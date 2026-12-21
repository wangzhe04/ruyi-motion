// Exercise a trusted staged Workbench. No server, live registry, editor or model is started.
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const [src, data] = process.argv.slice(2);
const load = file => fs.readFileSync(path.join(src, file + '.js'), 'utf8');
const jobs = ['motion_asset_inspect','motion_asset_import','motion_asset_ue','motion_keyframe','motion_follow'];
const server = 'toolbox-kimodo';
const entry = {id:server, _toolbox:'kimodo'};
const config = {};
const tools = [...jobs, 'kimodo_status', 'motion_guide', 'kimodo_info'].map(name =>
  ({name,inputSchema:{type:'object',properties:{idempotencyKey:{},expectedSources:{}}}}));
const client = {tools, toolboxKimodo:true};
const ctx = {config, session:{id:'test',cwd:data},canPoll:()=>true};
const enabled = (_, name) => name !== 'disabled';
const runtime = load('04-permission-runtime');
const catalog = new Function('sanitizeServerId', 'bridgedToolFunctionName', 'mcpToolAllowed',
  runtime.slice(runtime.indexOf('function buildBridgedCatalog('), runtime.indexOf('async function collectBridgedToolsScan('))
    + '\nreturn buildBridgedCatalog;')(x=>x,(x,y)=>x+'__'+y,enabled);
const descriptors = () => catalog([entry],[{entry,list:[...tools,{name:'disabled'}]}]).tools.map(x=>x.function);
assert.equal(descriptors().length, tools.length);
for (const t of descriptors()) {
  const name = t.name.split('__')[1];
  assert.equal(!!t.parameters.properties.rlinkWait, jobs.includes(name) || name==='kimodo_status');
  if (jobs.includes(name)) assert(!t.parameters.properties.rlinkBrief);
}
process.env.RUYI_HYPERLINK='0';
assert(descriptors().every(t=>!t.parameters.properties.rlinkWait));
delete process.env.RUYI_HYPERLINK;

const deps = {RuyiHyperLink:{}, crypto, path, fsp:fs.promises, paths:{data}, PrivacyGateway:{active:()=>false},
  resolveExternalMcpServers:()=>[entry], enabledToolboxComponents:()=>[], mcpToolAllowed:enabled,
  mcpEntryFingerprint:()=>server, mcpClients:new Map([[server,client]]), mcpClientFingerprints:new Map([[server,server]]),
  readConfig:async()=>config, runKeyedChain:(_,key,f)=>f(), HyperLinkIndex:{forget(){}},
  atomicWriteJson:(p,v)=>fs.promises.writeFile(p,JSON.stringify(v)),
  RuyiMotionBrief:{capabilities:{},planning:()=>({})}, RuyiMotionCoach:{guide:{}}};
const adapter = new Function(...Object.keys(deps),
  ['04js-motion-policy', ...['04jsa-motion-timing','04jss-motion-phases'].filter(name =>
    fs.existsSync(path.join(src, name+'.js'))),'04jt-motion-assessment','04jy-hyperlink-evidence','04k-hyperlink'].map(load).join('\n')
    + '\nreturn RuyiHyperLink;')(...Object.values(deps));
const schema='ruyi.hyperlink.v1';
// Optional real stdio session against a temporary Motion studio with a single BVH fixture.
async function verifyEngine(python, plugin) {
  const child = require('node:child_process').spawn(python,['-I','-B','-X','utf8',plugin,'serve'],
    {stdio:['pipe','pipe','inherit'], cwd:path.dirname(plugin)});
  const lines = require('node:readline').createInterface({input:child.stdout})[Symbol.asyncIterator]();
  let serial = 0;
  async function rpc(method, params={}) {
    const id=++serial;
    child.stdin.write(JSON.stringify({jsonrpc:'2.0',id,method,params})+'\n');
    const message = JSON.parse((await lines.next()).value);
    assert.equal(message.id,id);
    assert(!message.error,JSON.stringify(message.error));
    return message.result;
  }
  try {
    const init=await rpc('initialize',{protocolVersion:'2025-11-25'});
    assert(init.instructions.includes('motion_guide'));
    client.tools=(await rpc('tools/list')).tools;
    client.callTool=async (name, args)=>{
      const result=await rpc('tools/call',{name,arguments:args});
      assert(!result.isError,JSON.stringify(result.content));
      return {ok:true,...result.structuredContent};
    };
    const call = (toolName, args) => adapter.call(client,{toolName,serverId:server},args,ctx);
    assert((await call('kimodo_info',{})).rlink.capabilities.assetImport);
    assert.equal((await call('motion_guide',{topics:['assets']})).topics[0].topic,'assets');
    const inventory=await call('motion_asset_inspect',{source:'inbox/fixture.bvh',bvhUp:'Z',rlinkWait:90});
    assert(inventory.ok && inventory.rlink.state==='done',JSON.stringify(inventory));
    const next=inventory.result.next;
    assert(next.arguments.expectedSources['inbox/fixture.bvh']);
    const imported=await call(next.tool,{...next.arguments,rlinkWait:120});
    assert(imported.ok && imported.rlink.state==='done',JSON.stringify(imported));
    const master=imported.rlink.artifacts.find(a=>a.role==='master');
    assert.equal(master.frames,31);
    assert.equal(master.joints,77);
    assert.equal(master.fidelity,'retargeted');
    assert.equal((await call('kimodo_status',{id:imported.id,scope:'masters'})).rlink.scope,'masters');
    console.log('Workbench and Motion MCP import passed');
  } finally {
    child.stdin.end();
  }
}

async function verify() {
  const assets = await adapter.inspect({action:'capabilities',query:'assets'},ctx,config);
  assert(assets.available && !assets.brief && assets.motionGuide.includes('motion_asset_import'));
  assert(assets.motionGuide.includes('tool_load') && assets.motionGuide.includes('exportReadback'));
  for (const query of [undefined,'motion']) {
    const caps = await adapter.inspect({action:'capabilities',query},ctx,config);
    for (const hint of ['motion_guide','kimodo_info','engine','assets','delivery','motion_asset_ue'])
      assert(caps.motionGuide.includes(hint));
  }
  for (const operation of jobs) {
    const calls = [];
    let id;
    client.callTool = async (tool, args) => {
      calls.push(tool);
      assert(!('rlinkWait' in args));
      if (tool===operation) {
        assert.match(args.idempotencyKey,/^[a-f0-9]{32}$/);
        id=crypto.createHash('sha256').update(schema+'/motion/'+args.idempotencyKey).digest('hex').slice(0,32);
        return {ok:true,id,state:'running'};
      }
      assert.equal(tool,'kimodo_status');
      assert.equal(args.id,id);
      const [name,type,role] = operation==='motion_asset_ue' ? ['sequence.ruyi.json','motion.sampled','source'] :
        operation==='motion_asset_inspect' ? ['asset.json','report','metadata'] : ['motion.npz','motion.clip','master'];
      const file = 'jobs/'+id+'/'+name;
      const link = {schema,profile:'motion',operation,checks:[{name:'artifact_integrity',status:'passed'}],
        artifacts:[{path:file,type,role,sha256:'a'.repeat(64),bytes:100}]};
      if (args.scope==='masters') {
        link.scope='masters';
        link.originDigest='b'.repeat(64);
        link.checks.push({name:'master_integrity',status:'passed'},{name:'auxiliary_integrity',status:'not_verified'});
        return {ok:true,id,state:'done',files:[file],scope:'masters',code:'motion.master_verified',rlink:link};
      }
      return {ok:true,id,state:'done',files:[file],rlink:link};
    };
    const call = (toolName, args) => adapter.call(client,{toolName,serverId:server},args,ctx);
    const denied = await call(operation,{rlinkBrief:{}});
    assert.equal(denied.code,'rlink.brief');
    const badWait = await call(operation,{rlinkWait:301});
    assert.equal(badWait.code,'rlink.invalid_wait');
    assert.equal(calls.length,0);
    let result = await call(operation,{rlinkWait:operation==='motion_asset_ue'?0:2});
    if (operation==='motion_asset_ue') {
      assert(result.pending);
      assert.equal(result.rlink.resume.id,id);
      result = await call('kimodo_status',{id,rlinkWait:2});
    }
    assert.deepEqual(calls,[operation,'kimodo_status']);
    assert(result.ok && result.rlink.state==='done',JSON.stringify(result));
    assert.notEqual(result.rlink.recorded,false);
    assert.equal(result.rlink.operation,operation);
    assert.equal(result.rlink.artifacts[0].role,
      operation==='motion_asset_ue'?'source':operation==='motion_asset_inspect'?'metadata':'master');
    const scoped = await call('kimodo_status',{id,scope:'masters'});
    if (result.rlink.artifacts[0].role==='master') {
      assert(scoped.ok && scoped.rlink.scope==='masters');
      assert.notEqual(scoped.rlink.run,result.rlink.run);
    } else assert.equal(scoped.code,'rlink.scope');
  }
}
verify().then(()=>process.argv[4] && verifyEngine(process.argv[4],process.argv[5]))
  .catch(err=>{console.error(err);process.exitCode=1});
