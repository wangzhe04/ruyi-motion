'use strict';
// Isolated workbench + a loopback proxy that adds the key. The key never reaches config, logs or child env.
const fs=require('fs'),path=require('path'),http=require('http'),https=require('https'),cp=require('child_process');
const L=__dirname,cfg=JSON.parse(fs.readFileSync(path.join(L,'bench.json'),'utf8')),WB=cfg.workbench;
if(!process.env.KEYFILE)throw Error('Set KEYFILE to the text file that holds the DeepSeek key.');
const {releaseEnvironment}=require(WB+'/dev-harness/lib/release-checks');
const key=fs.readFileSync(process.env.KEYFILE,'utf8').replace(/^\uFEFF/,'').trim();
const usage=path.join(L,'out','usage.jsonl');
const proxy=http.createServer((req,res)=>{const c=[];req.on('data',d=>c.push(d));req.on('end',()=>{
  const body=Buffer.concat(c),t=Date.now();let model='',msgs=0;try{const j=JSON.parse(body);model=j.model;msgs=j.messages?.length;
    if(model!=='deepseek-flash'){res.writeHead(400);return res.end('{"error":{"message":"only deepseek-flash"}}');}}catch{}
  const up=https.request({host:'api.deepseek.com',path:req.url,method:req.method,headers:{'content-type':'application/json','accept':req.headers.accept||'*/*',
    'content-length':body.length,authorization:'Bearer '+key}},r=>{res.writeHead(r.statusCode,{'content-type':r.headers['content-type']||'application/json'});
    let tail='',first=0;r.on('data',d=>{first=first||Date.now();tail=(tail+d).slice(-6000);res.write(d);});
    r.on('end',()=>{res.end();let u=null;for(const m of tail.matchAll(/"usage":(\{[^}]*(?:\{[^}]*\}[^}]*)*\})/g))try{u=JSON.parse(m[1]);}catch{}
      fs.appendFileSync(usage,JSON.stringify({at:t,ms:Date.now()-t,ttfb:first-t,status:r.statusCode,msgs,u})+'\n');});});
  up.on('error',e=>{try{res.writeHead(502);res.end('{}');}catch{}});up.end(body);});});
proxy.listen(0,'127.0.0.1',()=>{
  const P=proxy.address().port,data=path.join(L,'data'),cwd=path.join(L,'work');fs.mkdirSync(data,{recursive:true});
  const m={id:'deepseek-flash',label:'DeepSeek Flash'};
  const env=releaseEnvironment(path.join(L,'home'),data);
  for(const k of Object.keys(env))if(/KEY|TOKEN|AUTH|SECRET|PASSWORD|CREDENTIAL/i.test(k))delete env[k];
  Object.assign(env,{RUYI_TOOLBOX_HOME:path.join(L,'registry'),RUYI_TOOLBOX_COMPONENTS_DIR:path.join(L,'registry','components'),RUYI_HYPERLINK:'1'});
  if(!fs.existsSync(path.join(data,'config.json')))fs.writeFileSync(path.join(data,'config.json'),JSON.stringify({
    permissionMode:'auto',privacyModeV1:'off',toolbox:{autoDiscover:true},desktopMcp:{enabled:false,autodetect:false},externalMcpServers:[],
    autoImportMcpServers:false,defaultWorkspace:cwd,stewardEnabledV1:false,schedulerEnabledV1:false,
    providers:[{id:'deepseek',label:'DeepSeek',type:'openai-compat',baseUrl:'http://127.0.0.1:'+P,apiKey:'proxy-adds-it',model:m.id,models:[m],reasoning:true}],activeProvider:'deepseek'}));
  else{const f=path.join(data,'config.json'),c=JSON.parse(fs.readFileSync(f));c.providers.find(p=>p.id==='deepseek').baseUrl='http://127.0.0.1:'+P;fs.writeFileSync(f,JSON.stringify(c));}
  const port=cfg.port||18931,w=cp.spawn(process.execPath,['app/server.js','serve','--port',String(port)],{cwd:WB+'/ruyi-workbench',env,windowsHide:true});
  for(const s of[w.stdout,w.stderr])s.on('data',d=>fs.appendFileSync(path.join(L,'out','server.log'),d));
  w.on('exit',c=>{console.log('server exit',c);process.exit(1);});console.log('proxy',P,'workbench',port,'pid',w.pid);
  const quit=setInterval(()=>{if(fs.existsSync(path.join(L,'STOP'))){clearInterval(quit);w.kill();}},1000);
});
