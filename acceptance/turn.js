'use strict';
// node turn.js <label> <message> : one user message in the same conversation. Approves only Motion/HyperLink tools.
const fs=require('fs'),path=require('path'),http=require('http');const L=__dirname,port=JSON.parse(fs.readFileSync(path.join(__dirname,'bench.json'),'utf8')).port||18931;
const token=JSON.parse(fs.readFileSync(path.join(L,'data','runtime.json'))).token;
const [label,message]=process.argv.slice(2),sf=path.join(L,'out','session.txt');
const post=(p,b)=>new Promise(r=>{const s=JSON.stringify(b),q=http.request({host:'127.0.0.1',port,path:p,method:'POST',headers:{'content-type':'application/json','content-length':Buffer.byteLength(s),'x-wcw-token':token}},x=>{let t='';x.on('data',d=>t+=d);x.on('end',()=>r({status:x.statusCode,body:t}));});q.end(s);});
(async()=>{let sid=fs.existsSync(sf)?fs.readFileSync(sf,'utf8'):'';
  if(!sid){const r=await post('/api/sessions',{title:'acceptance',cwd:path.join(L,'work')});sid=JSON.parse(r.body).session.id;fs.writeFileSync(sf,sid);}
  const log=path.join(L,'out',label+'.jsonl'),t0=Date.now(),sum={label,message,tools:{},errors:0,approvals:[],questions:[]};let text='';const at=()=>((Date.now()-t0)/1000).toFixed(0)+'s';
  const s=JSON.stringify({sessionId:sid,message,cwd:path.join(L,'work'),provider:'deepseek',model:'deepseek-flash'});
  await new Promise(done=>{const q=http.request({host:'127.0.0.1',port,path:'/api/chat/stream',method:'POST',headers:{'content-type':'application/json','content-length':Buffer.byteLength(s),'x-wcw-token':token}},x=>{let b='';
    x.on('data',d=>{b+=d;let n;while((n=b.indexOf('\n'))>=0){const l=b.slice(0,n);b=b.slice(n+1);if(!l.trim())continue;let e;try{e=JSON.parse(l);}catch{continue;}fs.appendFileSync(log,l+'\n');
      if(e.type==='assistant_delta')text+=e.text||'';
      if(e.type==='tool_use'){sum.tools[e.name]=(sum.tools[e.name]||0)+1;console.log(at(),'TOOL',e.name,JSON.stringify(e.input||{}).slice(0,420));}
      if(e.type==='tool_result'){if(e.isError)sum.errors++;console.log(at(),e.isError?'  ERR':'  ok',(typeof e.content==='string'?e.content:JSON.stringify(e.content)).slice(0,e.isError?700:260));}
      if(e.type==='permission_request'){const ok=/kimodo|motion|hyperlink/i.test(e.toolName+JSON.stringify(e.input?.tool||e.input?.name||''));sum.approvals.push([e.toolName,ok]);console.log(at(),'APPROVE?',e.toolName,ok,JSON.stringify(e.input||{}).slice(0,300));post('/api/permission/decision',{requestId:e.requestId,behavior:ok?'allow':'deny',message:'请只用动作工具'});}
      if(e.type==='ask_user'){sum.questions.push(e.questions);console.log(at(),'ASK',JSON.stringify(e.questions).slice(0,900));}
      if(e.type==='error'||e.type==='result')console.log(at(),e.type,JSON.stringify(e).slice(0,400));}});x.on('end',done);});q.on('error',e=>{console.log('ERR',e.message);done();});q.end(s);});
  sum.seconds=(Date.now()-t0)/1000;sum.reply=text;fs.appendFileSync(path.join(L,'out','summary.jsonl'),JSON.stringify(sum)+'\n');console.log('=== REPLY\n'+text+'\n===',sum.seconds,'s',JSON.stringify(sum.tools),'errors',sum.errors,'approvals',sum.approvals.length,'questions',sum.questions.length);
})();
