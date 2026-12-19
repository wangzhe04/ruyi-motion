'use strict';
// node answer.js <option id or text>... : answer the open question of the running turn, one answer for each of its parts. Counts as one intervention.
const fs=require('fs'),path=require('path'),http=require('http');const L=__dirname,out=path.join(L,'out');
const t=JSON.parse(fs.readFileSync(path.join(L,'data','runtime.json'))).token,port=JSON.parse(fs.readFileSync(path.join(L,'bench.json'),'utf8')).port||18931;
const asked=fs.readdirSync(out).filter(f=>/^t.*\.jsonl$/.test(f)).map(f=>path.join(out,f)).sort((a,b)=>fs.statSync(b).mtimeMs-fs.statSync(a).mtimeMs)[0];
const ask=fs.readFileSync(asked,'utf8').split('\n').filter(Boolean).map(l=>JSON.parse(l)).filter(e=>e.type==='ask_user').pop();
if(!ask||process.argv.length<3)throw Error('node answer.js <option id or text>..., while a question is open');
const s=JSON.stringify({sessionId:fs.readFileSync(path.join(out,'session.txt'),'utf8'),questionId:ask.questionId,
  answers:ask.questions.map((q,i)=>({questionId:q.id,answer:[process.argv[2+i]??process.argv[2]]}))});
const q=http.request({host:'127.0.0.1',port,path:'/api/chat/answer',method:'POST',headers:{'content-type':'application/json','content-length':Buffer.byteLength(s),'x-wcw-token':t}},x=>{let b='';x.on('data',d=>b+=d);x.on('end',()=>{
  console.log(x.statusCode,b);if(x.statusCode===200)fs.appendFileSync(path.join(out,'interventions.txt'),new Date().toISOString()+' answer '+process.argv.slice(2).join(' | ')+'\n');});});q.end(s);
