'use strict';
// node steer.js <message> : speak into the running turn. Every use counts as one intervention.
const fs=require('fs'),path=require('path'),http=require('http');const L=__dirname;const t=JSON.parse(fs.readFileSync(path.join(L,'data','runtime.json'))).token;
const s=JSON.stringify({sessionId:fs.readFileSync(path.join(L,'out','session.txt'),'utf8'),message:process.argv[2],text:process.argv[2]});
const q=http.request({host:'127.0.0.1',port:JSON.parse(fs.readFileSync(path.join(__dirname,'bench.json'),'utf8')).port||18931,path:'/api/steer',method:'POST',headers:{'content-type':'application/json','content-length':Buffer.byteLength(s),'x-wcw-token':t}},x=>{let b='';x.on('data',d=>b+=d);x.on('end',()=>{console.log(x.statusCode,b);fs.appendFileSync(path.join(L,'out','interventions.txt'),new Date().toISOString()+' '+process.argv[2]+'\n');});});q.end(s);
