// Compares the words that start the motion tools in a workbench (its built-in expressions) with the words of kimodo/registration.json.
// Call: node words.js <checkout of ruyi-workbench-oss> [texts | how many differences to print]
// Needs: Node.js and that checkout (its app sources and dev-harness); registration.json is read from ../kimodo.
const fs=require('fs'),path=require('path');
if(!process.argv[2]||/^(-h|--help)$/.test(process.argv[2])){console.log('usage: node words.js <workbench checkout> [texts | count]');process.exit(process.argv[2]?0:2)}
const B=path.resolve(process.argv[2]),W=path.join(B,'ruyi-workbench/app/src')+path.sep,S=path.join(B,'dev-harness')+path.sep;
const src=fs.readFileSync(W+'06b-prompt-registry.js','utf8'); const texts={};
for(const f of['motionBrief','motionPlan','motionAssets']){texts[f]=[...src.matchAll(new RegExp('^    '+f+": ('(?:[^'\\\\]|\\\\.)*'),$",'gm'))].map(m=>eval(m[1]));}
if(process.argv[3]==='texts'){console.log(JSON.stringify(texts));process.exit()}
const a=fs.readFileSync(W+'07-autonomy.js','utf8').split('\n'); const re=l=>{const i=l.indexOf('/',l.indexOf('=')<0||l.trim().startsWith('if')?0:l.indexOf('=')),j=l.lastIndexOf('/i.test');return new RegExp(l.slice(i+1,j),'i')};
const pick=s=>re(a.find(l=>l.includes(s))); const link=pick('动作选片'), file=pick('const motionFile ='), joins=pick('const joins =');
const wide=new RegExp(a.find(l=>l.includes('motionFile || /motion_')).split('motionFile || /')[1].split('/i.test')[0],'i');
const t=JSON.parse(fs.readFileSync(path.join(__dirname,'..','kimodo','registration.json'),'utf8')).triggers;
const edge=/[a-z0-9]/i; const at=(s,w,from=0)=>{s=s.toLowerCase();w=w.toLowerCase();for(let i=s.indexOf(w,from);i>=0;i=s.indexOf(w,i+1)){if(edge.test(w[0])&&i&&edge.test(s[i-1]))continue;const e=i+w.length;if(edge.test(w[w.length-1])&&e<s.length&&edge.test(s[e]))continue;return i}return -1};
const any=(s,ws)=>ws.some(w=>at(s,w)>=0); const pair=(s,p)=>p.first.some(f=>{for(let i=at(s,f);i>=0;i=at(s,f,i+1)){const e=i+f.length;if(p.then.some(w=>{const j=at(s,w,e);return j>=0&&j-e<=p.within}))return true}return false});
const mine=s=>({link:any(s,t.words)||t.pairs.some(p=>pair(s,p)),first:!any(s,t.first.words)?'':any(s,t.first.cases[0].words)?'read':any(s,t.first.cases[1].words)?'join':'make'});
const old=s=>({link:link.test(s),first:!(file.test(s)||wide.test(s))?'':file.test(s)?'read':joins.test(s)?'join':'make'});
const say=new Set(); const walk=d=>{for(const f of fs.readdirSync(d,{withFileTypes:true})){const p=path.join(d,f.name);if(f.isDirectory()){if(!/node_modules|vendor|media/.test(f.name))walk(p)}else if(/\.(test\.)?(js|cjs|mjs|json|md)$/.test(f.name)&&fs.statSync(p).size<4e6){for(const m of fs.readFileSync(p,'utf8').matchAll(/(['"`])((?:(?!\1)[^\\\n$]){4,160})\1/g))if(/[\u4e00-\u9fff]|[a-z] [a-z]/i.test(m[2]))say.add(m[2])}}}; walk(S);
const N={all:0,link:0,first:0},bad=[]; let hits=0;
for(const s of say){N.all++;const o=old(s),m=mine(s);if(o.link||o.first)hits++;if(o.link!==m.link){N.link++;bad.push(['link',o.link,m.link,s])}if(o.first!==m.first){N.first++;bad.push(['first',o.first,m.first,s])}}
console.log(N,'called in',hits);for(const b of bad.slice(0,+process.argv[3]||60))console.log(b.join(' | ').slice(0,210));
