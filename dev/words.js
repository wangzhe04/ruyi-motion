// Which sentences bring the first tools of this engine into a conversation, by the words of kimodo/registration.json and with the workbench's own matching.
// Call: node words.js <checkout of ruyi-workbench-oss> [file with sentences, default fixtures/sentences.json] [--all]
// The file is an object of lists of sentences. Prints how many of each list are caught, and the ones that are not (of a list named talk: the ones that are). --all prints every one.
const fs=require('fs'),path=require('path');
const args=process.argv.slice(2).filter(row=>row!=='--all'),all=process.argv.includes('--all');
if(!args[0]||/^-/.test(args[0])){console.log('usage: node words.js <workbench checkout> [sentences.json] [--all]');process.exit(args[0]?0:2)}
const source=fs.readFileSync(path.join(path.resolve(args[0]),'ruyi-workbench/app/src/03d-component-words.js'),'utf8');
const Words=new Function(source+';return ComponentWords')();
const mine=Words.read(JSON.parse(fs.readFileSync(path.join(__dirname,'..','kimodo','registration.json'),'utf8')));
if(mine.faults.length||!mine.triggers||!mine.rules||!mine.readOnly){console.log('The workbench does not use:',mine.faults);process.exit(1)}
const lists=JSON.parse(fs.readFileSync(args[1]?path.resolve(args[1]):path.join(__dirname,'fixtures','sentences.json'),'utf8'));
for(const [name,rows] of Object.entries(lists).filter(([,rows])=>Array.isArray(rows))){
  const found=rows.map(text=>[text,Words.first(mine.triggers,text)]),hits=found.filter(([,tools])=>tools.length).length;
  console.log(`${name}: ${hits} of ${rows.length}`);
  if(!args[1]&&((name==='bench'&&hits!==rows.length)||(name==='asked'&&hits<50)||(name==='talk'&&hits>4)))process.exitCode=1;
  for(const [text,tools] of found)if(all||(tools.length>0)===/talk|other/.test(name))console.log('  ',tools.length?'+':'-',text.replace(/\n/g,' ').slice(0,90),tools.length?'| '+tools.join(' '):'')}
