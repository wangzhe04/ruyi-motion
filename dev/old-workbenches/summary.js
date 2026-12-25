'use strict';
// Puts the differences of the last run in one place, read from the result-*.json files that compare.js wrote.
// Call: node summary.js <output folder> [names of the exports, default: every result there is]
// Needs: Node.js only.
const fs = require('node:fs'), path = require('node:path');
if (!process.argv[2]) { console.log('usage: node summary.js <output folder> [names]'); process.exit(2); }
const out = path.resolve(process.argv[2]);
const names = process.argv.length > 3 ? process.argv.slice(3) : fs.readdirSync(out).map(f => /^result-(.+)\.json$/.exec(f)?.[1]).filter(Boolean).sort();
for (const w of names) {
  let d; try { d = require(path.join(out, 'result-' + w + '.json')); } catch { console.log(w, 'no result'); continue; }
  console.log('=====', w);
  for (const j of d.jobs) {
    if (j.note) { console.log(j.name, j.note); continue; }
    const bad = j.state[1] === 'invalid';
    if (j.seenDiff.length || j.recordDiff.length || bad) console.log('--', j.name, j.operation, j.baseline, JSON.stringify(j.state), JSON.stringify(j.gate), '\n   seen', JSON.stringify(j.seenDiff).slice(0, 900), '\n   record', JSON.stringify(j.recordDiff).slice(0, 700), bad ? '\n   marks23 ' + JSON.stringify(j.marks23) : '');
  }
  const paths = {}; for (const j of d.jobs) for (const [p] of j.replyDiff || []) { const k = p.replace(/\.\d+(?=\.|$)/g, '[]'); (paths[k] ||= new Set()).add(j.name); }
  console.log('reply paths that differ:', Object.entries(paths).map(([p, n]) => p + ' (' + n.size + ')').join('; '));
  const v = {}; for (const x of d.variants) { const t = v[x.label] ||= { n: 0, state: 0, seen: 0, record: new Set(), grows: 0 }; t.n++; if (x.state[0] !== x.state[1] || x.gate[0] !== x.gate[1] || x.occlusions[0] !== x.occlusions[1]) t.state++; if (x.seenDiff.length) t.seen++; for (const r of x.recordDiff) t.record.add(JSON.stringify(r)); t.grows = Math.max(t.grows, x.replyGrows); }
  for (const [k, t] of Object.entries(v)) console.log('variant', k, '| n', t.n, '| verdict changed', t.state, '| seen changed', t.seen, '| record', [...t.record].slice(0, 4).join(' '), '| reply grows max', t.grows);
  console.log('new words:', d.newWords.map(x => x.at + '=' + x.word + (x.inSource ? '' : ' [NOT IN SOURCE]') + ' (' + x.jobs.length + ': ' + x.jobs[0] + ')').join('\n   '));
  console.log('film rows:', JSON.stringify(d.filmRows));
  console.log('occlusions 2.3:', d.jobs.filter(j => j.name.startsWith('film')).map(j => j.name + ' ' + j.marks22.occlusions + '/' + j.marks23.occlusions + ' ' + j.marks23.state + ' ' + j.marks23.gate + ' ' + JSON.stringify(j.marks23.conflicts) + JSON.stringify(j.marks23.warnings) + (j.marks23.differs ? ' differs ' + j.marks23.differs : '')).join(' | '));
  console.log('log lines', d.registration.logLines.length);
}
