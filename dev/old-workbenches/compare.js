'use strict';
// Reads the recorded answers of 2.2 and of the engine under test, and both registrations, with the code of one older workbench.
// Call: node compare.js <workbench export> <engine kimodo folder> <output folder of all.py> [registration]
// Needs: Node.js, an export of ruyi-workbench-oss (see README.md) and the answers-*.json and reg-* folders that all.py wrote.
const path = require('node:path'), fs = require('node:fs'), crypto = require('node:crypto');
if (process.argv.length < 5) { console.log('usage: node compare.js <workbench export> <engine folder> <output folder> [registration]'); process.exit(2); }
const base = path.resolve(process.argv[2]), engineFolder = path.resolve(process.argv[3]), here = path.resolve(process.argv[4]);
require(base + '/dev-harness/lib/self-isolate-home');
const { loadServerInternals } = require(base + '/dev-harness/lib/server-internals');
const { releaseEnvironment } = require(base + '/dev-harness/lib/release-checks');
const read = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const published = read(path.join(engineFolder, 'frozen_2_2_answers.json')).answers;
const regOnly = process.argv[5] === 'registration';
const old22 = regOnly ? {} : read(path.join(here, 'answers-2.2.json')).answers, new23 = regOnly ? {} : read(path.join(here, 'answers-2.3.json')).answers;
const root = path.join(here, 'wb-' + path.basename(base)); fs.rmSync(root, { recursive: true, force: true }); fs.mkdirSync(root, { recursive: true });
const [data, components, engine] = ['data', 'components', 'engine'].map(n => path.join(root, n));
for (const d of [data, components, engine]) fs.mkdirSync(d);
Object.assign(process.env, releaseEnvironment(path.join(root, 'home'), data), { RUYI_TOOLBOX_HOME: root, RUYI_HYPERLINK: '1', RUYI_BUNDLED_COMPONENTS: '0' });
const config = { privacyModeV1: 'off', toolbox: { autoDiscover: true, disabled: [] }, desktopMcp: { enabled: false, autodetect: false }, externalMcpServers: [], autoImportMcpServers: false };
fs.writeFileSync(path.join(data, 'config.json'), JSON.stringify(config));
const file = path.join(components, 'kimodo.json');
fs.writeFileSync(file, JSON.stringify({ schema: 1, id: 'kimodo', kind: 'mcp', version: '2.1.0', run: { cwd: engine, command: process.execPath, args: ['--version'] } }));
const app = loadServerInternals(['RuyiHyperLink', 'scanToolboxComponents', 'resolveExternalMcpServers', 'mcpClients', 'mcpEntryFingerprint', 'mcpClientFingerprints', 'flushWorkbenchLogs']);
const id = 'toolbox-kimodo', sha = t => crypto.createHash('sha256').update(t).digest('hex');
let answer, n = 0;
const client = { id, toolboxKimodo: true, tools: [{ name: 'kimodo_status', inputSchema: { type: 'object', properties: {} } }], callTool: async () => structuredClone({ ok: true, ...answer }) };
app.mcpClients.set(id, client); app.mcpClientFingerprints.set(id, app.mcpEntryFingerprint(app.resolveExternalMcpServers(config).find(e => e.id === id)));
async function see(value) {
  const cwd = path.join(root, 'p' + ++n); fs.mkdirSync(cwd);
  const ctx = { session: { id: 's' + n, cwd, mcpServers: [id] }, config, workingDir: cwd, canPoll: () => true };
  answer = value; const reply = await app.RuyiHyperLink.call(client, { serverId: id, toolName: 'kimodo_status' }, { id: value.id }, ctx);
  let row = null; try { row = read(path.join(data, 'hyperlink', sha(cwd), reply.rlink.run + '.json')); } catch {}
  return { reply, row };
}
const NOISE = new Set(['created', 'updated', 'verifiedAt', 'run', 'identity', 'digest', 'ref', 'bytes', 'sha256', 'timing']);
const plain = v => Array.isArray(v) ? v.map(plain) : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).filter(([k]) => !NOISE.has(k)).map(([k, x]) => [k, plain(x)]))
  : typeof v === 'string' ? v.replace(/[a-f0-9]{32,64}/g, '#').replace(/rlink:[\w-]+:/g, 'rlink:') : v;
function diff(a, b, at, out) {
  if (a === b) return out;
  if (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= 1e-4 * Math.max(1, Math.abs(a))) return out;
  if (a && b && typeof a === 'object' && typeof b === 'object' && Array.isArray(a) === Array.isArray(b)) { for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) diff(a[k], b[k], at + '.' + k, out); return out; }
  const s = v => v === undefined ? '(none)' : JSON.stringify(v).slice(0, 260);
  out.push([at, s(a), s(b)]); return out;
}
// What a person sees of a job: valid or not, the verdict, the marks with their reasons, and sentences.
const marks = ({ reply, row }) => ({ state: row?.state ?? '(no record)', gate: reply.quality_gate, conflicts: (reply.conflicts || []).map(c => c.reason ? c.kind + ': ' + c.reason : c.kind),
  warnings: (reply.warnings || []).map(c => c.reason ? c.kind + ': ' + c.reason : c.kind), differs: row?.differs, reason: row?.reason, next: reply.nextActions, occlusions: reply.occlusions?.length });
const words = (v, at, out) => { if (Array.isArray(v)) v.forEach(x => words(x, at + '[]', out)); else if (v && typeof v === 'object') for (const [k, x] of Object.entries(v)) words(x, at + '.' + (/[\/]|^[a-f0-9]{32,64}$/.test(k) ? '*' : k), out);
  else if (typeof v === 'string' && /^[A-Za-z][\w.-]{0,59}$/.test(v) && !/^[a-f0-9]{32,64}$/.test(v)) out.add(at + '=' + v); return out; };
let source = '';
(function walk(dir) { for (const e of fs.readdirSync(dir, { withFileTypes: true })) { const p = path.join(dir, e.name); if (e.isDirectory()) walk(p); else if (/\.js$/.test(e.name) && e.name !== 'server.js') source += fs.readFileSync(p, 'utf8'); } })(path.join(base, 'ruyi-workbench/app/src'));
const known = w => new RegExp('(^|[^\\w.-])' + w.replace(/[.]/g, '\\.') + '([^\\w-]|$)').test(source);

(async () => {
  const report = { workbench: base, jobs: [], variants: [], registration: {}, unknownNewWords: [], newWords: [] };
  const newWords = new Map();
  for (const name of Object.keys(new23)) {
    const before = (published[name] || old22[name])?.answer; if (!before) { report.jobs.push({ name, note: 'no 2.2 answer' }); continue; }
    const after = new23[name].answer, a = await see(before), b = await see(after);
    const mark = diff(plain(marks(a)), plain(marks(b)), 'seen', []), record = diff(plain(a.row), plain(b.row), 'record', []), reply = diff(plain(a.reply), plain(b.reply), 'reply', []);
    report.jobs.push({ name, baseline: published[name] ? 'published 2.2.0' : 'mo22 run', operation: after.rlink?.operation, state: [a.row?.state, b.row?.state], gate: [a.reply.quality_gate, b.reply.quality_gate],
      marks22: marks(a), marks23: marks(b), seenDiff: mark, recordDiff: record, replyDiff: reply });
    const was = words(before, '', new Set()), now = words(after, '', new Set());
    for (const w of now) if (!was.has(w) && !/^\.rlink\.(rules|request|film)\b/.test(w)) newWords.set(w, [...(newWords.get(w) || []), name]);
  }
  for (const [w, jobs] of newWords) { const [at, word] = w.split('='); report.newWords.push({ at, word, jobs, inSource: known(word) }); }
  // New things put into real 2.3 answers, each read beside the same answer without them.
  const vary = async (label, name, baseline, changed) => { const a = await see(baseline), b = await see(changed);
    report.variants.push({ label, name, state: [a.row?.state, b.row?.state], gate: [a.reply.quality_gate, b.reply.quality_gate], occlusions: [a.reply.occlusions?.length, b.reply.occlusions?.length],
      seenDiff: diff(plain(marks(a)), plain(marks(b)), 'seen', []), recordDiff: diff(plain(a.row), plain(b.row), 'record', []), replyDiffCount: diff(plain(a.reply), plain(b.reply), 'reply', []).length,
      replyGrows: JSON.stringify(b.reply).length - JSON.stringify(a.reply).length }); };
  for (const [name, { answer: x }] of Object.entries(new23)) {
    if (!x.rlink) continue;
    const without = structuredClone(x); delete without.rlink.request; delete without.rlink.rules; delete without.rlink.film;
    await vary('rlink.request + rules + film', name, without, x);
    const warned = structuredClone(x);
    if (warned.result) { warned.result.warnings = [...(warned.result.warnings || []),
      'expectedFrames names the length that engines up to 2.2 gave, so the last frame of a clip of more than 30 frames per second is left out as they did. Without expectedFrames, or with the new length, the clip keeps its end.',
      'No toes were recognised for the left foot, though it has a bone below it: ball_l. If that is the toes, name it in the mapping.']; await vary('new warnings', name, x, warned); }
  }
  const films = Object.entries(new23).filter(([k]) => k.startsWith('film:'));
  const all = films.flatMap(([, v]) => v.answer.result?.look || []), newer = all.filter(r => ['camera', 'unseen'].includes(r.kind));
  report.filmRows = Object.fromEntries(films.map(([k, v]) => [k, { rows: (v.answer.result?.look || []).map(r => r.kind), filmRules: v.answer.rlink?.film?.rules }]));
  if (films.length && newer.length) {
    const [name, { answer: x }] = films.find(([, v]) => v.answer.result?.look?.length) || films[0];
    const pair = i => ['depth', 'hidden-hand'].map(kind => ({ kind, limb: 'left-arm', side: 'left', frame: 2 * i, startFrame: 2 * i, endFrame: 2 * i + 1, text: 'row', notes: [{ kind: 'depth' }], shot: 0 }));
    const full = structuredClone(x); full.result.look = Array.from({ length: 12 }, (_, i) => pair(i)).flat(); full.result.lookCount = 24;
    const more = structuredClone(full); more.result.look.push(...Array.from({ length: 6 }, (_, i) => newer[i % newer.length])); more.result.lookCount = 30;
    await vary('6 camera/unseen rows after 24 old rows', name, full, more);
  }
  // Registration files.
  for (const engineName of ['2.2', '2.3']) {
    for (const f of fs.readdirSync(components)) fs.rmSync(path.join(components, f));
    const dir = path.join(here, 'reg-' + engineName);
    for (const f of fs.readdirSync(dir)) fs.copyFileSync(path.join(dir, f), path.join(components, f));
    await new Promise(r => setTimeout(r, 2600));
    const list = app.scanToolboxComponents(), entry = app.resolveExternalMcpServers(config).find(e => e.id === id);
    report.registration[engineName] = { sizes: Object.fromEntries(fs.readdirSync(dir).map(f => [f, fs.statSync(path.join(dir, f)).size])), installed: list.map(c => c.id).sort(),
      components: list.map(c => plain(c)).sort((a, b) => a.id.localeCompare(b.id)), offered: !!entry, entry: entry && plain(entry), fingerprint: entry && app.mcpEntryFingerprint(entry) };
  }
  report.registration.diff = diff(report.registration['2.2'], report.registration['2.3'], 'reg', []);
  await app.flushWorkbenchLogs();
  const logs = []; (function walk(dir) { for (const e of fs.readdirSync(dir, { withFileTypes: true })) { const p = path.join(dir, e.name); if (e.isDirectory()) walk(p); else if (/\.(jsonl|log)$/.test(e.name)) logs.push(...fs.readFileSync(p, 'utf8').split('\n').filter(l => /toolbox|component|"level":"(warn|error)"/i.test(l))); } })(data);
  report.registration.logLines = logs.slice(0, 20);
  fs.writeFileSync(path.join(here, (regOnly ? 'registration-' : 'result-') + path.basename(base) + '.json'), JSON.stringify(report, null, 1));
  const same = report.jobs.filter(j => j.state && !j.seenDiff.length && !j.recordDiff.length);
  console.log(path.basename(base), 'jobs', report.jobs.length, 'seen+record same', same.length, 'different', report.jobs.length - same.length,
    'invalid 2.2', report.jobs.filter(j => j.state?.[0] === 'invalid').length, 'invalid 2.3', report.jobs.filter(j => j.state?.[1] === 'invalid').length);
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
