// npm run check: everything that needs no browser, three at a time
import { spawn } from 'node:child_process';
const jobs = [['gcode'], ['sim'], ...['vase', 'ripple', 'loops', 'picture', 'star', 'wave', 'plate', 'arc', 'wire', 'blobs', 'curtain', 'droop'].map((d) => ['gen', d, 'ends']), ['slicer'], ['export'], ['examples']];
const want = process.argv.slice(2); const list = want.length ? jobs.filter((j) => want.includes(j[0]) || want.includes(j[1])) : jobs;
let bad = 0;
const next = async () => { for (let j; (j = list.shift());) await new Promise((ok) => { const c = spawn(process.execPath, [new URL(`./${j[0]}.mjs`, import.meta.url).pathname, ...j.slice(1)]); let t = ''; c.stdout.on('data', (d) => (t += d)); c.stderr.on('data', (d) => (t += d)); c.on('close', (code) => { if (code) bad++; process.stdout.write(t); ok(); }); }); };
await Promise.all([next(), next(), next()]);
console.log(bad ? `✗ ${bad} of the checks failed` : '✓ all of it'); process.exit(bad ? 1 : 0);
