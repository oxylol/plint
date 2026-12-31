// Every design with its own values and at the ends of its sliders: it must come out as a program that can be printed.
import { compile, run } from '../public/js/core/gcode.js';
import { simulate } from '../public/js/core/sim.js';
import { findings, clock } from '../public/js/core/report.js';
import { setupFor } from '../public/js/core/machine.js';
import { DESIGNS, generate, paramsOf } from '../public/js/gen/index.js';
import { check, near, done } from './lib.mjs';

// node test/gen.mjs [design] [-v] [ends]: ends also tries every slider at both ends and the other nozzles
const setup = setupFor(), only = process.argv[2]?.startsWith('-') ? null : process.argv[2], verbose = process.argv.includes('-v'), ends = !only || process.argv.includes('ends');
export function go(id, params, st = setup) {
  const t0 = Date.now(), g = generate(id, params, st), t1 = Date.now(), prog = run(compile(g.text), { setup: st }), t2 = Date.now(), r = simulate(prog.moves, { setup: st });
  return { ...g, prog, r, s: r.stats, f: findings(r, prog, { setup: st }), ms: [t1 - t0, t2 - t1, Date.now() - t2], kb: Math.round(g.text.length / 1024) };
}
const bad = (o) => o.f.filter((q) => q.level === 'fault');
for (const d of DESIGNS) {
  if (d.id === 'model' || (only && only !== d.id)) continue;
  const o = go(d.id, {});
  const cls = o.s.cls.map((v) => Math.round(v / Math.max(1, o.s.path) * 1000) / 10);
  console.log(`  ${d.id.padEnd(8)} ${String(o.prog.moves.n).padStart(7)} moves ${String(o.kb).padStart(5)} KB  ${clock(o.s.time).padStart(12)}  ${o.s.grams.toFixed(1).padStart(6)} g  bed/on/side/steep/free % ${cls.slice(0, 5).join(' ')}  gen/run/sim ${o.ms.join('/')} ms`);
  if (verbose) { for (const q of o.f) console.log(`      ${q.level}: ${q.title}. ${q.text}`); for (const q of o.notes) console.log(`      note: ${q}`); }
  check(`${d.id}: no faults as it comes`, !bad(o).length, bad(o).map((q) => [q.title, q.text]));
  check(`${d.id}: no warnings as it comes`, !o.f.some((q) => q.level === 'warn'), o.f.filter((q) => q.level === 'warn').map((q) => [q.title, q.text]));
  check(`${d.id}: on the bed`, o.s.bedArea > 100, o.s.bedArea);
}
if (ends) {
  // each slider alone at both ends, on a smaller print: no crash, no line the printer cannot read, nothing outside
  let n = 0; const small = { height: 14, belly: 0 };
  for (const d of DESIGNS) {
    if (d.id === 'model' || (only && only !== d.id)) continue;
    for (const q of paramsOf(d, setup)) for (const v of q.choices ? Object.keys(q.choices) : q.kind ? [] : [q.min, q.max]) {
      const p = { ...small, [q.id]: v }; if (d.id === 'plate' && q.id !== 'size') p.size = 40;
      if (q.id === 'height' && v > 60) p.height = 60;
      let o; try { o = go(d.id, p); } catch (e) { check(`${d.id} ${q.id}=${v}`, false, e.stack); continue; }
      n++;
      const wrong = o.f.filter((x) => ['code', 'empty', 'below', 'cold', 'nobed', 'tip', 'flow'].includes(x.id) && x.level === 'fault');
      check(`${d.id} ${q.id}=${v}`, !wrong.length && !/NaN|Infinity|undefined/.test(o.text), wrong.map((x) => [x.title, x.text]));
      if (verbose) for (const x of o.f.filter((y) => y.level === 'fault')) console.log(`   ${d.id} ${q.id}=${v}: ${x.title}. ${x.text}`);
    }
  }
  console.log(`  ${n} slider ends`);
  for (const noz of [0.2, 0.6, 0.8]) for (const d of DESIGNS) { if (d.id === 'model' || (only && only !== d.id)) continue; const st = setupFor({ nozzle: noz }); const o = go(d.id, { height: 14, belly: 0 }, st); check(`${d.id} with the ${noz} nozzle`, !bad(o).length, bad(o).map((q) => [q.title, q.text])); }
}
void near;
done(`generator ${only || ''}`);
