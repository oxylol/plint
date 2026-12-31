import { compile, run } from '../public/js/core/gcode.js';
import { simulate, plan, BED, ON, SIDE, STEEP, FREE } from '../public/js/core/sim.js';
import { setupFor, beadArea, FIL_AREA } from '../public/js/core/machine.js';
import { findings, reportText, clock } from '../public/js/core/report.js';
import { check, near, done } from './lib.mjs';
const setup = setupFor({}, {});
const sim = (t, o = {}) => { const r = run(compile(t), { setup }); if (r.errors.length) throw new Error(JSON.stringify(r.errors)); return { ...simulate(r.moves, { setup, ...o }), m: r.moves }; };
const P = 'BEAD W0.45 H0.2\n';
const line = (x0, y, x1, z, f = 1800) => `G0 X${x0} Y${y} Z${z} F9000\nG1 X${x1} E[BEAD] F${f}\n`;

{ // time, against numbers worked out by hand
  const t = (g) => { const r = run(compile(g), { start: [0, 0, 0] }); return plan(r.moves).total; };
  // 100 mm at 100 mm/s with 1000 mm/s²: 0.1 s up, 0.1 s down over 10 mm, 90 mm at 100 mm/s
  check('time: trapezoid', near(t('M204 S1000\nG1 X100 F6000'), 1.1, 1e-3), t('M204 S1000\nG1 X100 F6000'));
  check('time: never reaches its speed', near(t('M204 S1000\nG1 X1 F60000'), 2 * Math.sqrt(1 / 1000), 1e-3));
  check('time: a straight line in pieces takes the same', near(t('M204 S1000\nG1 X50 F6000\nG1 X100'), 1.1, 2e-3), t('M204 S1000\nG1 X50 F6000\nG1 X100'));
  check('time: a sharp corner costs time', t('M204 S1000\nG1 X50 F6000\nG1 Y50') > 1.15);
  check('time: Z cannot go faster than 20 mm/s', near(t('G1 Z20 F60000'), 1.04, 0.01), t('G1 Z20 F60000'));
  check('time: dwell', near(t('G1 X0.001 F60\nG4 P1500'), 1.5, 0.01));
}
{ // on the bed, on a strand, beside one, in the air
  const w = sim(P + line(100, 100, 140, 0.2) + line(100, 100, 140, 0.4));
  check('first on the bed, second on the first', w.stats.cls[BED] > 39 && w.stats.cls[ON] > 39 && w.stats.cls[FREE] === 0, w.stats.cls);
  check('width comes out as asked', near(w.beads.a[6], 0.45, 0.02) && near(w.beads.a[7], 0.2, 0.02), [w.beads.a[6], w.beads.a[7]]);
  check('contact with the bed', near(w.stats.bedArea, 40 * 0.45, 3), w.stats.bedArea);
  // two posts, and a strand from one to the other
  let g = P; for (let z = 0.2; z < 2.01; z += 0.2) for (const x of [100, 130]) for (let y = 0; y < 5; y++) g += line(x, 100 + y * 0.45, x + 5, z.toFixed(1));
  const br = sim(`${g}G0 X102 Y101 Z2.2 F9000\nG1 X133 E[BEAD] F600`);
  const run1 = br.runs.find((r) => r.len > 5);
  check('a bridge: one free strand, held at both ends', br.runs.length === 1 && run1?.startHeld && run1?.endHeld && near(run1.len, 25, 1.2), br.runs);
  const loose = sim(`${g}G0 X102 Y101 Z2.2 F9000\nG1 X120 E[BEAD] F600`);
  check('a loose end is seen', loose.runs[0]?.startHeld && !loose.runs[0]?.endHeld, loose.runs);
  const lost = sim(`${g}G0 X110 Y101 Z2.2 F9000\nG1 X120 E[BEAD] F600`);
  check('a strand that starts in the air is seen', lost.runs[0] && !lost.runs[0].startHeld, lost.runs);
  // beside each other, both past the edge of the post
  const shelf = sim(`${g}G0 X100 Y102.1 Z2.0 F9000\nBEAD D0.4\nG1 X105 Y102.2 E[BEAD] F300\nG0 X105 Y102.6 F9000\nG1 X100 E[BEAD] F300\nG0 X100 Y103 F9000\nG1 X105 E[BEAD] F300`);
  check('strands laid beside each other hold each other', shelf.stats.cls[SIDE] > 8 && shelf.runs.length === 0, [shelf.stats.cls, shelf.runs.length]);
  const steep = sim(P + line(100, 100, 140, 0.2) + line(100, 100.32, 140, 0.4));
  check('a strand half over the edge is steep', steep.stats.cls[STEEP] + steep.stats.cls[ON] > 39 && steep.stats.cls[FREE] === 0, steep.stats.cls);
  const off = sim(P + line(100, 100, 140, 0.2) + line(100, 102, 140, 0.4));
  check('a layer beside its layer is in the air', off.stats.cls[FREE] > 38, off.stats.cls);
}
{ // the nozzle and the head
  let tower = P; for (let k = 1; k <= 60; k++) tower += line(100, 100, 104, (k * 0.2).toFixed(1)) + line(100, 100.45, 104, (k * 0.2).toFixed(1));
  const kinds = (r) => [...new Set(r.hits.map((h) => h.kind))];
  check('layer on layer: nothing in the way', kinds(sim(tower)).length === 0, sim(tower).hits.slice(0, 3));
  let r = sim(`${tower}G0 Z8 F600\nG0 X110 F6000`);
  check('travel through the tower', kinds(r).includes('tip'), kinds(r));
  r = sim(`${tower}G0 Z20 F600\nG0 X140 F6000\nG0 Z1 F600\nG1 X150 E1`);
  check('printing low beside a 12 mm tower: the head hits it', kinds(r).includes('head') && !kinds(r).includes('tip'), kinds(r));
  r = sim(`${tower}G0 Z20 F600\nG0 X200 F6000\nG0 Z1 F600\nG1 X220 E1`);
  check('the same 100 mm away: free', kinds(r).length === 0, r.hits.slice(0, 2));
  // a wave 3 mm high on layers that follow it: gentle passes, steep does not
  const wave = (len) => `BEAD W0.45 H0.2\nG0 X50 Y100 Z0.2 F9000\n#1=0\nWHILE [#1 LT 100] DO1\n#1=#1+0.5\nG1 X[50+#1] Z[0.2+1.5-1.5*COS[#1*360/${len}]] E[BEAD] F1200\nEND1\n`;
  check('a gentle wave clears the nozzle', !sim(wave(40)).hits.length, sim(wave(40)).hits.slice(0, 2));
  check('a steep wave touches the cone', kinds(sim(wave(6))).includes('cone'), kinds(sim(wave(6))));
  check('the steepest slope is measured', near(sim(wave(40)).stats.maxSlope, Math.atan(1.5 * 2 * Math.PI / 40) * 180 / Math.PI, 0.5), sim(wave(40)).stats.maxSlope);
}
{ // limits
  let r = sim(P + 'G0 X250 Y10 Z0.2 F9000\nG1 X260 E[BEAD]');
  check('outside the bed', r.outside.length === 1 && near(r.outside[0].amount, 4, 0.01));
  r = sim(P + 'G0 X100 Y10 Z-0.1 F9000\nG1 X120 E[BEAD]');
  check('below the bed', r.below.length === 1);
  r = sim('BEAD W0.8 H0.4\nG0 X50 Y10 Z0.4 F9000\nG1 X150 E[BEAD] F9000');
  check('too much flow', r.hot.length === 1 && near(r.stats.maxFlow, beadArea(0.8, 0.4) * 150 * 0.98, 1), [r.stats.maxFlow]);
  r = sim('M104 S120\n' + P + line(100, 10, 120, 0.2));
  check('cold', r.cold.length === 1);
  r = sim('BEAD W0.45 H0.2\n' + line(100, 10, 200, 0.2));
  check('grams and metres', near(r.stats.volume, beadArea(0.45, 0.2) * 100 * 0.98, 0.05) && near(r.stats.filament, r.stats.volume / FIL_AREA, 1e-3));
  check('a plain first line is not called thin or wide', !r.thin.length && !r.wide.length, [r.thin, r.wide]);
}
{ // a vase of 300 turns: speed, and nothing wrong with it
  const t0 = Date.now();
  const r = sim('BEAD W0.45 H0.2\n#<r>=35\n#<n>=180\nG0 X[128+#<r>] Y128 Z0.2 F9000\n#1=0\nWHILE [#1 LT 300*#<n>] DO1\n#1=#1+1\n#2=#1*360/#<n>\nG1 X[128+#<r>*COS[#2]] Y[128+#<r>*SIN[#2]] Z[MAX[0.2,0.2*#1/#<n>]] E[BEAD] F3600\nEND1');
  const ms = Date.now() - t0;
  check(`vase: ${r.m.n} moves in ${ms} ms`, ms < 4000);
  check('vase: nothing free, nothing hit', !r.runs.length && !r.hits.length && r.stats.cls[ON] > 65000, [r.runs.length, r.hits.length, r.stats.cls]);
}
{ // the report in words
  const rep = (t) => { const prog = run(compile(t), { setup }), r = simulate(prog.moves, { setup }); return [findings(r, prog, { setup }), reportText(r, prog, { setup })]; };
  let [f, txt] = rep(P + line(100, 100, 140, 0.2) + line(100, 100, 140, 0.4));
  check('a sound print has no faults or warnings', !f.some((q) => q.level !== 'note'), f);
  check('the text says so in figures', /Time \d+ s/.test(txt) && /on the bed/.test(txt), txt);
  [f, txt] = rep(P + line(100, 100, 140, 0.2) + line(100, 100, 140, 3));
  check('a strand 3 mm up in nothing is a fault', f[0].id === 'lost' && f[0].level === 'fault' && f[0].places[0].line === 5, f[0]);
  [f] = rep('G1 X10 Q');
  check('a line it cannot read is a fault', f[0].level === 'fault' && f[0].places[0].line === 1, f[0]);
  [f] = rep('G0 X10 F600');
  check('nothing printed is said', f[0].id === 'empty');
  check('clock', clock(3725) === '1 h 02 min' && clock(65) === '1 min 05 s' && clock(9) === '9 s');
}
done('simulator');
