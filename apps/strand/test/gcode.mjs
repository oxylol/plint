import { compile, run, noise, TRAVEL, PRINT_MOVE, RETRACT, BLOB, DWELL } from '../public/js/core/gcode.js';
import { FIL_AREA, beadArea, roundArea, setupFor } from '../public/js/core/machine.js';
import { check, near, done } from './lib.mjs';
const go = (t, o = {}) => { const p = compile(t); const r = run(p, o); return { ...r, prog: p, m: r.moves }; };
const last = (r, k) => r.m[k][r.m.n - 1];

{ // plain lines
  const r = go('G90\nG1 X10 Y20 Z0.3 F1200\nG1 X20 E0.5\nG1 E-0.8 F1800\nG0 X30 F6000\nG1 E0.8 F1800\nG1 E1\nG4 P500');
  check('plain: no errors', !r.errors.length, r.errors);
  check('plain: kinds', JSON.stringify([...r.m.kind]) === JSON.stringify([TRAVEL, PRINT_MOVE, RETRACT, TRAVEL, RETRACT, BLOB, DWELL]), [...r.m.kind]);
  check('plain: F in mm/s', near(r.m.f[0], 20));
  check('plain: lines', r.m.line[1] === 3);
  check('plain: dwell seconds', near(r.m.f[6], 0.5));
}
{ // relative, absolute E, inch, lower case, no spaces, odd numbers
  let r = go('G91\nG1 X1 F60\nG1 X1Y-.5\n');
  check('relative', near(last(r, 'x'), 142) && near(last(r, 'y'), -0.5), [last(r, 'x'), last(r, 'y')]);
  r = go('M82\nG92 E0\nG1 X10 F600 E1\nG1 X20 E1.5\n');
  check('absolute E', near(r.m.e[1], 0.5));
  r = go('g20\ng1 x1 f60\n');
  check('inch', near(last(r, 'x'), 25.4));
  r = go('G1 X+5. Y.5 F600 ; note X99\n(note) G1 X6');
  check('number forms, comments', near(last(r, 'x'), 6) && near(last(r, 'y'), 0.5));
}
{ // formulas
  const val = (f) => go(`#1=${f}`).values['1'];
  for (const [f, v] of [['1+2*3', 7], ['[1+2]*3', 9], ['-2*-3', 6], ['10/4', 2.5], ['7 MOD 3', 1], ['-1 MOD 3', 2], ['SIN[30]', 0.5], ['COS[60]*2', 1], ['ATAN[1]/[1]', 45], ['ATAN[1,-1]', 135], ['SQRT[16]', 4], ['ABS[-3]', 3], ['ROUND[2.6]', 3], ['FIX[-2.6]', -2], ['FUP[2.1]', 3], ['MIN[3,1,2]', 1], ['MAX[3,1]', 3], ['POW[2,10]', 1024], ['PI', Math.PI], ['ASIN[0.5]', 30], ['EXP[LN[5]]', 5], ['2-3-4', -5], ['8/2/2', 2], ['[2 GT 1]*5', 5], ['TAN[45]', 1]]) check(`formula ${f}`, near(val(f), v, 1e-9), val(f));
  check('names are not case-sensitive', go('#<Rad>=4\n#2=#<rad>*2').values['2'] === 8);
  check('noise is smooth, repeatable and in range', noise(1.3, 2.7) === noise(1.3, 2.7) && Math.abs(noise(1.3) - noise(1.301)) < 0.01 && Array.from({ length: 999 }, (_, i) => Math.abs(noise(i * 0.37, i * 0.11))).every((v) => v <= 1));
  check('RND is the same on every run', go('#1=RND').values['1'] === go('#1=RND').values['1']);
}
{ // loops, conditions, jumps
  let r = go('#1=0\nWHILE [#1 LT 3] DO1\n#2=0\nWHILE [#2 LT 2] DO2\nG1 X[#1*10+#2] F600\n#2=#2+1\nEND2\n#1=#1+1\nEND1');
  check('nested loops', JSON.stringify([...r.m.x]) === '[0,1,10,11,20,21]', [...r.m.x]);
  r = go('#1=0\nN10 #1=#1+1\nIF [#1 LT 5] GOTO 10\nIF [#1 EQ 5] THEN #2=7');
  check('goto', r.values['1'] === 5 && r.values['2'] === 7, r.values);
  const br = (v) => go(`#1=${v}\nIF [#1 GT 1] THEN\n#2=1\nELSE\n#2=2\nENDIF\n#3=#2`).values['3'];
  check('if / else / endif', br(2) === 1 && br(0) === 2, [br(2), br(0)]);
  check('if without else', go('#1=0\nIF [#1 GT 1] THEN\n#1=9\nENDIF\n#2=#1').values['2'] === 0);
  check('steps of 0.1 end where they should', go('#1=0\n#2=0\nWHILE [#1 LT 1 AND #2 LT 99] DO1\n#1=ROUND[[#1+0.1]*1000]/1000\n#2=#2+1\nEND1').values['2'] === 10);
}
{ // the bead
  let r = go('BEAD W0.45 H0.2\nG0 X0 Y0 Z0.2 F600\nG1 X30 Y40 E[BEAD]');
  check('E[BEAD] on a line', near(last(r, 'e'), beadArea(0.45, 0.2) * 50 / FIL_AREA, 1e-5), last(r, 'e'));
  r = go('BEAD D0.4\nG0 X0 Y0 Z0 F600\nG1 Z10 E[BEAD*1.5]');
  check('E[BEAD] on a round strand, scaled', near(last(r, 'e'), roundArea(0.4) * 15 / FIL_AREA, 1e-5));
  r = go('BEAD W0.45 H0.2\nG0 X10 Y0 Z0.2 F600\nG3 X-10 Y0 I-10 J0 E[BEAD]');
  const sum = r.m.e.slice(1).reduce((a, b) => a + b, 0);
  check('E[BEAD] on an arc', near(sum, beadArea(0.45, 0.2) * Math.PI * 10 / FIL_AREA, 1e-4), sum);
  r = go('BEAD W0.45 H0.2\nG0 X0 Y0 Z0.2 F600\nG1 X10 E[BEAD]', { setup: { flow: 0.98 } });
  check('the material\'s flow counts', near(last(r, 'e'), beadArea(0.45, 0.2) * 10 / FIL_AREA * 0.98, 1e-5));
}
{ // arcs
  let r = go('G0 X10 Y0 Z0.2 F600\nG3 I-10 J0');
  check('full circle returns', near(last(r, 'x'), 10) && near(last(r, 'y'), 0) && r.m.n > 20);
  const mid = r.m.n >> 1;
  check('G3 is counter-clockwise', r.m.y[3] > 0 && near(Math.hypot(r.m.x[mid], r.m.y[mid]), 10, 0.01));
  r = go('G0 X10 Y0 Z0.2 F600\nG2 X-10 Y0 R10');
  check('G2 with R goes clockwise', Math.min(...r.m.y) < -9.9, Math.min(...r.m.y));
  r = go('G0 X10 Y0 Z0 F600\nG3 X10 Y0 Z2 I-10 J0');
  check('helix', near(last(r, 'z'), 2) && r.m.z[5] > 0 && r.m.z[5] < 1);
  check('a bad arc is an error', /not on the circle/.test(go('G0 X10 Y0 F600\nG3 X5 Y0 I-10 J0').errors[0]?.msg || ''));
}
{ // mistakes are said with the line
  const err = (t) => go(t).errors[0] || {};
  const cases = [['#1=#2+1', 1, /used before/], ['G1 X5', 1, /No speed/], ['WHILE [1 LT 2] DO1\nG1 X1 F60', 1, /never closed/], ['END1', 1, /without a WHILE/], ['WHILE [1 LT 2] DO1\nEND2', 2, /must match/], ['G1 X[1+] F60', 1, /Unexpected|stops/], ['G1 X[FOO[1]] F60', 1, /Unknown word FOO/], ['GOTO 5', 1, /no line N5/], ['#1=1/0', 1, /gives no number/], ['G1 X1 F60\nG1 E[BEAD]', 2, /before any BEAD/], ['X5', 1, /without G0 or G1/], ['G1 X F60', 1, /has no number/], ['IF [1 GT 0] THEN\n#1=1', 1, /ENDIF/], ['G1 X1 F0', 1, /more than 0/], ['G92 X0', 1, /zero of the bed/]];
  for (const [t, line, re] of cases) { const e = err(t); check(`error: ${t.replace(/\n/g, ' / ')}`, e.line === line && re.test(e.msg), e); }
  check('an endless loop stops', /does not come to an end|too long|too many/.test(go('WHILE [1 LT 2] DO1\n#1=1\nEND1', { limits: { steps: 100000 } }).errors[0]?.msg || ''));
  check('too many moves stop', /too many/.test(go('G91\nWHILE [1 LT 2] DO1\nG1 X0.001 F60\nEND1', { limits: { moves: 1000 } }).errors[0]?.msg || ''));
}
{ // unrolled text: runs to the same moves
  const src = ';PRINT material=PLA temp=210 name="a b"\n; a note\nM83\n#<r>=20\nBEAD W0.5 H0.25\nG0 X[128+#<r>] Y128 Z0.25 F9000\n;LAYER\n#1=0\nWHILE [#1 LT 360] DO1\n#1=#1+7.5\nG1 X[128+#<r>*COS[#1]] Y[128+#<r>*SIN[#1]] E[BEAD] F1800\nEND1\nM106 S[255*0.5]\nG1 E-0.8 F1800';
  const a = go(src, { plain: true });
  const b = go(a.plain);
  check('unrolled: plain only', !/[#[]|WHILE|BEAD/.test(a.plain), a.plain.slice(0, 200));
  check('unrolled: same count', a.m.n === b.m.n && a.m.n > 48, [a.m.n, b.m.n]);
  let worst = 0; for (let i = 0; i < a.m.n; i++) worst = Math.max(worst, Math.abs(a.m.x[i] - b.m.x[i]), Math.abs(a.m.y[i] - b.m.y[i]), Math.abs(a.m.e[i] - b.m.e[i]) * 10);
  check('unrolled: same places', worst < 0.001, worst);
  check('unrolled: comments and layer marks stay', /; a note/.test(a.plain) && /;LAYER 1/.test(a.plain));
  check('print line', a.prog.print.temp === 210 && a.prog.print.name === 'a b', a.prog.print);
  const s = setupFor(a.prog.print, { material: 'PETG', bed: 80 });
  check('the program\'s material brings its own bed temperature', s.material === 'PLA' && s.bed === 55 && s.temp === 210, s);
}
{ // states
  const r = go('M104 S230\nM106 S128\nM204 S5000\nG1 X1 F60 E1\nM107\nG1 X2 E1');
  const s = r.m.states;
  check('states', s[r.m.state[0]].temp === 230 && s[r.m.state[0]].fan === 50 && s[r.m.state[0]].accel === 5000 && s[r.m.state[1]].fan === 0, s);
}
{ // speed: half a million plain lines
  const t = []; for (let i = 0; i < 500000; i++) t.push(`G1 X${(100 + 20 * Math.cos(i / 50)).toFixed(3)} Y${(100 + 20 * Math.sin(i / 50)).toFixed(3)} E0.01234${i ? '' : ' F1800'}`);
  const text = t.join('\n'), t0 = Date.now(); const r = go(text); const ms = Date.now() - t0;
  check(`500,000 lines in ${ms} ms`, r.m.n === 500000 && ms < 4000, ms);
}
done('G-code');
