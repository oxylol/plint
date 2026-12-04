// Wear offsets (Iteration 2): mill D wear with G41/G42, lathe X/Z wear by offset, G10 forms, export, and
// nothing changed without a wear table (Iteration 2 off). node test/wear.mjs
import { interpret } from '../public/js/gcode/interpreter.js';
import { analyzeProgram } from '../public/js/sim/simrunner.js';
import { simulateJob } from '../public/js/sim/job.js';
import { exportJob } from '../public/js/gcode/export.js';
import { EXAMPLES } from '../public/js/examples.js';

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };
const near = (a, b, t = 1e-6) => Math.abs(a - b) <= t;
const errs = (res) => res.messages.filter((m) => m.level === 'error').map((m) => `L${m.line + 1} ${m.text}`);
const end = (m) => m.pts[m.pts.length - 1];

// ---------------------------------------------------------------- mill
// G41 around a 40x40 square with a Ø10 tool: the centre path spans 50 (±25); `pre` goes before the approach
const square = (pre = '', post = '') => `(TOOL T1 FLAT D10)
G90 G17 G21 G40 G80 G54
T1 M6
S3000 M3
${pre}G0 X-30 Y-30 Z5
G1 Z-2 F500
G41 D1 G1 X-20 Y-20
Y20
X20
Y-20
X-20
G40 G1 X-30 Y-30
G0 Z5
${post}M30`;
// span of the centre path along the four contour blocks (Y20 … X-20)
const span = (src, opts = {}) => {
  const res = interpret(src, { machine: 'mill', ...opts });
  const l0 = src.split('\n').indexOf('Y20');
  const pts = res.moves.filter((m) => m.kind === 'feed' && m.line >= l0 && m.line <= l0 + 3).flatMap((m) => m.pts);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return { res, x: Math.max(...xs) - Math.min(...xs), y: Math.max(...ys) - Math.min(...ys) };
};
const base = span(square());
ok(errs(base.res).length === 0 && near(base.x, 50, 1e-3) && near(base.y, 50, 1e-3), `mill: no wear, the centre path spans 50 x 50 (${base.x.toFixed(4)} x ${base.y.toFixed(4)})`);

// (a) D wear from the table
{
  const s = span(square(), { wear: { 1: { d: -0.02 } } });
  ok(errs(s.res).length === 0 && near(s.x, base.x - 0.04) && near(s.y, base.y - 0.04), `(a) D1 wear -0.02 from the table: the span is 0.04 smaller (${s.x.toFixed(4)} x ${s.y.toFixed(4)})`);
  const p = span(square(), { wear: { 1: { d: 0.05 } } });
  ok(near(p.x, base.x + 0.1), `(a) D1 wear +0.05: the span is 0.1 larger (${p.x.toFixed(4)})`);
  const other = span(square(), { wear: { 2: { d: -0.02 } } });
  ok(near(other.x, base.x), `(a) wear on D2 does not touch a contour cut with D1 (${other.x.toFixed(4)})`);
}

// (b) the same from G10 L13 in the program
{
  const s = span(square('G10 L13 P1 R-0.02\n'), { wear: {} });
  ok(errs(s.res).length === 0 && near(s.x, base.x - 0.04), `(b) G10 L13 P1 R-0.02 in the program: span 0.04 smaller (${s.x.toFixed(4)})`);
  const over = span(square('G10 L13 P1 R-0.02\n'), { wear: { 1: { d: -0.5 } } });
  ok(near(over.x, base.x - 0.04), `(b) G90 G10 L13 replaces the table's value (${over.x.toFixed(4)})`);
}

// (c) G91 G10 L13 adds
{
  const s = span(square('G91 G10 L13 P1 R-0.01\nG91 G10 L13 P1 R-0.01\nG90\n'), { wear: {} });
  ok(errs(s.res).length === 0 && near(s.x, base.x - 0.04), `(c) G91 G10 L13 P1 R-0.01 twice → D wear -0.02 (${s.x.toFixed(4)})`);
  const t = span(square('G91 G10 L13 P1 R-0.01\nG90\n'), { wear: { 1: { d: -0.01 } } });
  ok(near(t.x, base.x - 0.04), `(c) G91 adds to the table's value (-0.01 + -0.01) (${t.x.toFixed(4)})`);
}

// mill details: the radius counts from comp start; L11/L10 say they are not simulated
{
  const src = square().replace('X20\nY-20', 'X20\nG10 L13 P1 R-0.02\nY-20');
  const s = span(src, { wear: {} });
  ok(near(s.x, base.x) && s.res.messages.some((m) => m.level === 'info' && /takes effect at the next G41\/G42/.test(m.text)), `G10 L13 inside an active contour: same radius, an info says it takes effect at the next G41/G42 (${s.x.toFixed(4)})`);
  const r = interpret(square('G10 L11 P1 R-0.1\nG10 L10 P1 R5.\n'), { machine: 'mill', wear: {} });
  ok(r.messages.some((m) => /G10 L11 .*not simulated/.test(m.text)) && r.messages.some((m) => /G10 L10 .*geometry comes from the tool table/.test(m.text)), 'G10 L11 / L10 with wear on: info "not simulated" each');
}

// ---------------------------------------------------------------- lathe
const LHEAD = '(STOCK D40 L60)\n(TOOL T1 TURN R0.4 A80 "CNMG")\n(TOOL T2 TURN R0.8 A80 "CNMG")\nG18 G21 G40 G99\n';
// one finishing pass: Ø30 over Z2 … Z-20, then `tail` (after T0100 or a tool change) and a rapid to X50 Z10
const turn = (pre = '', tail = '', tc = 'T0101') => `${LHEAD}${pre}${tc}\nG97 S1500 M03\nG00 X42. Z2.\nG00 X30.\nG01 Z-20. F0.2\nG01 X42.\nG00 Z2.\n${tail}G00 X50. Z10.\nM30`;
const lathe = (src, opts = {}) => interpret(src, { machine: 'lathe', ...opts });
const pass = (res) => res.moves.find((m) => m.kind === 'feed' && Math.abs(m.pts[0][2] - end(m)[2]) > 15);
const lastRapid = (res) => res.moves.filter((m) => m.kind === 'rapid').pop();
const profileAt = (res, z) => { const s = analyzeProgram(res).sim; return s.outer[Math.round((z - s.zMin) / s.dz)] * 2; };

const l0 = lathe(turn());
const p0 = pass(l0);
ok(errs(l0).length === 0 && near(p0.pts[0][0] * 2, 30) && near(end(p0)[2], -20), `lathe: no wear, the pass is at Ø30 to Z-20 (Ø${(p0.pts[0][0] * 2).toFixed(4)})`);

// (d) X wear from the table, T0101 → offset 1
{
  const r = lathe(turn(), { wear: { 1: { x: -0.04 } } });
  const p = pass(r);
  ok(errs(r).length === 0 && near(p.pts[0][0] * 2, 29.96) && near(end(p)[0] * 2, 29.96), `(d) X wear -0.04 on offset 1: the pass runs at Ø29.96 (Ø${(p.pts[0][0] * 2).toFixed(4)})`);
  const d0 = profileAt(l0, -10), d1 = profileAt(r, -10);
  ok(near(d1, d0 - 0.04, 2e-3), `(d) the turned part measures 0.04 smaller at Z-10 (Ø${d0.toFixed(4)} → Ø${d1.toFixed(4)})`);
  const z = pass(lathe(turn(), { wear: { 1: { z: 0.1 } } }));
  ok(near(end(z)[2], -19.9) && near(z.pts[0][0] * 2, 30), `(d) Z wear +0.1: the pass ends at Z-19.9, the diameter stays (Z${end(z)[2].toFixed(4)})`);
  const two = pass(lathe(turn('', '', 'T0102'), { wear: { 1: { x: -0.04 }, 2: { x: 0.06 } } }));
  ok(near(two.pts[0][0] * 2, 30.06), `(d) T0102 uses offset 2's wear (Ø${(two.pts[0][0] * 2).toFixed(4)})`);
  const none = pass(lathe(turn('', '', 'T0100'), { wear: { 1: { x: -0.04 } } }));
  ok(near(none.pts[0][0] * 2, 30), `(d) T0100: no offset, no wear (Ø${(none.pts[0][0] * 2).toFixed(4)})`);
  const t1 = pass(lathe(turn('', '', 'T1'), { wear: { 1: { x: -0.04 } } }));
  ok(near(t1.pts[0][0] * 2, 29.96), `(d) T1 without offset digits: offset = tool (Ø${(t1.pts[0][0] * 2).toFixed(4)})`);
}

// (d) every cycle shifts by exactly the wear: G71 + G70 with nose comp, G90 box, G94 face
{
  const cyc = `${LHEAD}T0101\nG97 S1500 M03\nG00 X42. Z2.\nG71 U2. R0.5\nG71 P10 Q20 U0.4 W0.1 F0.25\nN10 G00 G42 X20.\nG01 Z-20. F0.1\nX36. Z-30.\nN20 Z-40.\nG70 P10 Q20\nG40 G00 X42. Z2.\nG90 X38. Z-45. F0.2\nX37.\nG00 X42. Z2.\nG94 X0. Z1. F0.15\nG00 X100. Z100.\nM30`;
  const a = lathe(cyc, { wear: {} }), b = lathe(cyc, { wear: { 1: { x: -0.04, z: 0.03 } } });
  const fa = a.moves.filter((m) => m.kind === 'feed'), fb = b.moves.filter((m) => m.kind === 'feed');
  let worst = 0, n = 0;
  for (let i = 0; i < Math.min(fa.length, fb.length); i++) {
    for (let j = 0; j < Math.min(fa[i].pts.length, fb[i].pts.length); j++) {
      worst = Math.max(worst, Math.abs(fb[i].pts[j][0] - fa[i].pts[j][0] + 0.02), Math.abs(fb[i].pts[j][2] - fa[i].pts[j][2] - 0.03));
      n++;
    }
  }
  const cycles = new Set(fb.map((m) => (m.cycle || '').split(' ')[0]));
  ok(errs(a).length === 0 && errs(b).length === 0 && fa.length === fb.length && fa.length > 20 && worst < 1e-9 && ['G71', 'G70', 'G90', 'G94'].every((c) => cycles.has(c)),
    `(d) G71, G70 (with G42), G90 and G94: all ${n} feed points move by X wear/2 and Z wear (worst ${worst.toExponential(1)}, ${fa.length}/${fb.length} moves)`);
}

// (e) G10 P1 X-0.04 (no L) in the program is wear; G54 stays
{
  const r = lathe(turn('G10 P1 X-0.04 Z0.1\n', 'T0100\n'), { wear: {} });
  const p = pass(r), last = end(lastRapid(r));
  ok(errs(r).length === 0 && near(p.pts[0][0] * 2, 29.96) && near(end(p)[2], -19.9), `(e) G10 P1 X-0.04 Z0.1: the pass runs at Ø29.96 to Z-19.9 (Ø${(p.pts[0][0] * 2).toFixed(4)}, Z${end(p)[2].toFixed(4)})`);
  ok(near(last[0] * 2, 50) && near(last[2], 10), `(e) G54 unchanged: after T0100 the rapid to X50 Z10 ends there (X${(last[0] * 2).toFixed(4)} Z${last[2].toFixed(4)})`);
  const u = pass(lathe(turn('G10 P1 X-0.02\nG10 P1 U-0.02 W0.05\n'), { wear: {} }));
  ok(near(u.pts[0][0] * 2, 29.96) && near(end(u)[2], -19.95), `(e) G10 P1 U/W add to the wear (Ø${(u.pts[0][0] * 2).toFixed(4)}, Z${end(u)[2].toFixed(4)})`);
  const later = lathe(turn('', 'G10 P1 X-0.04\nG00 X30. Z2.\n'), { wear: {} });
  ok(near(end(lastRapid(later))[0] * 2, 49.96), `(e) G10 on the active offset applies from the next move (X${(end(lastRapid(later))[0] * 2).toFixed(4)})`);
  const geo = lathe(turn('G10 P10001 X5.\n'), { wear: {} });
  ok(near(pass(geo).pts[0][0] * 2, 30) && geo.messages.some((m) => /geometry comes from the tool table/.test(m.text)), '(e) G10 P10001 (geometry): not simulated, said so, nothing moves');
}

// (f) G10 L2 P1 still sets G54 with wear on
{
  const r = lathe(turn('G10 L2 P1 X-1. Z-5.\n', 'T0100\n'), { wear: {} });
  const last = end(lastRapid(r));
  ok(near(last[0] * 2, 49) && near(last[2], 5), `(f) G10 L2 P1 X-1 Z-5 moves G54 (X50 Z10 lands at Ø${(last[0] * 2).toFixed(4)} Z${last[2].toFixed(4)})`);
}

// (g) export verifies clean with wear: a table and no G10, and a G10 L13 in the program
{
  const io = (wear) => (m) => ({ machine: m, ...(wear !== undefined ? { wear } : {}) });
  const run = (text, wear, verifyWear = wear) => {
    const list = [{ id: 'w', fileName: 'w.nc', machine: 'mill', text }];
    const outs = simulateJob(list, 0, { interp: io(wear) });
    return { out: outs[0], r: exportJob({ ops: [{ ...list[0], name: 'OP10', out: outs[0] }], subprograms: [], interpOptions: io(verifyWear) }) };
  };
  const contour = (res, src) => { const l = src.split('\n').indexOf('Y20'); const xs = res.moves.filter((m) => m.kind === 'feed' && m.line >= l && m.line <= l + 3).flatMap((m) => m.pts.map((p) => p[0])); return Math.max(...xs) - Math.min(...xs); };
  const t = run(square(), { 1: { d: -0.02 } });
  ok(near(contour(t.out.result, square()), base.x - 0.04) && t.r.verify.every((v) => v.ok), `(g) a table with D1 -0.02 and no G10: the job cuts with it and export verifies (${t.r.verify[0].text})`);
  const g = run(square('G10 L13 P1 R-0.02\n'), {});
  ok(near(contour(g.out.result, square('G10 L13 P1 R-0.02\n')), base.x - 0.04) && g.r.verify.every((v) => v.ok) && /G10 L13 P1 R-0\.02/.test(g.r.text), `(g) G10 L13 in the program: kept in the export, verifies (${g.r.verify[0].text})`);
  const bad = run(square(), { 1: { d: -0.02 } }, {});
  ok(!bad.r.verify[0].ok && /differs/.test(bad.r.verify[0].text), `(g) the check is real: verifying without the job's table is flagged (${bad.r.verify[0].text})`);
}

// (h) interpret() never changes opts.wear, and every run starts from it (a G28 program runs twice)
{
  const wear = { 1: { d: -0.01 }, 3: { d: 0.2 } };
  const snap = JSON.stringify(wear);
  const twice = square('G91 G10 L13 P1 R-0.01\nG90\n', 'G28 G91 Z0.\nG90\n');
  const s = span(twice, { wear });
  ok(JSON.stringify(wear) === snap, `(h) opts.wear unchanged after G91 G10 L13 (${JSON.stringify(wear)})`);
  ok(near(s.x, base.x - 0.04), `(h) a program interpreted twice (auto stock + G28) adds -0.01 once, not twice (${s.x.toFixed(4)})`);
  ok(s.res.wear && s.res.wear !== wear && JSON.stringify(s.res.wear) === snap, `(h) result.wear is a copy of the starting table (${JSON.stringify(s.res.wear)})`);
  const lw = { 1: { x: -0.02, z: 0 } };
  const lsnap = JSON.stringify(lw);
  lathe(turn('G10 P1 U-0.02 W0.1\n'), { wear: lw });
  ok(JSON.stringify(lw) === lsnap, '(h) lathe: opts.wear unchanged after G10 P1 U W');
}

// (i) without opts.wear (Iteration 2 off) everything is as before
{
  const s = span(square('G10 L13 P1 R-0.02\n'));
  ok(near(s.x, base.x) && s.res.messages.some((m) => m.level === 'info' && m.text === 'G10 L13 ignored') && !('wear' in s.res), `(i) no table: G10 L13 changes nothing and stays "ignored" (${s.x.toFixed(4)})`);
  const r = lathe(turn('G10 P1 X-0.04 Z0.1\n', 'T0100\n'));
  const last = end(lastRapid(r));
  ok(near(last[0] * 2, 49.96) && near(last[2], 10.1), `(i) no table: lathe G10 P1 X-0.04 Z0.1 still sets G54 (X50 Z10 lands at Ø${(last[0] * 2).toFixed(4)} Z${last[2].toFixed(4)})`);
  const wr = lathe(turn(), { wear: undefined });
  ok(near(pass(wr).pts[0][0] * 2, 30), '(i) wear: undefined is the same as no table');
  // an empty table changes nothing in any example (none of them sets tool offsets with G10)
  const key = (res) => JSON.stringify([res.moves.map((m) => [m.kind, m.pts, m.line, m.tool, m.t1]), res.messages, res.stock]);
  let same = 0, total = 0;
  for (const ex of EXAMPLES) for (const op of ex.ops || [{ machine: ex.machine, text: ex.text }]) {
    total++;
    if (key(interpret(op.text, { machine: op.machine })) === key(interpret(op.text, { machine: op.machine, wear: {} }))) same++;
    else console.log('     differs:', ex.id);
  }
  ok(same === total, `(i) every example (${total} programs): an empty wear table gives the same moves, messages and stock as none`);
}

console.log(fails ? `\n${fails} FAILED` : '\nall ok');
process.exit(fails ? 1 : 0);
