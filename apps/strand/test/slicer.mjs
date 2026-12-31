// The slicer against shapes whose size is known, and every trick on models that need it.
import { cut, place, boxes, lathe, readSTL, readOBJ, read3MF, testMesh, bounds, subdivide } from '../public/js/gen/mesh.js';
import { ready, loopsToRegion, areaOf, hatch, grow, waves, minus, fromC, lengthOf } from '../public/js/gen/slicer.js';
import { compile, run } from '../public/js/core/gcode.js';
import { simulate, FREE, SIDE } from '../public/js/core/sim.js';
import { findings, clock } from '../public/js/core/report.js';
import { setupFor } from '../public/js/core/machine.js';
import { generate } from '../public/js/gen/index.js';
import { check, near, done } from './lib.mjs';
await ready();
const setup = setupFor();
{ // cutting
  const { layers, open } = cut(boxes([[0, 0, 0, 20, 10, 5]]), [0.1, 2.5, 4.9]);
  check('a box cuts into one outline of its size', layers.length === 3 && layers.every((l) => near(areaOf(loopsToRegion(l)), 200, 0.01)) && !open, layers.map((l) => areaOf(loopsToRegion(l))));
  const cyl = cut(lathe([[0, 0], [10, 0], [10, 8], [0, 8]], 180), [4]).layers[0];
  check('a cylinder is round', near(areaOf(loopsToRegion(cyl)), Math.PI * 100, 0.3), areaOf(loopsToRegion(cyl)));
  // a tube: outer and inner walls
  const tube = cut(lathe([[6, 0], [10, 0], [10, 8], [6, 8], [6, 0]], 180), [4]).layers[0], r = loopsToRegion(tube);
  check('a tube has a hole', r.length === 2 && near(areaOf(r), Math.PI * 64, 0.3), [r.length, areaOf(r)]);
  const two = loopsToRegion(cut(boxes([[0, 0, 0, 10, 10, 5], [5, 0, 0, 15, 10, 5]]), [2]).layers[0]);
  check('overlapping bodies melt together', two.length === 1 && near(areaOf(two), 150, 0.05), areaOf(two));
  const holed = boxes([[0, 0, 0, 20, 20, 5]]).slice(0, -9);   // one triangle missing
  const hc = cut(holed, [2.5]); check('a hole in the surface is closed and told', hc.open === 1 && near(areaOf(loopsToRegion(hc.layers[0])), 400, 1), [hc.open, areaOf(loopsToRegion(hc.layers[0]))]);
  check('cut into small triangles it is the same', near(areaOf(loopsToRegion(cut(subdivide(boxes([[0, 0, 0, 20, 10, 5]]), 1.5), [2.5]).layers[0])), 200, 0.05));
}
{ // reading files
  const tri = boxes([[0, 0, 0, 3, 4, 5]]), n = tri.length / 9, b = new ArrayBuffer(84 + n * 50), dv = new DataView(b); dv.setUint32(80, n, true);
  for (let i = 0; i < n; i++) for (let k = 0; k < 9; k++) dv.setFloat32(84 + i * 50 + 12 + k * 4, tri[i * 9 + k], true);
  const same = (t) => t.length === tri.length && bounds(t).join() === '0,0,0,3,4,5';
  check('binary STL', same(readSTL(b)));
  let a = 'solid x\n'; for (let i = 0; i < n; i++) { a += 'facet normal 0 0 0\nouter loop\n'; for (let k = 0; k < 3; k++) a += `vertex ${tri[i * 9 + k * 3]} ${tri[i * 9 + k * 3 + 1]} ${tri[i * 9 + k * 3 + 2]}\n`; a += 'endloop\nendfacet\n'; }
  const enc = (s) => new TextEncoder().encode(s); check('text STL', same(readSTL(enc(a).buffer)));
  const obj = 'v 0 0 0\nv 3 0 0\nv 3 4 0\nv 0 4 0\nv 0 0 5\nv 3 0 5\nv 3 4 5\nv 0 4 5\nf 4 3 2 1\nf 5/1 6/2 7/3 8/4\nf 1//1 2//1 6//1 5//1\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n';
  check('OBJ with four-cornered faces', same(readOBJ(enc(obj).buffer)));
  const mf = '<model unit="centimeter" xmlns="x"><resources><object id="1" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="0" v2="3" v3="2"/></triangles></mesh></object><object id="2" type="model"><components><component objectid="1" transform="1 0 0 0 1 0 0 0 1 1 0 0"/></components></object></resources><build><item objectid="2" transform="2 0 0 0 2 0 0 0 2 0 0 0"/></build></model>';
  check('3MF: units, parts and where they stand', bounds(read3MF({ '3D/3dmodel.model': enc(mf) })).join() === '20,0,0,40,20,20', bounds(read3MF({ '3D/3dmodel.model': enc(mf) })));
  let e = ''; try { readSTL(enc('hello there').buffer); } catch (x) { e = x.message; } check('something else is refused in words', /not an STL/.test(e), e);
  check('placed in the middle, standing', bounds(place(tri, { rx: 90, scale: 200 })).map((v) => +v.toFixed(3)).join() === '125,123,0,131,133,8', bounds(place(tri, { rx: 90, scale: 200 })));
}
{ // lines and waves
  const sq = loopsToRegion([[0, 0, 20, 0, 20, 20, 0, 20]]), h = hatch(sq, 30, 0.5), L = h.reduce((s, c) => s + lengthOf(c), 0);
  check('hatching covers the square in one go', h.length === 1 && near(L * 0.5, 400, 28), [h.length, L * 0.5]);
  const ring = loopsToRegion([[0, 0, 40, 0, 40, 40, 0, 40], [10, 10, 10, 30, 30, 30, 30, 10]]);
  check('a hole stays free', near(hatch(ring, 45, 0.5).reduce((s, c) => { for (let i = 0; i < c.length; i += 2) s += Math.hypot(c[i][0] - c[i + 1][0], c[i][1] - c[i + 1][1]); return s; }, 0) * 0.5, 1200, 12));
  const held = loopsToRegion([[0, 0, 10, 0, 10, 20, 0, 20]]), all = loopsToRegion([[0, 0, 30, 0, 30, 20, 0, 20]]), g = waves(held, all, 0.4), LL = g.lines.reduce((s, l) => s + lengthOf(l.pts), 0);
  check('waves cover what hangs out', near(LL * 0.4, 400, 20) && g.left < 1, [LL * 0.4, g.left]);
  // around a corner: an L that starts at one leg only
  const elbow = loopsToRegion([[0, 0, 30, 0, 30, 10, 10, 10, 10, 30, 0, 30]]), g2 = waves(loopsToRegion([[0, 25, 10, 25, 10, 30, 0, 30]]), elbow, 0.4);
  check('waves go around a corner', near(g2.lines.reduce((s, l) => s + lengthOf(l.pts), 0) * 0.4, 450, 25) && g2.left < 1, [g2.lines.reduce((s, l) => s + lengthOf(l.pts), 0) * 0.4, g2.left]);
  check('an island in the air is told', waves(held, [...all, ...loopsToRegion([[50, 0, 60, 0, 60, 10, 50, 10]])], 0.4).left > 90);
  void minus; void grow; void fromC;
}
const go = (params, st = setup) => { const t = Date.now(), g = generate('model', params, st), prog = run(compile(g.text), { setup: st }), r = simulate(prog.moves, { setup: st }), f = findings(r, prog, { setup: st }); return { ...g, prog, r, s: r.stats, f, bad: f.filter((q) => q.level === 'fault'), ms: Date.now() - t }; };
const show = (n, o) => { console.log(`  ${n.padEnd(22)} ${String(o.prog.moves.n).padStart(7)} moves ${clock(o.s.time).padStart(12)} ${o.s.grams.toFixed(1).padStart(6)} g  bed/on/side/steep/free % ${o.s.cls.slice(0, 5).map((v) => Math.round(v / o.s.path * 1000) / 10).join(' ')}  ${o.ms} ms`); if (process.argv.includes('-v')) { for (const q of o.f) console.log(`      ${q.level}: ${q.title}. ${q.text}`); for (const q of o.notes) console.log(`      note: ${q}`); } };
const box = { tri: boxes([[0, 0, 0, 30, 30, 15]]) }, tee = { tri: boxes([[0, 0, 0, 12, 24, 14], [-14, 0, 14, 26, 24, 20]]) }, cone = { tri: lathe([[0, 0], [20, 0], [12, 30], [0, 30]], 90) };
{
  let o = go({ mesh: box, trick: 'plain', fill: 100, width: 0.42 }); show('box, solid', o);
  check('a solid box weighs what it should', near(o.s.volume / setup.flow, 13500, 350) && !o.bad.length, [o.s.volume / setup.flow, o.bad]);
  check('and is as large as it should be', near(o.s.box.x1 - o.s.box.x0, 30 - 0.42, 0.02) && near(o.s.box.z1, 15, 0.11), o.s.box);
  o = go({ mesh: box, trick: 'plain' }); show('box', o);
  check('a plain box: no faults or warnings', !o.f.some((q) => q.level !== 'note'), o.f.filter((q) => q.level !== 'note'));
  o = go({ mesh: tee, trick: 'plain' }); show('T, plain', o);
  check('a T without the trick starts strands in the air', o.f.some((q) => q.id === 'lost' || q.id === 'bridge'), o.f.map((q) => q.id));
  o = go({ mesh: tee, trick: 'hang' }); show('T, grown out', o);
  check('with it nothing starts in the air', !o.bad.length, o.bad);
  check('and the overhang holds from the side', o.s.cls[SIDE] > 1000 && o.r.runs.every((q) => q.len < 6), [o.s.cls[SIDE], Math.max(0, ...o.r.runs.map((q) => q.len))]);
  o = go({ trick: 'hang' }); show('mushroom, grown out', o); check('the mushroom: no faults', !o.bad.length && o.r.runs.every((q) => q.len < 5), [o.bad, Math.max(0, ...o.r.runs.map((q) => q.len))]);
  o = go({ mesh: box, trick: 'brick' }); show('box, brick', o); check('brick walls: no faults', !o.bad.length, o.bad);
  check('brick walls: strands at half heights', o.prog.moves.z.some((z) => Math.abs((z - 0.2) % 0.2 - 0.1) < 0.001));
  o = go({ mesh: { tri: boxes([[0, 0, 0, 60, 40, 30]]) }, trick: 'wavy' }); show('block, wavy', o); check('wavy layers: no faults or warnings', !o.f.some((q) => q.level !== 'note'), o.f.filter((q) => q.level !== 'note').map((q) => q.text));
  check('wavy layers: they rise and dip, and it stays the right size', o.s.maxSlope > 8 && near(o.s.box.z1, 30, 0.6), [o.s.maxSlope, o.s.box.z1]);
  o = go({ mesh: cone, trick: 'skin', depth: 0 }); show('cone, skin', o); check('a smooth skin: no faults or warnings', !o.f.some((q) => q.level !== 'note'), o.f.filter((q) => q.level !== 'note'));
  o = go({ mesh: cone, trick: 'skin' }); show('cone, rippled', o); check('a rippled skin: no faults', !o.bad.length, o.bad);
  o = go({ mesh: cone, trick: 'wire' }); show('cone, wire', o); check('a wire frame: no faults', !o.bad.length, o.bad);
}
{ // a large model
  const ball = { tri: subdivide(lathe(Array.from({ length: 60 }, (_, i) => [Math.sin(Math.PI * (0.12 + i / 59 * 0.88)) * 45, 45 - 45 * Math.cos(Math.PI * (0.12 + i / 59 * 0.88))]).map((q, i, a) => (i === a.length - 1 ? [0, q[1]] : q)).reduce((a, q) => [...a, q], [[0, 45 - 45 * Math.cos(Math.PI * 0.12)]]), 200), 1.2) };
  const o = go({ mesh: ball, trick: 'hang' }); show(`ball, ${Math.round(ball.tri.length / 9000)},000 triangles`, o); check('a large ball in under a minute, no faults', o.ms < 60000 && !o.bad.length, [o.ms, o.bad]);
}
void testMesh;
done('slicer');
