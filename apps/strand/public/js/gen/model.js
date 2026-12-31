// His own model, printed oddly: the slicer's layers with a trick on top.
import { D2, clamp, smooth, layerOf, beadArea, roundArea } from './path.js';
import { PRINT } from './shape.js';
import { place, bounds, subdivide, cut, testMesh } from './mesh.js';
import { loopsToRegion, grow, minus, inter, union, open, clean, hatch, waves, fromC, areaOf, lengthOf, resample, nearest } from './slicer.js';
import { HEADROOM } from './curved.js';

const TRICKS = { hang: 'Overhangs without support', skin: 'Skin in one line', wavy: 'Wavy layers', brick: 'Brick walls', wire: 'Wire frame', plain: 'Plain' };
const only = (...t) => (p) => t.includes(p.trick);
const solid = only('hang', 'wavy', 'brick', 'plain');

export const model = {
  id: 'model', family: 'model', name: 'My model', about: 'Your own STL, OBJ or 3MF, printed in a way a normal slicer will not: overhangs grown out of the wall, wavy layers, brick walls, a rippled skin, a wire frame.',
  params: [
    { id: 'mesh', group: 'Model', label: 'File', kind: 'mesh', def: null },
    { id: 'trick', group: 'Model', label: 'Printed as', choices: TRICKS, def: 'hang' },
    { id: 'scale', group: 'Model', label: 'Size', unit: '%', min: 5, max: 1000, step: 1, def: 100 },
    { id: 'rx', group: 'Model', label: 'Tip forward', unit: '°', min: -180, max: 180, step: 5, def: 0 },
    { id: 'ry', group: 'Model', label: 'Tip sideways', unit: '°', min: -180, max: 180, step: 5, def: 0 },
    { id: 'rz', group: 'Model', label: 'Turn', unit: '°', min: -180, max: 180, step: 5, def: 0 },
    { id: 'air', group: 'Trick', label: 'Speed in the air', unit: 'mm/s', min: 1, max: 15, step: 0.5, def: 4, when: only('hang', 'wire') },
    { id: 'space', group: 'Trick', label: 'Strand to strand', unit: '% of nozzle', min: 60, max: 110, step: 1, def: 88, when: only('hang') },
    { id: 'cool', group: 'Trick', label: 'Cooler by', unit: '°C', min: 0, max: 40, step: 1, def: 15, when: only('hang') },
    { id: 'depth', group: 'Trick', label: 'Ripple', unit: 'mm', min: 0, max: 4, step: 0.05, def: 0.8, when: only('skin') },
    { id: 'wavelen', group: 'Trick', label: 'Ripple length', unit: 'mm', min: 1.5, max: 30, step: 0.1, def: 4, when: only('skin') },
    { id: 'step', group: 'Trick', label: 'Out of step', unit: '%', min: 0, max: 50, step: 1, def: 50, when: only('skin') },
    { id: 'high', group: 'Trick', label: 'Wave, low to high', unit: 'mm', min: 0.4, max: HEADROOM - 0.4, step: 0.1, def: 2.4, when: only('wavy') },
    { id: 'long', group: 'Trick', label: 'Wave length', unit: 'mm', min: 8, max: 120, step: 1, def: 26, when: only('wavy') },
    { id: 'way', group: 'Trick', label: 'Waves run', choices: { x: 'Sideways', both: 'Both ways', ring: 'In rings' }, def: 'x', when: only('wavy') },
    { id: 'storey', group: 'Trick', label: 'Storey', unit: 'mm', min: 1.5, max: HEADROOM - 0.2, step: 0.1, def: 3, when: only('wire') },
    { id: 'gap', group: 'Trick', label: 'Foot to foot', unit: 'mm', min: 4, max: 20, step: 0.5, def: 7.5, when: only('wire') },
    { id: 'walls', group: 'Strand', label: 'Walls', unit: '', min: 1, max: 8, step: 1, def: 3, when: solid },
    { id: 'fill', group: 'Strand', label: 'Inside', unit: '%', min: 0, max: 100, step: 5, def: 15, when: solid },
    { id: 'roof', group: 'Strand', label: 'Solid on top', unit: 'layers', min: 0, max: 12, step: 1, def: 5, when: solid },
    ...PRINT.map((q) => (q.id === 'speed' ? { ...q, def: 100 } : q.id === 'width' ? { ...q, def: (s) => Math.round(s.nozzle * 21) / 20 } : q)),
  ],

  make(pen, p, ctx) {
    const tri0 = p.mesh?.tri ?? testMesh(), s = ctx.setup, first = layerOf(s).first, h = p.layer, w = p.width;
    let tri = place(tri0, p); const b = bounds(tri), top = b[5];
    if (b[3] - b[0] > 252 || b[4] - b[1] > 252 || top > 250) ctx.say(`It is ${Math.round(b[3] - b[0])} × ${Math.round(b[4] - b[1])} × ${Math.round(top)} mm, larger than the printer.`);
    if (top < first) throw new Error('The model is flatter than one layer.');
    if (tri.length / 9 > 600_000) ctx.say(`${Math.round(tri.length / 9000)},000 triangles: this takes a while.`);
    pen.fan(0);
    if (p.trick === 'wire') return wireFrame(pen, p, ctx, tri, top);

    // bent space: a wave that grows from the bed up, taken out of the model before it is cut and put back into the path
    let bend = null;
    if (p.trick === 'wavy') {
      const g = p.high * Math.PI / p.long * (p.way === 'both' ? 0.71 : 1), most = Math.tan(23 * Math.PI / 180); let high = p.high;
      if (g > most) { high *= most / g; ctx.say(`Waves lowered to ${high.toFixed(1)} mm: steeper than 23° the flat tip of the nozzle ploughs into the line beside it.`); }
      const [lo, hi] = s.layer, room = Math.max(0.01, Math.min(h - lo, hi - h) * 0.9 / h), up = high / 2 / room * 1.5, k = D2 / p.long, amp = high / 2 * Math.min(1, top / up);
      if (top < up) ctx.say(`Too low for the whole wave: it reaches ${(amp * 2).toFixed(1)} mm.`);
      const W = { x: (x) => Math.sin((x - 128) * k), both: (x, y) => (Math.sin((x - 128) * k) + Math.sin((y - 128) * k)) / 2, ring: (x, y) => Math.cos(Math.hypot(x - 128, y - 128) * k) }[p.way];
      const A = (z) => amp * smooth((z - first) / Math.min(up, top)), real = (x, y, z) => z + A(z) * W(x, y);
      bend = { real, over: (z) => z + A(z), thick: (x, y, z) => clamp((real(x, y, z) - real(x, y, z - h)) / h, 0.3, 1.6) };
      tri = subdivide(tri, Math.max(1, p.long / 12));
      for (let i = 0; i < tri.length; i += 3) { const x = tri[i], y = tri[i + 1], Z = tri[i + 2]; let z = Z; for (let q = 0; q < 12; q++) z += (Z - real(x, y, z)) * 0.8; tri[i + 2] = z; }
    }
    let ztop = 0; for (let i = 2; i < tri.length; i += 3) ztop = Math.max(ztop, tri[i]);
    const n = Math.max(1, Math.round((ztop - first) / h) + 1), zs = Array.from({ length: n }, (_, k) => (k ? first + (k - 0.5) * h : first / 2));
    const { layers, open: broken } = cut(tri, zs);
    if (broken) ctx.say(`The model has holes in its surface: ${broken} outlines had to be closed by guessing.`);
    const R = layers.map(loopsToRegion); while (R.length && !R[R.length - 1].length) R.pop();
    if (!R.length || !R[0].length) throw new Error('The model does not stand on the bed: nothing is left of it in the first layer.');
    pen.k0 = 0;
    if (p.brim > 0) brim(pen, R[0], p.brim, first, w);
    if (p.trick === 'skin') return skin(pen, p, ctx, R, first);
    return layersOf(pen, p, ctx, R, first, bend);
  },
};

const rev = (a) => [...a].reverse();
function brim(pen, region, wide, h, w) {
  pen.layer().note('brim');
  for (let k = Math.round(wide / w); k >= 1; k--) for (const l of grow(region, (k - 0.5) * w + w * 0.05, true)) if (areaOf([l]) > 0) loop(pen, fromC(l), h, beadArea(w, h), 40, w);
}
// a closed line, begun where the nozzle already is or at the back
function loop(pen, pts, z, A, v, w, { bend, start } = {}) {
  let i0 = 0, best = 1e9; for (let i = 0; i < pts.length; i++) { const d = start ? start(pts[i]) : Math.hypot(pts[i][0] - pen.x, pts[i][1] - pen.y); if (d < best) { best = d; i0 = i; } }
  line(pen, [...pts.slice(i0), ...pts.slice(0, i0), pts[i0]], z, A, v, { bend, near: w * 1.7, short: w * 0.15 });
}
function line(pen, pts, z, A, v, { bend, near = 1, short = 0, atEach } = {}) {
  let q = pts;
  if (short) { const a = q[q.length - 2], c = q[q.length - 1], L = Math.hypot(c[0] - a[0], c[1] - a[1]); if (L > short * 1.5) q = [...q.slice(0, -1), [c[0] + (a[0] - c[0]) * short / L, c[1] + (a[1] - c[1]) * short / L]]; }
  const Z = (x, y) => (bend ? bend.real(x, y, z) : z);
  pen.go(q[0][0], q[0][1], Z(q[0][0], q[0][1]), { near });
  for (let i = 1; i < q.length; i++) {
    const [x0, y0] = q[i - 1], [x, y] = q[i];
    if (!bend) { pen.to(x, y, z, atEach ? atEach(x, y) : A, v); continue; }
    const m = Math.max(1, Math.ceil(Math.hypot(x - x0, y - y0) / 1)); for (let j = 1; j <= m; j++) { const X = x0 + (x - x0) * j / m, Y = y0 + (y - y0) * j / m; pen.to(X, Y, Z(X, Y), A * bend.thick(X, Y, z), v); }
  }
}
// nearest first
function* order(pen, list, startOf = (q) => q[0], endOf = (q) => q[q.length - 1]) {
  const left = [...list];
  while (left.length) { let b = 0, bd = 1e9, flip = false; for (let i = 0; i < left.length; i++) { const s = startOf(left[i]), e = endOf(left[i]), d = Math.hypot(s[0] - pen.x, s[1] - pen.y), f = Math.hypot(e[0] - pen.x, e[1] - pen.y); if (d < bd) { bd = d; b = i; flip = false; } if (f < bd) { bd = f; b = i; flip = true; } } const q = left.splice(b, 1)[0]; yield flip ? rev(q) : q; }
}

function layersOf(pen, p, ctx, R, first, bend) {
  const s = ctx.setup, h = p.layer, w = p.width, n = R.length, sp = w - h * (1 - Math.PI / 4), brick = p.trick === 'brick', hang = p.trick === 'hang';
  const d = s.nozzle * 1.05, st = s.nozzle * p.space / 100, Ao = roundArea(d); let stranded = 0, strandedZ = 0, hung = 0;
  if (bend) p = { ...p, speed: Math.min(p.speed, 45) };
  for (let k = 0; k < n; k++) {
    const hh = k ? h : first, z = first + k * h, A = beadArea(w, hh), v = k ? p.speed : Math.min(40, p.speed);
    let all = R[k]; if (!all.length) continue;
    pen.layer(); if (k === 1) pen.fan(s.fan); if (bend) pen.clear = bend.over(z);
    // what hangs out past the layer below by more than half a strand
    let out = [];
    if (hang && k) { out = open(minus(all, grow(R[k - 1], w * 0.45)), w * 0.4); if (areaOf(out) < w * w * 3) out = []; }
    const body = out.length ? clean(open(minus(all, out), w * 0.25)) : all;
    const vw = v, vf = Math.min(k ? p.speed * 1.5 : 40, 250);
    const rings = []; for (let i = 0; i < p.walls; i++) { const g = clean(grow(body, -(w / 2 + i * sp))); if (!g.length) break; rings.push(g); }
    const inner = clean(grow(body, -(w / 2 + (rings.length - 0.5) * sp) - (rings.length < p.walls ? 9 : 0) + sp * 0.12));
    // solid where a roof or a floor shows
    let sparse = inner, full = [];
    if (inner.length && p.fill < 100) {
      let cover = inner; for (let q = 1; q <= p.roof && cover.length; q++) cover = k + q < n ? inter(cover, R[k + q]) : [];
      let under = inner; for (let q = 1; q < Math.max(1, p.floor) && under.length; q++) under = k - q >= 0 ? inter(under, R[k - q]) : [];
      if (p.floor === 0) under = inner;
      if (p.roof === 0) cover = inner;
      full = inter(grow(open(minus(inner, inter(cover, under)), sp * 0.6), sp * 0.5), inner); sparse = open(minus(inner, full), sp * 0.6);
    } else if (inner.length) { full = inner; sparse = []; }
    // walls from the inside out, so that the outer one has something to lean on
    for (let i = rings.length - 1; i >= 0; i--) for (const l of order(pen, rings[i].map(fromC))) {
      const half = brick && i % 2 === 1, zz = half ? z + h / 2 : z, a = half && !k ? beadArea(w, first + h / 2) : half && k === n - 1 ? 0 : A;
      if (a) loop(pen, l, zz, a, i ? vw : Math.min(vw, k ? p.speed * 0.7 : v), w, { bend, start: i ? null : (q) => -q[1] - q[0] * 0.01 });
      else if (k) loop(pen, l, z, beadArea(w, h / 2 + 0.01), vw, w, { bend });
    }
    if (full.length) for (const c of order(pen, hatch(full, k % 2 ? 45 : 135, sp))) line(pen, c, z, A, Math.min(vf, 120), { bend, near: 1 });
    if (sparse.length && p.fill > 0) for (const c of order(pen, hatch(sparse, k % 2 ? 45 : 135, w / (p.fill / 100), { link: 1.35 }))) line(pen, c, z, A, vf, { bend, near: 1 });
    if (out.length) {
      const g = waves(body, all, st);
      if (g.left > 1) { stranded += g.left; strandedZ = strandedZ || z; }
      if (!g.lines.length) continue;
      hung++; pen.note('grown out of the wall').fan(100); if (p.cool) pen.temp(s.temp - p.cool);
      // each round after the one it holds on to; within a round the nearest first
      const m = Math.max(...g.lines.map((q) => q.k)) + 1;
      for (let q = 0; q < m; q++) for (const l of order(pen, g.lines.filter((u) => u.k === q).map((u) => u.pts))) line(pen, l, z, Ao, p.air, { near: st * 2.5 });
      pen.fan(s.fan); if (p.cool) pen.temp(s.temp);
    }
  }
  if (hung) ctx.say(`${hung === 1 ? 'One layer has an overhang' : `${hung} layers have overhangs`} grown out sideways, at ${p.air} mm/s.`);
  if (stranded) ctx.say(`Something starts in the air at ${strandedZ.toFixed(1)} mm, with no wall beside it to grow from (${Math.round(stranded)} mm²). Turn the model, or give it a support in your CAD.`);
  if (bend) ctx.say('Each layer follows the wave; the top of the model keeps its own shape.');
}

function skin(pen, p, ctx, R, first) {
  const s = ctx.setup, h = p.layer, w = p.width, sp = w - h * (1 - Math.PI / 4), big = (r) => r.reduce((a, l) => (areaOf([l]) > (a ? areaOf([a]) : 0) ? l : a), null);
  const parts = Math.max(...R.map((r) => r.filter((l) => areaOf([l]) > 4).length)); if (parts > 1) ctx.say(`At its widest it has ${parts} outlines side by side; a skin in one line can only follow the largest.`);
  const O = []; for (const r of R) { const g = big(grow(r, -w / 2)); if (!g) break; O.push(fromC(clean([g], 0.02)[0] ?? g)); }
  if (O.length < R.length) ctx.say(`It ends at ${(first + O.length * h).toFixed(1)} mm: above that it is thinner than one strand.`);
  const F = Math.min(p.floor, O.length - 2);
  // the floor
  for (let k = 0; k < F; k++) {
    const hh = k ? h : first, z = first + k * h, A = beadArea(w, hh), v = k ? Math.min(p.speed, 80) : 40; pen.layer(); if (k === 1) pen.fan(s.fan);
    const reg = [O[k].map(([x, y]) => ({ X: Math.round(x * 1000), Y: Math.round(y * 1000) }))];
    for (const c of order(pen, hatch(grow(reg, -sp * 0.85), k % 2 ? 45 : 135, sp))) line(pen, c, z, A, v, { near: 1 });
    loop(pen, O[k], z, A, v, w);
  }
  // the wall: each round slides from the outline below to its own, and climbs as it goes
  const at0 = Math.max(0, F - 1), LMax = Math.max(...O.map((o) => lengthOf(o, true))), N = Math.max(60, Math.ceil(LMax / Math.min(0.8, p.depth > 0 ? p.wavelen / 10 : 0.8))), waveN = Math.max(3, Math.round(LMax / p.wavelen)) + p.step / 100;
  let z0 = first + at0 * h;
  if (!F) { pen.layer(); loop(pen, O[0], first, beadArea(w * 1.1, first), 30, w); }
  pen.fan(s.fan);
  let s0 = nearest(O[at0], [pen.x, pen.y])[1], prev = resample(O[at0], N, s0), lean = 0; const rounds = O.length - 1 - at0;
  for (let k = 1; k <= rounds; k++) {
    const own = O[at0 + k], q = nearest(own, prev[0]), cur = resample(own, N, q[1]), v = p.speed, fade = Math.min(1, smooth((k - 0.5) * h / 3), smooth((rounds - k) / 6 + 0.3));
    pen.layer();
    for (let i = 0; i <= N; i++) {
      const T = k - 1 + i / N, u = i / N, j = i % N, a = prev[j], c = cur[j]; let x = a[0] + (c[0] - a[0]) * u, y = a[1] + (c[1] - a[1]) * u;
      if (i % 40 === 0) lean = Math.max(lean, Math.hypot(c[0] - a[0], c[1] - a[1]) * 0 + nearest(prev, c)[0]);
      if (p.depth > 0) { const f = cur[(j + 1) % N], g = cur[(j + N - 1) % N], tx = f[0] - g[0], ty = f[1] - g[1], l = Math.hypot(tx, ty) || 1, o = p.depth * Math.sin(T * waveN * D2) * fade; x += ty / l * o; y -= tx / l * o; }
      const rise = T < 1 ? 0.35 + 0.65 * T : T <= rounds - 1 ? T : rounds - 1 + (T - rounds + 1) * 0.65, gap = T < 1 ? h * rise : T <= rounds - 1 ? (T < 2 ? h * (T - (0.35 + 0.65 * (T - 1))) : h) : h * (1 - 0.35 * (T - rounds + 1));
      if (k === 1 && !i) pen.go(x, y, z0 + h * rise, { near: 3 }); else pen.to(x, y, z0 + h * rise, beadArea(w, Math.max(0.05, gap)), v);
    }
    prev = cur;
  }
  if (lean > w * 0.6) ctx.say(`In places a round lies ${lean.toFixed(1)} mm beside the one below: too flat for a skin in one line. A steeper pose or lower layers help.`);
}

function wireFrame(pen, p, ctx, tri, top) {
  const s = ctx.setup, first = layerOf(s).first, d = s.nozzle * 1.4, A = roundArea(d), H = p.storey, w = s.nozzle * 1.6, side = 0.75 + d / 2 + 0.15, need = Math.max(p.gap, side + H / Math.tan(32 * Math.PI / 180));
  if (need > p.gap + 0.01) ctx.say(`Feet ${need.toFixed(1)} mm apart: closer, the side of the nozzle would touch the strand beside it.`);
  const zb = first + 2 * s.nozzle * 0.5, n = Math.max(1, Math.floor((top - zb - 0.05) / H)), zs = [0.05, ...Array.from({ length: n }, (_, k) => zb + (k + 1) * H)];
  const { layers } = cut(tri, zs), R = layers.map((l) => loopsToRegion(l)), O = R.map((r) => clean(grow(r, -d / 2), 0.05).map(fromC).filter((l) => lengthOf(l, true) > need * 2));
  if (!O[0].length) throw new Error('The foot of the model is too small for a wire frame.');
  if (p.brim > 0) brim(pen, R[0], p.brim, first, w);
  for (let k = 0; k < 3; k++) { pen.layer(); if (k === 1) pen.fan(100); for (const l of order(pen, O[0])) { loop(pen, l, first + k * s.nozzle * 0.5, beadArea(w, k ? s.nozzle * 0.5 : first), 40, w); } for (const l of clean(grow(R[0], -d / 2 - w * 0.92), 0.05).map(fromC)) loop(pen, l, first + k * s.nozzle * 0.5, beadArea(w, k ? s.nozzle * 0.5 : first), 40, w); }
  pen.fan(100); let z = zb, lost = 0, storeys = 0;
  for (let k = 0; k < n; k++) {
    const z1 = zb + (k + 1) * H + d * 0.25, low = z + d * 0.45, below = O[k], above = O[k + 1]; if (!above.length) break; storeys++;
    pen.layer();
    for (const l of order(pen, above)) {
      const m = Math.max(3, Math.floor(lengthOf(l, true) / need)), tops = resample(l, m, (k % 2) * lengthOf(l, true) / m / 2);
      const feet = tops.map((q) => { let b = [1e9]; for (const o of below) { const u = nearest(o, q); if (u[0] < b[0]) b = u; } return b; });
      pen.clear = z1; let on = false;
      for (let i = 0; i < m; i++) {
        const f = feet[i], t = tops[i], N1 = tops[(i + 1) % m], g = feet[(i + 1) % m];
        if (f[0] > H * 1.3) { lost++; on = false; continue; }
        if (!on) pen.go(f[2], f[3], low, { lift: true });
        pen.to(t[0], t[1], z1, A, p.air); pen.wait(0.8);
        if (i === m - 1 || g[0] > H * 1.3) { on = false; continue; }
        const L = Math.hypot(N1[0] - t[0], N1[1] - t[1]) || 1, c = side / L; pen.to(t[0] + (N1[0] - t[0]) * c, t[1] + (N1[1] - t[1]) * c, z1, A, p.air); pen.to(g[2], g[3], low, A, p.air * 1.4); pen.wait(0.3); on = true;
      }
      pen.clear = z1 + 0.3; const ring = resample(l, m * 6, (k % 2) * lengthOf(l, true) / m / 2), zr = z1 + d * 0.6;
      pen.go(ring[0][0], ring[0][1], zr, { lift: true }); for (let i = 1; i <= ring.length; i++) { const q = ring[i % ring.length]; pen.to(q[0], q[1], zr, A, p.air * 1.6); if (i % 6 === 0) pen.wait(0.2); }
    }
    z = z1 + d * 0.6;
    // the next storey starts where the rings lie now
    void union;
  }
  if (lost) ctx.say(`${lost} strands left out where the shape widens or narrows faster than a strand can lean.`);
  ctx.say(`${storeys} storeys of ${H} mm. Fine detail smaller than ${need.toFixed(0)} mm is lost in a wire frame.`);
}
