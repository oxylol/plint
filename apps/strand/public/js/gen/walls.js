// Shaped walls: one strand wide, one line from foot to mouth.
import { D2, clamp, lerp, smooth, layerOf, base, spiralWall, beadArea, roundArea, brimRings } from './path.js';
import { SHAPE, PRINT, shapeOf, but } from './shape.js';

const C = 128;

/** floor, then the wall: `off(a, T, t)` moves the wall point outwards and along: [out, along] */
export function vessel(pen, p, ctx, { off, per = 0, vAt, dz, dzMax = 0, area, fade = 3, fadeEnd = true } = {}) {
  const s = ctx.setup, S = shapeOf(p), h = p.layer, w = p.width, first = layerOf(s).first;
  if (S.lean > 50) ctx.say(`The wall leans ${Math.round(S.lean)}° at its flattest; past about 50° a layer no longer rests on the one below.`);
  if (S.rMax > 122) ctx.say('It is wider than the bed.');
  const foot = (a) => S.at(a, 0);
  pen.fan(0);
  let z0 = base(pen, foot, { layers: p.floor, first, h, w: Math.min(w, s.nozzle * 1.4), v: Math.min(p.speed, 80), brim: p.brim, fan: s.fan });
  const N = Math.max(48, Math.ceil(D2 * S.rMax / 0.9), Math.ceil(per * 10));
  if (!p.floor) { // an open tube starts with one level round
    pen.layer();
    const W = w * 1.15;
    for (let i = 0; i <= N; i++) { const a = i / N * D2, r = foot(a), x = C + r * Math.cos(a), y = C + r * Math.sin(a); if (!i) pen.go(x, y, first); else pen.to(x, y, first, beadArea(W, first), 30); }
    z0 = first;
  }
  pen.fan(s.fan);
  const turns = Math.max(2, Math.round((p.height - z0) / h));
  const inT = Math.max(1, fade / h);
  const at = (T) => {
    const t = clamp(T / turns, 0, 1), a = T * D2;
    let r = S.at(a, t), b = a;
    if (off) { const k = smooth(T / inT) * (fadeEnd ? smooth((turns - T) / Math.min(inT, 6) + 0.25) : 1), o = off(a, T, t); r += o[0] * k; b += (o[1] || 0) * k / r; }
    return [C + r * Math.cos(b), C + r * Math.sin(b)];
  };
  pen.note(`wall: ${turns} turns`);
  return spiralWall(pen, { at, turns, N, z0, h, w, v: p.speed, vAt, dz, area });
}

export const vase = {
  id: 'vase', family: 'walls', name: 'Vase', about: 'One line from foot to mouth, no seam. Sides, lobes, belly, twist.',
  params: [...but(SHAPE, [], { lobes: 7, twist: 60, lobe: 4 }), ...PRINT],
  make(pen, p, ctx) { vessel(pen, p, ctx); },
};

export const ripple = {
  id: 'ripple', family: 'walls', name: 'Ripple', about: 'The line swings in and out as it climbs. Half a wave out of step each turn, it comes out woven.',
  params: [
    { id: 'waves', group: 'Ripple', label: 'Waves a turn', unit: '', min: 6, max: 160, step: 1, def: 48 },
    { id: 'depth', group: 'Ripple', label: 'Depth', unit: 'mm', min: 0.1, max: 6, step: 0.05, def: 0.9 },
    { id: 'step', group: 'Ripple', label: 'Out of step', unit: '%', min: 0, max: 50, step: 1, def: 50, hint: '50 is woven, 0 is straight ribs, between is slanted' },
    { id: 'form', group: 'Ripple', label: 'Wave', choices: { sine: 'Round', zig: 'Pointed', square: 'Stepped', out: 'Beads outwards' }, def: 'sine' },
    { id: 'spread', group: 'Ripple', label: 'Grows towards', choices: { even: 'Even', top: 'Mouth', bottom: 'Foot', bands: 'Bands' }, def: 'even' },
    ...but(SHAPE, []), ...PRINT.map((q) => (q.id === 'speed' ? { ...q, def: 60 } : q)),
  ],
  make(pen, p, ctx) {
    const n = Math.round(p.waves) + p.step / 100;
    const form = { sine: (x) => Math.sin(x), zig: (x) => 2 / Math.PI * Math.asin(Math.sin(x)), square: (x) => clamp(Math.sin(x) * 3, -1, 1), out: (x) => Math.abs(Math.sin(x / 2)) * 2 - 1 }[p.form];
    const spread = { even: () => 1, top: (t) => t, bottom: (t) => 1 - t, bands: (t) => 0.5 - 0.5 * Math.cos(t * D2 * 4) }[p.spread];
    vessel(pen, p, ctx, { per: n, off: (a, T, t) => [p.depth * form(a * n) * spread(t), 0] });
  },
};

export const loops = {
  id: 'loops', family: 'walls', name: 'Loops', about: 'The line curls around itself all the way up, like knitting.',
  params: [
    { id: 'loops', group: 'Loops', label: 'Loops a turn', unit: '', min: 8, max: 90, step: 1, def: 34 },
    { id: 'size', group: 'Loops', label: 'Size', unit: 'mm', min: 0.5, max: 6, step: 0.1, def: 2.4 },
    { id: 'step', group: 'Loops', label: 'Out of step', unit: '%', min: 0, max: 50, step: 1, def: 50 },
    { id: 'lean', group: 'Loops', label: 'Shape', unit: '%', min: 40, max: 160, step: 5, def: 100, hint: 'Low is flat along the wall, high is deep' },
    ...but(SHAPE, [], { belly: 6 }), ...PRINT.map((q) => (q.id === 'speed' ? { ...q, def: 50 } : q.id === 'layer' ? { ...q, def: (s) => Math.round(s.nozzle * 60) / 100 } : q)),
  ],
  make(pen, p, ctx) {
    const n = Math.round(p.loops) + p.step / 100, deep = p.lean / 100;
    vessel(pen, p, ctx, { per: n * 1.6, off: (a) => [p.size * deep * Math.cos(a * n), p.size * Math.sin(a * n) * 1.25] });
  },
};

export const picture = {
  id: 'picture', family: 'walls', name: 'Picture', about: 'Your picture wrapped around the wall: dark parts ripple, light parts stay smooth.',
  params: [
    { id: 'image', group: 'Picture', label: 'Picture', kind: 'image', def: null },
    { id: 'depth', group: 'Picture', label: 'Depth', unit: 'mm', min: 0.1, max: 2.5, step: 0.05, def: 0.8 },
    { id: 'waves', group: 'Picture', label: 'Fineness', unit: 'waves', min: 60, max: 260, step: 2, def: 150 },
    { id: 'way', group: 'Picture', label: 'Shown as', choices: { ripple: 'Ripple', relief: 'Relief' }, def: 'ripple' },
    { id: 'flip', group: 'Picture', label: 'Light and dark', choices: { no: 'As it is', yes: 'Swapped' }, def: 'no' },
    { id: 'times', group: 'Picture', label: 'Times around', unit: '', min: 1, max: 6, step: 1, def: 2 },
    { id: 'from', group: 'Picture', label: 'Lowest edge', unit: '%', min: 0, max: 60, step: 1, def: 10 },
    { id: 'to', group: 'Picture', label: 'Highest edge', unit: '%', min: 40, max: 100, step: 1, def: 90 },
    ...but(SHAPE, ['sides', 'corner', 'lobes', 'lobe'], { belly: 0, mouth: 30, foot: 30, twist: 0 }), ...PRINT.map((q) => (q.id === 'speed' ? { ...q, def: 40 } : q)),
  ],
  make(pen, p, ctx) {
    const img = p.image?.data ? p.image : testImage(), n = p.waves + 0.5;
    const lo = Math.min(p.from, p.to - 5) / 100, hi = Math.max(p.to, p.from + 5) / 100;
    // the picture keeps its proportions unless it must be squeezed to go around
    const S = shapeOf({ sides: 2, lobes: 0, corner: 0, lobe: 0, ...p }), tall = (hi - lo) * p.height, wide = D2 * S.radius((lo + hi) / 2) / p.times;
    const fit = Math.min(1, tall * img.w / img.h / wide);
    const dark = (a, t) => {
      const v = (t - lo) / (hi - lo); if (v < 0 || v > 1) return p.flip === 'yes' ? 1 : 0;
      let u = ((a / D2 * p.times) % 1 + 1) % 1; u = (u - 0.5) / fit + 0.5; if (u < 0 || u > 1) return p.flip === 'yes' ? 1 : 0;
      // seen from outside, angles run to the right
      const x = u * (img.w - 1), y = (1 - v) * (img.h - 1), i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j;
      const q = (ii, jj) => img.data[Math.min(img.h - 1, jj) * img.w + Math.min(img.w - 1, ii)];
      const g = lerp(lerp(q(i, j), q(i + 1, j), fx), lerp(q(i, j + 1), q(i + 1, j + 1), fx), fy) / 255;
      return p.flip === 'yes' ? g : 1 - g;
    };
    vessel(pen, { sides: 2, corner: 0, lobes: 0, lobe: 0, ...p }, ctx, { per: p.way === 'ripple' ? n : 40, off: (a, T, t) => (p.way === 'ripple' ? [p.depth * dark(a, t) * Math.sin(a * n), 0] : [p.depth * 2 * dark(a, t), 0]) });
  },
};
// until a picture is chosen: a dot-matrix P
export function testImage() {
  const rows = ['1111110', '1100011', '1100011', '1111110', '1100000', '1100000', '1100000'], k = 12, w = 9 * k, h = 9 * k, data = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = Math.floor(x / k) - 1, j = Math.floor(y / k) - 1; if (rows[j]?.[i] === '1' && Math.hypot(x % k - k / 2 + 0.5, y % k - k / 2 + 0.5) < k * 0.46) data[y * w + x] = 0; }
  return { w, h, data };
}

export const star = {
  id: 'star', family: 'walls', name: 'Star', about: 'Every layer is a star drawn with straight strokes across the middle, turned a little each time.',
  params: [
    { id: 'points', group: 'Star', label: 'Points', unit: '', min: 5, max: 36, step: 1, def: 13 },
    { id: 'skip', group: 'Star', label: 'Reach', unit: 'points', min: 2, max: 17, step: 1, def: 5, hint: 'How many points each stroke skips past: more goes nearer the middle' },
    { id: 'round', group: 'Star', label: 'Round the tips', unit: 'mm', min: 0, max: 4, step: 0.25, def: 1 },
    ...but(SHAPE, ['sides', 'corner', 'lobes', 'lobe'], { height: 70, belly: -8, bellyAt: 50, twist: 70, foot: 30, mouth: 30 }).map((q) => ({ ...q, when: undefined })), ...PRINT.filter((q) => q.id !== 'floor'),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, n = Math.round(p.points), S = shapeOf({ sides: 2, lobes: 0, corner: 0, lobe: 0, ...p }), first = layerOf(s).first;
    let k = Math.min(Math.round(p.skip), Math.floor((n - 1) / 2));
    const gcd = (a, b) => (b ? gcd(b, a % b) : a), cycles = gcd(n, k);
    if (k !== Math.round(p.skip)) ctx.say(`With ${n} points a stroke can skip ${k} at most.`);
    if (cycles > 1) ctx.say(`${n} points skipping ${k} makes ${cycles} separate stars: the line is lifted between them.`);
    const layers = Math.max(2, Math.round((p.height - first) / p.layer) + 1);
    pen.fan(0);
    if (p.brim > 0) { pen.layer(); brimRings(pen, () => S.radius(0), { from: p.width, width: p.brim, h: first, w: p.width }); }
    // each layer may turn only so far that its strokes still lie on the last ones
    const step = Math.abs(p.twist) * Math.PI / 180 / layers * S.rMax;
    if (step > p.width * 0.6) ctx.say(`It turns ${step.toFixed(2)} mm at the tips each layer, more than half a strand: the tips hang out.`);
    for (let j = 0; j < layers; j++) {
      const z = first + j * p.layer, t = j / (layers - 1), R = S.radius(t), rot = p.twist * Math.PI / 180 * t, h = j ? p.layer : first, A = beadArea(p.width, h), v = j ? p.speed : Math.min(30, p.speed);
      pen.layer(); if (j === 1) pen.fan(s.fan);
      const P = (i) => { const a = rot + i * D2 / n; return [C + R * Math.cos(a), C + R * Math.sin(a)]; };
      for (let c = 0; c < cycles; c++) {
        const m = n / cycles, pts = [];
        for (let i = 0; i < m; i++) pts.push(P(((c + i * k) % n + n) % n));
        // tips are cut back and rounded, so that the nozzle does not stop on a point
        const path = [];
        pts.forEach((b, i) => {
          const a = pts[(i + m - 1) % m], d = pts[(i + 1) % m], cut = Math.min(p.round * 2.2, Math.hypot(d[0] - b[0], d[1] - b[1]) * 0.3);
          const to = (q) => { const L = Math.hypot(q[0] - b[0], q[1] - b[1]); return [b[0] + (q[0] - b[0]) / L * cut, b[1] + (q[1] - b[1]) / L * cut]; };
          if (cut < 0.1) { path.push(b); return; }
          const u = to(a), w = to(d); for (let q = 0; q <= 5; q++) { const f = q / 5; path.push([(1 - f) ** 2 * u[0] + 2 * f * (1 - f) * b[0] + f * f * w[0], (1 - f) ** 2 * u[1] + 2 * f * (1 - f) * b[1] + f * f * w[1]]); }
        });
        pen.go(path[0][0], path[0][1], z, { near: 3 });
        for (let i = 1; i <= path.length; i++) { const q = path[i % path.length]; pen.to(q[0], q[1], z, A, v); }
      }
    }
  },
};

export const droop = {
  id: 'droop', family: 'air', name: 'Droop loops', about: 'A pot that grows loops of loose strand. They are printed straight out into the air and hang down like petals.',
  params: [
    { id: 'reach', group: 'Loops', label: 'Reach', unit: 'mm', min: 3, max: 30, step: 0.5, def: 14 },
    { id: 'count', group: 'Loops', label: 'Loops a row', unit: '', min: 4, max: 60, step: 1, def: 22 },
    { id: 'rows', group: 'Loops', label: 'Space between rows', unit: 'mm', min: 0.6, max: 15, step: 0.2, def: 3 },
    { id: 'low', group: 'Loops', label: 'Start at', unit: '%', min: 5, max: 90, step: 1, def: 25 },
    { id: 'grow', group: 'Loops', label: 'Longer towards', choices: { even: 'Even', top: 'Mouth', bottom: 'Foot' }, def: 'bottom' },
    { id: 'air', group: 'Loops', label: 'Speed in the air', unit: 'mm/s', min: 2, max: 40, step: 1, def: 9 },
    ...but(SHAPE, ['sides', 'corner', 'lobes', 'lobe', 'twist'], { height: 60, foot: 22, mouth: 30, belly: 6 }), ...PRINT,
  ],
  make(pen, p, ctx) {
    const q = { sides: 2, corner: 0, lobes: 0, lobe: 0, twist: 0, ...p }, s = ctx.setup, S = shapeOf(q), h = p.layer, w = p.width, first = layerOf(s).first;
    pen.fan(0);
    let z0 = base(pen, (a) => S.at(a, 0), { layers: Math.max(1, p.floor), first, h, w: Math.min(w, s.nozzle * 1.4), v: Math.min(p.speed, 80), brim: p.brim, fan: s.fan });
    pen.fan(100);
    const turns = Math.max(3, Math.round((p.height - z0) / h)), every = Math.max(2, Math.round(p.rows / h)), from = Math.ceil(turns * p.low / 100), N = Math.max(60, Math.ceil(D2 * S.rMax / 0.9));
    const A = beadArea(w, h), Ao = roundArea(s.nozzle * 1.05);
    const P = (T, out = 0) => { const t = T / turns, a = T * D2, r = S.at(a, clamp(t, 0, 1)) + out; return [C + r * Math.cos(a), C + r * Math.sin(a), z0 + h * (T < 1 ? 0.35 + 0.65 * T : Math.min(T, turns - 1) + Math.max(0, T - turns + 1) * 0.65)]; };
    let p0 = P(0); pen.go(p0[0], p0[1], p0[2], { near: 2 });
    let row = 0;
    for (let k = 0; k < turns; k++) {
      pen.layer();
      const has = k >= from && (k - from) % every === 0 && k < turns - 3, t = k / turns;
      if (!has) { for (let i = 1; i <= N; i++) { const b = P(k + i / N); pen.to(b[0], b[1], b[2], k ? A : A * Math.max(0.35, i / N), p.speed); } continue; }
      const n = Math.round(p.count), L = p.reach * { even: 1, top: 0.35 + 0.65 * t, bottom: 1 - 0.65 * t }[p.grow], half = (row++ % 2) / 2;
      const c = 1 / n, foot = Math.min(0.5, w * 2.5 / (S.radius(t) * D2 / n));   // the part of each pitch a loop stands on
      const M = Math.max(4, Math.ceil(N / n));
      // from `u` on, one pitch: a loop, then along the wall to the next
      for (let i = 0; i < n; i++) {
        const u0 = k + (i + half * (1 - foot)) * c, u1 = u0 + foot * c, end = k + (i + 1) * c;
        for (let j = 1, m = Math.max(1, Math.round(half * (1 - foot) * M)); j <= m && u0 > k + i * c + 1e-9; j++) { const b = P(k + i * c + (u0 - k - i * c) * j / m); pen.to(b[0], b[1], b[2], A, p.speed); }
        pen.wait(0.15);
        const J = 22, wide = Math.min(0.9, L * 0.42 / (S.radius(t) * D2 / n)) * c;
        for (let j = 1; j <= J; j++) { const f = j / J, b = P(lerp(u0, u1, f) - wide * Math.sin(f * D2) * Math.sin(Math.PI * f), L * Math.sin(Math.PI * f) ** 0.85); const zz = P(lerp(u0, u1, f))[2]; pen.to(b[0], b[1], zz, Ao, p.air); }
        pen.wait(0.15);
        for (let j = 1, m = Math.max(1, Math.round((end - u1) / c * M)); j <= m && end > u1 + 1e-9; j++) { const b = P(lerp(u1, end, j / m)); pen.to(b[0], b[1], b[2], A, p.speed); }
      }
    }
    ctx.say(`Each loop is about ${Math.round(p.reach * 2.2)} mm of loose strand. How far they hang down is not calculated.`);
  },
};
