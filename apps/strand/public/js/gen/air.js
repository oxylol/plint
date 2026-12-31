// In the air: strands that set as they leave the nozzle, with nothing under them.
import { D2, clamp, lerp, layerOf, beadArea, roundArea, rectLayer, base, brimRings } from './path.js';
import { SHAPE, PRINT, shapeOf, but, pick } from './shape.js';
import { HEADROOM } from './curved.js';

const C = 128;
const strandPrint = (over) => PRINT.filter((q) => ['layer', 'width', 'speed', 'brim'].includes(q.id)).map((q) => (over[q.id] !== undefined ? { ...q, def: over[q.id] } : q));

export const arc = {
  id: 'arc', family: 'air', name: 'Arc shelf', about: 'A shelf that grows straight out of a post, arc beside arc, with no support under it.',
  params: [
    { id: 'form', group: 'Shelf', label: 'Outline', choices: { square: 'Square', round: 'Half round' }, def: 'square' },
    { id: 'reach', group: 'Shelf', label: 'Reach', unit: 'mm', min: 5, max: 80, step: 1, def: 28 },
    { id: 'wide', group: 'Shelf', label: 'Width', unit: 'mm', min: 10, max: 120, step: 1, def: 34 },
    { id: 'top', group: 'Shelf', label: 'Layers on top', unit: '', min: 0, max: 12, step: 1, def: 3 },
    { id: 'air', group: 'Arcs', label: 'Speed in the air', unit: 'mm/s', min: 1, max: 15, step: 0.5, def: 4 },
    { id: 'space', group: 'Arcs', label: 'Arc to arc', unit: '% of nozzle', min: 60, max: 110, step: 1, def: 88, hint: 'Closer holds better, further goes faster' },
    { id: 'cool', group: 'Arcs', label: 'Cooler by', unit: '°C', min: 0, max: 40, step: 1, def: 20, hint: 'Cooler plastic sets sooner' },
    { id: 'height', group: 'Post', label: 'Height', unit: 'mm', min: 3, max: 120, step: 1, def: 18 },
    { id: 'deep', group: 'Post', label: 'Depth', unit: 'mm', min: 8, max: 80, step: 1, def: 16 },
    ...strandPrint({ speed: 80, brim: 3 }).map((q) => (q.id === 'width' ? { ...q, def: (s) => Math.round(s.nozzle * 22) / 20 } : q)),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, W = p.wide, R = p.form === 'round' ? W / 2 : p.reach, first = layerOf(s).first, h = p.layer, w = p.width;
    const x0 = C - W / 2, x1 = C + W / 2, yE = C - (R - p.deep) / 2, y0 = yE - p.deep;   // the post is y0..yE, the shelf goes on to yE + R
    const n = Math.max(4, Math.round((p.height - first) / h) + 1), z = (k) => first + k * h;
    pen.fan(0);
    if (p.brim) { pen.layer(); for (let k = Math.round(p.brim / w); k >= 1; k--) { const o = k * w - w / 2; pen.go(x0 - o, y0 - o, first, { near: w * 2 }); for (const q of [[x1 + o, y0 - o], [x1 + o, yE + o], [x0 - o, yE + o], [x0 - o, y0 - o]]) pen.to(q[0], q[1], first, beadArea(w, first), 40); } }
    for (let k = 0; k < n; k++) {
      pen.layer(); if (k === 1) pen.fan(s.fan);
      rectLayer(pen, x0, y0, x1, yE, z(k), k ? h : first, { w, v: k ? p.speed : 40, fill: k < 3 || k >= n - 4 ? 1 : 0.2, angle: k });
    }
    // the arcs: all around one point on the post, a little behind its edge, each beside the last
    const zA = z(n), back = Math.min(2, p.deep / 3), cy = yE - back, d = s.nozzle * 1.05, st = s.nozzle * p.space / 100, A = roundArea(d);
    pen.layer().note('arcs').fan(100);
    if (p.cool) pen.temp(s.temp - p.cool);
    const far = p.form === 'round' ? R + back : Math.hypot(W / 2, R + back), top = R + back;
    // where an arc of radius r lies inside the shelf (angles from the right, 90° straight out)
    const spans = (r) => {
      const half = W / 2 - w / 2;
      let a0 = -Math.asin(clamp(back * 0.9 / r, 0, 1)); if (r > half) a0 = Math.max(a0, Math.acos(half / r));
      if (p.form === 'round') { // the edge of a half circle around the edge of the post
        const Rr = R - w / 2, c = (r * r + back * back - Rr * Rr) / (2 * r * back); if (c <= -1) return [[a0, Math.PI - a0]]; if (c >= 1) return [];
        const m = Math.asin(clamp(c, -1, 1)); return m > a0 ? [[m, Math.PI - m]] : [[a0, Math.PI - a0]];
      }
      const lim = top - w / 2; if (r <= lim) return [[a0, Math.PI - a0]];
      const b = Math.asin(lim / r); return b > a0 ? [[a0, b], [Math.PI - b, Math.PI - a0]] : [];
    };
    const queue = [[], []]; let flip = false;
    const draw = (r, a, b) => {
      const m = Math.max(3, Math.ceil(r * (b - a) / 0.7)), at = (i) => { const q = lerp(a, b, i / m); return [C + r * Math.cos(q), cy + r * Math.sin(q)]; };
      const seq = Array.from({ length: m + 1 }, (_, i) => at(flip ? m - i : i));
      pen.go(seq[0][0], seq[0][1], zA, { near: 2.5 });
      for (let i = 1; i <= m; i++) { const q = seq[i], on = (q[1] + seq[i - 1][1]) / 2 < yE - 0.1; pen.to(q[0], q[1], zA, on ? st * h : A, on ? 20 : p.air); }
      flip = !flip;
    };
    for (let r = st; r < far; r += st) { const q = spans(r).filter((u) => (u[1] - u[0]) * r > 0.6); if (q.length === 1) draw(r, ...q[0]); else if (q.length) { queue[0].push([r, ...q[0]]); queue[1].push([r, ...q[1]]); } }
    for (const side of queue) { flip = false; for (const q of side) draw(...q); }
    if (p.cool) pen.temp(s.temp);
    // the rest of that layer on the post, then the layers on top
    pen.fan(s.fan);
    rectLayer(pen, x0, y0, x1, cy - back * 0.9 - d / 2, zA, h, { w, v: p.speed, walls: 1, fill: 1, angle: 0 });
    const round = p.form === 'round', reachAt = (x) => (round ? Math.sqrt(Math.max(0, R * R - (x - C) ** 2)) : R);
    for (let k = 1; k <= p.top; k++) {
      pen.layer();
      const zz = zA + k * h, m = Math.round((k % 2 ? W : p.deep + R) / w), v = Math.min(p.speed, k === 1 ? 25 : 60);
      if (k % 2) { // first straight across the arcs' ends, out and back
        const sw = W / m; for (let i = 0; i < m; i++) { const x = x0 + (i + 0.5) * sw, e = yE + reachAt(x) - w / 2, b = y0 + w / 2, f = i % 2; if (!i) pen.go(x, f ? e : b, zz); else pen.to(x, f ? e : b, zz, sw * h, v); pen.to(x, f ? b : e, zz, sw * h, v); }
      } else {
        const sw = (p.deep + R) / m; let started = false; for (let i = 0; i < m; i++) { const y = y0 + (i + 0.5) * sw, half = (round && y > yE ? Math.sqrt(Math.max(0, R * R - (y - yE) ** 2)) : W / 2) - w / 2; if (half < w) continue; const f = i % 2 ? 1 : -1; if (!started) pen.go(C + f * half, y, zz); else pen.to(C + f * half, y, zz, sw * h, v); started = true; pen.to(C - f * half, y, zz, sw * h, v); }
      }
    }
    ctx.say('Print it slowly and cool: arcs that curl up get hit by the nozzle. If they do, lower the speed in the air first.');
  },
};

export const wire = {
  id: 'wire', family: 'air', name: 'Wire tower', about: 'Only the edges: strands go up, wait, and come down to the next foot, with a ring around every storey.',
  params: [
    { id: 'storey', group: 'Wire', label: 'Storey', unit: 'mm', min: 1.5, max: HEADROOM - 0.2, step: 0.1, def: 3.6 },
    { id: 'strand', group: 'Wire', label: 'Strand', unit: 'mm', min: (s) => s.nozzle, max: (s) => s.nozzle * 2.2, step: 0.05, def: (s) => Math.round(s.nozzle * 30) / 20 },
    { id: 'air', group: 'Wire', label: 'Speed in the air', unit: 'mm/s', min: 1, max: 12, step: 0.5, def: 3 },
    { id: 'wait', group: 'Wire', label: 'Wait at the top', unit: 's', min: 0, max: 4, step: 0.1, def: 0.8 },
    { id: 'gap', group: 'Wire', label: 'Foot to foot', unit: 'mm', min: 4, max: 20, step: 0.5, def: 8 },
    { id: 'turnStep', group: 'Wire', label: 'Turn a storey', unit: '%', min: 0, max: 100, step: 5, def: 50, hint: '50 puts every storey between the feet of the last' },
    ...but(SHAPE, ['sides', 'corner', 'lobes', 'lobe', 'twist'], { height: 50, foot: 28, mouth: 22, belly: 0 }),
    ...pick(PRINT, ['brim'], { brim: 3 }),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, S = shapeOf({ sides: 2, lobes: 0, corner: 0, lobe: 0, twist: 0, ...p }), first = layerOf(s).first, d = p.strand, A = roundArea(d), w = s.nozzle * 1.6, H = p.storey;
    const side = 0.75 + d / 2 + 0.15, need = side + H / Math.tan(32 * Math.PI / 180);
    let least = 1e9; for (let i = 0; i <= 20; i++) least = Math.min(least, S.radius(i / 20));
    const floorR = need * 3.4 / D2, rad = S.radius; if (least < floorR) { ctx.say(`Kept at least ${floorR.toFixed(0)} mm in radius: three feet need that much room.`); least = floorR; S.radius = (t) => Math.max(floorR, rad(t)); }
    let n = Math.floor(D2 * S.radius(0.5) / p.gap); const most = Math.floor(D2 * least / need);
    if (n > most) { n = most; ctx.say(`${n} feet a round: closer than ${need.toFixed(1)} mm the side of the nozzle would touch the strand beside it.`); }
    n = Math.max(3, n);
    pen.fan(0);
    if (p.brim) { pen.layer(); brimRings(pen, () => S.radius(0), { from: w, width: p.brim, h: first, w }); }
    const N = Math.max(48, Math.ceil(D2 * S.rMax / 1.2)), foot = 4, h = s.nozzle * 0.5;
    let z = first;
    const ring = (R, zz, a0, area, v) => { for (let i = 0; i <= N; i++) { const a = a0 + i / N * D2; if (!i) pen.go(C + R * Math.cos(a), C + R * Math.sin(a), zz, { near: 1 }); else pen.to(C + R * Math.cos(a), C + R * Math.sin(a), zz, area, v); } };
    for (let k = 0; k < foot; k++) { pen.layer(); if (k === 1) pen.fan(100); z = first + k * h; ring(S.radius(0) - w * 0.9, z, 0, beadArea(w, k ? h : first), 40); ring(S.radius(0), z, 0, beadArea(w, k ? h : first), 40); }
    const storeys = Math.max(1, Math.round((p.height - z) / H));
    pen.fan(100).note(`${storeys} storeys, ${n} feet`);
    let off = 0;
    for (let k = 0; k < storeys; k++) {
      const R0 = S.radius(k / storeys), R1 = S.radius((k + 1) / storeys), pitch = D2 / n, z1 = z + H, low = z + d * 0.45, cut = side / R1;
      const at = (R, a, zz) => [C + R * Math.cos(a), C + R * Math.sin(a), zz];
      pen.layer();
      let q = at(R0, off, low); pen.clear = z1; pen.go(...q, { lift: k > 0 });
      for (let i = 0; i < n; i++) {
        const a = off + i * pitch, b = a + pitch;
        pen.to(...at(R1, a, z1), A, p.air); pen.wait(p.wait);
        if (i === n - 1) break;    // the first strand stands where the last one would come down
        // a little level piece first, so that the nozzle does not drag the top down with it
        pen.to(...at(R1, a + cut, z1), A, p.air);
        pen.to(...at(R0, b, low), A, p.air * 1.4); pen.wait(p.wait * 0.4);
      }
      // the ring that ties the tops together
      pen.clear = z1 + 0.2;
      pen.layer(); pen.go(...at(R1, off - 0.02, z1 + d * 0.6), { lift: true });
      const M = n * 6; for (let i = 1; i <= M; i++) { const a = off + i / M * D2; pen.to(...at(R1, a, z1 + d * 0.6), A, p.air * 1.6); if (i % 6 === 0) pen.wait(p.wait * 0.25); }
      z = z1 + d * 0.6; off += pitch * p.turnStep / 100;
    }
    ctx.say('Try it low first: two storeys show whether the strands stand up at this speed.');
  },
};

export const blobs = {
  id: 'blobs', family: 'air', name: 'Blob vase', about: 'No lines at all: the nozzle stops, pushes out a pearl, and goes on to the next.',
  params: [
    { id: 'pearl', group: 'Pearls', label: 'Pearl', unit: 'mm', min: (s) => s.nozzle * 1.5, max: (s) => s.nozzle * 6, step: 0.1, def: (s) => s.nozzle * 3.5 },
    { id: 'squash', group: 'Pearls', label: 'Pressed flat', unit: '%', min: 10, max: 60, step: 1, def: 32, hint: 'More holds better, less is rounder' },
    { id: 'near', group: 'Pearls', label: 'Pearl to pearl', unit: '%', min: 70, max: 130, step: 1, def: 92 },
    { id: 'wait', group: 'Pearls', label: 'Wait after each', unit: 's', min: 0, max: 2, step: 0.05, def: 0.15 },
    ...but(SHAPE, ['sides', 'corner', 'lobes', 'lobe', 'twist'], { height: 45, foot: 18, mouth: 22, belly: 7 }),
    ...pick(PRINT, ['floor', 'brim'], { floor: 3 }),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, S = shapeOf({ sides: 2, lobes: 0, corner: 0, lobe: 0, twist: 0, ...p }), first = layerOf(s).first, h = s.nozzle * 0.5, d = p.pearl, V = Math.PI / 6 * d ** 3, st = d * (1 - p.squash / 100);
    pen.fan(0);
    let z = base(pen, () => S.radius(0) + d * 0.4, { layers: Math.max(1, p.floor), first, h, w: s.nozzle * 1.1, v: 60, brim: p.brim, fan: s.fan });
    pen.fan(100);
    const rows = Math.max(1, Math.round((p.height - z) / st));
    let a = 0, total = 0;
    for (let k = 0; k < rows; k++) {
      const R = S.radius((k + 0.5) / rows), n = Math.max(6, Math.round(D2 * R / (d * p.near / 100)));
      z += st; pen.layer();
      for (let i = 0; i < n; i++) {
        const q = a + i / n * D2, x = C + R * Math.cos(q), y = C + R * Math.sin(q);
        pen.move('G0', pen.x, pen.y, z + 0.5, 20); pen.move('G0', x, y, z + 0.5, 120); pen.move('G0', x, y, z, 20);
        pen.blob(V, 0.05); pen.wait(p.wait); total++;
      }
      a += D2 / n / 2;
    }
    ctx.say(`${total} pearls in ${rows} rows.`);
    if (Math.tan(S.lean * Math.PI / 180) * st > d * 0.55) ctx.say(`The side leans ${Math.round(S.lean)}°: some pearls find nothing below them.`);
  },
};

export const curtain = {
  id: 'curtain', family: 'air', name: 'Strand curtain', about: 'Two posts with hair-thin strands strung between them. Cut them in the middle and you have two brushes.',
  params: [
    { id: 'span', group: 'Strands', label: 'Free length', unit: 'mm', min: 5, max: 120, step: 1, def: 45 },
    { id: 'hair', group: 'Strands', label: 'Thickness', unit: 'mm', min: (s) => s.nozzle * 0.5, max: (s) => s.nozzle * 1.4, step: 0.01, def: (s) => s.nozzle * 0.8 },
    { id: 'every', group: 'Strands', label: 'Side by side', unit: 'mm', min: 0.8, max: 8, step: 0.1, def: 1.6 },
    { id: 'rows', group: 'Strands', label: 'Row to row', unit: 'layers', min: 1, max: 12, step: 1, def: 3 },
    { id: 'air', group: 'Strands', label: 'Speed in the air', unit: 'mm/s', min: 3, max: 80, step: 1, def: 25 },
    { id: 'wide', group: 'Posts', label: 'Width', unit: 'mm', min: 5, max: 150, step: 1, def: 30 },
    { id: 'thick', group: 'Posts', label: 'Thickness', unit: 'mm', min: 3, max: 25, step: 0.5, def: 6 },
    { id: 'height', group: 'Posts', label: 'Height', unit: 'mm', min: 3, max: 120, step: 1, def: 20 },
    ...strandPrint({ speed: 80, brim: 5 }).map((q) => (q.id === 'width' ? { ...q, max: (s) => s.nozzle * 1.6, def: (s) => Math.round(s.nozzle * 22) / 20 } : q)),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, first = layerOf(s).first, h = p.layer, w = p.width, T = p.thick, W = p.wide, a0 = C - p.span / 2 - T, a1 = a0 + T, b0 = C + p.span / 2, b1 = b0 + T, y0 = C - W / 2, y1 = y0 + W;
    const n = Math.max(5, Math.round((p.height - first) / h) + 1), Ah = roundArea(p.hair);
    if (a0 - p.brim < 1) ctx.say('It is wider than the bed.');
    pen.fan(0);
    if (p.brim) { pen.layer(); for (const [u, v] of [[a0, a1], [b0, b1]]) for (let k = Math.round(p.brim / w); k >= 1; k--) { const o = k * w - w / 2; pen.go(u - o, y0 - o, first, { near: w * 2 }); for (const q of [[v + o, y0 - o], [v + o, y1 + o], [u - o, y1 + o], [u - o, y0 - o]]) pen.to(q[0], q[1], first, beadArea(w, first), 40); } }
    let rows = 0;
    for (let k = 0; k < n; k++) {
      const z = first + k * h, hh = k ? h : first, v = k ? p.speed : 40;
      pen.layer(); if (k === 1) pen.fan(s.fan);
      const strung = k >= 4 && k < n - 2 && (k - 4) % p.rows === 0;
      if (!strung) { for (const [u, q] of [[a0, a1], [b0, b1]]) rectLayer(pen, u, y0, q, y1, z, hh, { w, v, fill: 1, angle: 1 + k }); continue; }
      rows++;
      // straight lines across both posts; the strands are those that go on over the gap
      const m = Math.max(2, Math.round(W / w)), sw = W / m, skip = Math.max(1, Math.round(p.every / sw)), A = sw * hh; let right = true;
      pen.fan(100);
      for (let i = 0; i < m; i += skip) {
        const y = y0 + (i + 0.5) * sw, p0 = right ? a0 + w / 2 : b1 - w / 2, e0 = right ? a1 : b0, e1 = right ? b0 : a1, p1 = right ? b1 - w / 2 : a0 + w / 2;
        pen.go(p0, y, z, { near: 9 }); pen.to(e0 - (right ? 0.4 : -0.4), y, z, A, Math.min(v, 40)); pen.to(e1 + (right ? 0.4 : -0.4), y, z, Ah, p.air); pen.to(p1, y, z, A, Math.min(v, 40)); right = !right;
      }
      pen.fan(s.fan);
      for (const [u, q] of right ? [[a0, a1], [b0, b1]] : [[b0, b1], [a0, a1]]) { let f = false; for (let i = 0; i < m; i++) { if (i % skip === 0) continue; const y = y0 + (i + 0.5) * sw, x = f ? q - w / 2 : u + w / 2, xx = f ? u + w / 2 : q - w / 2; pen.go(x, y, z, { near: sw * 2.3 }); pen.to(xx, y, z, A, v); f = !f; } }
    }
    ctx.say(`${rows} rows of strands.`);
  },
};
