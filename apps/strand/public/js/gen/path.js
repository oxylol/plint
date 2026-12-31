// The pen: turns points into plain G-code, one line a move, the filament worked out from the strand's cross-section.
import { FIL_AREA, beadArea, roundArea } from '../core/machine.js';

const D2 = Math.PI * 2;
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const num = (v, d) => { const s = v.toFixed(d); return (s.includes('.') ? s.replace(/\.?0+$/, '') : s).replace(/^-0$/, '0').replace(/^(-?)0\./, '$1.'); };

export class Pen {
  constructor(setup, start = [140, 0, 1]) {
    this.s = setup; this.out = [];
    [this.x, this.y, this.z] = start; this.f = 0; this.fanAt = -1; this.back = false;
    this.k = setup.flow / FIL_AREA;       // filament per mm³
    this.vq = setup.vmax * 0.92;          // stay a little under what the nozzle melts
    this.clear = 0;                       // travels go over everything below this height
    this.hop = 0.4; this.fastest = 0; this.capped = false; this.travelV = 250; this.run = null; this.tol = 0.01; this.from = -1; this.time = 0; this.nth = 0; this.slowed = 0;
  }
  // Moves are held back until the line bends: points that lie within 0.01 mm of a straight line become one move.
  flush() {
    const q = this.run; if (!q) return this;
    this.run = null; this.print(q.x, q.y, q.z, q.vol, q.v); return this;
  }
  raw(s) { this.flush().out.push(s); return this; }
  note(s) { return this.raw(`; ${s}`); }
  layer() {
    this.settle(); this.raw(';LAYER'); this.nth++;
    if (this.nth === 1) this.raw('M204 S1000'); else if (this.nth === 2) this.raw('M204 S5000'); // softly on the bed
    this.from = this.out.length; this.time = 0; this.f = 0; return this;
  }
  // a layer that was over too soon is printed slower, down to 20 mm/s, as Bambu's own slicer does
  settle() {
    this.flush();
    if (this.from < 0 || this.nth < 2 || this.time >= this.s.set || !this.time) return;
    const k = this.time / this.s.set; this.slowed++;
    for (let i = this.from; i < this.out.length; i++) { const l = this.out[i]; if (l.startsWith('G1 ') && !l.startsWith('G1 E')) this.out[i] = l.replace(/ F(\d+)$/, (a, f) => (f > 1200 ? ` F${Math.max(1200, Math.round(f * k))}` : a)); }
  }
  fan(p) { p = clamp(Math.round(p), 0, 100); if (p !== this.fanAt) { this.fanAt = p; this.raw(`M106 S${Math.round(p * 2.55)}`); } return this; }
  temp(t) { return this.raw(`M104 S${Math.round(t)}`); }
  wait(s) { this.time += s; if (s > 0.005) this.raw(`G4 P${Math.round(s * 1000)}`); return this; }
  move(g, x, y, z, v, e) { this.flush(); return this.put(g, x, y, z, v, e); }
  put(g, x, y, z, v, e) {
    // the pen stands where the text says it stands: what rounding leaves out is made up by the next move
    let s = g; const X = Math.round(x * 1000) / 1000, Y = Math.round(y * 1000) / 1000, Z = Math.round(z * 1000) / 1000;
    if (X !== this.x) s += ` X${num(X, 3)}`;
    if (Y !== this.y) s += ` Y${num(Y, 3)}`;
    if (Z !== this.z) s += ` Z${num(Z, 3)}`;
    if (s === g) return false;
    if (e) s += ` E${num(e, 5)}`;
    const f = Math.max(1, Math.round(v * 60));
    if (f !== this.f) { s += ` F${f}`; this.f = f; }
    this.out.push(s);
    this.x = X; this.y = Y; this.z = Z;
    return true;
  }
  pull() { this.flush(); if (!this.back) { this.out.push(`G1 E-${num(this.s.retract, 2)} F1800`); this.f = 1800; this.back = true; } return this; }
  push() { this.flush(); if (this.back) { this.out.push(`G1 E${num(this.s.retract, 2)} F1800`); this.f = 1800; this.back = false; } return this; }
  // go there without printing: pulled back and lifted unless it is only a step away
  go(x, y, z, o = {}) {
    this.flush();
    const d = Math.hypot(x - this.x, y - this.y);
    if (d < (o.near ?? 1.4) && Math.abs(z - this.z) < 1.2 && !o.lift) { if (d > 1e-3 || Math.abs(z - this.z) > 1e-3) this.move('G0', x, y, z, o.v ?? 120); return this; }
    this.pull();
    const over = Math.max(this.z, z, this.clear) + this.hop;
    this.move('G0', this.x, this.y, over, 20);
    this.move('G0', x, y, over, o.v ?? this.travelV);
    this.move('G0', x, y, z, 20);
    return this.push();
  }
  // print a strand of cross-section `area` (mm²) to there
  to(x, y, z, area, v) {
    let q = this.run;
    const ax = q ? q.x : this.x, ay = q ? q.y : this.y, az = q ? q.z : this.z, L = Math.hypot(x - ax, y - ay, z - az);
    if (L < 1e-3) return this;
    if (area < 1e-6) { this.flush(); this.put('G0', x, y, z, v, 0); return this; }
    const cap = this.vq / area / this.s.flow;
    if (v > cap) { v = cap; this.capped = true; }
    if (v > this.fastest) this.fastest = v;
    if (q && Math.abs(area - q.area) < q.area * 0.03 && Math.abs(v - q.v) < q.v * 0.05) {
      // does everything held back still lie on the line from the start to here?
      const dx = x - this.x, dy = y - this.y, dz = z - this.z, D = Math.hypot(dx, dy, dz);
      let ok = D < 6 && D > 1e-6;
      for (let i = 0; ok && i < q.pts.length; i += 3) {
        const px = q.pts[i] - this.x, py = q.pts[i + 1] - this.y, pz = q.pts[i + 2] - this.z, t = (px * dx + py * dy + pz * dz) / D / D;
        if (t < 0 || t > 1 || Math.hypot(px - t * dx, py - t * dy, pz - t * dz) > this.tol) ok = false;
      }
      if (ok && q.pts.length < 90) { q.pts.push(x, y, z); q.x = x; q.y = y; q.z = z; q.vol += L * area; return this; }
    }
    this.flush();
    this.run = { x, y, z, vol: Math.hypot(x - this.x, y - this.y, z - this.z) * area, area, v, pts: [x, y, z] };
    return this;
  }
  print(x, y, z, vol, v) { this.time += Math.hypot(x - this.x, y - this.y, z - this.z) / v; this.put('G1', x, y, z, v, vol * this.k); }
  blob(volume, seconds) { this.flush(); const e = volume * this.k; const f = Math.max(1, Math.round(e / Math.max(seconds, volume / this.vq) * 60)); this.out.push(`G1 E${num(e, 5)} F${f}`); this.f = f; return this; }
  end() { this.settle(); this.from = -1; this.pull(); this.move('G0', this.x, this.y, Math.min(250, Math.max(this.z, this.clear) + 5), 20); return this; }
  text() { this.flush(); return `${this.out.join('\n')}\n`; }
}

// ------------------------------------------------------------------ what the designs are made of
export const layerOf = (s) => ({ first: s.nozzle === 0.2 ? 0.1 : s.nozzle === 0.4 ? 0.2 : s.nozzle === 0.6 ? 0.3 : 0.4 });

/** an even spiral that fills an outline r(θ) from the middle to its edge: [[x, y, areaPerHeight]…], edge last */
export function spiralFill(r, w, cx, cy, { hole = 0 } = {}) {
  let R = 0; for (let i = 0; i < 180; i++) R = Math.max(R, r(i * D2 / 180));
  const n = Math.max(1, Math.round((R - hole) / w)), from = hole / R, pts = [];
  const N = Math.max(24, Math.ceil(D2 * R / 0.9));
  const put = (T, s, part) => {
    const a = (T - n - 0.5) * D2, q = r(a), dq = (r(a + 1e-3) - r(a - 1e-3)) / 2e-3;
    const tilt = q / Math.hypot(q, dq);                       // rings lie closer where the outline runs askew
    pts.push([cx + q * s * Math.cos(a), cy + q * s * Math.sin(a), q * (1 - from) / n * tilt * part]);
  };
  // fewer points where the ring is small
  for (let T = 0.12 / n; T < n;) { const s = from + (1 - from) * T / n; put(T, s, 1); T += 1 / Math.max(14, Math.ceil(N * s)); }
  for (let i = 0; i <= N / 2; i++) put(n + Math.min(0.5, i / N), 1, 1 - i / N);  // half a round on the edge closes most of the step
  return pts;
}

/** flat, solid layers under a wall. Ends on the edge, where the wall starts. Returns the height reached */
export function base(pen, r, { layers, first, h, w, v, cx = 128, cy = 128, brim = 0, fan }) {
  let z = 0;
  if (brim > 0) brimRings(pen, r, { from: w, width: brim, h: first, w, cx, cy });
  if (!layers) return 0;
  const pts = spiralFill(r, w, cx, cy);
  for (let k = 0; k < layers; k++) {
    const hh = k ? h : first; z += hh;
    const out = (layers - 1 - k) % 2 === 0;
    pen.layer();
    if (k === 1) pen.fan(fan);
    const list = out ? pts : [...pts].reverse();
    pen.go(list[0][0], list[0][1], z);
    for (let i = 1; i < list.length; i++) pen.to(list[i][0], list[i][1], z, (out ? list[i][2] : list[i - 1][2]) * hh, k ? v : Math.min(v, 40));
  }
  return z;
}

export function brimRings(pen, r, { from, width, h, w, cx = 128, cy = 128 }) {
  const n = Math.max(1, Math.round(width / w));
  let R = 0; for (let i = 0; i < 90; i++) R = Math.max(R, r(i * D2 / 90));
  const N = Math.ceil(D2 * R / 1.2);
  pen.note('brim');
  for (let k = n - 1; k >= 0; k--) for (let i = 0; i <= N; i++) {
    const a = i / N * D2, q = r(a), dq = (r(a + 1e-3) - r(a - 1e-3)) / 2e-3, o = (from + k * w) * Math.hypot(q, dq) / q;
    const x = cx + (q + o) * Math.cos(a), y = cy + (q + o) * Math.sin(a);
    if (!i) pen.go(x, y, h, { near: w * 1.6 }); else pen.to(x, y, h, w * h, 35);
  }
}

/** a wall in one line, climbing all the way: at(T) gives [x, y, dz] for T turns, z climbs h a turn between two level ends */
export function spiralWall(pen, { at, turns, N, z0, h, w, v, vAt, area, dz }) {
  const rise = (T) => (T <= 0 ? 0 : T < 1 ? 0.35 + 0.65 * T : T <= turns - 1 ? T : turns - 1 + (T - turns + 1) * 0.65);
  const total = Math.round(turns * N);
  for (let i = 0; i <= total; i++) {
    const T = i / N, p = at(T);
    const Z = (t) => z0 + h * rise(t) + (dz && t > 0 ? dz(t) : 0);
    const gap = T < 1 ? Z(T) - z0 : Z(T) - Z(T - 1);
    if (i % N === 0 && i < total) pen.layer();
    if (i === 0) pen.go(p[0], p[1], z0 + h * 0.35, { near: w * 2 });
    else pen.to(p[0], p[1], Z(T), area ? area(T, gap) : beadArea(w, Math.max(0.04, gap)), vAt ? vAt(T) : v);
  }
  return z0 + h * rise(turns);
}

/** a rectangle, solid or with sparse lines inside: used for posts and blocks */
export function rectLayer(pen, x0, y0, x1, y1, z, h, { w, v, walls = 2, fill = 0.18, angle = 0 }) {
  const A = beadArea(w, h), i0 = w / 2;
  for (let k = 0; k < walls; k++) {
    const o = i0 + k * w * 0.95, a = [x0 + o, y0 + o], b = [x1 - o, y1 - o];
    if (b[0] - a[0] < w || b[1] - a[1] < w) break;
    pen.go(a[0], a[1], z); pen.to(b[0], a[1], z, A, v); pen.to(b[0], b[1], z, A, v); pen.to(a[0], b[1], z, A, v); pen.to(a[0], a[1] + w * 0.3, z, A, v);
  }
  const o = i0 + (walls - 0.35) * w, X0 = x0 + o, X1 = x1 - o, Y0 = y0 + o, Y1 = y1 - o;
  if (X1 - X0 < w || Y1 - Y0 < w || fill <= 0) return;
  const across = angle % 2 === 1, span = across ? X1 - X0 : Y1 - Y0, n = Math.max(1, Math.round(span / (w / fill))), st = span / n;
  const aa = fill >= 0.99 ? st * h : A;
  for (let k = 0; k <= n; k++) {
    if (fill >= 0.99 && k === n) break;
    const c = (across ? X0 : Y0) + (fill >= 0.99 ? (k + 0.5) * st : k * st), f = k % 2;
    const p = across ? [[c, f ? Y1 : Y0], [c, f ? Y0 : Y1]] : [[f ? X1 : X0, c], [f ? X0 : X1, c]];
    if (fill >= 0.99 && k) pen.to(p[0][0], p[0][1], z, aa, v); else pen.go(p[0][0], p[0][1], z, { near: st * 1.2 });
    pen.to(p[1][0], p[1][1], z, aa, v);
  }
}
export { D2, beadArea, roundArea };
