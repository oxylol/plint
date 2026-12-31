// What the printer would do with the moves: when, how fast, what each strand lies on, and what the nozzle or the head
// would run into. It is geometry and timing, not physics: a strand is laid where the nozzle goes, it never sags.
import { FIL_AREA, P2S, beadWidth } from './machine.js';
import { TRAVEL, PRINT_MOVE, RETRACT, BLOB, DWELL } from './gcode.js';

// what a strand lies on
export const BED = 0, ON = 1, SIDE = 2, STEEP = 3, FREE = 4, BLOB_CLS = 5;
export const CLASS_NAMES = ['on the bed', 'on printed plastic', 'held from the side', 'steep overhang', 'free in the air', 'blob'];

// ------------------------------------------------------------------ time: a look-ahead planner like the firmware's
export function plan(m, machine = P2S) {
  const n = m.n;
  const V = new Float32Array(n), L = new Float32Array(n), T = new Float64Array(n), slow = new Uint8Array(n);
  const acc = new Float32Array(n), vj = new Float32Array(n + 1), vin = new Float32Array(n + 1);
  let px = m.start[0], py = m.start[1], pz = m.start[2];
  let ux = 0, uy = 0, uz = 0, ue = 0, moving = false;
  const { vmax, amax, jerk } = machine;
  const jl = (a, b, j) => { const d = Math.abs(a - b); return d > 1e-6 ? j / d : 1e9; };
  for (let i = 0; i < n; i++) {
    const k = m.kind[i];
    if (k === RETRACT || k === BLOB || k === DWELL) { moving = false; vj[i] = 0; continue; }
    const dx = m.x[i] - px, dy = m.y[i] - py, dz = m.z[i] - pz, d = Math.hypot(dx, dy, dz);
    px = m.x[i]; py = m.y[i]; pz = m.z[i];
    L[i] = d;
    if (d < 1e-7) { V[i] = m.f[i]; vj[i] = 0; continue; }
    const vx = dx / d, vy = dy / d, vz = dz / d, ve = m.e[i] / d;
    let v = m.f[i];
    if (Math.abs(vx) > 1e-9) v = Math.min(v, vmax.x / Math.abs(vx));
    if (Math.abs(vy) > 1e-9) v = Math.min(v, vmax.y / Math.abs(vy));
    if (Math.abs(vz) > 1e-9) v = Math.min(v, vmax.z / Math.abs(vz));
    if (Math.abs(ve) > 1e-9) v = Math.min(v, vmax.e / Math.abs(ve));
    if (v < m.f[i] * 0.8) slow[i] = 1;
    V[i] = v;
    let a = m.states[m.state[i]].accel;
    if (Math.abs(vx) > 1e-9) a = Math.min(a, amax.x / Math.abs(vx));
    if (Math.abs(vy) > 1e-9) a = Math.min(a, amax.y / Math.abs(vy));
    if (Math.abs(vz) > 1e-9) a = Math.min(a, amax.z / Math.abs(vz));
    if (Math.abs(ve) > 1e-9) a = Math.min(a, amax.e / Math.abs(ve));
    acc[i] = a;
    let j = 0;
    if (moving) j = Math.min(jl(vx, ux, jerk.x), jl(vy, uy, jerk.y), jl(vz, uz, jerk.z), jl(ve, ue, jerk.e), v, V[i - 1]);
    vj[i] = j;
    ux = vx; uy = vy; uz = vz; ue = ve; moving = true;
  }
  // the speed at each joint: never more than what can still be braked before the next one, nor reached from the last
  for (let i = n - 1; i >= 0; i--) vin[i] = L[i] > 1e-7 && acc[i] ? Math.min(vj[i], Math.sqrt(vin[i + 1] * vin[i + 1] + 2 * acc[i] * L[i])) : 0;
  let t = 0;
  const peak = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const k = m.kind[i];
    if (k === DWELL) t += m.f[i];
    else if (k === RETRACT || k === BLOB) t += Math.abs(m.e[i]) / Math.min(m.f[i], vmax.e);
    else if (L[i] > 1e-7) {
      const a = acc[i], v = V[i], d = L[i], v0 = vin[i];
      let v1 = Math.min(vin[i + 1], Math.sqrt(v0 * v0 + 2 * a * d));
      vin[i + 1] = v1;
      const reach = Math.sqrt((2 * a * d + v0 * v0 + v1 * v1) / 2);
      if (reach <= v) { t += (reach - v0) / a + (reach - v1) / a; peak[i] = reach; } else {
        const da = (v * v - v0 * v0) / (2 * a), db = (v * v - v1 * v1) / (2 * a);
        t += (v - v0) / a + (v - v1) / a + (d - da - db) / v; peak[i] = v;
      }
    }
    T[i] = t;
  }
  return { T, L, V, peak, slow, total: t };
}

// ------------------------------------------------------------------ printed plastic, column by column
// Every cell of the bed keeps the height ranges that hold plastic. The two newest stay apart, so that a strand can tell
// what it lies on from its own trail; older ones that touch are joined.
class Columns {
  constructor(x0, y0, x1, y1, cell) {
    this.c = cell; this.x0 = x0; this.y0 = y0;
    this.nx = Math.max(1, Math.ceil((x1 - x0) / cell)); this.ny = Math.max(1, Math.ceil((y1 - y0) / cell));
    this.head = new Int32Array(this.nx * this.ny).fill(-1);
    this.grow(1 << 16); this.n = 0; this.free = -1;
  }
  grow(n) {
    const f = (T, a) => { const b = new T(n); if (a) b.set(a); return b; };
    this.zb = f(Float32Array, this.zb); this.zt = f(Float32Array, this.zt); this.s0 = f(Float32Array, this.s0); this.s1 = f(Float32Array, this.s1); this.next = f(Int32Array, this.next); this.cap = n;
  }
  cell(x, y) { const i = Math.floor((x - this.x0) / this.c), j = Math.floor((y - this.y0) / this.c); return i < 0 || j < 0 || i >= this.nx || j >= this.ny ? -1 : j * this.nx + i; }
  add(c, zb, zt, s, own) {
    const { head, next } = this;
    const a = head[c];
    if (a >= 0 && s - this.s1[a] < own && zb <= this.zt[a] + 0.03 && zt >= this.zb[a] - 0.03) {
      if (zb < this.zb[a]) this.zb[a] = zb;
      if (zt > this.zt[a]) this.zt[a] = zt;
      this.s1[a] = s;
      return;
    }
    let k = this.free;
    if (k >= 0) this.free = next[k]; else { if (this.n === this.cap) this.grow(this.cap * 2); k = this.n++; }
    this.zb[k] = zb; this.zt[k] = zt; this.s0[k] = s; this.s1[k] = s; this.next[k] = a; head[c] = k;
    // the third newest may join an older one it touches
    const b = a >= 0 ? this.next[a] : -1;
    if (b < 0) return;
    for (let r = this.next[b]; r >= 0; r = this.next[r]) {
      if (this.zb[b] <= this.zt[r] + 0.05 && this.zt[b] >= this.zb[r] - 0.05) {
        this.zb[r] = Math.min(this.zb[r], this.zb[b]); this.zt[r] = Math.max(this.zt[r], this.zt[b]);
        this.s0[r] = Math.min(this.s0[r], this.s0[b]); this.s1[r] = Math.max(this.s1[r], this.s1[b]);
        this.next[a] = this.next[b]; this.next[b] = this.free; this.free = b;
        return;
      }
    }
  }
  // the highest plastic at or below z here (0 = the bed), leaving out what was laid less than `own` mm ago
  below(c, z, s, own) {
    let best = 0;
    if (c < 0) return best;
    for (let k = this.head[c]; k >= 0; k = this.next[k]) {
      if (s - this.s1[k] < own) continue;
      const t = this.zt[k];
      if (t <= z + 0.02) { if (t > best) best = t; } else if (this.zb[k] < z - 0.02) return z; // inside plastic
    }
    return best;
  }
  // is there older plastic between lo and hi here?
  beside(c, lo, hi, s, own) {
    if (c < 0) return false;
    for (let k = this.head[c]; k >= 0; k = this.next[k]) if (s - this.s1[k] >= own && this.zt[k] > lo && this.zb[k] < hi) return true;
    return false;
  }
  has(c, z) { if (c < 0) return false; for (let k = this.head[c]; k >= 0; k = this.next[k]) if (this.zb[k] - 0.02 <= z && this.zt[k] + 0.02 >= z) return true; return false; }
}

class Grow {
  constructor(T, n = 8192) { this.T = T; this.a = new T(n); this.n = 0; }
  push(v) { if (this.n === this.a.length) { const b = new this.T(this.n * 2); b.set(this.a); this.a = b; } this.a[this.n++] = v; }
  done() { return this.a.slice(0, this.n); }
}

// events of one kind that follow each other become one, with the worst place kept
class Events {
  constructor(max = 400) { this.list = []; this.max = max; this.total = 0; }
  add(kind, move, line, x, y, z, amount) {
    const last = this.list[this.list.length - 1];
    if (last && last.kind === kind && move - last.lastMove <= 3) {
      last.lastMove = move; last.lastLine = line; last.count++;
      if (amount > last.amount) Object.assign(last, { amount, x, y, z, line, move });
      return;
    }
    this.total++;
    if (this.list.length < this.max) this.list.push({ kind, move, lastMove: move, line, firstLine: line, lastLine: line, x, y, z, amount, count: 1 });
  }
}

/** The whole print. m: moves (gcode.js run), setup: machine.js setupFor */
export function simulate(m, { setup, machine = P2S, cell } = {}) {
  const p = plan(m, machine);
  const n = m.n;
  const H = machine.head;
  // the ground it covers, and how much there is of it
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, ztop = 0, zmin = 1e9, small = 1e9, path = 0, travel = 0, eOut = 0, printMoves = 0;
  {
    let px = m.start[0], py = m.start[1], pz = m.start[2];
    for (let i = 0; i < n; i++) {
      const k = m.kind[i], x = m.x[i], y = m.y[i], z = m.z[i];
      if (k === PRINT_MOVE || k === BLOB) {
        x0 = Math.min(x0, x, px); x1 = Math.max(x1, x, px); y0 = Math.min(y0, y, py); y1 = Math.max(y1, y, py);
        ztop = Math.max(ztop, z, k === PRINT_MOVE ? pz : z); zmin = Math.min(zmin, z);
        eOut += m.e[i]; printMoves++; if (k === BLOB && m.e[i] > 1e-4) small = Math.min(small, Math.cbrt(6 * m.e[i] * FIL_AREA / Math.PI));
        if (k === PRINT_MOVE) path += p.L[i];
      } else if (k === TRAVEL) travel += p.L[i];
      px = x; py = y; pz = z;
    }
  }
  const empty = !printMoves;
  if (empty) { x0 = y0 = 0; x1 = y1 = 1; zmin = 0; }
  const c = cell || Math.min(Math.max(0.08, small / 5), path < 60_000 ? 0.15 : path < 400_000 ? 0.2 : path < 1_500_000 ? 0.3 : 0.45);
  const grid = new Columns(x0 - 4, y0 - 4, x1 + 4, y1 + 4, c);

  // the highest plastic, on two coarser maps: 0.5 mm for the nozzle, 4 mm for the head
  const NC = 0.5, NN = Math.ceil(machine.bed[0] / NC), NM = Math.ceil(machine.bed[1] / NC), top = new Float32Array(NN * NM), topS = new Float32Array(NN * NM).fill(-1e9);
  const HC = 4, HN = Math.ceil(machine.bed[0] / HC), HM = Math.ceil(machine.bed[1] / HC), htop = new Float32Array(HN * HM);
  let highest = 0, s = 0;   // s: millimetres of strand laid so far
  const raise = (x, y, z) => {
    const i = (x / NC) | 0, j = (y / NC) | 0;
    if (x < 0 || y < 0 || i >= NN || j >= NM) return;
    const k = j * NN + i; if (z > top[k]) { top[k] = z; topS[k] = s; const h = ((y / HC) | 0) * HN + ((x / HC) | 0); if (z > htop[h]) htop[h] = z; if (z > highest) highest = z; }
  };
  const slope = Math.tan(H.cone * Math.PI / 180);
  const coneR = H.nozzle / slope;              // where the cone reaches the bottom of the head
  const ring = [];                             // cells around the nozzle, with the height that is free above the tip there
  for (let j = -12; j <= 12; j++) for (let i = -12; i <= 12; i++) { const r = Math.hypot(i, j) * NC; if (r <= coneR + H.tip) ring.push([i, j, 0.2 + (r ? Math.max(0, r + 0.3 - H.tip) * slope : 0), r <= H.tip]); } // + 0.3: the height may sit anywhere in its cell
  const hits = new Events();
  // is anything in the way with the nozzle at x, y, z? the worst place, or null
  const inTheWay = (x, y, z) => {
    if (highest <= z + 0.2) return null;
    let kind = null, over = 0;
    const ci = (x / NC) | 0, cj = (y / NC) | 0;
    for (let q = 0; q < ring.length; q++) {
      const i = ci + ring[q][0], j = cj + ring[q][1];
      if (i < 0 || j < 0 || i >= NN || j >= NM) continue;
      const d = top[j * NN + i] - z - ring[q][2];   // its own fresh strand, trailing behind it, is no obstacle
      if (d > 0.05 && d > over && s - topS[j * NN + i] > 2) { over = d; kind = ring[q][3] ? 'tip' : 'cone'; }
    }
    if (highest > z + H.nozzle) {
      const R = H.radius, hi = Math.ceil(R / HC), a = (x / HC) | 0, b = (y / HC) | 0;
      for (let j = Math.max(0, b - hi); j <= Math.min(HM - 1, b + hi); j++) for (let i = Math.max(0, a - hi); i <= Math.min(HN - 1, a + hi); i++) {
        const t = htop[j * HN + i] - z;
        if (t <= H.nozzle) continue;
        const r = Math.hypot((i + 0.5) * HC - x, (j + 0.5) * HC - y);
        if (r > coneR + HC && r <= R && t - H.nozzle > 0.1 && t - H.nozzle > over && kind !== 'tip') { over = t - H.nozzle; kind = 'head'; }
      }
      if (highest > z + H.rod) for (let j = Math.max(0, b - 9); j <= Math.min(HM - 1, b + 9); j++) for (let i = 0; i < HN; i++) if (htop[j * HN + i] > z + H.rod && kind === null) { kind = 'rod'; over = htop[j * HN + i] - z - H.rod; }
    }
    return kind && { kind, over };
  };

  // beads for the view: pieces of moves with one size and one footing
  const B = { a: new Grow(Float32Array), move: new Grow(Uint32Array), cls: new Grow(Uint8Array) };
  const clsLen = new Float64Array(6);
  const runs = [];           // free strands
  const outside = new Events(50), hot = new Events(200), slowZ = new Events(50), thin = new Events(100), wide = new Events(100);
  const twice = new Events(100); let dbl = 0, dblLen = 0, fat = 0, tight = 0, lean = 0;
  const cold = new Events(20), below = new Events(20);
  let run = null, footing = -1;     // the free strand being laid; what the last sample of this path lay on (-1: path starts)
  let bedCells = 0, travelsOpen = 0, travelsOpenLen = 0, retracted = 0, retracts = 0, maxFlow = 0, maxSlope = 0, blobs = 0, maxFree = 0;
  const bedSeen = new Uint8Array(grid.nx * grid.ny);
  const endRun = (held) => { if (!run) return; run.endHeld = held; if (run.len >= 0.8) runs.push(run); if (run.len > maxFree) maxFree = run.len; run = null; };
  const gaps = [];
  const areaE = FIL_AREA / (setup?.flow || 1); // the flow correction only makes up for the filament: not a thicker strand
  let px = m.start[0], py = m.start[1], pz = m.start[2], lastH = 0.2;
  const bx = machine.bed[0], by = machine.bed[1];
  for (let i = 0; i < n; i++) {
    const k = m.kind[i], x = m.x[i], y = m.y[i], z = m.z[i], line = m.line[i], L = p.L[i];
    if (x < -0.01 || y < -0.01 || x > bx + 0.01 || y > by + 0.01 || z > machine.height + 0.01) outside.add('outside', i, line, x, y, z, Math.max(-x, -y, x - bx, y - by, z - machine.height));
    if (z < -0.001) below.add('below', i, line, x, y, z, -z);
    if (k === DWELL) continue;
    if (k === RETRACT) { retracted -= m.e[i]; if (m.e[i] < 0) { retracts++; } if (retracted < 1e-6) retracted = 0; continue; }
    if (k === TRAVEL) {
      endRun(false); footing = -1;
      if (highest > Math.min(z, pz)) for (let q = 0, N = Math.max(1, Math.ceil(L / 0.8)); q <= N; q++) { const t = q / N, qx = px + (x - px) * t, qy = py + (y - py) * t, qz = pz + (z - pz) * t; const h = inTheWay(qx, qy, qz); if (h && !(q === 0 && h.over < 0.4)) hits.add(h.kind, i, line, qx, qy, qz, h.over); }
      if (retracted < 0.2 && L > 1.5 && highest > 0) { travelsOpen++; travelsOpenLen += L; }
      px = x; py = y; pz = z;
      continue;
    }
    const st = m.states[m.state[i]];
    if (st.temp < 170) cold.add('cold', i, line, x, y, z, 170 - st.temp);
    if (k === BLOB) {
      // plastic pushed out on the spot: as wide as it must be to fill the gap below the nozzle, or a ball
      const vol = m.e[i] * areaE;
      const ball = Math.cbrt(6 * vol / Math.PI);
      let gap = 1e9, feel = 0;
      for (let q = 0; q < 9; q++) { const o = q ? ball * 0.38 : 0, g = z - grid.below(grid.cell(x + o * Math.cos(q * Math.PI / 4), y + o * Math.sin(q * Math.PI / 4)), z, s, 0.5); if (g <= ball * 1.1) { feel++; if (g > 0.05 && g < gap) gap = g; } }
      const held = feel >= 2 && gap < 1e9;
      const h = held ? Math.min(gap, ball) : ball, w = held ? Math.sqrt(4 * vol / (Math.PI * h)) : ball;
      if (!held && footing === -1) runs.push({ kind: 'blob', len: ball, line, move: i, x, y, z, ex: x, ey: y, ez: z, startHeld: false, endHeld: false, speed: 0, fan: st.fan });
      s += 1;
      for (let yy = -w / 2, q7 = c * 0.7; yy <= w / 2; yy += q7) for (let xx = -w / 2; xx <= w / 2; xx += q7) if (xx * xx + yy * yy <= w * w / 4) { const q = grid.cell(x + xx, y + yy); if (q >= 0) { grid.add(q, z - h, z, s, 0.5); if (z - h < 0.02 && !bedSeen[q]) { bedSeen[q] = 1; bedCells++; } } raise(x + xx, y + yy, z); }
      blobs++; footing = held ? ON : footing === -1 ? FREE : footing;
      if (held) endRun(true);
      B.a.push(x); B.a.push(y); B.a.push(z - h / 2); B.a.push(x); B.a.push(y); B.a.push(z - h / 2); B.a.push(w); B.a.push(h); B.move.push(i); B.cls.push(BLOB_CLS);
      clsLen[BLOB_CLS] += ball;
      continue;
    }
    // ---- a strand
    if (L < 1e-6) continue;
    const dx = (x - px) / L, dy = (y - py) / L, dz = (z - pz) / L, flat = Math.hypot(dx, dy);
    const A = m.e[i] * areaE / L, d = Math.sqrt(4 * A / Math.PI);
    const flowNow = m.e[i] * FIL_AREA / L * p.peak[i];
    if (flowNow > maxFlow) maxFlow = flowNow;
    if (setup && flowNow > setup.vmax * 1.03) hot.add('flow', i, line, x, y, z, flowNow);
    if (p.slow[i]) slowZ.add('slow', i, line, x, y, z, m.f[i] / Math.max(0.01, p.V[i]));
    if (flat > 0.3 && Math.abs(dz / flat) > maxSlope) maxSlope = Math.abs(dz / flat);
    const nxp = flat > 1e-6 ? -dy / flat : 0, nyp = flat > 1e-6 ? dx / flat : 1;
    const steepUp = flat < 0.35;                  // a standing strand
    const N = Math.max(1, Math.ceil(L / (c * 0.98))), step = L / N;
    const hmax = d * 1.1 + 0.02, own = Math.max(1.2, d * 3);
    const check = highest > Math.min(z, pz) + 0.2, every = Math.max(1, Math.round(0.6 / step));
    // the piece of this move being gathered
    let q0 = 0, qc = -1, qh = 0, qw = 0, qhN = 0;
    const flush = (t1) => {
      if (qc < 0 || t1 <= q0) return;
      const hh = qh / qhN, ww = qw / qhN, a = q0 / N, b = t1 / N;
      B.a.push(px + (x - px) * a); B.a.push(py + (y - py) * a); B.a.push(pz + (z - pz) * a - hh / 2);
      B.a.push(px + (x - px) * b); B.a.push(py + (y - py) * b); B.a.push(pz + (z - pz) * b - hh / 2);
      B.a.push(ww); B.a.push(hh); B.move.push(i); B.cls.push(qc);
    };
    for (let q = 0; q < N; q++) {
      const t = (q + 0.5) / N, X = px + (x - px) * t, Y = py + (y - py) * t, Z = pz + (z - pz) * t;
      s += step;
      if (check && q % every === 0) { const h = inTheWay(X, Y, Z); if (h) hits.add(h.kind, i, line, X, Y, Z, h.over); }
      // what is under it, at five places across its width
      let held = 0, onBed = 0, level = 0; gaps.length = 0;
      const wGuess = beadWidth(A, Math.min(lastH, d)), half = Math.max(d, Math.min(wGuess, d * 1.6)) / 2;
      for (let o = -2; o <= 2; o++) {
        const off = o * 0.4 * half, cc = grid.cell(X + nxp * off, Y + nyp * off);
        const u = grid.below(cc, Z, s, own), gap = Z - u;
        if (gap < 0.03) { held++; level++; continue; } // level with older plastic: a crossing
        if (gap <= hmax) { held++; if (u <= 0) onBed++; gaps.push(gap); }
      }
      let cls;
      if (steepUp) cls = held ? (onBed ? BED : ON) : FREE;
      else if (held >= 3) cls = onBed >= 3 ? BED : ON;
      else {
        const lo = Z - d * 0.55, hi = Z - 0.02;
        let side = false;
        for (let o = 0.4; o < 2 && !side; o += 0.7) { const q = d / 2 + c * o; side = grid.beside(grid.cell(X + nxp * q, Y + nyp * q), lo, hi, s, own) || grid.beside(grid.cell(X - nxp * q, Y - nyp * q), lo, hi, s, own); }
        cls = side ? SIDE : held ? STEEP : FREE;
      }
      let hh, ww;
      if (cls <= ON) { gaps.sort((a, b) => a - b); hh = gaps.length ? Math.max(0.03, gaps[gaps.length >> 1]) : lastH; ww = beadWidth(A, hh); lastH = hh; } else { hh = d; ww = d; }
      if (steepUp) { hh = d; ww = d; }
      // free strands: from where they leave something to where they reach something again
      if (cls === FREE) {
        if (!run) run = { kind: 'strand', len: 0, line, move: i, x: X, y: Y, z: Z, startHeld: footing >= 0 && footing !== FREE, up: 0, flat: 0, speed: 0, fan: 100, temp: st.temp, top: Z };
        run.len += step; run.up += Math.abs(dz) * step; run.flat += flat * step; run.ex = X; run.ey = Y; run.ez = Z; run.lastLine = line; run.lastMove = i;
        if (p.peak[i] > run.speed) run.speed = p.peak[i];
        if (st.fan < run.fan) run.fan = st.fan;
        if (Z > run.top) run.top = Z;
      } else endRun(true);
      footing = cls;
      clsLen[cls] += step;
      if (level >= 4 && !steepUp) { dbl += step; if (dbl > 2.5) { dblLen += dbl === step ? 0 : step; twice.add('twice', i, line, X, Y, Z, dbl); } } else dbl = 0;
      if (cls <= ON && !steepUp) {
        if (hh < 0.05 && Z > 0) { tight += step; if (tight > 1.5) thin.add('squeezed', i, line, X, Y, Z, hh); } else tight = 0;
        if (ww < (setup?.nozzle ?? 0.4) * 0.5) { lean += step; if (lean > 2) thin.add('narrow', i, line, X, Y, Z, ww); } else lean = 0;
        if (ww > (setup?.nozzle ?? 0.4) * 3.2) { fat += step; if (fat > 2) wide.add('wide', i, line, X, Y, Z, ww); } else fat = 0;
      }
      if (cls <= ON) ww = Math.min(ww, d * 2.4);  // with no room below it heaps up, it does not run out flat for ever
      // lay it down
      const rise = Math.abs(dz) * step / 2, zb = Z - hh - rise, zt = Z + rise;
      const w2 = ww / 2;
      if (steepUp) {
        for (let yy = -w2; yy <= w2; yy += c) for (let xx = -w2; xx <= w2; xx += c) { const cc = grid.cell(X + xx, Y + yy); if (cc >= 0) { grid.add(cc, zb, zt, s, own); if (zb < 0.02 && !bedSeen[cc]) { bedSeen[cc] = 1; bedCells++; } } raise(X + xx, Y + yy, zt); }
      } else {
        const lanes = Math.max(1, Math.ceil(ww / c));
        for (let o = 0; o < lanes; o++) {
          const off = -w2 + ww * (o + 0.5) / lanes, cc = grid.cell(X + nxp * off, Y + nyp * off);
          if (cc >= 0) { grid.add(cc, zb, zt, s, own); if (zb < 0.02 && !bedSeen[cc]) { bedSeen[cc] = 1; bedCells++; } }
          raise(X + nxp * off, Y + nyp * off, zt);
        }
      }
      // one piece as long as footing and height stay alike
      if (cls !== qc || Math.abs(hh - qh / Math.max(1, qhN)) > 0.05) { flush(q); q0 = q; qc = cls; qh = 0; qw = 0; qhN = 0; }
      qh += hh; qw += ww; qhN++;
    }
    flush(N);
    px = x; py = y; pz = z;
  }
  endRun(false);

  // layers: how long each took, from the marks in the program
  const volume = eOut * FIL_AREA;
  return {
    plan: p, grid, runs,
    beads: { a: B.a.done(), move: B.move.done(), cls: B.cls.done(), n: B.cls.n },
    hits: hits.list, hitsTotal: hits.total,
    outside: outside.list, below: below.list, hot: hot.list, slowZ: slowZ.list, thin: thin.list, wide: wide.list, cold: cold.list, twice: twice.list,
    stats: {
      empty, moves: n, path, travel, time: p.total, filament: eOut, volume, grams: volume / 1000 * (setup?.density ?? 1.24),
      box: empty ? null : { x0, x1, y0, y1, z0: 0, z1: ztop }, firstZ: zmin, maxFlow, maxSlope: Math.atan(maxSlope) * 180 / Math.PI, retracts, travelsOpen, travelsOpenLen, blobs, maxFree,
      bedArea: bedCells * c * c, twice: dblLen, cls: [...clsLen], cell: c,
    },
  };
}
