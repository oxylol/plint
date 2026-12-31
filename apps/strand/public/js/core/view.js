// The simulated print as arrays the 3D view can draw, and what Claude may ask about it.
import { TRAVEL, PRINT_MOVE, BLOB } from './gcode.js';
import { CLASS_NAMES, FREE, SIDE, STEEP } from './sim.js';
import { FIL_AREA } from './machine.js';
import { clock } from './report.js';

/** without the analysis: every printed move as one bead, for while a slider is dragged */
export function quickBeads(m, plan, setup) {
  const a = [], move = [], cls = []; let px = m.start[0], py = m.start[1], pz = m.start[2];
  for (let i = 0; i < m.n; i++) {
    const x = m.x[i], y = m.y[i], z = m.z[i], k = m.kind[i];
    if (k === PRINT_MOVE && plan.L[i] > 1e-5) { const A = m.e[i] * FIL_AREA / setup.flow / plan.L[i], h = Math.min(Math.sqrt(A) * 0.9, 0.3), w = A / h; a.push(px, py, pz - h / 2, x, y, z - h / 2, w, h); move.push(i); cls.push(1); }
    else if (k === BLOB && m.e[i] > 0) { const d = Math.cbrt(6 * m.e[i] * FIL_AREA / Math.PI); a.push(x, y, z - d * 0.4, x, y, z - d * 0.4, d * 1.05, d * 0.8); move.push(i); cls.push(5); }
    if (k <= PRINT_MOVE) { px = x; py = y; pz = z; }
  }
  return { a: new Float32Array(a), move: new Uint32Array(move), cls: new Uint8Array(cls), n: move.length };
}

/** beads and travels with their times and figures, as plain typed arrays */
export function viewData(m, plan, beads, prog) {
  const n = beads.n, t = new Float32Array(n * 2), speed = new Float32Array(n), flow = new Float32Array(n), fan = new Float32Array(n), temp = new Float32Array(n), line = new Uint32Array(n);
  const at = new Float64Array(3); let done = -1, L0 = 0;
  for (let i = 0; i < n; i++) {
    const q = beads.move[i], A = beads.a, o = i * 8, T1 = plan.T[q], T0 = q ? plan.T[q - 1] : 0, L = plan.L[q];
    if (q !== done) { done = q; L0 = 0; at[0] = 0; }
    const len = Math.hypot(A[o + 3] - A[o], A[o + 4] - A[o + 1], A[o + 5] - A[o + 2]);
    if (L > 1e-6 && beads.cls[i] !== 5) { t[i * 2] = T0 + (T1 - T0) * Math.min(1, L0 / L); L0 += len; t[i * 2 + 1] = T0 + (T1 - T0) * Math.min(1, L0 / L); } else { t[i * 2] = T0; t[i * 2 + 1] = T1; }
    speed[i] = L > 1e-6 && T1 > T0 ? L / (T1 - T0) : 0;
    flow[i] = T1 > T0 ? m.e[q] * FIL_AREA / (T1 - T0) : 0;
    const st = m.states[m.state[q]]; fan[i] = st.fan; temp[i] = st.temp; line[i] = m.line[q];
  }
  // travels, as line pairs
  let k = 0; for (let i = 0; i < m.n; i++) if (m.kind[i] === TRAVEL) k++;
  const go = new Float32Array(k * 6), goT = new Float32Array(k * 2); let j = 0, px = m.start[0], py = m.start[1], pz = m.start[2];
  for (let i = 0; i < m.n; i++) { if (m.kind[i] === TRAVEL) { go.set([px, py, pz, m.x[i], m.y[i], m.z[i]], j * 6); goT[j * 2] = i ? plan.T[i - 1] : 0; goT[j * 2 + 1] = plan.T[i]; j++; } px = m.x[i]; py = m.y[i]; pz = m.z[i]; }
  // where the nozzle is at any moment
  const N = m.n + 1, pos = new Float32Array(N * 3), posT = new Float32Array(N), posLine = new Uint32Array(N); pos.set(m.start, 0);
  for (let i = 0; i < m.n; i++) { pos[i * 3 + 3] = m.x[i]; pos[i * 3 + 4] = m.y[i]; pos[i * 3 + 5] = m.z[i]; posT[i + 1] = plan.T[i]; posLine[i + 1] = m.line[i]; }
  const layers = prog.layers.map((l) => ({ line: l.line, z: l.z, t: l.move ? plan.T[l.move - 1] : 0 }));
  return { n, a: even(beads.a.slice(0, n * 8), beads.cls, n), cls: beads.cls.slice(0, n), t, speed, flow, fan, temp, line, go, goT, pos, posT, posLine, layers, total: plan.total };
}
/** a corner a fifth of a millimetre long that the footing says is rounder than the strand before and after it is drawn
 *  like them: it would be a wart in the picture (the check keeps what it found there) */
function even(a, cls, n) {
  const H = Float32Array.from({ length: n }, (_, i) => a[i * 8 + 7]), W = Float32Array.from({ length: n }, (_, i) => a[i * 8 + 6]), w = [];
  const touch = (i, j) => { const o = i * 8 + 3, q = j * 8; return Math.abs(a[o] - a[q]) < 0.02 && Math.abs(a[o + 1] - a[q + 1]) < 0.02 && Math.abs(a[o + 2] + H[i] / 2 - a[q + 2] - H[j] / 2) < 0.03; };
  const top = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 8; if (cls[i] === 5 || Math.hypot(a[o + 3] - a[o], a[o + 4] - a[o + 1]) > 0.75) continue; w.length = 0; w.push(i);
    for (let k = i - 1; k >= Math.max(0, i - 3) && cls[k] !== 5 && touch(k, k + 1); k--) w.push(k); for (let k = i + 1; k <= Math.min(n - 1, i + 3) && cls[k] !== 5 && touch(k - 1, k); k++) w.push(k);
    if (w.length < 3) continue; w.sort((x, y) => H[x] - H[y]); const m = w[w.length >> 1]; if (Math.abs(H[m] - H[i]) > 0.03) { top[i] = H[m]; }
    if (top[i]) { a[o + 6] = W[m]; a[o + 7] = H[m]; }
  }
  for (let i = 0; i < n; i++) if (top[i]) { const d = (H[i] - top[i]) / 2; a[i * 8 + 2] += d; a[i * 8 + 5] += d; }
  return a;
}
export const buffersOf = (v) => Object.values(v).filter((x) => ArrayBuffer.isView(x)).map((x) => x.buffer);

// ------------------------------------------------------------------ what Claude asks
const r2 = (v) => Math.round(v * 100) / 100, r1 = (v) => Math.round(v * 10) / 10;
export function inspect(prog, r, { setup }, q) {
  const m = prog.moves, p = r.plan;
  if (q.what === 'air') {
    const a = r.runs; if (!a.length) return 'No strand is free in the air.';
    const sorted = [...a].sort((x, y) => y.len - x.len).slice(0, q.limit || 40);
    return `${a.length} pieces lie free in the air. The ${sorted.length} longest:\nline | from | to | mm | rises° | held at start | held at end | mm/s | fan %\n${sorted.map((s) => (s.kind === 'blob' ? `${s.line} | blob at ${r1(s.x)},${r1(s.y)},${r2(s.z)} | | ${r1(s.len)} | | no | no | | ${Math.round(s.fan)}` : `${s.line} | ${r1(s.x)},${r1(s.y)},${r2(s.z)} | ${r1(s.ex)},${r1(s.ey)},${r2(s.ez)} | ${r1(s.len)} | ${Math.round(Math.atan2(s.ez - s.z, Math.hypot(s.ex - s.x, s.ey - s.y)) * 180 / Math.PI)} | ${s.startHeld ? 'yes' : 'NO'} | ${s.endHeld ? 'yes' : 'no'} | ${r1(s.speed)} | ${Math.round(s.fan)}`)).join('\n')}`;
  }
  if (q.what === 'hits') {
    if (!r.hits.length) return 'Neither the nozzle nor the head touches printed plastic.';
    const a = [...r.hits].sort((x, y) => y.amount - x.amount).slice(0, q.limit || 40);
    return `${r.hitsTotal} places. tip = the flat of the nozzle, cone = its side, head = the head 4.2 mm above the tip (72 mm around it), rod = the rods 32.5 mm above.\nline | part | nozzle at | mm too low | travel or print\n${a.map((h) => `${h.line} | ${h.kind} | ${r1(h.x)},${r1(h.y)},${r2(h.z)} | ${r2(h.amount)} | ${m.kind[h.move] === TRAVEL ? 'travel' : 'print'}`).join('\n')}`;
  }
  if (q.what === 'layers') {
    const L = prog.layers; if (!L.length) return 'The program has no ;LAYER marks.';
    const rows = L.map((l, i) => { const a = l.move, b = L[i + 1]?.move ?? m.n; let len = 0, vol = 0, zl = 1e9, zh = -1e9; for (let k = a; k < b; k++) if (m.kind[k] === PRINT_MOVE) { len += p.L[k]; vol += m.e[k] * FIL_AREA; zl = Math.min(zl, m.z[k]); zh = Math.max(zh, m.z[k]); } return `${i + 1} | ${l.line} | ${zl < 1e8 ? (zh - zl < 0.005 ? r2(zh) : `${r2(zl)}..${r2(zh)}`) : '-'} | ${Math.round(len)} | ${r1((b ? p.T[b - 1] : 0) - (a ? p.T[a - 1] : 0))} | ${len ? r2(vol / len) : 0}`; });
    const max = q.limit || 60, step = Math.ceil(rows.length / max);
    return `${L.length} layers${step > 1 ? `, every ${step}th` : ''}:\nlayer | line | Z | strand mm | seconds | mm² across\n${rows.filter((_, i) => i % step === 0).join('\n')}`;
  }
  if (q.what === 'moves') {
    const a = q.from || 1, b = q.to || a + 40, out = []; let k = 0, bead = 0, left = 0;
    for (let i = 0; i < m.n; i++) {
      const l = m.line[i]; if (l < a || l > b) continue; if (out.length >= 150) { left++; continue; }
      while (k < r.beads.n && r.beads.move[k] < i) k++; bead = k;
      const c = new Set(); let w = 0, h = 0, n = 0; while (bead < r.beads.n && r.beads.move[bead] === i) { c.add(CLASS_NAMES[r.beads.cls[bead]]); w += r.beads.a[bead * 8 + 6]; h += r.beads.a[bead * 8 + 7]; n++; bead++; }
      const kind = ['travel', 'print', 'filament back or forward', 'blob', 'wait'][m.kind[i]];
      out.push(`${l} | ${kind} | ${r2(m.x[i])},${r2(m.y[i])},${r2(m.z[i])} | ${r2(p.L[i])} | ${n ? `${r2(w / n)} × ${r2(h / n)}` : ''} | ${[...c].join(' + ')} | ${m.kind[i] <= 1 ? `${r1(m.f[i])}${p.peak[i] < m.f[i] * 0.95 ? ` (gets to ${r1(p.peak[i])})` : ''}` : ''} | ${clock(p.T[i])}`);
    }
    if (!out.length) return `No moves on lines ${a} to ${b}.`;
    return `line | what | to X,Y,Z | mm | strand w × h | lies | mm/s | at\n${out.join('\n')}${left ? `\n… and ${left} more moves; ask for fewer lines.` : ''}`;
  }
  return null;
}
export { FREE, SIDE, STEEP };
