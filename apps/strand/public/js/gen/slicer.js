// The small slicer: outlines into walls, infill, solid floors and roofs, and overhangs grown sideways out of the wall.
// Polygon work by Clipper (Angus Johnson, Boost licence).
let CL = null;
export async function ready(lib) {
  if (CL) return;
  if (lib) CL = lib;
  else if (typeof process !== 'undefined' && process.versions?.node) CL = (await import('clipper-lib')).default;
  else { await import('/vendor/clipper-lib/clipper.js'); CL = globalThis.ClipperLib; }
}
const SC = 1000;
export const toC = (loop) => { const o = []; for (let i = 0; i < loop.length; i += 2) o.push({ X: Math.round(loop[i] * SC), Y: Math.round(loop[i + 1] * SC) }); return o; };
export const fromC = (p) => p.map((q) => [q.X / SC, q.Y / SC]);
const run = (op, a, b, fill = 1) => {
  const c = new CL.Clipper(); if (a.length) c.AddPaths(a, 0, true); if (b?.length) c.AddPaths(b, 1, true);
  const o = new CL.Paths(); c.Execute(op, o, fill, fill); return o;
};
export const union = (a, b = []) => run(1, a, b);
export const inter = (a, b) => (a.length && b.length ? run(0, a, b) : []);
export const minus = (a, b) => (a.length ? (b.length ? run(2, a, b) : a) : []);
export const grow = (a, d, round = false) => {
  if (!a.length) return [];
  const c = new CL.ClipperOffset(2.5, 0.02 * SC); c.AddPaths(a, round ? 1 : 2, 4);
  const o = new CL.Paths(); c.Execute(o, d * SC); return o;
};
export const areaOf = (a) => a.reduce((s, p) => s + CL.Clipper.Area(p), 0) / SC / SC;
export const clean = (a, tol = 0.012) => CL.Clipper.CleanPolygons(a, tol * SC).filter((p) => p.length > 2);
// without the slivers narrower than 2 d
export const open = (a, d) => grow(grow(a, -d), d * 1.02);
/** the parts of closed outlines that lie inside a region, as open lines */
export function inside(lines, region) {
  if (!lines.length || !region.length) return [];
  const c = new CL.Clipper(); for (const l of lines) c.AddPath([...l, l[0]], 0, false); c.AddPaths(region, 1, true);
  const t = new CL.PolyTree(); c.Execute(0, t, 1, 1);
  const o = CL.Clipper.OpenPathsFromPolyTree(t);
  // an outline cut open at its own first point is joined again
  for (let i = 0; i < o.length; i++) for (let j = 0; j < o.length; j++) if (i !== j && o[i] && o[j]) { const e = o[i][o[i].length - 1], s = o[j][0]; if (e.X === s.X && e.Y === s.Y) { o[i] = o[i].concat(o[j].slice(1)); o[j] = null; } }
  return o.filter(Boolean);
}
export const loopsToRegion = (loops) => (loops.length ? clean(run(1, loops.map(toC), [], 1), 0.004) : []);

/** straight lines across a region: chains of [x, y] that can be printed in one go */
export function hatch(region, deg, step, { shift = 0, link = 2.2 } = {}) {
  if (!region.length) return [];
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), E = []; let lo = 1e9, hi = -1e9;
  for (const p of region) for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
    const x0 = (p[j].X * c + p[j].Y * s) / SC, y0 = (-p[j].X * s + p[j].Y * c) / SC, x1 = (p[i].X * c + p[i].Y * s) / SC, y1 = (-p[i].X * s + p[i].Y * c) / SC;
    lo = Math.min(lo, y0); hi = Math.max(hi, y0);
    if (y0 !== y1) E.push(y0 < y1 ? [y0, y1, x0, (x1 - x0) / (y1 - y0)] : [y1, y0, x1, (x0 - x1) / (y0 - y1)]);
  }
  const k0 = Math.ceil((lo - shift) / step), k1 = Math.floor((hi - shift) / step), rows = Array.from({ length: Math.max(0, k1 - k0 + 1) }, () => []);
  for (const e of E) for (let k = Math.max(k0, Math.ceil((e[0] - shift) / step)); k <= k1; k++) { const y = k * step + shift; if (y >= e[1]) break; if (y < e[0]) continue; rows[k - k0].push(e[2] + (y - e[0]) * e[3]); }
  const back = (x, y) => [x * c - y * s, x * s + y * c], chains = [], live = [];
  rows.forEach((xs, i) => {
    xs.sort((p, q) => p - q); const y = (k0 + i) * step + shift, used = new Set();
    for (let j = 0; j + 1 < xs.length; j += 2) {
      const l = xs[j], r = xs[j + 1]; if (r - l < step * 0.35) continue;
      let best = null, bd = step * link;
      for (const ch of live) { if (ch.row !== i - 1 || used.has(ch)) continue; const d = Math.hypot((ch.right ? r : l) - ch.x, step); if (d < bd) { bd = d; best = ch; } }
      if (best) { used.add(best); const [f, t] = best.right ? [r, l] : [l, r]; best.pts.push(back(f, y), back(t, y)); best.right = !best.right; best.x = t; best.row = i; } else { const ch = { row: i, right: true, x: r, pts: [back(l, y), back(r, y)] }; used.add(ch); live.push(ch); chains.push(ch.pts); }
    }
  });
  return chains;
}

/** grow a floor out of the wall it hangs on: strand beside strand, each one round the last.
 *  held: what is printed at this height already, all: what there should be. → open or closed lines, in printing order */
export function waves(held, all, step, { max = 600 } = {}) {
  const lines = [], room = grow(all, -step * 0.45); let S = inter(held, all), last = areaOf(S), left = 0;
  for (let k = 0; k < max; k++) {
    const mid = grow(S, step * 0.5, true), next = inter(grow(S, step, true), all), a = areaOf(next);
    if (a - last < step * step * 0.6) break;
    // along the edge of the region the outline of `mid` lies outside it and falls away: what is left is the front
    const front = inside(clean(mid, 0.008), room);
    for (const l of front) { let L = 0; for (let i = 1; i < l.length; i++) L += Math.hypot(l[i].X - l[i - 1].X, l[i].Y - l[i - 1].Y) / SC; if (L > step * 1.5) lines.push({ k, pts: fromC(l) }); }
    S = clean(next, 0.01); last = a;
  }
  left = areaOf(open(minus(all, S), step * 0.6));
  return { lines, left };
}

export const lengthOf = (pts, closed) => { let L = 0; for (let i = closed ? 0 : 1; i < pts.length; i++) { const a = pts[i ? i - 1 : pts.length - 1], b = pts[i]; L += Math.hypot(b[0] - a[0], b[1] - a[1]); } return L; };
/** a closed line cut into n even points, starting at s0 along it */
export function resample(pts, n, s0 = 0) {
  const cum = [0]; for (let i = 0; i < pts.length; i++) { const a = pts[i], b = pts[(i + 1) % pts.length]; cum.push(cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1])); }
  const L = cum[pts.length], out = []; let j = 0, prev = -1;
  for (let i = 0; i < n; i++) { const s = ((s0 + i * L / n) % L + L) % L; if (s < prev) j = 0; prev = s; while (cum[j + 1] < s) j++; const f = (s - cum[j]) / Math.max(1e-9, cum[j + 1] - cum[j]), a = pts[j % pts.length], b = pts[(j + 1) % pts.length]; out.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]); }
  return out;
}
/** the point of a closed line nearest to p: [distance, along it, x, y] */
export function nearest(pts, p) {
  let best = [1e9, 0, 0, 0], s = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length], dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy, l = Math.sqrt(l2);
    const t = l2 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2)) : 0, x = a[0] + dx * t, y = a[1] + dy * t, d = Math.hypot(x - p[0], y - p[1]);
    if (d < best[0]) best = [d, s + t * l, x, y];
    s += l;
  }
  return best;
}
