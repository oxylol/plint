// A model as triangles: read, turned, put on the bed, cut into outlines.
const D2 = Math.PI * 2;

export function bounds(t) {
  const b = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
  for (let i = 0; i < t.length; i += 3) for (let k = 0; k < 3; k++) { const v = t[i + k]; if (v < b[k]) b[k] = v; if (v > b[k + 3]) b[k + 3] = v; }
  return b;
}

/** turned (degrees about X, Y, Z), scaled (%), centred on the bed, standing on it */
export function place(tri, { rx = 0, ry = 0, rz = 0, scale = 100 } = {}, cx = 128, cy = 128) {
  const r = [rx, ry, rz].map((a) => a * Math.PI / 180), s = scale / 100, o = new Float32Array(tri.length);
  const [ca, cb, cc] = r.map(Math.cos), [sa, sb, sc] = r.map(Math.sin);
  for (let i = 0; i < tri.length; i += 3) {
    let x = tri[i] * s, y = tri[i + 1] * s, z = tri[i + 2] * s, u;
    u = y * ca - z * sa; z = y * sa + z * ca; y = u;
    u = x * cb + z * sb; z = -x * sb + z * cb; x = u;
    u = x * cc - y * sc; y = x * sc + y * cc; x = u;
    o[i] = x; o[i + 1] = y; o[i + 2] = z;
  }
  const b = bounds(o), dx = cx - (b[0] + b[3]) / 2, dy = cy - (b[1] + b[4]) / 2, dz = -b[2];
  for (let i = 0; i < o.length; i += 3) { o[i] += dx; o[i + 1] += dy; o[i + 2] += dz; }
  return o;
}

/** no edge longer than `max`, so that a bent space bends the model with it */
export function subdivide(tri, max, limit = 1_500_000) {
  const out = [], m2 = max * max, st = [];
  for (let i = 0; i < tri.length; i += 9) {
    st.push(Array.from(tri.subarray(i, i + 9)));
    while (st.length) {
      const t = st.pop(), d = (a, b) => (t[a] - t[b]) ** 2 + (t[a + 1] - t[b + 1]) ** 2 + (t[a + 2] - t[b + 2]) ** 2;
      const e = [d(0, 3), d(3, 6), d(6, 0)], k = e[0] >= e[1] && e[0] >= e[2] ? 0 : e[1] >= e[2] ? 1 : 2;
      if (e[k] <= m2 || out.length > limit * 9) { for (const v of t) out.push(v); continue; }
      const a = k * 3, b = (k + 1) % 3 * 3, c = (k + 2) % 3 * 3, M = [(t[a] + t[b]) / 2, (t[a + 1] + t[b + 1]) / 2, (t[a + 2] + t[b + 2]) / 2];
      const P = (q) => [t[q], t[q + 1], t[q + 2]];
      st.push([...P(a), ...M, ...P(c)], [...M, ...P(b), ...P(c)]);
    }
  }
  return new Float32Array(out);
}

/** the outlines at each height: [[ [x, y, x, y…] closed loops, the inside on the left ]…]. open: loops that had to be closed by force */
export function cut(tri, zs) {
  const n = tri.length / 9, ids = new Map(), V = new Uint32Array(n * 3); let nv = 0; const zOf = [];
  const key = (i) => `${Math.round(tri[i] * 5000)},${Math.round(tri[i + 1] * 5000)},${Math.round(tri[i + 2] * 5000)}`;
  const X = [], Y = [];
  for (let i = 0; i < n * 3; i++) { const k = key(i * 3); let id = ids.get(k); if (id === undefined) { id = nv++; ids.set(k, id); X.push(tri[i * 3]); Y.push(tri[i * 3 + 1]); zOf.push(tri[i * 3 + 2]); } V[i] = id; }
  // which triangles reach which cut
  const lists = zs.map(() => []);
  for (let t = 0; t < n; t++) {
    const a = zOf[V[t * 3]], b = zOf[V[t * 3 + 1]], c = zOf[V[t * 3 + 2]], lo = Math.min(a, b, c), hi = Math.max(a, b, c);
    let p = 0, q = zs.length; while (p < q) { const m = (p + q) >> 1; if (zs[m] <= lo) p = m + 1; else q = m; }
    for (; p < zs.length && zs[p] < hi; p++) lists[p].push(t);
  }
  let open = 0;
  const layers = zs.map((z0, li) => {
    const z = z0 + 1.7e-5, next = new Map(), pts = new Map();   // a hair off, so that no corner lies on the cut
    const cross = (a, b) => { const k = a < b ? a * nv + b : b * nv + a; if (!pts.has(k)) { const f = (z - zOf[a]) / (zOf[b] - zOf[a]); pts.set(k, [X[a] + (X[b] - X[a]) * f, Y[a] + (Y[b] - Y[a]) * f]); } return k; };
    for (const t of lists[li]) {
      const v = [V[t * 3], V[t * 3 + 1], V[t * 3 + 2]], up = v.map((i) => zOf[i] > z), c = up[0] + up[1] + up[2];
      if (c === 0 || c === 3) continue;
      const lone = up.findIndex((u) => u === (c === 1)), a = v[lone], b = v[(lone + 1) % 3], d = v[(lone + 2) % 3];
      const p = cross(a, b), q = cross(a, d); if (p === q) continue;
      // the outside is on the right when walking from one crossing to the other, by the way the triangle winds
      const [from, to] = c === 1 ? [p, q] : [q, p];
      const l = next.get(from); if (l) l.push(to); else next.set(from, [to]);
    }
    const loops = [], loose = [];
    for (const start of [...next.keys()]) {
      while (next.get(start)?.length) {
        const loop = [start]; let at = start;
        for (;;) { const l = next.get(at); if (!l?.length) break; at = l.pop(); if (at === start) break; loop.push(at); }
        const P = []; for (const k of loop) { const q = pts.get(k); P.push(q[0], q[1]); }
        if (at === start) { if (loop.length > 2) loops.push(P); } else loose.push(P);
      }
    }
    // holes in the model: join loose ends that are near each other, close the rest
    while (loose.length) {
      const P = loose.pop();
      let gap = 0;
      for (;;) {
        const ex = P[P.length - 2], ey = P[P.length - 1], own = Math.hypot(P[0] - ex, P[1] - ey); let best = own, bi = -1;
        loose.forEach((q, i) => { const d = Math.hypot(q[0] - ex, q[1] - ey); if (d < best) { best = d; bi = i; } });
        gap = Math.max(gap, best); if (bi < 0) break; P.push(...loose.splice(bi, 1)[0]);
      }
      if (P.length > 5) { loops.push(P); if (gap > 0.05) open++; }
    }
    return loops;
  });
  return { layers, open };
}

// ------------------------------------------------------------------ reading files
const text = (b) => new TextDecoder().decode(b);

export function readSTL(buf) {
  const u = new Uint8Array(buf), dv = new DataView(buf), n = buf.byteLength >= 84 ? dv.getUint32(80, true) : 0;
  if (n > 0 && 84 + n * 50 <= buf.byteLength && 84 + n * 50 >= buf.byteLength - 512) {
    const o = new Float32Array(n * 9);
    for (let i = 0; i < n; i++) for (let k = 0; k < 9; k++) o[i * 9 + k] = dv.getFloat32(84 + i * 50 + 12 + k * 4, true);
    return o;
  }
  const o = []; for (const m of text(u).matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) o.push(+m[1], +m[2], +m[3]);
  if (!o.length || o.length % 9) throw new Error('This is not an STL file I can read.');
  return new Float32Array(o);
}
export function readOBJ(buf) {
  const v = [], o = [];
  for (const line of text(new Uint8Array(buf)).split('\n')) {
    const w = line.trim().split(/\s+/);
    if (w[0] === 'v') v.push([+w[1], +w[2], +w[3]]);
    else if (w[0] === 'f') { const f = w.slice(1).map((q) => { const i = parseInt(q, 10); return v[i < 0 ? v.length + i : i - 1]; }); for (let i = 2; i < f.length; i++) if (f[0] && f[i - 1] && f[i]) o.push(...f[0], ...f[i - 1], ...f[i]); }
  }
  if (!o.length) throw new Error('There are no faces in this OBJ file.');
  return new Float32Array(o);
}
/** files: name → bytes. The parts are put where the build says, units turned into mm */
export function read3MF(files) {
  const objects = new Map(), root = Object.keys(files).filter((n) => /\.model$/i.test(n));
  if (!root.length) throw new Error('There is no model in this 3MF file.');
  const attr = (s, n) => new RegExp(`(?:^|[\\s:])${n}\\s*=\\s*"([^"]*)"`).exec(s)?.[1];
  const mat = (s) => { const m = s ? s.trim().split(/\s+/).map(Number) : null; return m?.length === 12 && m.every(Number.isFinite) ? m : [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]; };
  const build = []; let unit = 1;
  for (const name of root) {
    const x = text(files[name]), path = `/${name}`.replace('//', '/');
    const u = attr(/<model[^>]*>/.exec(x)?.[0] || '', 'unit'); if (u) unit = { micron: 0.001, millimeter: 1, centimeter: 10, inch: 25.4, foot: 304.8, meter: 1000 }[u] ?? 1;
    for (const m of x.matchAll(/<object\s([^>]*)>([\s\S]*?)<\/object>/g)) {
      const id = `${path}#${attr(m[1], 'id')}`, V = [], T = [], parts = [];
      for (const q of m[2].matchAll(/<vertex\s([^>]*)\/?>/g)) V.push([+attr(q[1], 'x'), +attr(q[1], 'y'), +attr(q[1], 'z')]);
      for (const q of m[2].matchAll(/<triangle\s([^>]*)\/?>/g)) T.push([+attr(q[1], 'v1'), +attr(q[1], 'v2'), +attr(q[1], 'v3')]);
      for (const q of m[2].matchAll(/<component\s([^>]*)\/?>/g)) parts.push([`${attr(q[1], 'path') || path}#${attr(q[1], 'objectid')}`, mat(attr(q[1], 'transform'))]);
      objects.set(id, { V, T, parts, type: attr(m[1], 'type') });
    }
    for (const q of (/<build[^>]*>([\s\S]*?)<\/build>/.exec(x)?.[1] || '').matchAll(/<item\s([^>]*)\/?>/g)) build.push([`${attr(q[1], 'path') || path}#${attr(q[1], 'objectid')}`, mat(attr(q[1], 'transform'))]);
  }
  const o = [], mul = (p, m) => [p[0] * m[0] + p[1] * m[3] + p[2] * m[6] + m[9], p[0] * m[1] + p[1] * m[4] + p[2] * m[7] + m[10], p[0] * m[2] + p[1] * m[5] + p[2] * m[8] + m[11]];
  const put = (id, ms, deep) => { const b = objects.get(id); if (!b || deep > 8 || b.type === 'support') return; for (const t of b.T) for (const i of t) { let p = b.V[i]; if (!p) return; for (const m of ms) p = mul(p, m); o.push(p[0] * unit, p[1] * unit, p[2] * unit); } for (const [q, m] of b.parts) put(q, [m, ...ms], deep + 1); };
  if (build.length) for (const [id, m] of build) put(id, [m], 0); else for (const id of objects.keys()) put(id, [], 0);
  if (!o.length) throw new Error('There are no triangles in this 3MF file.');
  return new Float32Array(o);
}

// ------------------------------------------------------------------ shapes to try things on
export function boxes(list) {
  const o = [];
  for (const [x0, y0, z0, x1, y1, z1] of list) {
    const v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    for (const f of [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]) for (const i of f) o.push(...v[i]);
  }
  return new Float32Array(o);
}
/** a turned shape from [radius, height] pairs */
export function lathe(prof, n = 72) {
  const o = [], P = (r, z, i) => [r * Math.cos(i * D2 / n), r * Math.sin(i * D2 / n), z];
  for (let k = 0; k + 1 < prof.length; k++) for (let i = 0; i < n; i++) { const [a, z0] = prof[k], [b, z1] = prof[k + 1], p = P(a, z0, i), q = P(a, z0, i + 1), r = P(b, z1, i + 1), s = P(b, z1, i); if (a > 0) o.push(...p, ...q, ...r); if (b > 0) o.push(...p, ...r, ...s); }
  return new Float32Array(o);
}
/** until a file is opened: a mushroom, since its hat is what the tricks are about */
export const testMesh = () => lathe([[0, 0], [15, 0], [13, 3], [9, 8], [8, 18], [26, 18], [27.5, 20], [27, 25], [23, 31], [14, 36], [5, 38], [0, 38]], 96);
