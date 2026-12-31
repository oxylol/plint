// Curved layers: the nozzle goes up and down while it prints. On this printer 4 mm between high and low is the most.
import { D2, clamp, smooth, layerOf, beadArea, base, spiralFill } from './path.js';
import { SHAPE, PRINT, but, shapeOf } from './shape.js';
import { vessel } from './walls.js';

export const HEADROOM = 4;   // mm: the nozzle sticks out 4.2

export const wave = {
  id: 'wave', family: 'curved', name: 'Wavy vase', about: 'The layers themselves rise and dip. Flat at the foot, they swell into waves on the way up.',
  params: [
    { id: 'high', group: 'Wave', label: 'Wave, low to high', unit: 'mm', min: 0.4, max: HEADROOM, step: 0.1, def: 3.6 },
    { id: 'waves', group: 'Wave', label: 'Waves a turn', unit: '', min: 1, max: 24, step: 1, def: 6 },
    { id: 'drift', group: 'Wave', label: 'Drift', unit: '°', min: -360, max: 360, step: 5, def: 50, hint: 'How far the crests wander sideways on the way up' },
    { id: 'swing', group: 'Wave', label: 'Crests lean out', unit: 'mm', min: -6, max: 6, step: 0.25, def: 2 },
    { id: 'rim', group: 'Wave', label: 'Rim', choices: { wavy: 'Wavy', flat: 'Flat' }, def: 'wavy' },
    ...but(SHAPE, ['lobes', 'lobe'], { height: 80, foot: 30, mouth: 38, belly: 0 }).map((q) => (q.id === 'twist' ? { ...q, when: (p) => p.sides > 2 } : q)),
    ...PRINT.map((q) => (q.id === 'speed' ? { ...q, def: 40 } : q)),
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, k = Math.round(p.waves), S = shapeOf({ lobes: 0, lobe: 0, ...p });
    let r = 1e9; for (let i = 0; i <= 20; i++) r = Math.min(r, S.radius(i / 20));
    let amp = p.high / 2;
    // the side of the nozzle clears a slope of about 35°
    const steep = Math.atan(amp * k / r) * 180 / Math.PI;
    if (steep > 35) { amp = Math.tan(35 * Math.PI / 180) * r / k; ctx.say(`Wave lowered to ${(amp * 2).toFixed(1)} mm: ${k} waves of ${p.high} mm would be ${Math.round(steep)}° steep and touch the side of the nozzle.`); }
    const h = p.layer, [lo, hi] = s.layer, room = Math.min(h - lo, hi - h) * 0.9;
    if (room < 0.01) { ctx.say(`Layers of ${h} mm leave no room to vary: take one between ${lo} and ${hi} mm.`); }
    const z0 = p.floor ? layerOf(s).first + (p.floor - 1) * h : layerOf(s).first, turns = Math.max(4, Math.round((p.height - z0) / h));
    const up = Math.max(3, amp / Math.max(0.01, room * 0.68) * 1.55), long = p.rim === 'flat' ? turns / 2 : turns;
    const peak = amp * Math.min(1, long / up);
    if (long < up) ctx.say(`Too low for the whole wave: it reaches ${(peak * 2).toFixed(1)} mm.`);
    const A = (T) => { const a = smooth(T / Math.min(up, long)) * peak; return p.rim === 'flat' ? a * smooth((turns - T) / Math.min(up, long)) : a; };
    // crests that wander make the layers thicker on one side and thinner on the other
    const wander = p.drift * Math.PI / 180 * k * peak / turns, far = Math.abs(wander) > room * 0.32 ? room * 0.32 / Math.abs(wander) : 1;
    if (far < 1) ctx.say(`Drift held to ${Math.round(Math.abs(p.drift) * far)}°: more, and the layers get too thin on one side of each crest.`);
    const phase = (T) => k * T * D2 - p.drift * far * Math.PI / 180 * k * T / turns;
    vessel(pen, { lobes: 0, lobe: 0, ...p }, ctx, {
      per: k * 3, fade: up * h, fadeEnd: false,
      off: (a, T) => [p.swing * Math.sin(phase(T)) * A(T) / Math.max(0.1, amp), 0],
      dz: (T) => A(T) * Math.sin(phase(T)),
    });
  },
};

const surfaces = {
  dome: (x, y) => { const q = Math.min(1, x * x + y * y); return Math.sqrt(1 - 0.75 * q) * 2 - 1; },
  bowl: (x, y) => 1 - surfaces.dome(x, y),
  waves: (x, y, n) => 0.5 + 0.5 * Math.sin(x * Math.PI * n),
  eggs: (x, y, n) => 0.5 + 0.25 * (Math.cos(x * Math.PI * n) + Math.cos(y * Math.PI * n)),
  drop: (x, y, n) => { const r = Math.hypot(x, y); return 0.5 + 0.5 * Math.cos(r * Math.PI * n) * Math.exp(-r * 1.1); },
  saddle: (x, y) => 0.5 + 0.5 * (x * x - y * y),
};

export const plate = {
  id: 'plate', family: 'curved', name: 'Curved plate', about: 'A solid plate whose layers bend, little by little, into a dome, waves or rings. No steps on top.',
  params: [
    { id: 'surface', group: 'Surface', label: 'Top', choices: { dome: 'Dome', bowl: 'Bowl', waves: 'Waves', eggs: 'Egg box', drop: 'Drop in water', saddle: 'Saddle' }, def: 'drop' },
    { id: 'high', group: 'Surface', label: 'Low to high', unit: 'mm', min: 0.4, max: HEADROOM - 0.2, step: 0.1, def: 2.4 },
    { id: 'count', group: 'Surface', label: 'Waves', unit: '', min: 1, max: 12, step: 0.5, def: 4, when: (p) => ['waves', 'eggs', 'drop'].includes(p.surface) },
    { id: 'form', group: 'Plate', label: 'Outline', choices: { round: 'Round', square: 'Square' }, def: 'round' },
    { id: 'size', group: 'Plate', label: 'Size', unit: 'mm', min: 20, max: 200, step: 1, def: 80 },
    { id: 'lines', group: 'Plate', label: 'Lines', choices: { spiral: 'Spiral', cross: 'Crosswise', same: 'All one way' }, def: 'spiral' },
    { id: 'angle', group: 'Plate', label: 'Direction', unit: '°', min: 0, max: 175, step: 5, def: 45, when: (p) => p.lines !== 'spiral' },
    ...PRINT.filter((q) => !['floor', 'layer', 'width'].includes(q.id)).map((q) => (q.id === 'speed' ? { ...q, def: 50 } : q)),
    { id: 'width', group: 'Strand', label: 'Width', unit: 'mm', min: (s) => s.nozzle, max: (s) => s.nozzle * 1.5, step: 0.01, def: (s) => Math.round(s.nozzle * 110) / 100 },
  ],
  make(pen, p, ctx) {
    const s = ctx.setup, R = p.size / 2, f = surfaces[p.surface], w = p.width, first = layerOf(s).first, [lo, hi] = s.layer;
    // how steep it gets, and how low it must be for the nozzle's side to clear it
    let g = 0; for (let i = -40; i <= 40; i++) for (let j = -40; j <= 40; j++) { const x = i / 40, y = j / 40; if (p.form === 'round' && Math.hypot(x, y) > 0.98) continue; g = Math.max(g, Math.hypot(f(x + 0.01, y, p.count) - f(x - 0.01, y, p.count), f(x, y + 0.01, p.count) - f(x, y - 0.01, p.count)) / 0.02 / R); }
    let high = p.high; const most = Math.tan(23 * Math.PI / 180) / g;
    if (high > most) { high = most; ctx.say(`Lowered to ${high.toFixed(1)} mm between low and high: steeper than 23° the flat tip of the nozzle ploughs into the line beside it.`); }
    // n layers, each thicker where it ends high: from lo to hi mm
    const a = lo * 1.1, b = hi * 0.96, n = Math.max(2, Math.ceil(high / (b - a))), low = a * n;
    const z = (x, y, k) => first + (low + high * clamp(f((x - 128) / R, (y - 128) / R, p.count), 0, 1)) * k / n;
    ctx.say(`${n} curved layers of ${a.toFixed(2)} to ${((low + high) / n).toFixed(2)} mm on one flat one.`);
    const square = (q) => { const c = Math.max(Math.abs(Math.cos(q)), Math.abs(Math.sin(q))); return R / c; }, edge = p.form === 'round' ? () => R : square;
    const spiral = p.lines === 'spiral' ? spiralFill(edge, w, 128, 128) : null;
    // straight lines in a direction, each one [x0, y0, x1, y1]
    const hatch = (deg) => {
      const c = Math.cos(deg * Math.PI / 180), q = Math.sin(deg * Math.PI / 180), out = [], H = p.form === 'round' ? R : R * (Math.abs(c) + Math.abs(q)), m = Math.round(2 * H / w);
      for (let i = 0; i < m; i++) {
        const o = -H + (i + 0.5) * 2 * H / m; let t0, t1;
        if (p.form === 'round') { const L = Math.sqrt(Math.max(0, R * R - o * o)); t0 = -L; t1 = L; } else {
          t0 = -1e9; t1 = 1e9;
          for (const [d, e] of [[c, -q * o], [q, c * o]]) if (Math.abs(d) > 1e-9) { const u = (-R - e) / d, v = (R - e) / d; t0 = Math.max(t0, Math.min(u, v)); t1 = Math.min(t1, Math.max(u, v)); } else if (Math.abs(e) > R) t1 = t0;
        }
        if (t1 - t0 < w) continue;
        t0 += w / 2; t1 -= w / 2;
        const A = [128 + c * t0 - q * o, 128 + q * t0 + c * o], B = [128 + c * t1 - q * o, 128 + q * t1 + c * o];
        out.push(i % 2 ? [...B, ...A] : [...A, ...B]);
      }
      return { lines: out, step: 2 * H / m };
    };
    pen.fan(0);
    let zb = base(pen, edge, { layers: 1, first, h: first, w, v: 40, brim: p.brim, fan: s.fan });
    pen.fan(s.fan);
    void zb;
    for (let k = 1; k <= n; k++) {
      pen.layer();
      const gap = (x, y) => z(x, y, k) - z(x, y, k - 1);
      if (spiral) {
        const pts = k % 2 ? [...spiral].reverse() : spiral;
        pen.go(pts[0][0], pts[0][1], z(pts[0][0], pts[0][1], k), { near: 3 });
        for (let i = 1; i < pts.length; i++) { const q = pts[i]; pen.to(q[0], q[1], z(q[0], q[1], k), (k % 2 ? pts[i - 1][2] : q[2]) * gap(q[0], q[1]), p.speed); }
      } else {
        const { lines, step } = hatch(p.angle + (p.lines === 'cross' && k % 2 ? 90 : 0));
        for (const [i, l] of lines.entries()) {
          const L = Math.hypot(l[2] - l[0], l[3] - l[1]), m = Math.max(1, Math.ceil(L / 1));
          if (!i) pen.go(l[0], l[1], z(l[0], l[1], k)); else pen.to(l[0], l[1], z(l[0], l[1], k), step * 0.8 * gap(l[0], l[1]), p.speed);
          for (let j = 1; j <= m; j++) { const x = l[0] + (l[2] - l[0]) * j / m, y = l[1] + (l[3] - l[1]) * j / m; pen.to(x, y, z(x, y, k), step * gap(x, y), p.speed); }
        }
      }
    }
  },
};
export { beadArea };
