// The outline all the walls share: a profile from foot to mouth, sides, lobes and twist.
import { D2, clamp, smooth } from './path.js';

export const SHAPE = [
  { id: 'height', group: 'Shape', label: 'Height', unit: 'mm', min: 10, max: 220, step: 1, def: 90 },
  { id: 'foot', group: 'Shape', label: 'Foot, radius', unit: 'mm', min: 8, max: 90, step: 0.5, def: 28 },
  { id: 'mouth', group: 'Shape', label: 'Mouth, radius', unit: 'mm', min: 8, max: 110, step: 0.5, def: 34 },
  { id: 'belly', group: 'Shape', label: 'Belly', unit: 'mm', min: -40, max: 50, step: 0.5, def: 10, hint: 'Below zero it is a waist' },
  { id: 'bellyAt', group: 'Shape', label: 'Belly sits at', unit: '%', min: 15, max: 85, step: 1, def: 42 },
  { id: 'sides', group: 'Shape', label: 'Sides', unit: '', min: 2, max: 12, step: 1, def: 2, words: { 2: 'round' } },
  { id: 'corner', group: 'Shape', label: 'Corners', unit: '%', min: 0, max: 100, step: 5, def: 50, hint: '0 is soft, 100 is sharp', when: (p) => p.sides > 2 },
  { id: 'lobes', group: 'Shape', label: 'Lobes', unit: '', min: 0, max: 24, step: 1, def: 0, words: { 0: 'none' } },
  { id: 'lobe', group: 'Shape', label: 'Lobe depth', unit: 'mm', min: 0, max: 15, step: 0.25, def: 3, when: (p) => p.lobes > 0 },
  { id: 'twist', group: 'Shape', label: 'Twist', unit: '°', min: -360, max: 360, step: 5, def: 0, when: (p) => p.lobes > 0 || p.sides > 2 || p.turns },
];

export function shapeOf(p) {
  const pow = Math.log(0.5) / Math.log(clamp(p.bellyAt, 5, 95) / 100);
  const n = p.sides, sharp = 5 + (p.corner / 100) ** 2 * 75;
  const poly = (a) => {
    let s = 0;
    for (let i = 0; i < n; i++) { const c = Math.cos(a - i * D2 / n); if (c > 0) s += c ** sharp; }
    return s ** (-1 / sharp);
  };
  // radius at angle a (radians) and height t (0..1)
  const radius = (t) => Math.max(3, p.foot + (p.mouth - p.foot) * smooth(t) + p.belly * Math.sin(Math.PI * clamp(t, 0, 1) ** pow));
  const at = (a, t) => {
    let r = radius(t);
    const b = a - p.twist * Math.PI / 180 * t;
    if (n > 2) r *= poly(b);
    if (p.lobes > 0) r += p.lobe * Math.cos(p.lobes * b) * Math.min(1, r / 12);
    return Math.max(2, r);
  };
  let rMax = 0; for (let i = 0; i <= 40; i++) for (let k = 0; k < 72; k++) rMax = Math.max(rMax, at(k * D2 / 72, i / 40));
  // the step sideways from one turn to the next, as degrees from upright
  let lean = 0; for (let i = 0; i < 60; i++) lean = Math.max(lean, Math.abs(radius((i + 1) / 60) - radius(i / 60)) / (p.height / 60));
  return { at, radius, rMax, lean: Math.atan(lean) * 180 / Math.PI };
}

export const PRINT = [
  { id: 'layer', group: 'Strand', label: 'Layer', unit: 'mm', min: (s) => s.layer[0], max: (s) => s.layer[1], step: 0.01, def: (s) => Math.round(s.nozzle * 50) / 100 },
  { id: 'width', group: 'Strand', label: 'Width', unit: 'mm', min: (s) => s.nozzle, max: (s) => s.nozzle * 2.5, step: 0.05, def: (s) => Math.round(s.nozzle * 26) / 20 },
  { id: 'speed', group: 'Strand', label: 'Speed', unit: 'mm/s', min: 5, max: 200, step: 1, def: 60 },
  { id: 'floor', group: 'Strand', label: 'Floor', unit: 'layers', min: 0, max: 10, step: 1, def: 3, words: { 0: 'open' } },
  { id: 'brim', group: 'Strand', label: 'Brim', unit: 'mm', min: 0, max: 12, step: 1, def: 0, words: { 0: 'none' } },
];
export const pick = (list, ids, over = {}) => list.filter((q) => ids.includes(q.id)).map((q) => ({ ...q, ...(over[q.id] !== undefined ? { def: over[q.id] } : {}) }));
export const but = (list, ids, over = {}) => list.filter((q) => !ids.includes(q.id)).map((q) => ({ ...q, ...(over[q.id] !== undefined ? { def: over[q.id] } : {}) }));
