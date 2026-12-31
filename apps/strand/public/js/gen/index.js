// Every design, and the way from a design and its values to a program.
import { Pen } from './path.js';
import { vase, ripple, loops, picture, star, droop } from './walls.js';
import { wave, plate } from './curved.js';
import { arc, wire, blobs, curtain } from './air.js';
import { model } from './model.js';
import { NOZZLES } from '../core/machine.js';

export const FAMILIES = { walls: 'Shaped walls', curved: 'Curved layers', air: 'In the air', model: 'My model' };
export const DESIGNS = [vase, ripple, loops, picture, star, wave, plate, arc, wire, blobs, curtain, droop, model];
export const byId = Object.fromEntries(DESIGNS.map((d) => [d.id, d]));

const val = (v, s) => (typeof v === 'function' ? v(s) : v);
export const paramsOf = (d, setup) => d.params.map((q) => ({ ...q, min: val(q.min, setup), max: val(q.max, setup), def: val(q.def, setup) }));

/** the design's values, filled in and kept within their limits. `said` gets a line for each one that had to move */
export function fill(d, given = {}, setup, said = []) {
  const p = {};
  for (const q of paramsOf(d, setup)) {
    let v = given[q.id] ?? q.def;
    if (q.choices) { if (!(v in q.choices)) { if (given[q.id] !== undefined) said.push(`${q.label}: there is no "${v}"; it is one of ${Object.keys(q.choices).join(', ')}.`); v = q.def; } } else if (q.kind === 'image' || q.kind === 'mesh') { /* as it is */ } else {
      v = Number(v); if (!Number.isFinite(v)) v = q.def;
      const c = Math.min(q.max, Math.max(q.min, v)); if (Math.abs(c - v) > 1e-9 && given[q.id] !== undefined) said.push(`${q.label} is ${+c.toFixed(3)}, the ${c < v ? 'most' : 'least'} it can be.`); v = c;
      if (q.step >= 1 && Number.isInteger(q.step)) v = Math.round(v);
    }
    p[q.id] = v;
  }
  return p;
}

/** → { text, notes, params } */
export function generate(id, given, setup, extra = {}) {
  const d = byId[id]; if (!d) throw new Error(`There is no design "${id}". The designs are ${DESIGNS.map((q) => q.id).join(', ')}.`);
  const notes = [], p = fill(d, given, setup, notes), pen = new Pen(setup);
  const say = (t) => { if (!notes.includes(t)) notes.push(t); };
  pen.raw(`; ${d.name}, from Strand's generator`);
  pen.raw(`;GEN ${id} ${d.params.filter((q) => !['image', 'mesh'].includes(q.kind) && (!q.when || q.when(p))).map((q) => `${q.id}=${typeof p[q.id] === 'number' ? +p[q.id].toFixed(3) : p[q.id]}`).join(' ')}`);
  pen.raw(`;PRINT material=${setup.material} nozzle=${setup.nozzle} temp=${setup.temp} bed=${setup.bed}${NOZZLES.includes(setup.nozzle) ? '' : ''}`);
  d.make(pen, p, { setup, say, ...extra });
  pen.end();
  if (pen.capped) say(`Slower than asked in places: ${setup.name} through a ${setup.nozzle} mm nozzle melts ${+setup.vmax.toFixed(1)} mm³ a second.`);
  if (pen.slowed > 3) say(`${pen.slowed} layers are printed slower than asked, so that each gets ${setup.set} s to set.`);
  return { text: pen.text(), notes, params: p };
}
