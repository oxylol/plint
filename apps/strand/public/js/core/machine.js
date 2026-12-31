// The printer and the materials: numbers from Bambu Studio's own P2S profile (scripts/fetch-profiles.mjs reads the same
// file whole for the export). What Bambu does not publish is marked as an assumption.
export const FIL_AREA = Math.PI / 4 * 1.75 * 1.75; // mm² of 1.75 mm filament

export const P2S = {
  id: 'P2S', name: 'Bambu Lab P2S', bed: [256, 256], height: 256,
  // where the start code leaves the nozzle: at the end of its load line
  start: [140, 0, 1],
  // speed mm/s, acceleration mm/s², jerk mm/s
  vmax: { x: 1000, y: 1000, z: 20, e: 30 }, amax: { x: 20000, y: 20000, z: 500, e: 5000 }, accel: 10000,
  jerk: { x: 9, y: 9, z: 3, e: 2.5 },
  retract: { len: 0.8, speed: 30 },
  head: {
    nozzle: 4.2,      // the nozzle sticks out this far below the head (nozzle_height)
    radius: 72,       // nothing of the head is further from the nozzle than this (extruder_clearance_max_radius)
    rod: 32.5,        // the rods run this high above the nozzle tip (extruder_clearance_height_to_rod)
    tip: 0.6,         // radius of the flat tip: an assumption
    cone: 40,         // degrees a curved layer may rise beside the nozzle before the cone touches it: an assumption
  },
};

// set: seconds a layer needs before the next one goes on it (Bambu's slow_down_layer_time)
// vmax: the most the hotend melts (mm³/s), fine: the same through the 0.2 nozzle (0: Bambu does not print it with that one); flow: how much of the computed plastic Bambu feeds; glass: softening point;
// cool: the bed on the Cool Plate SuperTack (0: not on that plate)
export const MATERIALS = {
  PLA: { name: 'PLA (generic)', profile: 'Generic PLA', temp: 220, first: 220, bed: 55, cool: 45, vmax: 12, fine: 1.6, density: 1.24, flow: 0.98, fan: 100, aux: 70, set: 8, glass: 45 },
  'PLA-BASIC': { name: 'Bambu PLA Basic', profile: 'Bambu PLA Basic', temp: 220, first: 220, bed: 55, cool: 40, vmax: 21, fine: 2, density: 1.26, flow: 0.98, fan: 100, aux: 70, set: 4, glass: 45 },
  'PLA-MATTE': { name: 'Bambu PLA Matte', profile: 'Bambu PLA Matte', temp: 220, first: 220, bed: 55, cool: 40, vmax: 22, fine: 2, density: 1.32, flow: 1.01, fan: 100, aux: 100, set: 4, glass: 45 },
  'PLA-SILK': { name: 'Bambu PLA Silk+', profile: 'Bambu PLA Silk+', temp: 230, first: 230, bed: 55, cool: 35, vmax: 12, fine: 2, density: 1.27, flow: 0.98, fan: 100, aux: 80, set: 6, glass: 45 },
  'PLA-CF': { name: 'PLA-CF (generic)', profile: 'Generic PLA-CF', temp: 220, first: 220, bed: 55, cool: 50, vmax: 12, fine: 0, density: 1.24, flow: 0.95, fan: 100, aux: 0, set: 7, glass: 45 },
  PETG: { name: 'PETG (generic)', profile: 'Generic PETG', temp: 255, first: 255, bed: 70, cool: 70, vmax: 12, fine: 1, density: 1.27, flow: 0.95, fan: 90, aux: 0, set: 12, glass: 60 },
  'PETG-HF': { name: 'PETG HF (generic)', profile: 'Generic PETG HF', temp: 220, first: 220, bed: 70, cool: 70, vmax: 16, fine: 1, density: 1.28, flow: 0.95, fan: 40, aux: 0, set: 25, glass: 60 },
  TPU: { name: 'TPU (generic)', profile: 'Generic TPU', temp: 240, first: 240, bed: 35, cool: 0, vmax: 3.2, fine: 0, density: 1.24, flow: 1, fan: 100, aux: 70, set: 8, glass: 30 },
  ABS: { name: 'ABS (generic)', profile: 'Generic ABS', temp: 270, first: 260, bed: 90, cool: 0, vmax: 15, fine: 2, density: 1.04, flow: 0.95, fan: 80, aux: 0, set: 3, glass: 100 },
  ASA: { name: 'ASA (generic)', profile: 'Generic ASA', temp: 260, first: 260, bed: 90, cool: 0, vmax: 12, fine: 2, density: 1.04, flow: 0.95, fan: 80, aux: 0, set: 3, glass: 100 },
};
export const NOZZLES = [0.2, 0.4, 0.6, 0.8];
export const PLATES = { textured: 'Textured PEI Plate', smooth: 'High Temp Plate', cool: 'Supertack Plate', engineering: 'Engineering Plate' };

// the setup a program runs with: the ;PRINT line over the page's own choice over the material's defaults
export function setupFor(print = {}, chosen = {}) {
  const pick = (k) => print[k] ?? chosen[k];
  const key = String(pick('material') ?? 'PLA').toUpperCase();
  const material = MATERIALS[key] ? key : 'PLA';
  const m = MATERIALS[material];
  // numbers the user set by hand belong to the material they set them for
  const own = print.material && chosen.material && String(print.material).toUpperCase() !== chosen.material ? {} : chosen;
  const num = (v, d) => (v !== undefined && v !== null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : d);
  const nozzle = num(pick('nozzle'), 0.4);
  const temp = num(print.temp ?? own.temp, m.temp), plate = PLATES[pick('plate')] ? pick('plate') : 'textured';
  return {
    material, name: m.name, profile: m.profile,
    nozzle: NOZZLES.includes(nozzle) ? nozzle : 0.4,
    temp, first: num(print.first ?? own.first, print.temp !== undefined ? temp : m.first),
    bed: num(print.bed ?? own.bed, plate === 'cool' ? m.cool || m.bed : m.bed), plate, unfitPlate: plate === 'cool' && !m.cool,
    flow: num(print.flow ?? own.flow, m.flow),
    vmax: nozzle === 0.2 ? m.fine || 1 : m.vmax, unfit: nozzle === 0.2 && !m.fine, density: m.density, fan: m.fan, aux: m.aux, glass: m.glass, set: m.set,
    layer: { 0.2: [0.04, 0.14], 0.4: [0.08, 0.28], 0.6: [0.12, 0.42], 0.8: [0.16, 0.56] }[nozzle] || [0.08, 0.28],
    retract: { 0.2: 0.4, 0.4: 0.8, 0.6: 1.4, 0.8: 3 }[nozzle] ?? 0.8,
    unknownMaterial: MATERIALS[key] ? null : key,
  };
}

// cross-section of a bead w wide and h high (flat with round sides), or of a round strand of diameter d
export const beadArea = (w, h) => (w >= h ? (w - h) * h + Math.PI * h * h / 4 : Math.PI * w * h / 4);
export const roundArea = (d) => Math.PI * d * d / 4;
export const beadWidth = (area, h) => { const w = (area - Math.PI * h * h / 4) / h + h; return w >= h ? w : 4 * area / (Math.PI * h); };
