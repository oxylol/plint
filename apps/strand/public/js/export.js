// The file for the printer. The program is wrapped in Bambu's own start and end code for the P2S, filled in as Bambu
// Studio fills it in, with Bambu's layer code at every layer mark, and packed the way Bambu Studio packs a sliced plate.
import { compile, run, PRINT_MOVE, BLOB } from './core/gcode.js';
import { simulate, FREE, SIDE } from './core/sim.js';
import { setupFor, PLATES, FIL_AREA } from './core/machine.js';
import { fillTemplate, value, float } from './template.js';
import { md5 } from './md5.js';
import { zip } from './zip.js';

const STUDIO = '02.09.02.65';            // the Bambu Studio whose files these are made after
const PREPARE = 422;                     // s the start code takes there: heating, wiping, levelling
const BED = { textured: ['textured_plate', 'textured_plate'], smooth: ['hot_plate', 'hot_plate'], cool: ['supertack_plate', 'supertack_plate'], engineering: ['eng_plate', 'eng_plate'] };
const COLOUR = '#E4F8EA';
const r2 = (v) => Math.round(v * 100) / 100, r3 = (v) => Math.round(v * 1000) / 1000;
const hms = (s) => { s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60; return `${h ? `${h}h ` : ''}${h || m ? `${m}m ` : ''}${s % 60}s`; };
const xml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[c]).replace(/[\u0000-\u001f]/g, ' ');
export const fileName = (s) => (String(s || 'print').normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^\w .-]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/^\.+/, '').slice(0, 60) || 'print');

/** the settings of the whole plate, as Bambu Studio writes them in the file */
export function settingsOf(profiles, setup) {
  const m = profiles.machine, f = profiles.filament, p = profiles.process;
  const c = { ...p, ...f, ...m };
  for (const k of ['type', 'inherits', 'include', 'instantiation', 'setting_id', 'filament_id', 'compatible_printers', 'compatible_prints', 'description', 'renamed_from', 'filament_settings_id', 'model_id', 'nozzle_type_id',
    // in the profiles but unknown to Bambu Studio itself
    'adaptive_layer_height', 'layer_time_smoothing', 'layer_time_smoothing_threshold', 'only_one_wall_top', 'wall_infill_order', 'filament_contact_safe', 'filament_emission_safe', 'filament_ingredients_safe', 'filament_long_retractions_when_ec', 'filament_retraction_distances_when_ec', 'extruder_height_gap', 'extruder_clearance_radius', 'deretract_speed_extruder_change']) delete c[k];
  const plain = (x) => x.replace(/^(-?\d+)\.0+$/, '$1');
  for (const k in c) c[k] = Array.isArray(c[k]) ? c[k].map((x) => plain(String(x))) : plain(String(c[k]));
  for (const k of ['bottom_surface_density', 'top_surface_density', 'monotonic_travel_into_wall']) if (/^\d+$/.test(c[k] ?? '')) c[k] += '%';
  for (const k of ['best_object_pos', 'default_wipe_tower_pos']) if (c[k]) c[k] = c[k].replace('x', ',');
  const all = (k, v) => { c[k] = (Array.isArray(c[k]) && c[k].length ? c[k] : ['']).map(() => String(v)); };
  all('nozzle_temperature', setup.temp); all('nozzle_temperature_initial_layer', setup.first);
  const bed = BED[setup.plate][0]; all(`${bed}_temp`, setup.bed); all(`${bed}_temp_initial_layer`, setup.bed);
  all('filament_flow_ratio', setup.flow);
  return Object.assign(c, {
    name: 'project_settings', from: 'project', version: STUDIO,
    curr_bed_type: PLATES[setup.plate], filament_colour: [COLOUR], filament_ids: [f.filament_id || ''], filament_settings_id: [f.name],
    printer_settings_id: m.name, print_settings_id: p.name, print_compatible_printers: [m.name],
    different_settings_to_system: ['', '', ''], inherits_group: ['', '', ''],
    filament_map: ['1'], filament_map_2: ['0'], filament_map_mode: 'Auto For Flush', filament_nozzle_map: ['0'], filament_volume_map: ['0'], filament_self_index: ['1', '1', '1'],
    nozzle_volume_type: ['Standard'], extruder_nozzle_count: ['1'], extruder_nozzle_diameter: [String(setup.nozzle)], extruder_nozzle_volume_type: ['Standard'],
    use_relative_e_distances: '1', timelapse_type: '0',
  });
}

const esc = (s) => s.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\n/g, '\\n');
const quoted = (s) => (s === '' || /[\s;"\\,]/.test(s) ? `"${esc(s)}"` : s);
/** the same settings as comments in the G-code: of the values for each kind of hotend only the one that is used */
export function settingsBlock(c) {
  const out = [], kinds = new Set([c.printer_extruder_variant?.length || 1, c.filament_extruder_variant?.length || 1]);
  for (const k of Object.keys(c).sort()) {
    let v = c[k]; if (k === 'name' || k === 'from' || k === 'version' || k === 'extruder_printable_height' || (Array.isArray(v) && v[0] === 'nil')) continue;
    if (Array.isArray(v)) {
      if (k === 'inherits_group' || k === 'different_settings_to_system') v = v.join(';');
      else {
        if (/^machine_max_/.test(k)) v = v.slice(0, 2); else if (/^filament_dev_/.test(k) || (kinds.has(v.length) && !/^(start_end_points|upward_compatible)/.test(k))) v = v.slice(0, 1);
        v = /(^|_)(extruder_type|z_hop_types)$/.test(k) ? v[0] : v.some((x) => !/^[-+\d.%x]*$/.test(x) || x === '') ? v.map(quoted).join(';') : v.join(',');
      }
    } else v = esc(v);
    out.push(`; ${k} = ${v}`);
  }
  return out;
}

/** what Bambu's templates may ask for */
export function templateVars(c, setup, o) {
  const v = {}; for (const [k, x] of Object.entries(c)) v[k] = value(x);
  const list = (k) => (Array.isArray(c[k]) ? c[k] : [c[k]]), first = (k) => Number(list(k)[0] ?? 0);
  const flushT = first('filament_flush_temp') || first('nozzle_temperature_range_high'), flushV = first('filament_flush_volumetric_speed') || first('filament_max_volumetric_speed');
  for (const k of ['initial_extruder', 'initial_no_support_extruder', 'initial_filament_id', 'initial_no_support_filament_id', 'initial_nozzle_id', 'current_extruder', 'current_filament_id', 'current_nozzle_id', 'extruder_id']) v[k] = value(0);
  return Object.assign(v, {
    bed_temperature: value([setup.bed]), bed_temperature_initial_layer: value([setup.bed]), bed_temperature_initial_layer_single: value(setup.bed), first_layer_bed_temperature: value([setup.bed]),
    first_layer_temperature: value([setup.first]), nozzle_diameter_at_nozzle_id: float([setup.nozzle]), filament_max_volumetric_speed: float(list('filament_max_volumetric_speed')),
    flush_temperatures: value([flushT]), flush_volumetric_speeds: float([flushV]),
    min_vitrification_temperature: value(first('temperature_vitrification')), overall_chamber_temperature: value(first('chamber_temperatures')), hold_chamber_temp_for_flat_print: value(false),
    max_additional_fan: value(first('additional_cooling_fan_speed')),
    max_print_z: value(Math.ceil(o.maxZ - 1e-6)), max_layer_z: float(r3(o.maxZ)), total_layer_count: value(o.layers), layer_num: value(0), layer_z: float(0),
    first_layer_print_min: float([o.min[0], o.min[1]]), first_layer_print_max: float([o.max[0], o.max[1]]), first_layer_print_size: float([o.max[0] - o.min[0], o.max[1] - o.min[1]]),
    curr_bed_type: value(PLATES[setup.plate]), spiral_mode: value(false), timelapse_type: value(0), is_all_bbl_filament: value(false),
  });
}

/** where the program changes layer: its own marks, or else worked out from the height it prints at */
function marksOf(prog, setup) {
  const m = prog.moves; if (prog.layers.length) return prog.layers.map((l) => ({ move: l.move, z: 0 }));
  const step = setup.nozzle * 0.45, out = []; let z = -1;
  for (let i = 0; i < m.n; i++) if ((m.kind[i] === PRINT_MOVE || m.kind[i] === BLOB) && (z < 0 || m.z[i] > z + step)) { z = m.z[i]; out.push({ move: i, z }); }
  return out;
}

export function buildGcode({ text, chosen, profiles, name, sim }) {
  const prog = run(compile(text), { setup: setupFor(compile(text).print, chosen), plain: true });
  const setup = setupFor(prog.print || compile(text).print, chosen);
  if (prog.errors.length) throw new Error(`Line ${prog.errors[0].line}: ${prog.errors[0].msg}`);
  const m = prog.moves, r = sim || simulate(m, { setup }), T = r.plan.T, s = r.stats, notes = [];
  if (s.empty) throw new Error('The program prints nothing.');
  if (setup.unfit) throw new Error(`${setup.name} does not go through a 0.2 mm nozzle.`);
  const lines = prog.plain.split('\n'), at = prog.plainAt, marks = marksOf(prog, setup), own = prog.homed;

  // the first layer's footprint, for the levelling; the highest the nozzle prints
  const b = { x0: 1e9, y0: 1e9, x1: -1e9, y1: -1e9 }; let maxZ = 0, px = m.start[0], py = m.start[1];
  for (let i = 0; i < m.n; i++) { if ((m.kind[i] === PRINT_MOVE || m.kind[i] === BLOB) && m.e[i] > 0) { if (m.z[i] > maxZ) maxZ = m.z[i]; if (m.z[i] < s.firstZ + 0.05) for (const [x, y] of [[px, py], [m.x[i], m.y[i]]]) { b.x0 = Math.min(b.x0, x); b.y0 = Math.min(b.y0, y); b.x1 = Math.max(b.x1, x); b.y1 = Math.max(b.y1, y); } } px = m.x[i]; py = m.y[i]; }
  const half = setup.nozzle * 0.55, min = [Math.max(0, r2(b.x0 - half)), Math.max(0, r2(b.y0 - half))], max = [Math.min(256, r2(b.x1 + half)), Math.min(256, r2(b.y1 + half))];

  const c = settingsOf(profiles, setup), vars = templateVars(c, setup, { maxZ, layers: marks.length, min, max });
  const total = PREPARE + s.time, out = [], push = (t) => { for (const l of t.split('\n')) if (l.trim()) out.push(l.trimEnd()); };
  const free = r.runs.some((q) => q.len > 5) || s.cls[FREE] + s.cls[SIDE] > s.path * 0.03, ownAux = /^\s*(N\d+\s*)?M106\b[^;(]*P(2|10)\b/mi.test(text), ownTemp = /^\s*(N\d+\s*)?M10[49]\b/mi.test(text);

  let left = Math.ceil(total / 60), pct = 0;
  push(`; EXECUTABLE_BLOCK_START\nM73 P0 R${left}`);
  if (!own) {
    push('M201 X20000 Y20000 Z500 E5000\nM203 X1000 Y1000 Z20 E30\nM204 P20000 R5000 T20000\nM205 X9.00 Y9.00 Z3.00 E2.50\nM106 S0\nM106 P2 S0\n; FEATURE: Custom');
    push(fillTemplate(c.machine_start_gcode, vars));
    push('; MACHINE_START_GCODE_END'); push(fillTemplate(String(c.filament_start_gcode?.[0] ?? ''), vars));
    if (free) { push(`; free strands: the printer would take them for printing in the air and stop\nM1015.3 S0\nM1015.4 S0 K0 H${setup.nozzle}`); notes.push('The printer\'s own "printing in the air" and clog alarms are switched off for this print: its free strands would set them off.'); }
    push('G90\nG21\nM83\nG92 E0\nM204 S10000\nM220 S100\nM221 S100');
  } else notes.push('The program homes the printer itself, so Bambu\'s start and end code are left out.');
  if (ownAux) notes.push('The program sets the side fan itself, so Bambu\'s own steering of it is left out.');

  let k = 0, prev = 0, layer = 0, movesBefore = 0;
  const mark = (move) => {
    // the height of a layer is where it prints first
    let z = prev, i = move; const end = marks[k]?.move ?? m.n; while (i < end && !(m.kind[i] === PRINT_MOVE || m.kind[i] === BLOB)) i++; if (i < end) z = m.z[i];
    push(`; CHANGE_LAYER\n; Z_HEIGHT: ${r3(z)}\n; LAYER_HEIGHT: ${r3(Math.max(0.01, z - prev))}`); if (z > prev) prev = z;
    if (!own) {
      vars.layer_num = value(layer); vars.layer_z = float(z);
      if (ownAux) push(`M73 L${layer + 1}\nM991 S0 P${layer}`); else push(fillTemplate(c.layer_change_gcode, vars));
      if (layer === 1 && setup.first !== setup.temp && !ownTemp) push(`M104 S${setup.temp}`);
    }
    push('; FEATURE: Outer wall'); layer++;
  };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i], after = at[i] ?? m.n;
    if (/^;LAYER\b/.test(l)) { k++; if (prog.layers.length) mark(prog.layers[k - 1].move); continue; }
    if (!prog.layers.length) while (k < marks.length && after > marks[k].move) { k++; mark(marks[k - 1].move); }
    // how far it is, for the printer's screen
    if (after > movesBefore) { const t = PREPARE + (movesBefore ? T[movesBefore - 1] : 0), p = Math.min(99, Math.floor(t / total * 100)), m1 = Math.ceil((total - t) / 60); if (p !== pct || m1 !== left) { pct = p; left = m1; out.push(`M73 P${p} R${m1}`); } movesBefore = after; }
    if (/^;/.test(l)) { out.push(l); continue; }
    if (!l.trim() || l.trim() === '%') continue;
    let q = l; if (!/M\s*11[78]\b/i.test(q)) { const cut = q.indexOf(';'); let code = cut < 0 ? q : q.slice(0, cut); if (code.includes('(')) code = code.replace(/\([^)]*\)/g, ''); if (/^\s*[Nn]/.test(code)) code = code.replace(/^\s*[Nn]\d+\s*/, ''); q = (code.trimEnd() + (cut < 0 ? '' : ` ${q.slice(cut)}`)).trim(); if (/^M0*(2|30)\b/i.test(q) || !q) continue; }
    out.push(q);
  }
  if (!own) {
    push(`G90\nM83${prog.retracted > 0.1 ? '' : `\nG1 E-${setup.retract} F1800`}\nM106 S0\nM106 P2 S0\nM981 S0 P20000\n; FEATURE: Custom\n; MACHINE_END_GCODE_START`);
    push(fillTemplate(String(c.filament_end_gcode?.[0] ?? ''), vars)); push(fillTemplate(c.machine_end_gcode, vars));
  }
  push('M73 P100 R0\n; EXECUTABLE_BLOCK_END');

  const grams = s.grams, mm = s.filament;
  const head = ['; HEADER_BLOCK_START', `; BambuStudio ${STUDIO}`, `; made by Strand: ${name.replace(/[\r\n]/g, ' ')}`, `; model printing time: ${hms(s.time)}; total estimated time: ${hms(total)}`, `; total layer number: ${layer}`, `; total filament length [mm] : ${mm.toFixed(2)}`, `; total filament volume [cm^3] : ${(mm * FIL_AREA).toFixed(2)}`, `; total filament weight [g] : ${grams.toFixed(2)}`, `; filament_density: ${setup.density}`, '; filament_diameter: 1.75', `; max_z_height: ${maxZ.toFixed(2)}`, '; filament: 1', '; support_material_on_wipe_tower: 0', '; HEADER_BLOCK_END', '', '; CONFIG_BLOCK_START', ...settingsBlock(c), '; CONFIG_BLOCK_END', ''];
  return { gcode: `${head.join('\n')}\n${out.join('\n')}\n`, settings: c, setup, stats: s, layers: layer, total, min, max, maxZ, notes };
}

export async function exportPrint({ text, chosen, profiles, name = 'print', format = '3mf', thumbs = {}, sim }) {
  const title = fileName(name), g = buildGcode({ text, chosen, profiles, name: title, sim }), bytes = new TextEncoder().encode(g.gcode), notes = g.notes;
  if (format === 'gcode') return { bytes, name: `${title}.gcode`, mime: 'text/plain', notes, layers: g.layers, total: g.total };
  const st = g.stats, box = [g.min[0], g.min[1], g.max[0], g.max[1]], day = new Date().toISOString().slice(0, 10), nz = g.setup.nozzle, id = profiles.filament.filament_id || '', type = String(g.settings.filament_type?.[0] ?? 'PLA');
  const rel = (list) => `<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n${list.map(([to, i, t]) => ` <Relationship Target="${to}" Id="rel-${i}" Type="${t}"/>`).join('\n')}\n</Relationships>`;
  const meta = (o, pad) => Object.entries(o).map(([k, v]) => `${pad}<metadata key="${k}" value="${xml(v)}"/>`).join('\n');
  const pics = []; if (thumbs.big) pics.push({ name: 'Metadata/plate_1.png', data: thumbs.big }, { name: 'Metadata/plate_no_light_1.png', data: thumbs.big }, { name: 'Metadata/top_1.png', data: thumbs.big }); if (thumbs.small) pics.push({ name: 'Metadata/plate_1_small.png', data: thumbs.small });
  const files = [
    { name: '[Content_Types].xml', data: '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n <Default Extension="png" ContentType="image/png"/>\n <Default Extension="gcode" ContentType="text/x.gcode"/>\n</Types>' },
    { name: '_rels/.rels', data: rel([['/3D/3dmodel.model', 1, 'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel'], ...(thumbs.big ? [['/Metadata/plate_1.png', 2, 'http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail'], ['/Metadata/plate_1.png', 4, 'http://schemas.bambulab.com/package/2021/cover-thumbnail-middle']] : []), ...(thumbs.small ? [['/Metadata/plate_1_small.png', 5, 'http://schemas.bambulab.com/package/2021/cover-thumbnail-small']] : [])]) },
    { name: '3D/3dmodel.model', data: `<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">\n <metadata name="Application">BambuStudio-${STUDIO}</metadata>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n <metadata name="CreationDate">${day}</metadata>\n <metadata name="Description">Made by Strand</metadata>\n <metadata name="ModificationDate">${day}</metadata>\n <metadata name="Title">${xml(title)}</metadata>\n <resources>\n </resources>\n <build/>\n</model>` },
    ...pics,
    { name: 'Metadata/plate_1.gcode', data: bytes }, { name: 'Metadata/plate_1.gcode.md5', data: md5(bytes).toUpperCase() },
    { name: 'Metadata/plate_1.json', data: JSON.stringify({ bbox_all: box, bbox_objects: [{ area: r2((box[2] - box[0]) * (box[3] - box[1])), bbox: box, id: 1, layer_height: r3(st.firstZ), name: title }], bed_type: BED[g.setup.plate][1], filament_colors: [COLOUR], filament_ids: [0], first_extruder: 0, first_layer_time: 0, is_seq_print: false, nozzle_diameter: nz, version: 2 }) },
    { name: 'Metadata/_rels/model_settings.config.rels', data: rel([['/Metadata/plate_1.gcode', 1, 'http://schemas.bambulab.com/package/2021/gcode']]) },
    { name: 'Metadata/model_settings.config', data: `<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <plate>\n${meta({ plater_id: 1, plater_name: title, locked: 'false', filament_map_mode: 'Auto For Flush', filament_maps: 1, filament_volume_maps: 0, gcode_file: 'Metadata/plate_1.gcode', ...(thumbs.big ? { thumbnail_file: 'Metadata/plate_1.png', thumbnail_no_light_file: 'Metadata/plate_no_light_1.png', top_file: 'Metadata/top_1.png' } : {}), pattern_bbox_file: 'Metadata/plate_1.json' }, '    ')}\n  </plate>\n</config>` },
    { name: 'Metadata/project_settings.config', data: JSON.stringify(g.settings, Object.keys(g.settings).sort(), 4) },
    { name: 'Metadata/filament_sequence.json', data: '{"plate_1":{"nozzle_sequence":[0],"optimal_assignment":[0],"sequence":[1]}}' },
    { name: 'Metadata/slice_info.config', data: `<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <header>\n    <header_item key="X-BBL-Client-Type" value="slicer"/>\n    <header_item key="X-BBL-Client-Version" value="${STUDIO}"/>\n  </header>\n  <plate>\n${meta({ index: 1, extruder_type: 0, nozzle_volume_type: 0, printer_model_id: profiles.model_id, nozzle_diameters: nz, timelapse_type: 0, prediction: Math.round(g.total), weight: st.grams.toFixed(2), pause_count: 0, first_layer_time: '0.000000', outside: 'false', support_used: 'false', label_object_enabled: 'false', support_material_on_wipe_tower: 'false', enable_filament_dynamic_map: 'false', has_filament_switcher: 'false', multi_nozzle_diameter_mode: 0, filament_maps: 1, limit_filament_maps: 0 }, '    ')}\n    <object identify_id="1" name="${xml(title)}" skipped="false" />\n    <filament id="1" tray_info_idx="${xml(id)}" type="${xml(type)}" color="${COLOUR}" used_m="${(st.filament / 1000).toFixed(2)}" used_g="${st.grams.toFixed(2)}" group_id="0" nozzle_diameter="${nz.toFixed(2)}" volume_type="Standard" used_for_object="true" used_for_support="false" directly_used="true" total_load_time="26.00" total_unload_time="0.00"/>\n    <nozzle id="0" extruder_id="1" nozzle_diameter="${nz}" volume_type="Standard"/>\n    <layer_filament_lists>\n      <layer_filament_list filament_list="0" layer_ranges="0 ${Math.max(0, g.layers - 1)}" />\n    </layer_filament_lists>\n  </plate>\n</config>` },
  ];
  return { bytes: await zip(files), name: `${title}.gcode.3mf`, mime: 'application/vnd.ms-package.3dmanufacturing-3dmodel+xml', notes, layers: g.layers, total: g.total };
}

