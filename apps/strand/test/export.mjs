// The file for the printer against Bambu Studio's own: the same six prints sliced by Bambu Studio 2.9.2 for the P2S are in
// data/strand/genuine.json (start, layer and end code as it filled them in, and its settings). Not in git: that code is Bambu's.
// node test/export.mjs [-v]   DATA=/data
import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fillTemplate, value } from '../public/js/template.js';
import { md5 } from '../public/js/md5.js';
import { unzip, crc32 } from '../public/js/zip.js';
import { buildGcode, exportPrint, settingsOf, settingsBlock, templateVars } from '../public/js/export.js';
import { setupFor } from '../public/js/core/machine.js';
import { compile, run } from '../public/js/core/gcode.js';
import { generate } from '../public/js/gen/index.js';
import { check, near, done } from './lib.mjs';
const V = process.argv.includes('-v'), dir = process.env.DATA || new URL('../../../data/strand', import.meta.url).pathname;

// the template language by itself
const T = (s, v = {}) => fillTemplate(s, Object.fromEntries(Object.entries(v).map(([k, x]) => [k, value(x)])));
check('a number', T('Z{+0.0} {-0.02} {12/2.4053*60}') === 'Z0 -0.02 299.339', T('Z{+0.0} {-0.02} {12/2.4053*60}'));
check('whole numbers divide whole', T('{7/2} {7/2.0} {a/b}', { a: 9, b: 2 }) === '3 3.5 4');
check('if, elsif, else', T('{if a > 2}x{elsif a == 2}y{else}z{endif}', { a: 2 }) === 'y' && T('{if a > 2}x{elsif a == 3}y{else}z{endif}', { a: 0 }) === 'z');
check('nested, the unknown in a branch not taken', T('{if 0 > 1}{if nope}x{endif}{else}{if t == "PLA" && !(1 > 2)}ok{endif}{endif}', { t: 'PLA' }) === 'ok');
{ let e = null; try { await exportPrint({ text: ';PRINT material=PLA nozzle=0.4\nBEAD W0.5 H0.2\nG0 X10 Y10 Z0.2 F9000\nG1 X50 E[BEAD] F1800\nG1 X[#nope] E1\n', chosen: {}, profiles: {}, name: 'x', format: 'gcode' }); } catch (x) { e = x; } check('a program with a mistake is not exported', /Line 5/.test(e?.message || ''), e?.message); }
check('brackets', T('S[a]A {b[i]} {max(1, 2.5)}', { a: 0, b: ['4', '5'], i: 1 }) === 'S0A 5 2.5');
for (const [name, s] of [['an unknown name', '{nope}'], ['no endif', '{if 1 > 0}x'], ['garbage', '{1 $ 2}']]) { let e = null; try { T(s); } catch (x) { e = x; } check(`${name} is an error`, !!e); }
for (const n of [0, 1, 55, 56, 63, 64, 65, 1000, 100000]) { const u = Uint8Array.from({ length: n }, (_, i) => (i * 7 + 3) & 255); check(`md5 of ${n} bytes`, md5(u) === createHash('md5').update(u).digest('hex')); }

const profPath = `${dir}/profiles.json`;
if (!existsSync(profPath)) { console.log('  (no profiles.json: the rest is not checked)'); done('export'); process.exit(); }
const all = JSON.parse(readFileSync(profPath, 'utf8'));
const profilesFor = (s) => ({ model_id: all.model_id, commit: all.commit, machine: all.machines[s.nozzle], process: all.processes[s.nozzle], filament: all.filaments[s.nozzle][s.profile] });

// our filled-in templates against Bambu's, line by line
const lines = (t) => t.split('\n').map((l) => l.trimEnd()).filter((l) => l.trim());
const same = (name, a, b) => { const n = Math.max(a.length, b.length), bad = []; for (let i = 0; i < n; i++) if ((a[i] ?? '').trim() !== (b[i] ?? '').trim()) bad.push(`${i}: ours "${a[i]}" Bambu "${b[i]}"`); check(`${name}: ${b.length} lines`, !bad.length, `${bad.length} differ: ${bad.slice(0, 5).join(' | ')}`); };
if (existsSync(`${dir}/genuine.json`)) for (const [n, g] of Object.entries(JSON.parse(readFileSync(`${dir}/genuine.json`, 'utf8')))) {
  // Bambu Studio was given the 0.4 nozzle's filament there too
  const setup = setupFor({}, { material: g.material, nozzle: g.nozzle, plate: g.plate }), prof = { ...profilesFor(setup), filament: all.filaments['0.4'][setup.profile] }, c = settingsOf(prof, setup), [x, y, i, j] = g.box;
  const minutes = (a) => a.filter((l, k) => !(/^M73 P\d+ R\d+$/.test(l) && !(l === 'M73 P100 R0' && k < 9))); // Bambu's progress lines, put in between
  const v = templateVars(c, setup, { maxZ: g.maxZ, layers: g.layers, min: [x, y], max: [x + i, y + j] });
  const s = lines(fillTemplate(c.machine_start_gcode, v)), at = g.start.findIndex((l) => l === s[0]);
  same(`${n}: start`, s, minutes(g.start.slice(at)));
  g.layer.forEach((l, k) => { v.layer_num = value(k === g.layer.length - 1 ? g.layers - 1 : k); same(`${n}: layer ${v.layer_num.v + 1}`, lines(fillTemplate(c.layer_change_gcode, v)), l.code); });
  // the genuine end has Bambu's finish on it
  same(`${n}: end`, lines(fillTemplate(c.machine_end_gcode, v)), minutes(g.end));
  // the settings
  const block = Object.fromEntries(settingsBlock(c).map((l) => { const m = /^; (\S+) = ([\s\S]*)$/.exec(l); return [m[1], m[2]]; }));
  const off = Object.keys(block).filter((k) => k in g.config && block[k] !== g.config[k]), extra = Object.keys(block).filter((k) => !(k in g.config)), miss = Object.keys(g.config).filter((k) => !(k in block));
  if (V) { console.log(n, 'missing', miss.join(' ')); console.log(n, 'differ', off.map((k) => `${k}: ${block[k].slice(0, 40)} | ${g.config[k].slice(0, 40)}`)); console.log('extra', extra.join(' ')); console.log('missing', miss.length); }
  const ex2 = Object.keys(c).filter((k) => !(k in g.project)); if (V) console.log('extra in json', ex2.join(' '));
  const known = new Set(['filament_colour', 'extruder_offset', ...(n === 'pla02' ? ['extruder_nozzle_diameter'] : [])]);
  check(`${n}: settings as Bambu's`, off.every((k) => known.has(k)), off.filter((k) => !known.has(k)).map((k) => `${k}: ${block[k].slice(0, 40)} | ${g.config[k].slice(0, 40)}`).join(' ; '));
  check(`${n}: no setting Bambu Studio does not know`, !extra.length && !ex2.length, [...extra, ...ex2].join(' '));
}

// whole files: what the printer gets must move exactly as what was simulated
const PRINTS = {
  vase: ['vase', { height: 70 }, {}], arc: ['arc', {}, {}], wire: ['wire', {}, { material: 'PETG' }], blobs: ['blobs', {}, {}], plate: ['plate', {}, { plate: 'smooth' }], fine: ['ripple', { height: 8 }, { nozzle: 0.2 }],
  loops: [null, `;PRINT material=PLA-MATTE temp=205
; a ring with a macro
#<r>=30
BEAD W0.45 H0.2
N10 G0 X[128+#<r>] Y128 Z0.2 F9000 (go there)
#1=0
WHILE [#1 LT 5] DO1
G3 I[0-#<r>] E[BEAD] F1800
#1=#1+1
G91
G0 Z0.2
G90
END1
M106 P2 S90
M30`, {}],
  whole: [null, 'G28\nM104 S215\nG90\nM83\nG0 X100 Y100 Z0.2 F6000\nG1 X150 E3 F1200\nG1 Y150 E3\nM400', {}],
};
const { writeFileSync } = await import('node:fs');
for (const [n, [design, params, chosen]] of Object.entries(PRINTS)) {
  const setup0 = setupFor({}, chosen), text = design ? generate(design, params, setup0).text : params;
  const prog = run(compile(text), { setup: setupFor(compile(text).print, chosen) }), setup = setupFor(compile(text).print, chosen), profiles = profilesFor(setup);
  const f = await exportPrint({ text, chosen, profiles, name: `Tést <${n}>/&`, thumbs: {} }), zipped = await unzip(f.bytes);
  const g = new TextDecoder().decode(zipped['Metadata/plate_1.gcode']);
  check(`${n}: the sum beside the G-code`, new TextDecoder().decode(zipped['Metadata/plate_1.gcode.md5']) === createHash('md5').update(zipped['Metadata/plate_1.gcode']).digest('hex').toUpperCase());
  check(`${n}: a name any system takes`, f.name === `Test ${n}.gcode.3mf`, f.name);
  const body = g.includes('; MACHINE_START_GCODE_END') ? g.slice(g.indexOf('; MACHINE_START_GCODE_END'), g.indexOf('; MACHINE_END_GCODE_START')) : g.slice(g.indexOf('; EXECUTABLE_BLOCK_START'));
  check(`${n}: nothing of the macro language is left`, !/^[^;\n]*(#|\[|WHILE|BEAD|GOTO)/m.test(body), (/^[^;\n]*(#|\[|WHILE|BEAD|GOTO).*$/m.exec(body) || [])[0]);
  const again = run(compile(body), { setup }), A = prog.moves, B = again.moves;
  check(`${n}: it can be read back`, !again.errors.length, again.errors.map((e) => `${e.line} ${e.msg}`)[0]);
  // the wrapping adds one pull at the end; every move of the program is there, in place, with its filament and its speed
  let worst = 0, k = 0; const added = B.n - A.n;
  for (; k < A.n; k++) worst = Math.max(worst, Math.abs(A.x[k] - B.x[k]), Math.abs(A.y[k] - B.y[k]), Math.abs(A.z[k] - B.z[k]), Math.abs(A.e[k] - B.e[k]) * 10, Math.abs(A.f[k] - B.f[k]) / 10, A.kind[k] === B.kind[k] ? 0 : 9);
  check(`${n}: ${A.n} moves, the same ones`, added >= 0 && added <= 1 && worst < 0.0021, { added, worst });
  if (n !== 'whole') { check(`${n}: Bambu's start and end are round it`, /^G28 X T300|^\s*G28 X T300/m.test(g) && /M620 S65535/.test(g)); check(`${n}: a layer line for every layer`, (g.match(/^M991 S0 P\d+ ?;?.*$/gm) || []).length - 1 + 1 >= f.layers && f.layers >= 1, [f.layers]); } else check('whole: left as it is', !/M620/.test(g.slice(g.indexOf('; EXECUTABLE_BLOCK_START'))));
  { const off = ['arc', 'wire', 'fine'].includes(n); check(`${n}: the air alarm ${off ? 'off' : 'as Bambu has it'}`, /free strands: the printer/.test(body) === off, f.notes); }
  check(`${n}: no M30 before the end code`, !/^M0*(2|30)\b/m.test(body));
  if (V) console.log(n, f.name, f.bytes.length, f.layers, 'layers', Math.round(f.total / 60), 'min', f.notes);
  if (process.env.OUT) writeFileSync(`${process.env.OUT}/${n}.gcode.3mf`, f.bytes);
}
done('export');
