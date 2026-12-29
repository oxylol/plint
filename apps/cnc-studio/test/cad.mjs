// Fusion and DXF files: what Claude gets of them (model/cad.js), the guard on a Fusion shape, and cad/read.py itself.
// node test/cad.mjs   (the reader part needs Python with cad/requirements.txt: it is skipped without, and runs in the
// app's own image: docker run --rm -v "$PWD":/app -w /app plint/cnc-studio:local node test/cad.mjs)
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { designBrief, designInline, readDesign, isFusionFile, isDxfFile } from '../public/js/model/cad.js';
import { brokenBodies, isModelFile } from '../public/js/model/model.js';

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };

ok(isModelFile('Part v3.F3D') && isModelFile('a.f3z') && isFusionFile('a.f3z') && !isModelFile('a.dxf') && isDxfFile('A.DXF'), 'F3D and F3Z are models, DXF is a drawing');

const many = Array.from({ length: 900 }, (_, i) => ({ name: `d${i + 1}`, line: `d${i + 1} = ${i} mm   [Linear Dimension-2]` }));
const fusion = { kind: 'fusion', name: 'Bracket v3.f3d', summary: '1 visible body.', sections: [{ id: 'parameters', title: 'Parameters', items: [{ name: 'bore', line: 'bore = 12 mm' }, ...many] }, { id: 'cam', title: 'CAM', items: [{ name: 'Adaptive1', line: '“Adaptive1” T2', text: '“Adaptive1” T2\nmaximumStepdown = 3' }] }] };
const dxf = { kind: 'dxf', name: 'plate.dxf', summary: '80 × 60 mm.', sections: [{ id: 'contours', title: 'Contours', items: [{ name: 'Contour 1', line: 'Contour 1: closed', text: 'Contour 1: closed\n  start (0, 0)' }] }] };
{
  ok(/parameters \(901\), cam \(1\)/.test(designBrief(fusion)), 'the short text names the sections and their sizes');
  ok(designInline(dxf).includes('start (0, 0)'), 'a small drawing goes along whole');
  const t = designInline(fusion, true, 5000);
  ok(t.length < 6000 && /read_cad_file/.test(t) && t.includes('bore = 12 mm'), `a large one is cut and says where the rest is (${t.length} characters)`);
  ok(!/read_cad_file/.test(designInline(fusion, false)) && !/read_cad_file/.test(designBrief(fusion, false)), 'without the tool (Iteration 2 off) it is not mentioned');
  const both = [fusion, dxf];
  ok(readDesign(both, { section: 'parameters', item: 'bore' }).text === '[parameters] bore = 12 mm', 'one parameter by name');
  ok(readDesign(both, { item: 'maximumstepdown' }).text.includes('= 3'), 'text inside an entry finds it');
  ok(readDesign(both, { section: 'contours' }).text.includes('plate.dxf'), 'a section is found in the file that has it');
  const a = readDesign(both, { section: 'parameters' }, 4000), next = Number(/from (\d+)/.exec(a.text)?.[1]);
  ok(next > 10 && readDesign(both, { section: 'parameters', from: next }, 4000).text.includes(`d${next - 1} =`), `a long section goes on where it stopped (${next})`);
  const big = { kind: 'fusion', name: 'big.f3d', summary: '', sections: [{ id: 'sketches', title: 'S', items: [{ name: 'Sketch 1', line: 'Sketch 1: 3000 lines', text: ['Sketch 1: 3000 lines', ...Array.from({ length: 3000 }, (_, i) => `line ${i}`)].join('\n') }] }] };
  let at = 1, seen = [], calls = 0;
  while (at && calls++ < 20) { const t = readDesign([big], { section: 'sketches', item: 'Sketch 1', from: at }, 8000).text; seen.push(...t.split('\n').filter((l) => /^line \d+$/.test(l))); at = Number(/from (\d+)\.$/.exec(t)?.[1]); }
  ok(seen.length === 3000 && seen[2999] === 'line 2999' && calls > 2, `a long entry can be read to its end, page by page (${calls} calls)`);
  ok(readDesign([], {}).error && readDesign(both, { file: 'nope' }).error && readDesign(both, { section: 'texts' }).error && readDesign(both, { item: 'zzz' }).error, 'nothing there: an error that says what there is');
}
{
  const cube = (o = 0) => ({ open: o, attributes: { position: { array: Float32Array.from([0, 0, 0, 10, 10, 10]) } } });
  const b = { name: 'Part', solids: 1, min: [0, 0, 0], max: [10, 10, 10] };
  ok(brokenBodies({ meshes: [cube()] }, [b]) === '', 'a closed body of the right size passes');
  ok(/Part did not/.test(brokenBodies({ meshes: [cube(3)] }, [b])) && /Part did not/.test(brokenBodies({ meshes: [cube()] }, [{ ...b, max: [10, 10, 11] }])) && /only 1 of 2/.test(brokenBodies({ meshes: [cube()] }, [b, b])), 'an open, a short and a missing body are refused');
}

const PY = process.env.PYTHON || 'python3';
if (spawnSync(PY, ['-I', '-c', 'import buildf3d, ezdxf']).status !== 0) console.log('skip the reader: no Python with cad/requirements.txt here');
else {
  const path = (f) => new URL(`cad/${f}`, import.meta.url).pathname;
  const read = (name, file) => JSON.parse(spawnSync(PY, ['-I', new URL('../cad/read.py', import.meta.url).pathname, file, name], { maxBuffer: 1e9 }).stdout);
  const junk = (text) => { const f = join(mkdtempSync(join(tmpdir(), 'cad-')), 'f'); writeFileSync(f, text); return f; };
  for (const f of ['plate.dxf', 'plate_in.dxf']) { // the same plate, drawn in mm and in inches
    const d = read(f, path(f));
    const all = d.design.sections.flatMap((s) => s.items.map((i) => i.text || i.line)).join('\n');
    ok(/closed, 8 step\(s\), X0\.\.80 Y0\.\.60/.test(all), `${f}: loose lines and arcs join into one outline of 80 × 60`);
    ok(all.includes('line to (75, 0)\n  arc CCW R5 centre (75, 5) to (80, 5)\n  line to (80, 55)'), `${f}: in travelling order, arcs with direction`);
    ok(all.includes('4× Ø6.6, layer HOLES: (10, 10) (10, 50) (70, 10) (70, 50)') && all.includes('Ø8, layer HOLES: (40, 30)'), `${f}: holes from blocks, and one drawn mirrored`);
    ok(all.includes('linear 80 ±0.1') && all.includes('4x Ø6.6 H7') && all.includes('Plåt 5 mm, S355'), `${f}: tolerance, fit and text`);
    ok(/HIDDEN/.test(d.design.summary) && d.svg?.includes('<svg'), `${f}: a layer that is off is left out and named; a picture comes along`);
  }
  ok(/DWG/.test(read('a.dxf', junk('AC1032xxxx')).error) && read('a.f3d', junk('nonsense')).error && read('a.dxf', junk('nonsense')).error, 'a DWG or a broken file gives an error, not a crash');
}
console.log(fails ? `${fails} failed` : 'all ok');
process.exit(fails ? 1 : 0);
