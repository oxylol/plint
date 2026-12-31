// Everything that takes time runs here: designs, the program, the simulation, his models and the file for the printer.
import { compile, run } from './core/gcode.js';
import { simulate, plan } from './core/sim.js';
import { findings, facts, reportText } from './core/report.js';
import { quickBeads, viewData, buffersOf, inspect } from './core/view.js';
import { setupFor } from './core/machine.js';
import { generate } from './gen/index.js';
import { ready } from './gen/slicer.js';
import { readSTL, readOBJ, read3MF, bounds } from './gen/mesh.js';
import { unzip } from './zip.js';
import { exportPrint } from './export.js';

const meshes = new Map(); let last = null;   // the newest full simulation, for questions about it
const MAX_MOVES = 3_000_000;

function setupOf(text, chosen) { return setupFor(compile(text.slice(0, 20000)).print, chosen); }

const jobs = {
  async generate({ design, params, chosen, quick }) {
    await ready();
    const setup = setupFor({}, chosen), p = { ...params };
    if (design === 'model') p.mesh = p.mesh ? meshes.get(p.mesh.id) ?? null : null;
    if (p.mesh === null && params.mesh) throw new Error(`Open ${params.mesh.name || 'the model'} again: its file is not loaded here.`);
    const g = generate(design, p, setup); if (g.params.mesh) g.params.mesh = params.mesh;
    return { ...(await jobs.program({ text: g.text, chosen, quick })), notes: g.notes, params: g.params, text: g.text };
  },
  async program({ text, chosen, quick }) {
    const t0 = performance.now(), prog0 = compile(text), setup = setupFor(prog0.print, chosen), prog = run(prog0, { setup, limits: { moves: MAX_MOVES } });
    const m = prog.moves;
    if (quick) { const pl = plan(m), v = viewData(m, pl, quickBeads(m, pl, setup), prog); return { view: v, setup, quick: true, errors: prog.errors, ms: performance.now() - t0 }; }
    const r = simulate(m, { setup }), list = findings(r, prog, { setup });
    last = { prog, r, setup, text, list, chosen: JSON.stringify(chosen) };
    return { view: viewData(m, r.plan, r.beads, prog), setup, errors: prog.errors, findings: list, facts: facts(r, prog, { setup }), report: reportText(r, prog, { setup }, list), macro: prog0.macro, homed: prog.homed, freeMax: r.stats.maxFree, ms: performance.now() - t0 };
  },
  async inspect(q) { if (!last) return { text: 'Nothing has been simulated yet.' }; return { text: inspect(last.prog, last.r, { setup: last.setup }, q) ?? reportText(last.r, last.prog, { setup: last.setup }, last.list) }; },
  async mesh({ id, name, buf }) {
    const ext = name.toLowerCase().split('.').pop(); let tri;
    if (ext === 'stl') tri = readSTL(buf); else if (ext === 'obj') tri = readOBJ(buf); else if (ext === '3mf') tri = read3MF(await unzip(new Uint8Array(buf), (n) => /\.model$/i.test(n))); else throw new Error('That is not an STL, OBJ or 3MF file.');
    for (const v of tri) if (!Number.isFinite(v)) throw new Error('The file has broken numbers in it.');
    meshes.set(id, { id, name, tri }); const b = bounds(tri);
    return { id, name, triangles: tri.length / 9, size: [b[3] - b[0], b[4] - b[1], b[5] - b[2]] };
  },
  // the simulation at hand is used again when it is of the same program
  async export(q) { return exportPrint({ ...q, sim: last?.text === q.text && last.chosen === JSON.stringify(q.chosen) ? last.r : undefined }); },
};
export { setupOf };

self.onmessage = async ({ data }) => {
  try { const out = await jobs[data.type](data); self.postMessage({ id: data.job, out }, [...(out.view ? buffersOf(out.view) : []), ...(out.bytes ? [out.bytes.buffer] : [])]); } catch (e) { self.postMessage({ id: data.job, error: e.message || String(e), kind: e.name }); }
};
