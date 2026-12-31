// Every example must run through the simulator without a fault or a warning.
import { readFileSync } from 'node:fs';
import { compile, run } from '../public/js/core/gcode.js';
import { simulate } from '../public/js/core/sim.js';
import { findings, reportText } from '../public/js/core/report.js';
import { setupFor } from '../public/js/core/machine.js';
import { check, done } from './lib.mjs';
const dir = new URL('../public/examples/', import.meta.url), list = JSON.parse(readFileSync(new URL('list.json', dir)));
for (const { id } of list.filter((x) => !process.argv[2] || x.id === process.argv[2])) {
  const text = readFileSync(new URL(`${id}.gcode`, dir), 'utf8'), prog = compile(text), setup = setupFor(prog.print), out = run(prog, { setup }), r = simulate(out.moves, { setup }), f = findings(r, out, { setup });
  console.log(`— ${id}: ${text.length} letters, ${text.split('\n').length} lines\n${reportText(r, out, { setup }, f)}`);
  check(`${id}: no fault, no warning`, !f.some((x) => x.level !== 'note'), f.filter((x) => x.level !== 'note').map((x) => `${x.title} ${x.text}`).join(' | '));
  check(`${id}: short enough to read`, text.length < 5200, text.length);
}
done('examples');
