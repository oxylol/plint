// What Claude can do in Strand. The list of designs is made from the generator itself, so the two cannot drift apart.
import { DESIGNS, FAMILIES, paramsOf } from '../public/js/gen/index.js';
import { setupFor } from '../public/js/core/machine.js';

const n = (v) => +Number(v).toFixed(3);
const one = (q) => (q.kind === 'image' ? `${q.id} (the user's picture: only they can open one)` : q.kind === 'mesh' ? `${q.id} (the user's model file: only they can open one)`
  : q.choices ? `${q.id}=${Object.keys(q.choices).join('|')} [${q.def}]` : `${q.id} ${n(q.min)}..${n(q.max)}${q.unit ? ` ${q.unit}` : ''} [${n(q.def)}]`);
export const catalogue = () => Object.entries(FAMILIES).map(([f, name]) => `${name}:\n${DESIGNS.filter((d) => d.family === f).map((d) => `- ${d.id}: ${d.about}\n  ${paramsOf(d, setupFor()).map(one).join(', ')}`).join('\n')}`).join('\n');

const tool = (name, description, properties, required) => ({ name, description, input_schema: { type: 'object', properties, required, additionalProperties: false } });
export const TOOLS = [
  { ...tool('write_program', 'Writes a whole new program into the editor, in place of the one there (the old one stays as a version). The user sees every line as you write it. The app then runs it and answers with the simulator\'s report. Use loops and variables for anything over a few hundred lines.', {
    title: { type: 'string', description: 'What it is, in two to five words' },
    gcode: { type: 'string', description: 'The whole program. No start or end code of the printer, no code fences.' },
  }, ['title', 'gcode']), eager_input_streaming: true },
  { ...tool('edit_program', 'Changes parts of the program in the editor. Every `old` must be in the program exactly once, letter for letter; take enough lines with it. The edits are made in order. Answers with the simulator\'s report. Better than writing the program again when only some of it changes.', {
    edits: { type: 'array', description: 'What to change', items: { type: 'object', properties: { old: { type: 'string', description: 'The text as it stands now' }, new: { type: 'string', description: 'What to put in its place; empty takes it away' } }, required: ['old', 'new'], additionalProperties: false } },
  }, ['edits']), eager_input_streaming: true },
  tool('read_program', 'Reads lines of the program in the editor, numbered. Needed only when the program was too long to come with the message.', { from: { type: 'integer', description: 'First line, 1 is the first' }, to: { type: 'integer', description: 'Last line; at most 600 lines at a time' } }, ['from', 'to']),
  tool('inspect_print', 'Looks closer at the last simulation. summary: the report again. air: every strand that lies free, with its ends, its angle, whether each end is held, speed and fan. hits: every place where the nozzle or the head touches plastic, and by how much. layers: one row a layer with height, length, seconds. moves: every move of a range of lines, with what the strand lies on.', {
    what: { type: 'string', enum: ['summary', 'air', 'hits', 'layers', 'moves'] }, from: { type: 'integer', description: 'moves: first line' }, to: { type: 'integer', description: 'moves: last line' }, limit: { type: 'integer', description: 'air, hits, layers: how many rows at most' },
  }, ['what']),
  tool('view_print', 'Takes pictures of the simulated print. Look when the shape matters (a new form, a texture, a lattice), not after every small change.', {
    views: { type: 'array', items: { type: 'string', enum: ['iso', 'front', 'side', 'back', 'left', 'top', 'below'] }, description: 'One to three directions' },
    show: { type: 'string', enum: ['plain', 'speed', 'flow', 'fan', 'support', 'height'], description: 'plain: as it looks. support: strands with nothing under them are brightest. The others: brighter is more.' },
    z: { type: 'number', description: 'Cut the print off at this height (mm), to look inside' },
    near: { type: 'array', items: { type: 'number' }, description: 'X, Y, Z of a point to look at from close by (about 25 mm across)' },
  }, ['views']),
  tool('run_generator', `Makes a program with one of Strand's own designs instead of writing it, and sets the user's controls to match so they can go on by hand. Good when what the user asks for is one of these; write the G-code yourself when it is not. Values left out keep their default [in brackets]; when the design is already open, they keep what the user has set. Answers with the report.\n${catalogue()}`, {
    design: { type: 'string', enum: DESIGNS.map((d) => d.id) }, params: { type: 'object', description: 'Values by name' },
  }, ['design', 'params']),
];
TOOLS[5].input_schema.properties.params.additionalProperties = true;
