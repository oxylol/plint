// A stand-in for Claude, for the page's own checks (MOCK_CLAUDE=1): the same stream as the real one, no key, no cost.
// What it does hangs on a word in the message: make, fix, change, look, generator, slow, fail, cut, refuse; else it only talks.
import { readFileSync } from 'node:fs';
const nap = (ms) => new Promise((ok) => setTimeout(ok, ms));
const example = (id) => readFileSync(new URL(`../public/examples/${id}.gcode`, import.meta.url), 'utf8');
const BAD = '; Two posts and a strand that starts in the air\n;PRINT material=PLA nozzle=0.4\nBEAD W0.6 H0.2\n;LAYER\nG0 X120 Y120 F9000\nG0 Z0.2 F1200\nG1 X140 E[BEAD] F1800\nG1 Y124 E[BEAD]\nG1 X120 E[BEAD]\nBEAD D0.5\nG0 Z8 F1200\nG0 X100 Y100 F9000\nG1 X130 Y100 E[BEAD] F240\nG0 Z20 F1200\n';

export async function mockStream(body, send) {
  const M = body.messages, real = (m) => m.role === 'user' && (typeof m.content === 'string' || m.content.some((c) => c.type === 'text'));
  let k = M.length - 1; while (k > 0 && !real(M[k])) k--;
  const words = (typeof M[k].content === 'string' ? M[k].content : M[k].content.filter((c) => c.type === 'text').map((c) => c.text).join('\n')).split('</printer_state>').pop().toLowerCase();
  const round = M.slice(k + 1).filter((m) => m.role === 'assistant').length, content = [], model = body.model || 'mock'; let i = 0;
  send({ t: 'start', model });
  const part = async (type, extra, text, size = 40, ms = 4) => { send({ t: 'block', i, type, ...extra }); for (let a = 0; a < text.length; a += size) { send({ t: 'delta', i, v: text.slice(a, a + size) }); if (ms) await nap(ms); } send({ t: 'stop', i }); i++; };
  const think = async (t) => { await part('thinking', {}, t); content.push({ type: 'thinking', thinking: t, signature: 'x' }); };
  const say = async (t) => { await part('text', {}, t); content.push({ type: 'text', text: t }); };
  const use = async (name, input, ms) => { const id = `toolu_${k}_${round}_${i}`; await part('tool_use', { name, id }, JSON.stringify(input), 60, ms); content.push({ type: 'tool_use', id, name, input }); };
  const end = (stop_reason) => send({ t: 'final', message: { model, content, stop_reason, stop_details: null, usage: { input_tokens: 900, output_tokens: 1200, cache_read_input_tokens: 6000, cache_creation_input_tokens: 2000 } } });
  if (words.includes('fail')) { await nap(50); return send({ t: 'error', kind: 'rate', message: 'Too much at once for the API: try again in 20 s.' }); }
  if (words.includes('refuse')) { return end('refusal'); }
  if (words.includes('slow')) { await think('Waiting.'); for (let q = 0; q < 200; q++) { send({ t: 'ping' }); await nap(100); } await say('That took a while.'); return end('end_turn'); }
  if (words.includes('cut')) { await use('write_program', { title: 'Cut short', gcode: example('twist').slice(0, 900) }); return end('max_tokens'); }
  if (words.includes('fix')) {
    if (round === 0) { await think('A strand between two posts.'); await say('I will write it first and see what the simulator says.'); await use('write_program', { title: 'Hanging strand', gcode: BAD }); return end('tool_use'); }
    if (round === 1) { await use('edit_program', { edits: [{ old: 'G0 Z8 F1200\nG0 X100 Y100 F9000\nG1 X130 Y100 E[BEAD] F240', new: 'G0 X130 Y124 Z0.6 F1200\nG1 X130 Y124 Z4 E[BEAD] F180\nG4 P800' }] }); return end('tool_use'); }
    await say('The strand now stands on the plate. **3.4 mm** tall, held at its foot; a test print shows whether it stays upright.'); return end('end_turn');
  }
  if (words.includes('change')) { if (round === 0) { await use('edit_program', { edits: [{ old: '#<tall>=80', new: '#<tall>=40' }] }); return end('tool_use'); } await say('Half as tall now.'); return end('end_turn'); }
  if (words.includes('look')) { if (round === 0) { await use('view_print', { views: ['iso', 'top'], show: 'support' }); await use('inspect_print', { what: 'layers', limit: 5 }); return end('tool_use'); } await say('It looks the way it should.'); return end('end_turn'); }
  if (words.includes('generator')) { if (round === 0) { await use('run_generator', { design: 'ripple', params: { waves: 30, height: 40, depth: 1.5 } }); return end('tool_use'); } await say('Made with Ripple: 30 waves a turn, 40 mm tall. The sliders are yours.'); return end('end_turn'); }
  if (words.includes('make')) { if (round === 0) { await think('A star with five points, twisted.\n\nOne line all the way.'); await use('write_program', { title: 'Twisted star', gcode: example('twist') }, 60); return end('tool_use'); } await say('A **twisted star**, 80 mm tall, one line all the way.\n\n- 11 g\n- 42 min\n\nEvery strand lies on the one below. Whether it stays on the bed only a print can tell.'); return end('end_turn'); }
  await say(`I have ${words.includes('log') || JSON.stringify(M[k]).includes('<log>') ? 'your log' : 'no log'} and ${M.length} messages.`); return end('end_turn');
}
