// Managed Agents session events -> the chat's NDJSON protocol (agent/relay.js). node test/agent-relay.mjs
// Replays the real event streams the CP1-A spike recorded (test/fixtures/agent, previews on) and synthesized
// ones for what the spike could not produce (shed previews, refusal, budget, errors, termination).
import { readFileSync } from 'node:fs';
import { createRelay } from '../agent/relay.js';

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };

const fx = (name) => JSON.parse(readFileSync(new URL(`./fixtures/agent/${name}`, import.meta.url), 'utf8'));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const idx = (events, id) => events.findIndex((e) => e.id === id);

// Feed events through a relay. `sends`: [{ after, ids }]: relay.expect(ids) is called after event number `after`
// has been fed (-1 = before the first event), as agent.js does with the ids each events.send returned.
function replay(events, { model = 'claude-haiku-5-5', sends = [] } = {}) {
  const r = createRelay({ model });
  const out = [];
  const perEvent = [];
  let doneAt = -1;
  let afterDone = 0;
  for (const s of sends) if (s.after < 0) r.expect(s.ids);
  events.forEach((ev, k) => {
    const res = r.onEvent(ev);
    if (doneAt >= 0) afterDone += res.emit.length;
    perEvent.push(res.emit);
    out.push(...res.emit);
    if (res.done && doneAt < 0) doneAt = k;
    for (const s of sends) if (s.after === k) r.expect(s.ids);
  });
  const finals = out.filter((o) => o.t === 'final');
  const errors = out.filter((o) => o.t === 'error');
  return { out, perEvent, doneAt, afterDone, finals, errors, final: finals[0]?.message, error: errors[0] };
}

// Protocol shape: start first and once; deltas and stops only on open blocks; every block closed; one final or
// error, last.
function wellFormed(out, model) {
  if (!out.length || out[0].t !== 'start' || out[0].model !== model) return 'start is not first with the model';
  if (out.filter((o) => o.t === 'start').length !== 1) return 'start more than once';
  const open = new Map();
  const seen = new Set();
  for (let k = 1; k < out.length; k++) {
    const o = out[k];
    if (o.t === 'block_start') {
      if (seen.has(o.i)) return `block ${o.i} started twice`;
      seen.add(o.i); open.set(o.i, o);
    } else if (o.t === 'delta') {
      if (!open.has(o.i)) return `delta on block ${o.i} that is not open`;
    } else if (o.t === 'block_stop') {
      if (!open.has(o.i)) return `stop on block ${o.i} that is not open`;
      open.delete(o.i);
    } else if (o.t === 'final' || o.t === 'error') {
      if (k !== out.length - 1) return `${o.t} is not last`;
    } else return `unknown line ${JSON.stringify(o)}`;
  }
  if (open.size) return `blocks left open: ${[...open.keys()]}`;
  return '';
}

// Blocks as the browser builds them: block_start, then deltas appended in order.
function blocks(out) {
  const m = new Map();
  for (const o of out) {
    if (o.t === 'block_start') m.set(o.i, { ...o, text: '', input: '', deltas: 0 });
    else if (o.t === 'delta') { const b = m.get(o.i); b.deltas++; if (o.kind === 'input') b.input += o.v; else b.text += o.v; }
  }
  return [...m.values()];
}
const shownText = (out) => blocks(out).filter((b) => b.type === 'text').map((b) => b.text).join('');
const finalText = (msg) => msg.content.filter((b) => b.type === 'text').map((b) => b.text).join('');
const fixtureText = (events) => events.filter((e) => e.type === 'agent.message').map((e) => e.content.filter((c) => c.type === 'text').map((c) => c.text).join('')).join('');
function fixtureUsage(events) {
  const u = { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
  for (const e of events) if (e.type === 'span.model_request_end') for (const k of Object.keys(u)) u[k] += e.model_usage[k] || 0;
  return u;
}
function checkFinalShape(msg, model) {
  return !!msg && same(Object.keys(msg).sort(), ['content', 'id', 'model', 'role', 'stop_details', 'stop_reason', 'usage'])
    && msg.model === model && msg.role === 'assistant' && Array.isArray(msg.content)
    && same(Object.keys(msg.usage).sort(), ['cache_creation_input_tokens', 'cache_read_input_tokens', 'input_tokens', 'output_tokens']);
}

// The ids the spike's events.send calls returned (/opt/plint/.scratch/cnc-agent/out/*.json); each comes back on
// the stream as the echo with the same id.
const SENT = {
  text: 'sevt_01WxtWhqDYociDnzqPbNwKSe',
  tool: 'sevt_01HmoTTy3oLS4hyuLQM587Nb',
  memory: 'sevt_01QjnFTsNLgovDg6SJM7PuhQ',
  interrupt: 'sevt_01K8YkN5kPdMQVp1NftvgKER',
  toolResult: 'sevt_01W5UhXoaDPHYo39At1oqXKx',
  staleResult: 'sevt_01AC9GFzBcqrQNX2LoiwVwz1',
  q4Result: 'sevt_011aXv8KAqijEMKwCjG7sweH',
  q4Message: 'sevt_01YDj3Pt1kW8mdk1feMguh1t',
};

// --- turn-text: a plain answer with live previews -----------------------------------------------------------
{
  const ev = fx('turn-text.json');
  const model = 'claude-haiku-5-5';
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.text] }] });
  ok(wellFormed(r.out, model) === '', `text: protocol well formed, start first with the model ${wellFormed(r.out, model)}`);
  const deltaCount = ev.filter((e) => e.type === 'event_delta').length;
  const tb = blocks(r.out).filter((b) => b.type === 'text');
  ok(tb.length === 1 && tb[0].deltas === deltaCount, `text: every preview delta forwarded live (${tb[0]?.deltas}/${deltaCount}), nothing added`);
  ok(shownText(r.out) === fixtureText(ev) && finalText(r.final) === fixtureText(ev), 'text: deltas join to the final text exactly, no duplication');
  ok(blocks(r.out).some((b) => b.type === 'thinking' && b.text === ''), 'text: thinking shows as an empty thinking block');
  ok(r.final?.stop_reason === 'end_turn' && r.final.stop_details === null, 'text: end_turn -> stop_reason end_turn');
  ok(same(r.final?.usage, fixtureUsage(ev)) && r.final.usage.output_tokens === 134, 'text: usage summed from span.model_request_end');
  ok(checkFinalShape(r.final, model) && r.final.id === ev[ev.length - 1].id, 'text: final has the Messages-API message shape');
  ok(r.doneAt === ev.length - 1 && r.finals.length === 1, 'text: done at the closing idle, one final');
  // the text block opens at event_start, before the first delta, and the thinking spinner runs until agent.thinking
  const thinkStart = ev.findIndex((e) => e.type === 'event_start' && e.event.type === 'agent.thinking');
  const thinkEnd = ev.findIndex((e) => e.type === 'agent.thinking');
  ok(r.perEvent[thinkStart].some((o) => o.t === 'block_start' && o.type === 'thinking') && r.perEvent[thinkEnd].some((o) => o.t === 'block_stop'), 'text: thinking block runs from its preview start to the buffered agent.thinking');
  const noExpect = replay(ev, { model });
  ok(noExpect.doneAt === ev.length - 1 && same(noExpect.final, r.final), 'text: without expect() the same turn (nothing pending)');
}

// --- turn-tool: a custom tool use, input not previewed ------------------------------------------------------
{
  const ev = fx('turn-tool.json');
  const model = 'claude-haiku-5-5';
  const use = ev.find((e) => e.type === 'agent.custom_tool_use');
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.tool] }] });
  ok(wellFormed(r.out, model) === '', `tool: protocol well formed ${wellFormed(r.out, model)}`);
  const tb = blocks(r.out).filter((b) => b.type === 'tool_use');
  ok(tb.length === 1 && tb[0].id === use.id && tb[0].name === 'write_program', 'tool: custom tool use -> tool_use block with the event id and name');
  let parsed = null;
  try { parsed = JSON.parse(tb[0].input); } catch { /* checked below */ }
  ok(tb[0].deltas === 1 && same(parsed, use.input) && /M30\s*\n%\s*$/.test(parsed.gcode), 'tool: one input delta carrying the full input (the whole program, to its closing %)');
  const cu = r.final?.content.filter((b) => b.type === 'tool_use');
  ok(cu?.length === 1 && same(cu[0], { type: 'tool_use', id: use.id, name: use.name, input: use.input }), 'tool: final content has the tool_use block the browser runs');
  ok(r.final?.stop_reason === 'tool_use', 'tool: requires_action -> stop_reason tool_use');
  ok(same(r.final?.usage, fixtureUsage(ev)) && r.final.usage.output_tokens === 1991, 'tool: usage summed');
  ok(r.doneAt === ev.length - 1, 'tool: done at the requires_action idle');
}

// --- turn-memory-read: the agent reads its book with read/glob/grep ----------------------------------------
{
  const ev = fx('turn-memory-read.json');
  const model = 'claude-haiku-5-5';
  const uses = ev.filter((e) => e.type === 'agent.tool_use');
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.memory] }] });
  ok(wellFormed(r.out, model) === '', `memory: protocol well formed ${wellFormed(r.out, model)}`);
  const at = blocks(r.out).filter((b) => b.type === 'agent_tool');
  ok(at.length === uses.length && at.length === 5 && at.every((b, k) => b.id === uses[k].id && b.name === uses[k].name), 'memory: each book tool call -> an agent_tool block with its event id and tool name');
  ok(at[0].v === '/mnt/memory/cnc-studio-shop-book-test/INDEX.md' && at[3].v === '/mnt/memory/cnc-studio-shop-book-test/spike/INDEX.md' && at[4].v.endsWith('/spike/face-milling.md'), 'memory: a read shows the file path');
  ok(at[1].v === '**/*' && at[2].v === 'face', 'memory: glob and grep show their pattern');
  ok(at[0].text === 'failed' && at.slice(1).every((b) => b.text === ''), 'memory: a failed read (missing file) says "failed", the others nothing');
  ok(!r.final?.content.some((b) => b.type === 'agent_tool' || b.type === 'thinking'), 'memory: book reads stay out of the final content');
  ok(shownText(r.out) === fixtureText(ev) && finalText(r.final) === fixtureText(ev) && r.final.content.length === 2, 'memory: both messages (preamble and answer) shown once, as two text blocks');
  ok(same(r.final?.usage, fixtureUsage(ev)) && r.final.usage.cache_creation_input_tokens === 7789 + 351 + 380 + 398, 'memory: usage summed over the four model requests');
  ok(r.final?.stop_reason === 'end_turn' && r.doneAt === ev.length - 1, 'memory: end_turn at the closing idle');
}

// --- turn-interrupt: the preview is cut off by an errored model request ------------------------------------
{
  const ev = fx('turn-interrupt.json');
  const model = 'claude-haiku-5-5';
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.interrupt] }] });
  ok(wellFormed(r.out, model) === '', `interrupt: protocol well formed ${wellFormed(r.out, model)}`);
  const preview = ev.filter((e) => e.type === 'event_delta').map((e) => e.delta.content.text).join('');
  const spanEnd = ev.findIndex((e) => e.type === 'span.model_request_end');
  const tb = blocks(r.out).filter((b) => b.type === 'text');
  ok(r.perEvent[spanEnd].some((o) => o.t === 'block_stop' && o.i === tb[0].i), 'interrupt: the open text block closes at span.model_request_end {is_error}');
  ok(tb.length === 1 && tb[0].text === preview && finalText(r.final) === preview && preview.length > 100, 'interrupt: the previewed text is kept as the block\'s text');
  ok(r.final?.stop_reason === 'end_turn' && same(r.final.usage, { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 }), 'interrupt: end_turn with zero usage');
}

// --- turn-tool-result: an image tool result answered at once (no stale idle) -------------------------------
{
  const ev = fx('turn-tool-result.json');
  const model = 'claude-haiku-5-5';
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.toolResult] }] });
  ok(wellFormed(r.out, model) === '', `tool-result: protocol well formed (start first though the echo comes before status_running) ${wellFormed(r.out, model)}`);
  ok(r.final?.stop_reason === 'end_turn' && finalText(r.final) === fixtureText(ev) && shownText(r.out) === fixtureText(ev), 'tool-result: the answer to the result, end_turn');
  ok(r.doneAt === ev.length - 1, 'tool-result: done at the idle');
}

// --- turn-tool-result-stale-idle: the stream replays the old requires_action idle first --------------------
{
  const ev = fx('turn-tool-result-stale-idle.json');
  const model = 'claude-haiku-5-5';
  const stale = ev.findIndex((e) => e.type === 'session.status_idle');
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.staleResult] }] });
  ok(stale === 4 && ev[stale].stop_reason.type === 'requires_action' && r.perEvent[stale].length === 0, 'stale: the stale requires_action idle before the echo is ignored');
  ok(wellFormed(r.out, model) === '', `stale: protocol well formed ${wellFormed(r.out, model)}`);
  ok(r.doneAt === ev.length - 1 && r.finals.length === 1 && r.final.stop_reason === 'end_turn' && finalText(r.final) === fixtureText(ev), 'stale: the real turn after the echo ends it, end_turn with the answer');
  const late = replay(ev, { model, sends: [{ after: 2, ids: [SENT.staleResult] }] });
  ok(late.doneAt === ev.length - 1, 'stale: also when expect() comes after the first events');
  const none = replay(ev, { model });
  ok(none.doneAt === stale && none.final.stop_reason === 'tool_use' && none.final.content.length === 0, 'stale: without expect() nothing is pending, so the first idle ends it (why agent.js must call expect)');
}

// --- turn-tool-then-message: results, wait for their echo, then a queued user.message -----------------------
{
  const ev = fx('turn-tool-then-message.json');
  const model = 'claude-haiku-5-5';
  const resultEcho = idx(ev, SENT.q4Result);
  const msgEcho = idx(ev, SENT.q4Message);
  const firstSpanEnd = ev.findIndex((e) => e.type === 'span.model_request_end');
  // as agent.js does it: expect the results, and the message once its send returned (after the results' echo)
  const r = replay(ev, { model, sends: [{ after: -1, ids: [SENT.q4Result] }, { after: resultEcho, ids: [SENT.q4Message] }] });
  ok(wellFormed(r.out, model) === '', `results+message: protocol well formed ${wellFormed(r.out, model)}`);
  ok(r.perEvent[4].length === 0 && ev[4].type === 'session.status_idle', 'results+message: the stale idle before the results\' echo is ignored');
  ok(firstSpanEnd < msgEcho && r.doneAt > msgEcho && r.doneAt === ev.length - 1, 'results+message: not done after the answer to the results, only after the message ran');
  ok(r.finals.length === 1 && r.final.stop_reason === 'end_turn', 'results+message: exactly one finished turn, end_turn');
  const texts = r.final.content.filter((b) => b.type === 'text').map((b) => b.text);
  ok(texts.length === 2 && texts[0].startsWith('The simulation ran') && texts[1].startsWith('I used S1200') && shownText(r.out) === fixtureText(ev), 'results+message: both answers shown once and in the final content, in order');
  ok(same(r.final.usage, fixtureUsage(ev)), 'results+message: usage summed over both model requests');
  const both = replay(ev, { model, sends: [{ after: -1, ids: [SENT.q4Result, SENT.q4Message] }] });
  ok(both.doneAt === ev.length - 1 && same(both.final, r.final), 'results+message: same when both ids are expected at once');
  const echoFirst = replay(ev, { model, sends: [{ after: -1, ids: [SENT.q4Result] }, { after: msgEcho, ids: [SENT.q4Message] }] });
  ok(echoFirst.doneAt === ev.length - 1, 'results+message: an echo that came before expect() still counts');
}

// --- synthesized streams (shapes from events.d.ts and the docs) --------------------------------------------
let n = 0;
const sid = () => `sevt_syn${String(++n).padStart(4, '0')}`;
const running = () => ({ type: 'session.status_running', id: sid() });
const echo = (id, type = 'user.message') => ({ type, id, content: [] });
const reqStart = () => ({ type: 'span.model_request_start', id: sid() });
const reqEnd = (u = {}, isError = false) => ({ type: 'span.model_request_end', id: sid(), is_error: isError, model_usage: { input_tokens: 0, output_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, ...u } });
const msgStart = (id) => ({ type: 'event_start', event: { type: 'agent.message', id } });
const delta = (id, text) => ({ type: 'event_delta', event_id: id, delta: { type: 'content_delta', index: 0, content: { type: 'text', text } } });
const message = (id, ...texts) => ({ type: 'agent.message', id, content: texts.map((text) => ({ type: 'text', text })) });
const idle = (type, extra = {}) => ({ type: 'session.status_idle', id: sid(), stop_reason: { type, ...extra }, stop_details: null });
const threadIdle = (type) => ({ type: 'session.thread_status_idle', id: sid(), agent_name: 'CNC Studio', session_thread_id: 'sthr_1', stop_reason: { type }, stop_details: null });
const usageEv = () => ({ type: 'session.usage', id: sid(), usage: {} });
const model = 'claude-opus-5-5';

// a partial preview: deltas shed under load, the buffered message is longer
{
  const u = sid(), m = sid();
  const ev = [running(), echo(u), reqStart(), msgStart(m), delta(m, 'Offset the face mill '), delta(m, 'by about a sixth'),
    message(m, 'Offset the face mill by about a sixth of its diameter so it enters with a thin chip.'), reqEnd({ output_tokens: 20 }), usageEv(), idle('end_turn')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  const tb = blocks(r.out).filter((b) => b.type === 'text');
  ok(wellFormed(r.out, model) === '', `partial preview: protocol well formed ${wellFormed(r.out, model)}`);
  ok(tb.length === 1 && tb[0].text === 'Offset the face mill by about a sixth of its diameter so it enters with a thin chip.' && tb[0].deltas === 3, 'partial preview: the buffered message adds only the missing suffix, no duplicated text');
  ok(finalText(r.final) === tb[0].text && r.final.usage.output_tokens === 20, 'partial preview: final text is the full message');
}
// every delta shed: event_start, then only the buffered message; and a stream without previews at all
{
  const u = sid(), m = sid(), m2 = sid();
  const ev = [running(), echo(u), reqStart(), msgStart(m), message(m, 'All in one go.'), reqEnd(), reqStart(), message(m2, 'No preview here.'), reqEnd(), idle('end_turn')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  const tb = blocks(r.out).filter((b) => b.type === 'text');
  ok(wellFormed(r.out, model) === '' && tb.length === 2 && tb[0].text === 'All in one go.' && tb[1].text === 'No preview here.' && tb.every((b) => b.deltas === 1), 'no deltas: the full text arrives as one delta, previewed or not');
}
// two text blocks in one buffered message, previewed by index
{
  const u = sid(), m = sid();
  const d1 = { type: 'event_delta', event_id: m, delta: { type: 'content_delta', index: 1, content: { type: 'text', text: 'Second ' } } };
  const ev = [running(), echo(u), reqStart(), msgStart(m), delta(m, 'First. '), d1, message(m, 'First. ', 'Second part.'), reqEnd(), idle('end_turn')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && shownText(r.out) === 'First. Second part.' && finalText(r.final) === 'First. Second part.', 'two content blocks: shown once, in order');
}
// refusal
{
  const u = sid(), m = sid();
  const details = { type: 'refusal', category: 'cyber', explanation: 'This request looks like it is about attacking a machine controller.' };
  const ev = [running(), echo(u), reqStart(), msgStart(m), delta(m, 'I can'), message(m, 'I can\'t help with that.'), reqEnd({ output_tokens: 7 }), threadIdle('refusal'), usageEv(),
    { ...idle('refusal'), stop_details: details }];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.final?.stop_reason === 'refusal' && same(r.final.stop_details, details), 'refusal -> final stop_reason refusal with the stop_details claude.js shows');
  ok(r.doneAt === ev.length - 1 && r.errors.length === 0, 'refusal: the thread idle is ignored, the session idle ends it');
}
// budget_reached: ends the turn even while a queued message has not been echoed
{
  const res = sid(), u = sid(), m = sid();
  const ev = [echo(res, 'user.custom_tool_result'), running(), reqStart(), msgStart(m), delta(m, 'Done.'), message(m, 'Done.'), reqEnd({ output_tokens: 3 }), threadIdle('budget_reached'), usageEv(), idle('budget_reached')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [res] }, { after: 0, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.error?.kind === 'budget' && r.error.message === 'This chat reached its spending cap. A new message starts a new chat.' && typeof r.error.status === 'number', 'budget_reached -> error kind budget with the cap message');
  ok(r.doneAt === ev.length - 1 && r.finals.length === 0 && r.perEvent[7].length === 0, 'budget_reached: the thread-level idle is ignored, the session-level one ends it (queued message never echoed)');
}
// retries_exhausted after session.error
{
  const u = sid();
  const err = { type: 'session.error', id: sid(), error: { type: 'model_overloaded_error', message: 'Overloaded', retry_status: { type: 'exhausted' } } };
  const ev = [running(), echo(u), reqStart(), reqEnd({}, true), err, idle('retries_exhausted')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.error && r.error.kind !== 'budget' && r.error.kind !== 'terminated' && r.error.message.includes('Overloaded') && r.perEvent[4].length === 0, 'retries_exhausted -> error with the session.error message (not shown before the idle)');
  const bare = replay([running(), echo(u), idle('retries_exhausted')], { model, sends: [{ after: -1, ids: [u] }] });
  ok(bare.error && /repeated errors/.test(bare.error.message), 'retries_exhausted without a session.error -> error');
}
// session.error then an end_turn idle -> error; a retrying error the session recovered from -> normal end
{
  const u = sid(), m = sid();
  const err = { type: 'session.error', id: sid(), error: { type: 'unknown_error', message: 'Sandbox lost', retry_status: { type: 'exhausted' } } };
  const r = replay([running(), echo(u), reqStart(), err, idle('end_turn')], { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.error && r.error.message.includes('Sandbox lost') && r.finals.length === 0, 'session.error then idle -> error');
  const retry = { type: 'session.error', id: sid(), error: { type: 'model_rate_limited_error', message: 'Rate limited', retry_status: { type: 'retrying' } } };
  const ok2 = replay([running(), echo(u), reqStart(), retry, { type: 'session.status_rescheduled', id: sid() }, running(), reqStart(), message(m, 'Fine now.'), reqEnd(), idle('end_turn')], { model, sends: [{ after: -1, ids: [u] }] });
  ok(ok2.final?.stop_reason === 'end_turn' && ok2.errors.length === 0 && finalText(ok2.final) === 'Fine now.', 'a retrying session.error followed by a good request -> normal end_turn');
  const early = replay([running(), err, idle('end_turn')], { model, sends: [{ after: -1, ids: [u] }] });
  ok(early.error && early.doneAt === 2, 'a session.error on this stream ends the turn at the next idle even before the echo');
}
// session.status_terminated
{
  const u = sid(), m = sid();
  const ev = [running(), echo(u), reqStart(), msgStart(m), delta(m, 'Half'), { type: 'session.status_terminated', id: sid() }, idle('end_turn')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.error?.kind === 'terminated' && r.doneAt === 5, 'session.status_terminated -> error kind terminated, done (open preview closed first)');
  ok(r.afterDone === 0, 'nothing is emitted after done');
}
// session.thread_status_* are ignored
{
  const u = sid(), m = sid();
  const ev = [running(), { type: 'session.thread_status_running', id: sid(), agent_name: 'CNC Studio', session_thread_id: 'sthr_1' }, echo(u), reqStart(), message(m, 'Hi.'), reqEnd(),
    threadIdle('end_turn'), { type: 'session.thread_status_rescheduled', id: sid() }, { type: 'session.thread_status_terminated', id: sid() }, { type: 'agent.thread_context_compacted', id: sid() },
    { type: 'session.updated', id: sid() }, usageEv(), idle('end_turn')];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok([1, 6, 7, 8, 9, 10, 11].every((k) => r.perEvent[k].length === 0) && r.doneAt === ev.length - 1 && r.final.stop_reason === 'end_turn', 'session.thread_status_*, compaction, session.updated, session.usage: nothing shown, not done');
}
// the exception: a new custom tool use while a queued message waits -> the turn ends for the browser to run it
{
  const res = sid(), u = sid(), tool = sid();
  const input = { gcode: '%\nO2\nM30\n%', title: 'Second try' };
  const ev = [echo(res, 'user.custom_tool_result'), running(), reqStart(), reqEnd({ output_tokens: 40 }), { type: 'agent.custom_tool_use', id: tool, name: 'write_program', input },
    threadIdle('requires_action'), usageEv(), idle('requires_action', { event_ids: [tool] })];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [res] }, { after: 0, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && r.doneAt === ev.length - 1 && r.final?.stop_reason === 'tool_use' && same(r.final.content, [{ type: 'tool_use', id: tool, name: 'write_program', input }]),
    'requires_action naming a tool use seen on this stream ends the turn before the queued message\'s echo');
  const staleOther = replay([echo(res, 'user.custom_tool_result'), running(), idle('requires_action', { event_ids: ['sevt_someOldUse'] })], { model, sends: [{ after: -1, ids: [res, u] }] });
  ok(staleOther.doneAt === -1 && staleOther.out.length === 1, 'requires_action naming a tool use not seen on this stream, before the last echo: ignored');
}
// a buffered message that arrives after an errored request closed its preview, and duplicate events
{
  const u = sid(), m = sid(), tool = sid();
  const use = { type: 'agent.custom_tool_use', id: tool, name: 'read_program', input: {} };
  const ev = [running(), echo(u), reqStart(), msgStart(m), delta(m, 'Reading'), reqEnd({}, true), message(m, 'Reading the program now.'), message(m, 'Reading the program now.'), use, use, idle('requires_action', { event_ids: [tool] })];
  const r = replay(ev, { model, sends: [{ after: -1, ids: [u] }] });
  ok(wellFormed(r.out, model) === '' && shownText(r.out) === 'Reading the program now.' && finalText(r.final) === 'Reading the program now.', 'a late buffered message after a closed preview adds only the rest');
  ok(r.final.content.filter((b) => b.type === 'tool_use').length === 1 && blocks(r.out).filter((b) => b.type === 'tool_use').length === 1, 'a repeated event (reconnect overlap) is shown once');
}

console.log(fails ? `\n${fails} FAILED` : '\nall ok');
process.exit(fails ? 1 : 0);
