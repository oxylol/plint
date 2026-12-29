// The Console agent and shop book routes of server.js + agent.js against a local fake of the Managed Agents and
// Messages APIs: /api/agent (session create with overrides, tool results, the message after their echo, stale idles,
// interrupt, reconnect, watchdog), /api/memory* (incl. /read for read_book), the book's INDEX.md in /api/chat, and
// Iteration 2 off unchanged.
// node test/agent-routes.mjs
import http from 'node:http';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const FAKE = 5188, SRV = 5186, BARE = 5187;
const NOT_RUN = 'Not run: the user stopped this step.';

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (pred, ms = 5000) => { const end = Date.now() + ms; while (Date.now() < end) { if (pred()) return true; await sleep(25); } return pred(); };

// --------------------------------------------------------------------------
// the fake API
// --------------------------------------------------------------------------
const log = []; // {k, sid, store, path, query, body}
let seq = 0;
const nid = (p) => `${p}_${String(++seq).padStart(6, '0')}`;
let clock = Date.parse('2026-12-04T22:00:00Z');
const stamp = () => new Date((clock += 7)).toISOString();
const sha = (c) => createHash('sha256').update(c, 'utf8').digest('hex');
const apiError = (res, status, type, message) => { res.writeHead(status, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ type: 'error', error: { type, message } })); };
const json = (res, o) => { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(o)); };

// sessions: each has a kind that scripts what follows a send
const sessions = new Map();
function addSession(id, kind, { model = 'claude-opus-5-5', history = [], extra = {} } = {}) {
  const s = { id, kind, history: [], streams: new Set(), answered: new Set(), state: {}, obj: { id, type: 'session', status: 'idle', agent: { type: 'agent', id: 'agent_test', version: 1, name: 'CNC Studio (test)', model: { id: model, effort: { type: 'high' }, speed: 'standard' } }, ...extra } };
  for (const ev of history) emit(s, ev, { stream: false });
  sessions.set(id, s);
  return s;
}
function emit(s, ev, { stream = true, history = true } = {}) {
  const preview = ev.type === 'event_start' || ev.type === 'event_delta';
  const e = preview ? ev : { id: ev.id || nid('sevt'), processed_at: stamp(), ...ev };
  if (history && !preview) s.history.push(e);
  if (stream) for (const r of s.streams) r.write(`event: message\ndata: ${JSON.stringify(e)}\n\n`);
  return e;
}
const usage = { input_tokens: 3, output_tokens: 20, cache_read_input_tokens: 1000, cache_creation_input_tokens: 50 };
function reply(s, text, opt) {
  const start = emit(s, { type: 'span.model_request_start' }, opt);
  const id = nid('sevt');
  emit(s, { type: 'event_start', event: { type: 'agent.message', id } }, opt);
  for (const part of text.match(/.{1,6}/gs)) emit(s, { type: 'event_delta', event_id: id, delta: { type: 'content_delta', index: 0, content: { type: 'text', text: part } } }, opt);
  emit(s, { id, type: 'agent.message', content: [{ type: 'text', text }] }, opt);
  emit(s, { type: 'span.model_request_end', is_error: false, model_request_start_id: start.id, model_usage: usage }, opt);
}
function idle(s, stop_reason, opt) {
  emit(s, { type: 'session.thread_status_idle', stop_reason }, opt);
  emit(s, { type: 'session.usage', usage: {} }, opt);
  emit(s, { type: 'session.status_idle', stop_reason, stop_details: null }, opt);
}
const echoOf = (ev) => ({ ...ev, id: nid('sevt'), processed_at: stamp() });

async function onSend(s, events, res) {
  const results = events.filter((e) => e.type === 'user.custom_tool_result');
  const msgs = events.filter((e) => e.type === 'user.message');
  const interrupt = events.find((e) => e.type === 'user.interrupt');
  const pending = s.state.pending || [];
  const waiting = pending.filter((id) => !s.answered.has(id));
  if (interrupt) {
    const e = echoOf(interrupt);
    json(res, { data: [e] });
    log.push({ k: 'interrupt', sid: s.id });
    emit(s, { type: 'span.model_request_end', is_error: true, model_usage: { input_tokens: 0, output_tokens: 0 } });
    emit(s, e);
    idle(s, { type: 'end_turn' });
    return;
  }
  if (msgs.length && waiting.length) {
    log.push({ k: 'early-message', sid: s.id });
    return apiError(res, 400, 'invalid_request_error', `Invalid user.message event at events[${events.indexOf(msgs[0])}]: waiting on responses to events [${waiting.join(', ')}]`);
  }
  const echoes = events.map(echoOf);
  if (s.kind === 'tool' && results.length) {
    // after a long idle the stream first replays the idle the session was in, before the send even returns
    emit(s, { type: 'session.status_running' });
    idle(s, { type: 'requires_action', event_ids: pending });
    await sleep(120);
    json(res, { data: echoes });
    await sleep(150);
    for (const e of echoes) { emit(s, e); s.answered.add(e.custom_tool_use_id); }
    log.push({ k: 'echoed', sid: s.id });
    emit(s, { type: 'session.thread_status_running' });
    reply(s, 'Results read.');
    return;
  }
  json(res, { data: echoes });
  await sleep(30);
  if (s.kind === 'tool') { // the message after the results
    emit(s, echoes[0]);
    reply(s, ' Faster now.');
    idle(s, { type: 'end_turn' });
    return;
  }
  emit(s, { type: 'session.status_running' });
  emit(s, { type: 'session.thread_status_running' });
  for (const e of echoes) emit(s, e);
  if (s.kind === 'new') {
    emit(s, { type: 'event_start', event: { type: 'agent.thinking', id: 'sevt_think1' } });
    emit(s, { id: 'sevt_think1', type: 'agent.thinking' });
    reply(s, 'Hello from the agent.');
    idle(s, { type: 'end_turn' });
  } else if (s.kind === 'hang') {
    const id = nid('sevt');
    emit(s, { type: 'span.model_request_start' });
    emit(s, { type: 'event_start', event: { type: 'agent.message', id } });
    emit(s, { type: 'event_delta', event_id: id, delta: { type: 'content_delta', index: 0, content: { type: 'text', text: 'Thinking about' } } });
  } else if (s.kind === 'drop') { // the connection drops; what follows is only in the history
    for (const r of s.streams) r.end();
    s.streams.clear();
    reply(s, 'After the drop.', { stream: false });
    idle(s, { type: 'end_turn' }, { stream: false });
  } else if (s.kind === 'quiet') { // the stream stays open but delivers nothing more
    reply(s, 'Seen by the watchdog.', { stream: false });
    idle(s, { type: 'end_turn' }, { stream: false });
  }
}

// memory stores
const stores = { memstore_book: new Map(), memstore_inbox: new Map() };
function putMemory(store, path, content) {
  const m = { id: nid('mem'), type: 'memory', path, content, content_sha256: sha(content), content_size_bytes: Buffer.byteLength(content), memory_store_id: store, created_at: stamp(), updated_at: stamp(), memory_version_id: nid('memver') };
  stores[store].set(m.id, m);
  return m;
}
const memView = (m, full) => { const { content, ...rest } = m; return full ? { ...rest, content } : rest; }; // basic omits content, as the real API does
const byPath = (store, path) => [...stores[store].values()].find((m) => m.path === path);

const captured = []; // /v1/messages bodies
const fake = http.createServer((req, res) => {
  let raw = '';
  req.on('data', (c) => (raw += c));
  req.on('end', async () => {
    const url = new URL(req.url, 'http://x');
    const p = url.pathname;
    const body = raw ? JSON.parse(raw) : null;
    const q = url.searchParams;
    let m;
    if (p === '/v1/messages' && req.method === 'POST') {
      captured.push(body);
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      for (const e of [
        { type: 'message_start', message: { id: 'msg_fake', type: 'message', role: 'assistant', model: body.model, content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 10, output_tokens: 1 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 2 } },
        { type: 'message_stop' },
      ]) res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
      return res.end();
    }
    if (p === '/v1/sessions' && req.method === 'POST') {
      log.push({ k: 'create', body });
      const id = `sesn_new${[...sessions.keys()].filter((k) => k.startsWith('sesn_new')).length + 1}`;
      const s = addSession(id, 'new', { model: `${body.agent.model.id}-resolved`, extra: { resources: (body.resources || []).map((r) => ({ ...r, mount_path: '/mnt/memory/cnc-studio-shop-book-test' })), budget: body.budget ?? null } });
      return json(res, s.obj);
    }
    if ((m = /^\/v1\/sessions\/([^/]+)(\/events(\/stream)?)?$/.exec(p))) {
      const s = sessions.get(m[1]);
      if (!s) return apiError(res, 404, 'not_found_error', 'no such session');
      if (!m[2] && req.method === 'GET') return json(res, s.obj);
      if (m[3] && req.method === 'GET') {
        log.push({ k: 'stream-open', sid: s.id, query: q.getAll('event_deltas[]') });
        await sleep(120); // headers come back a little later: a send before them would be lost
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
        res.write(': connected\n\n');
        s.streams.add(res);
        log.push({ k: 'stream-ready', sid: s.id });
        req.on('close', () => s.streams.delete(res));
        res.on('close', () => s.streams.delete(res));
        return;
      }
      if (m[2] && req.method === 'GET') {
        const types = [...q.getAll('types[]'), ...q.getAll('types')];
        let list = s.history.filter((e) => !types.length || types.includes(e.type));
        if (q.get('order') === 'desc') list = [...list].reverse();
        const limit = Number(q.get('limit')) || 20, off = Number(q.get('page')) || 0;
        log.push({ k: 'list', sid: s.id, query: Object.fromEntries(q) });
        return json(res, { data: list.slice(off, off + limit), next_page: off + limit < list.length ? String(off + limit) : null });
      }
      if (m[2] && req.method === 'POST') {
        log.push({ k: 'send', sid: s.id, body });
        return onSend(s, body.events, res);
      }
    }
    if ((m = /^\/v1\/memory_stores\/([^/]+)\/memories(?:\/([^/]+))?$/.exec(p))) {
      const store = m[1], id = m[2];
      if (!stores[store]) return apiError(res, 404, 'not_found_error', 'no such store');
      const entry = { k: `mem-${req.method === 'GET' ? (id ? 'get' : 'list') : req.method === 'DELETE' ? 'delete' : id ? 'update' : 'create'}`, store, id, query: Object.fromEntries(q), body };
      log.push(entry);
      if (!id && req.method === 'GET') {
        const full = q.get('view') === 'full';
        const limit = Math.min(Number(q.get('limit')) || 20, 20), off = Number(q.get('page')) || 0;
        const prefix = q.get('path_prefix') || '/';
        const all = [...stores[store].values()].filter((x) => x.path.startsWith(prefix)).sort((a, b) => a.path.localeCompare(b.path));
        return json(res, { data: all.slice(off, off + limit).map((x) => memView(x, full)), next_page: off + limit < all.length ? String(off + limit) : null });
      }
      if (!id && req.method === 'POST') {
        const have = byPath(store, body.path);
        if (have) return apiError(res, 409, 'memory_path_conflict_error', `path ${body.path} is in use`);
        return json(res, memView(putMemory(store, body.path, body.content), q.get('view') === 'full'));
      }
      const mem = stores[store].get(id);
      if (!mem) return apiError(res, 404, 'not_found_error', 'no such memory');
      if (req.method === 'GET') return json(res, memView(mem, q.get('view') !== 'basic'));
      if (req.method === 'POST') {
        if (body.precondition && body.precondition.content_sha256 !== mem.content_sha256) return apiError(res, 409, 'memory_precondition_failed_error', 'content changed');
        if (typeof body.content === 'string') Object.assign(mem, { content: body.content, content_sha256: sha(body.content), content_size_bytes: Buffer.byteLength(body.content), updated_at: stamp() });
        if (typeof body.path === 'string') mem.path = body.path;
        return json(res, memView(mem, q.get('view') === 'full'));
      }
      if (req.method === 'DELETE') {
        const want = q.get('expected_content_sha256');
        if (want && want !== mem.content_sha256) return apiError(res, 409, 'memory_precondition_failed_error', 'content changed');
        stores[store].delete(id);
        return json(res, { id, type: 'memory_deleted' });
      }
    }
    apiError(res, 404, 'not_found_error', `fake: no route ${req.method} ${p}`);
  });
});
await new Promise((r) => fake.listen(FAKE, '127.0.0.1', r));

// the book: INDEX.md lists tricks, f03, f01, f02, f04-f20; f21, f22 and lathe/turning.md are not listed
const fileText = (n) => `# File ${n}\n\n## Entry ${n}\n- **Rule:** rule-${n}-text\n- **Why:** why ${n}\n- **In CNC Studio:** studio ${n}\n- **Source:** https://example.com/source-${n}\n`;
const nums = Array.from({ length: 22 }, (_, i) => String(i + 1).padStart(2, '0'));
const listed = ['03', '01', '02', ...nums.slice(3, 20)];
putMemory('memstore_book', '/INDEX.md', `# CNC Studio shop book\n\nRead this first.\n\n- filip/tricks.md — Filip's tricks\n${listed.map((n) => `- mill/f${n}.md — file ${n}`).join('\n')}\n`);
putMemory('memstore_book', '/filip/tricks.md', `# Filip's tricks\n\n## Off centre\n- **Rule:** Don't run a face mill in the dead centre as that creates chatter.\n- **Why:** chatter\n- **In CNC Studio:** offset\n- **Source:** Filip\n- **By:** Filip\n`);
for (const n of nums) putMemory('memstore_book', `/mill/f${n}.md`, fileText(n));
putMemory('memstore_book', '/lathe/turning.md', fileText('lathe'));

// sessions that exist before the requests
const toolUses = ['sevt_toolA', 'sevt_toolB', 'sevt_toolC'];
const toolSess = addSession('sesn_tool', 'tool', { history: [
  { type: 'user.message', content: [{ type: 'text', text: 'Face it' }] },
  ...toolUses.map((id) => ({ id, type: 'agent.custom_tool_use', name: 'write_program', input: { gcode: '%\nM30\n%' } })),
  { type: 'session.status_idle', stop_reason: { type: 'requires_action', event_ids: toolUses }, stop_details: null },
] });
toolSess.state.pending = toolUses;
const endTurn = [{ type: 'session.status_idle', stop_reason: { type: 'end_turn' }, stop_details: null }];
for (const [id, kind] of [['sesn_hang', 'hang'], ['sesn_drop', 'drop'], ['sesn_quiet', 'quiet']]) addSession(id, kind, { history: endTurn });
addSession('sesn_spent', 'new', { history: [{ type: 'session.status_idle', stop_reason: { type: 'budget_reached' }, stop_details: null }] });

// --------------------------------------------------------------------------
// the servers: one with agent.json, one without
// --------------------------------------------------------------------------
const DATA = mkdtempSync(join(tmpdir(), 'cncstudio-agent-'));
const BARE_DATA = mkdtempSync(join(tmpdir(), 'cncstudio-agent-bare-'));
writeFileSync(join(DATA, 'agent.json'), JSON.stringify({ agentId: 'agent_test', agentVersion: 1, definitionHash: 'x', environmentId: 'env_test', bookStoreId: 'memstore_book', bookStoreName: 'CNC Studio shop book (test)', inboxStoreId: 'memstore_inbox', suffix: ' (test)', updatedAt: '2026-12-04T22:00:00Z' }));
const start = (env, port) => {
  const srv = spawn(process.execPath, [join(ROOT, 'server.js')], {
    env: { ...process.env, ANTHROPIC_BASE_URL: `http://127.0.0.1:${FAKE}`, ANTHROPIC_API_KEY: 'sk-ant-test', ANTHROPIC_AUTH_TOKEN: '', MOCK_CLAUDE: '', PORT: String(port), HOST: '127.0.0.1', CNC_SETUP: '', ...env },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  srv.stderr.on('data', (d) => { if (process.env.VERBOSE) process.stderr.write('[server] ' + d); });
  return new Promise((r) => srv.stdout.once('data', () => r(srv)));
};
const srv = await start({ DATA_DIR: DATA, CNC_AGENT_BUDGET_CENTS: '100', CNC_AGENT_WATCHDOG_MS: '1500' }, SRV);
const bare = await start({ DATA_DIR: BARE_DATA, CNC_AGENT_BUDGET_CENTS: '' }, BARE);

const base = `http://127.0.0.1:${SRV}`;
const call = (method, path, body, port = SRV) => fetch(`http://127.0.0.1:${port}${path}`, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
async function agent(body, { stopAt } = {}) {
  const ac = new AbortController();
  const r = await fetch(`${base}/api/agent`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ac.signal });
  if (!(r.headers.get('content-type') || '').includes('ndjson')) return { status: r.status, body: await r.json() };
  const lines = [];
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, i); buf = buf.slice(i + 1); if (l.trim()) lines.push(JSON.parse(l)); }
      if (stopAt && lines.some(stopAt)) { ac.abort(); break; }
    }
  } catch (e) { if (e.name !== 'AbortError') throw e; }
  return { status: r.status, lines, final: lines.find((l) => l.t === 'final'), errors: lines.filter((l) => l.t === 'error') };
}
const textOf = (final) => (final?.message?.content || []).filter((b) => b.type === 'text').map((b) => b.text).join('');
const sendsTo = (sid) => log.filter((e) => e.k === 'send' && e.sid === sid);
const streamBeforeSend = (sid) => {
  const ready = log.findIndex((e) => e.k === 'stream-ready' && e.sid === sid);
  const send = log.findIndex((e) => e.k === 'send' && e.sid === sid);
  return ready >= 0 && send > ready;
};
async function chat(features) {
  const n = captured.length;
  const r = await call('POST', '/api/chat', { model: 'claude-opus-5-5', effort: 'high', messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }], ...(features ? { features } : {}) });
  await r.text();
  return captured.length > n ? captured.at(-1) : null;
}

try {
  // ---------------- status and set-up ----------------
  const st = await (await fetch(`${base}/api/status`)).json();
  ok(st.agent?.ready === true && st.agent.name === 'CNC Studio (test)' && st.memory?.ready === true, '/api/status: agent and memory ready, with the agent\'s name');
  const stBare = await (await fetch(`http://127.0.0.1:${BARE}/api/status`)).json();
  ok(stBare.agent?.ready === false && stBare.memory?.ready === false, 'without agent.json neither is ready');
  const a409 = await call('POST', '/api/agent', { model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'hi' }] }, BARE);
  ok(a409.status === 409 && /not set up/.test((await a409.json()).error), 'without agent.json /api/agent is 409 "not set up"');
  const m404 = await call('GET', '/api/memory', undefined, BARE);
  ok(m404.status === 404 && (await m404.json()).enabled === false, 'without agent.json /api/memory is 404 {enabled:false}');

  // ---------------- a new session ----------------
  const t1 = await agent({ model: 'claude-sonnet-5-5', effort: 'low', content: [{ type: 'text', text: 'Hello' }] });
  const create = log.find((e) => e.k === 'create')?.body;
  ok(create?.agent?.type === 'agent_with_overrides' && create.agent.id === 'agent_test' && create.agent.model?.id === 'claude-sonnet-5-5' && create.agent.model?.effort === 'low' && create.environment_id === 'env_test',
    'a new chat creates a session with agent_with_overrides and the model and effort from Settings');
  const res0 = create?.resources?.[0];
  ok(create?.resources?.length === 1 && res0.type === 'memory_store' && res0.memory_store_id === 'memstore_book' && res0.access === 'read_only' && /INDEX\.md/.test(res0.instructions || ''),
    'the session mounts the book read-only with instructions');
  ok(create?.budget?.type === 'limit' && create.budget.max_list_cost?.amount === '100' && create.budget.max_list_cost?.currency === 'USD', 'CNC_AGENT_BUDGET_CENTS=100 sets a budget of "100" cents');
  ok(t1.lines[0]?.t === 'session' && t1.lines[0].id === 'sesn_new1' && t1.lines[0].model === 'claude-sonnet-5-5-resolved', 'the first line is {t:"session", id, model} with the model the session resolved');
  ok(t1.lines.find((l) => l.t === 'start')?.model === 'claude-sonnet-5-5-resolved', 'the turn starts with the resolved model, not the requested one');
  ok(t1.final?.message?.stop_reason === 'end_turn' && textOf(t1.final) === 'Hello from the agent.' && !t1.errors.length && t1.lines.at(-1).t === 'final', 'the turn ends with a final end_turn and the agent\'s text');
  const s1 = sendsTo('sesn_new1');
  ok(s1.length === 1 && s1[0].body.events.length === 1 && s1[0].body.events[0].type === 'user.message' && s1[0].body.events[0].content[0].text === 'Hello', 'the message goes in as one user.message');
  ok(streamBeforeSend('sesn_new1'), 'the stream is open (headers back) before the message is sent');
  ok(log.find((e) => e.k === 'stream-open' && e.sid === 'sesn_new1')?.query?.includes('agent.message'), 'the stream asks for agent.message previews (event_deltas[])');
  const createsAfterNew = log.filter((e) => e.k === 'create').length;

  // ---------------- tool results, then the message after their echo ----------------
  const img = { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgo=' } };
  const t2 = await agent({ sessionId: 'sesn_tool', model: 'claude-opus-5-5', effort: 'high', content: [
    { type: 'tool_result', tool_use_id: 'sevt_toolA', content: 'Report A: 0 errors' },
    { type: 'tool_result', tool_use_id: 'sevt_old', content: 'an old result the session already has' },
    { type: 'tool_result', tool_use_id: 'sevt_toolC', content: [{ type: 'text', text: 'Picture' }, img], is_error: true },
    { type: 'text', text: 'Also make it faster' },
  ] });
  const s2 = sendsTo('sesn_tool');
  const r2 = s2[0]?.body?.events || [];
  ok(s2.length === 2 && r2.length === 3 && r2.every((e) => e.type === 'user.custom_tool_result') && r2.map((e) => e.custom_tool_use_id).join() === toolUses.join(), 'the first send carries one custom_tool_result per pending tool use, in order');
  ok(JSON.stringify(r2[0]?.content) === JSON.stringify([{ type: 'text', text: 'Report A: 0 errors' }]) && r2[0]?.is_error === false, 'a string result is wrapped as a text block, is_error false');
  ok(r2[1]?.is_error === true && r2[1]?.content?.[0]?.text === NOT_RUN, 'a pending tool use without a result gets "Not run…" as an error');
  ok(r2[2]?.is_error === true && r2[2]?.content?.length === 2 && r2[2].content[1].type === 'image', 'an array result keeps its blocks (text + image) and is_error');
  ok(!JSON.stringify(s2.map((e) => e.body)).includes('sevt_old'), 'a result for a tool use that is not pending is dropped');
  ok(s2[1]?.body?.events?.length === 1 && s2[1].body.events[0].type === 'user.message' && s2[1].body.events[0].content[0].text === 'Also make it faster', 'the text goes in a second send, as one user.message');
  const echoedAt = log.findIndex((e) => e.k === 'echoed' && e.sid === 'sesn_tool');
  ok(echoedAt >= 0 && log.indexOf(s2[1]) > echoedAt && !log.some((e) => e.k === 'early-message'), 'the message is sent only after the results\' echo (never refused as early)');
  ok(streamBeforeSend('sesn_tool'), 'the stream is open before the results are sent');
  ok(t2.final?.message?.stop_reason === 'end_turn' && textOf(t2.final) === 'Results read. Faster now.' && t2.lines.filter((l) => l.t === 'final').length === 1 && t2.lines.at(-1).t === 'final' && !t2.errors.length,
    'a stale requires_action idle that arrives before the send returns does not end the turn: one final, after the message ran');

  // ---------------- a session at its spending cap ----------------
  const t3 = await agent({ sessionId: 'sesn_spent', model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'more' }] });
  ok(t3.errors[0]?.kind === 'budget' && !sendsTo('sesn_spent').length, 'a session at its budget gives an error of kind budget and sends nothing');
  const t3b = await agent({ sessionId: 'sesn_unknown', model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'more' }] });
  ok(t3b.errors[0]?.kind === 'terminated', 'a session that no longer exists gives an error of kind terminated (the browser starts a new chat)');

  // ---------------- Stop: the browser goes away mid-turn ----------------
  const t4 = await agent({ sessionId: 'sesn_hang', model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'Write a long program' }] }, { stopAt: (l) => l.t === 'delta' });
  ok(t4.lines.some((l) => l.t === 'delta' && l.v === 'Thinking about'), 'previewed text is relayed while the agent writes');
  ok(await until(() => log.some((e) => e.k === 'interrupt' && e.sid === 'sesn_hang'), 3000), 'when the browser disconnects the session gets a user.interrupt');

  // ---------------- the stream drops: reconnect once and fetch what was missed ----------------
  const t5 = await agent({ sessionId: 'sesn_drop', model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'go' }] });
  ok(t5.final?.message?.stop_reason === 'end_turn' && textOf(t5.final) === 'After the drop.' && log.filter((e) => e.k === 'stream-open' && e.sid === 'sesn_drop').length === 2, 'after a dropped stream it reconnects and finishes the turn from the event history');

  // ---------------- a silent stream: the watchdog reads the history ----------------
  const t6 = await agent({ sessionId: 'sesn_quiet', model: 'claude-opus-5-5', effort: 'high', content: [{ type: 'text', text: 'go' }] });
  ok(t6.final?.message?.stop_reason === 'end_turn' && textOf(t6.final) === 'Seen by the watchdog.', 'when the stream goes silent the watchdog finishes the turn from the event history');
  ok(log.filter((e) => e.k === 'create').length === createsAfterNew, 'requests with a sessionId create no new session');

  // ---------------- the book in the built-in chat ----------------
  const it2 = await chat({ iteration2: true });
  const sys2 = it2?.system?.[0]?.text || '';
  const memoryMd = readFileSync(join(ROOT, 'prompts', 'memory.md'), 'utf8');
  const builtinPara = /<!-- builtin -->\n([\s\S]*?)\n<!-- \/builtin -->/.exec(memoryMd)[1].trim();
  const consolePara = /<!-- console -->\n([\s\S]*?)\n<!-- \/console -->/.exec(memoryMd)[1].trim();
  ok(sys2.includes(builtinPara) && !sys2.includes(consolePara) && !sys2.includes('<!--'), '/api/chat with Iteration 2: memory.md\'s built-in paragraph is in the system prompt, the console one is not');
  const book2 = sys2.slice(sys2.indexOf('## The book'));
  ok(sys2.indexOf('## The book') > sys2.indexOf(builtinPara) && book2.includes('Read this first.') && book2.includes('- mill/f03.md — file 03') && book2.includes("- filip/tricks.md — Filip's tricks"),
    'the built-in prompt carries the book\'s INDEX.md under "## The book"');
  ok(!sys2.includes('rule-07-text') && !sys2.includes('## Entry') && !sys2.includes('Don\'t run a face mill in the dead centre') && !sys2.includes('https://example.com/'), 'but none of the topic files (they are opened with read_book)');
  ok(/^Also in the book \(not in INDEX\.md\): lathe\/turning\.md, mill\/f21\.md, mill\/f22\.md$/m.test(book2), 'files INDEX.md does not list are named after it, so read_book can find them');
  const names2 = it2?.tools?.map((t) => t.name) || [];
  const rb = it2?.tools?.find((t) => t.name === 'read_book');
  ok(names2.includes('read_book') && names2.includes('propose_lesson') && rb.input_schema.required.includes('paths') && rb.input_schema.properties.paths.maxItems === 6 && it2.tools.find((t) => t.name === 'write_program')?.eager_input_streaming === true,
    'with Iteration 2 the built-in chat has read_book (1-6 paths) and propose_lesson, and keeps live typing');
  process.env.CNC_SETUP = '1';
  const { toolsFor, systemPromptFor } = await import('../server.js');
  // ---------------- Settings → Shop book off ----------------
  const noBook = await chat({ iteration2: true, shopBook: false });
  ok(noBook?.system?.[0]?.text === systemPromptFor({ iteration2: true }) && !/shop book|read_book|propose_lesson/i.test(noBook.system[0].text) && !noBook.tools.some((t) => ['read_book', 'propose_lesson'].includes(t.name)) && noBook.tools.some((t) => t.name === 'edit_program'),
    'Shop book off: the built-in chat has Iteration 2 without the book, read_book and propose_lesson');
  await agent({ model: 'claude-opus-5-5', effort: 'high', shopBook: false, content: [{ type: 'text', text: 'Hello' }] });
  const bare = log.filter((e) => e.k === 'create').at(-1).body;
  ok(!bare.resources && bare.agent.id === 'agent_test' && bare.agent.system === systemPromptFor({ iteration2: true, console: true }) && !/shop book|propose_lesson/i.test(bare.agent.system) && bare.agent.tools.every((t) => t.type === 'custom' && t.name !== 'propose_lesson') && bare.agent.tools.some((t) => t.name === 'write_program'),
    'Shop book off: a Console session starts without the mount, the file tools, propose_lesson and the book\'s prompt');
  ok(create.agent.system === undefined && create.agent.tools === undefined, 'with the book on, the agent\'s own prompt and tools stand');
  const consoleTools = toolsFor({ iteration2: true, memory: true, console: true });
  ok(consoleTools.length === 7 && !consoleTools.some((t) => t.name === 'read_book') && consoleTools.some((t) => t.name === 'propose_lesson') && !consoleTools.some((t) => t.eager_input_streaming), 'the Console agent\'s tools have propose_lesson but no read_book (it reads its mount) and no eager streaming');
  const fullLists = log.filter((e) => e.k === 'mem-list' && e.store === 'memstore_book' && e.query.view === 'full');
  ok(fullLists.length >= 2 && fullLists.every((e) => Number(e.query.limit || 20) <= 20) && fullLists.some((e) => e.query.page), 'the book is read with view=full, 20 at a time, paging through');

  const off = await chat(undefined);
  const fixture = readFileSync(join(ROOT, 'test', 'fixtures', 'agent', 'prompt-it2-off.txt'), 'utf8');
  ok(off?.system?.[0]?.text === fixture, 'with Iteration 2 off the system prompt equals the one at commit 8ceb1aa (test/fixtures/agent/prompt-it2-off.txt)');
  ok(off?.tools?.map((t) => t.name).join() === 'write_program,inspect_part,view_simulation', 'with Iteration 2 off the tools are today\'s three');
  const off2 = await chat({ iteration2: false, memory: true, memoryText: 'INJECTED' });
  ok(off2?.system?.[0]?.text === fixture && off2.tools.length === 3, 'the browser cannot switch the book on by itself (features.memory/memoryText are the server\'s)');

  // ---------------- /api/memory ----------------
  const n0 = log.length;
  const mem = await (await call('GET', '/api/memory')).json();
  const lists = log.slice(n0).filter((e) => e.k === 'mem-list' && e.store === 'memstore_book');
  ok(mem.enabled === true && mem.bookStoreName === 'CNC Studio shop book (test)' && mem.book.length === 25 && mem.book.every((f) => typeof f.content === 'string' && f.content.length > 0 && /^[0-9a-f]{64}$/.test(f.sha)) && Array.isArray(mem.inbox),
    'GET /api/memory lists every book file with content and sha (25 files, more than one page)');
  ok(lists.length >= 2 && lists.every((e) => e.query.view === 'full') && lists.some((e) => e.query.page), 'it asks for view=full and follows next_page');

  const rd = await (await call('GET', '/api/memory/read?paths=mill/f05.md,/filip/tricks.md,mill/nope.md')).json();
  ok(rd.files?.map((f) => f.path).join() === 'mill/f05.md,filip/tricks.md' && rd.missing?.join() === 'mill/nope.md', '/api/memory/read returns the files asked for (with or without a leading slash) and names the missing ones');
  ok(rd.files[0].content.includes('- **Rule:** rule-05-text') && !rd.files[0].content.includes('Source') && rd.files[1].content.includes('- **By:** Filip') && !rd.files[1].content.includes('**Source:**'), 'read files come without their Source lines; By lines stay');
  const rdBad = [];
  for (const q of ['../x.md', 'mill/../x.md', 'mill/x.txt', '', 'a.md,b.md,c.md,d.md,e.md,f.md,g.md']) rdBad.push((await call('GET', `/api/memory/read?paths=${encodeURIComponent(q)}`)).status);
  ok(rdBad.every((x) => x === 400), 'it refuses bad paths, no paths and more than six');
  const rd404 = await call('GET', '/api/memory/read?paths=mill/f05.md', undefined, BARE);
  ok(rd404.status === 404 && (await rd404.json()).enabled === false, 'without memory /api/memory/read is 404 {enabled:false}');

  const p1 = await call('POST', '/api/memory/inbox', { title: 'Leave 0.2 mm on walls', lesson: 'Leave 0.2 mm for the finishing pass on walls.', why: 'Filip said so.', topic: 'mill/contours-and-finishing', source: 'user' });
  const p1b = await p1.json();
  ok(p1.ok && /^\/proposed\/\d{4}-\d{2}-\d{2}-leave-0-2-mm-on-walls\.md$/.test(p1b.path) && byPath('memstore_inbox', p1b.path), 'POST /api/memory/inbox writes /proposed/<date>-<slug>.md to the inbox store');
  ok(!byPath('memstore_book', p1b.path), 'a proposal never lands in the book');
  const inbox1 = (await (await call('GET', '/api/memory')).json()).inbox;
  const it = inbox1.find((x) => x.id === p1b.id);
  ok(it?.title === 'Leave 0.2 mm on walls' && it.lesson === 'Leave 0.2 mm for the finishing pass on walls.' && it.why === 'Filip said so.' && it.source === 'user' && it.suggestedPath === '/mill/contours-and-finishing.md' && it.entry.startsWith('## Leave 0.2 mm on walls\n- **Rule:**') && !it.entry.includes('Topic'),
    'the inbox lists the proposal with title, lesson, why, source, suggested file and the entry it would become');
  ok((await call('POST', '/api/memory/inbox', { title: '', lesson: 'x' })).status === 400, 'a proposal needs a title');

  const f01 = byPath('memstore_book', '/mill/f01.md');
  const f01Before = f01.content, f01Sha = f01.content_sha256;
  const n1 = log.length;
  const ap = await call('POST', `/api/memory/inbox/${p1b.id}/approve`, { path: '/mill/f01.md', entry: it.entry });
  const upd = log.slice(n1).find((e) => e.k === 'mem-update' && e.store === 'memstore_book');
  ok(ap.ok && upd?.id === f01.id && upd.body.precondition?.type === 'content_sha256' && upd.body.precondition.content_sha256 === f01Sha, 'approve updates the book file with the sha it read (precondition)');
  ok(f01.content.startsWith(f01Before.trimEnd()) && f01.content.endsWith(`${it.entry}\n`), 'the entry is appended to the file');
  ok(!stores.memstore_inbox.has(p1b.id), 'and the inbox item is deleted');

  const rdAfter = await (await call('GET', '/api/memory/read?paths=mill/f01.md')).json();
  ok(rdAfter.files?.[0]?.content.includes('## Leave 0.2 mm on walls'), 'a memory write refreshes what read_book returns (cache dropped)');

  const p2b = await (await call('POST', '/api/memory/inbox', { title: 'Spring pass on thin walls', lesson: 'Run a spring pass.', why: 'Deflection.', topic: 'mill/new-topic', source: 'simulation' })).json();
  const idx = byPath('memstore_book', '/INDEX.md');
  const idxSha = idx.content_sha256;
  const n2 = log.length;
  const ap2 = await call('POST', `/api/memory/inbox/${p2b.id}/approve`, { path: '/mill/new-topic.md' });
  const created = byPath('memstore_book', '/mill/new-topic.md');
  const idxUpd = log.slice(n2).find((e) => e.k === 'mem-update' && e.id === idx.id);
  ok(ap2.ok && created?.content.includes('## Spring pass on thin walls') && created.content.includes('- **Rule:** Run a spring pass.') && !stores.memstore_inbox.has(p2b.id), 'approve into a new path creates the file with the entry (from the proposal when none is sent) and empties the inbox');
  ok(idxUpd?.body?.precondition?.content_sha256 === idxSha && /^- mill\/new-topic\.md — /m.test(idx.content), 'a new book file gets a line in /INDEX.md (updated with its sha)');
  const sysAfter = (await chat({ iteration2: true }))?.system?.[0]?.text || '';
  ok(/^- mill\/new-topic\.md — New topic$/m.test(sysAfter), 'and the next built-in chat has it in its INDEX.md');

  const tr = await call('PUT', '/api/memory/book', { path: '/filip/more.md', content: '# More tricks\n\n## One\n- **Rule:** r\n' });
  ok(tr.ok && byPath('memstore_book', '/filip/more.md') && /^- filip\/more\.md — More tricks$/m.test(byPath('memstore_book', '/INDEX.md').content), 'PUT without an id creates a file and adds it to INDEX.md with its title');

  const f02 = byPath('memstore_book', '/mill/f02.md');
  const c409 = await call('PUT', '/api/memory/book', { id: f02.id, path: '/mill/f02.md', content: 'x', sha: '0'.repeat(64) });
  ok(c409.status === 409 && /refresh/i.test((await c409.json()).error) && f02.content === fileText('02'), 'an edit with a stale sha is passed on as 409 (changed elsewhere, refresh)');
  const nBad = log.filter((e) => e.k.startsWith('mem-') && e.k !== 'mem-list' && e.k !== 'mem-get').length;
  const bad = [];
  for (const path of ['/../x.md', '/mill/../x.md', '/mill/x.txt', 'mill/x.md', '/Mill/x.md', '/mill/x y.md', '/mill//x.md']) bad.push((await call('PUT', '/api/memory/book', { path, content: 'x' })).status);
  bad.push((await call('POST', `/api/memory/inbox/${'mem_x'}/approve`, { path: '/../etc.md' })).status);
  ok(bad.every((s) => s === 400) && log.filter((e) => e.k.startsWith('mem-') && e.k !== 'mem-list' && e.k !== 'mem-get').length === nBad, 'bad paths are refused (400) and never reach the store');
  const idx2 = byPath('memstore_book', '/INDEX.md');
  const okIdx = await call('PUT', '/api/memory/book', { id: idx2.id, path: '/INDEX.md', content: `${idx2.content}- extra line\n`, sha: idx2.content_sha256 });
  ok(okIdx.ok && byPath('memstore_book', '/INDEX.md').content.endsWith('- extra line\n'), '/INDEX.md is a valid path and can be edited');

  const f03 = byPath('memstore_book', '/mill/f03.md');
  const d409 = await call('DELETE', `/api/memory/book/${f03.id}?sha=${'1'.repeat(64)}`);
  const dOk = await call('DELETE', `/api/memory/book/${f03.id}?sha=${f03.content_sha256}`);
  ok(d409.status === 409 && dOk.ok && !byPath('memstore_book', '/mill/f03.md'), 'delete takes the sha: a stale one is 409, the right one deletes');
  const p3b = await (await call('POST', '/api/memory/inbox', { title: 'Reject me', lesson: 'x', why: 'y', topic: 'mill/x', source: 'claude' })).json();
  ok((await call('DELETE', `/api/memory/inbox/${p3b.id}`)).ok && !stores.memstore_inbox.has(p3b.id), 'DELETE /api/memory/inbox/:id rejects a proposal');
} finally {
  srv.kill();
  bare.kill();
  for (const s of sessions.values()) for (const r of s.streams) r.end();
  fake.close();
  fake.closeAllConnections?.();
  rmSync(DATA, { recursive: true, force: true });
  rmSync(BARE_DATA, { recursive: true, force: true });
}
process.exitCode = fails ? 1 : 0;
