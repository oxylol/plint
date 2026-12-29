// CNC Studio's Console agent and shop book, server side (Iteration 2; plan: .scratch/plan-cnc-agent.md §3.3).
//   POST /api/agent        one turn of the browser's chat loop on a Managed Agents session ("CNC Studio" in Claude
//                          Console), relayed in /api/chat's NDJSON protocol (agent/relay.js) plus {t:'session'}
//   /api/memory*           the two memory stores: the shop book and the lessons inbox
//   memoryText()           the book's INDEX.md, for the built-in chat's system prompt (it opens files with read_book)
//   /api/memory/read       the read_book tool of the built-in chat: book files, Source lines left out
//   agentStatus()          what /api/status says about them
// The agent and the stores live in the workspace of the server's key, so they always use it (new Anthropic()),
// never a key typed into the browser. Ids come from DATA_DIR/agent.json, written by agent/setup.mjs.
// No side effects at import; server.js calls initAgent() with its helpers (it cannot be imported from here).
import { readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';
import Anthropic from '@anthropic-ai/sdk';

let ctx = null; // {DATA_DIR, describeError, sendJson, readJson, toolsFor, systemPromptFor, heartbeat, MODELS, EFFORTS}
export function initAgent(c) { ctx = c; }

let client = null;
const api = () => (client ||= new Anthropic());

const DELTAS = ['agent.message', 'agent.thinking'];
const BOOK_PATH = /^\/([a-z0-9_-]+\/)*[A-Za-z0-9_-]+\.md$/; // /INDEX.md, /mill/face-milling.md; never ..
const API_ID = /^[A-Za-z0-9_-]{1,128}$/;
const BOOK_TTL = 60_000;
const WATCHDOG_MS = Number(process.env.CNC_AGENT_WATCHDOG_MS) || 120_000;
const ECHO_WAIT_MS = 60_000;
const GONE = 'The Console session of this chat has ended. A new message starts a new chat.';
const BUDGET = 'This chat reached its spending cap. A new message starts a new chat.';
const NOT_RUN = 'Not run: the user stopped this step.';

// --------------------------------------------------------------------------
// agent.json (re-read when it changes) and readiness
// --------------------------------------------------------------------------
let cfg = { mtimeMs: -1, value: null };
async function readConfig() {
  if (!ctx?.DATA_DIR) return null;
  try {
    const file = join(ctx.DATA_DIR, 'agent.json');
    const st = await stat(file);
    if (st.mtimeMs !== cfg.mtimeMs) cfg = { mtimeMs: st.mtimeMs, value: JSON.parse(await readFile(file, 'utf8')) };
  } catch {
    cfg = { mtimeMs: -1, value: null };
  }
  return cfg.value;
}
const serverKey = () => Boolean(process.env.ANTHROPIC_API_KEY || process.env.ANTHROPIC_AUTH_TOKEN);
const agentReady = (a) => Boolean(serverKey() && a?.agentId && a?.environmentId && a?.bookStoreId);
const storesReady = (a) => Boolean(serverKey() && a?.bookStoreId && a?.inboxStoreId);

export async function agentStatus() {
  const a = await readConfig();
  return {
    agent: { ready: agentReady(a), name: `CNC Studio${a?.suffix || ''}` },
    memory: { ready: storesReady(a) },
  };
}
export async function memoryReady() { return storesReady(await readConfig()); }

// --------------------------------------------------------------------------
// memory store helpers
// --------------------------------------------------------------------------
const memories = () => api().beta.memoryStores.memories;
const conflict = (e) => e?.status === 409;
const WRITE = { maxRetries: 0 }; // the SDK retries a 409 (and a create could land twice): a write is tried once

// every memory of a store with its content (view=full: at most 20 per page, the SDK pages through)
async function listStore(storeId, params = {}) {
  const out = [];
  for await (const m of memories().list(storeId, { view: 'full', limit: 20, ...params })) if (m?.type !== 'memory_prefix') out.push(m);
  return out.sort((a, b) => a.path.localeCompare(b.path));
}
async function findByPath(storeId, path) {
  const dir = path.slice(0, path.lastIndexOf('/') + 1);
  for await (const m of memories().list(storeId, { view: 'basic', ...(dir !== '/' ? { path_prefix: dir } : {}) })) if (m?.path === path) return m;
  return null;
}
const retrieve = (storeId, id) => memories().retrieve(id, { memory_store_id: storeId, view: 'full' });
const sha256Of = (m) => m.content_sha256;
const titleOf = (path, content) => /^# +(.+)$/m.exec(content || '')?.[1]?.trim()
  || path.split('/').pop().replace(/\.md$/, '').replace(/[-_]+/g, ' ').replace(/^./, (c) => c.toUpperCase());

// a new book file gets a line in /INDEX.md: the agent finds files through it
async function addToIndex(storeId, path, content) {
  if (path === '/INDEX.md') return;
  const rel = path.slice(1);
  const line = `- ${rel} — ${titleOf(path, content)}`;
  for (let attempt = 0; attempt < 2; attempt++) {
    const found = await findByPath(storeId, '/INDEX.md');
    if (!found) {
      try { await memories().create(storeId, { path: '/INDEX.md', content: `# Shop book\n\n${line}\n` }, WRITE); return; } catch (e) { if (conflict(e)) continue; throw e; }
    }
    const index = await retrieve(storeId, found.id);
    if (new RegExp(`^- ${rel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(\\s|$)`, 'm').test(index.content || '')) return;
    try {
      await memories().update(found.id, { memory_store_id: storeId, content: `${(index.content || '').trimEnd()}\n${line}\n`, precondition: { type: 'content_sha256', content_sha256: sha256Of(index) } }, WRITE);
      return;
    } catch (e) { if (!conflict(e) || attempt) throw e; }
  }
}

// append an entry to a book file: update with the sha it was read at, or create the file (and its INDEX line)
async function appendToBook(storeId, path, entry) {
  const found = await findByPath(storeId, path);
  if (!found) {
    const content = `# ${titleOf(path, '')}\n\n${entry.trim()}\n`;
    const m = await memories().create(storeId, { path, content }, WRITE);
    await addToIndex(storeId, path, content);
    return { id: m.id, path, created: true };
  }
  const file = await retrieve(storeId, found.id);
  const m = await memories().update(found.id, { memory_store_id: storeId, content: `${(file.content || '').trimEnd()}\n\n${entry.trim()}\n`, precondition: { type: 'content_sha256', content_sha256: sha256Of(file) } }, WRITE);
  return { id: m.id, path, created: false };
}

// --------------------------------------------------------------------------
// the book for the built-in chat: its INDEX.md goes into the system prompt (memoryText), the topic files are read
// on demand with the read_book tool (GET /api/memory/read), like the Console agent reads its mount
// --------------------------------------------------------------------------
// The whole store, cached for BOOK_TTL. An older copy is used at once while a fresh one is fetched in the
// background (a chat does not wait ~1-2 s for ten pages once a minute); after a write in the Memory tab the next
// read waits for the new book. A failed fetch keeps the last good copy.
let book = { storeId: null, at: 0, files: null, gen: 0 };
let bookGen = 0; // bumped by every write
let background = null;
const invalidateBook = () => { bookGen++; };
async function fetchBook(storeId) {
  const gen = bookGen;
  const files = new Map((await listStore(storeId)).map((m) => [m.path, m.content ?? '']));
  if (gen === bookGen || book.gen !== bookGen) book = { storeId, at: Date.now(), files, gen };
}
// the book's files (path -> content), or null when it cannot be read and there is no copy
async function bookFiles(a) {
  const have = book.storeId === a.bookStoreId && book.files != null;
  const warn = (e) => { console.warn(`[memory] could not read the shop book${have ? ', using the last copy' : ''}: ${ctx.describeError(e).message}`); if (have) book.at = Date.now(); };
  if (have && book.gen === bookGen) {
    if (Date.now() - book.at >= BOOK_TTL && !background) background = fetchBook(a.bookStoreId).catch(warn).finally(() => { background = null; });
    return book.files;
  }
  try { await fetchBook(a.bookStoreId); } catch (e) { warn(e); if (!have) return null; }
  return book.files;
}
// without the Source lines (the files, the store and the Memory tab keep them): fewer tokens for the model
const withoutSources = (content) => content.split('\n').filter((l) => !/^\s*-\s+\*\*Source:\*\*/.test(l)).join('\n').trim();

// INDEX.md, plus any file it does not list (added in Console), so read_book can find every file
function indexText(files) {
  const index = files.get('/INDEX.md') || '';
  const listed = new Set([...index.matchAll(/^\s*[-*]\s+`?\/?([A-Za-z0-9_/-]+\.md)`?/gm)].map((m) => `/${m[1]}`));
  const others = [...files.keys()].filter((p) => p !== '/INDEX.md' && !listed.has(p)).sort().map((p) => p.slice(1));
  return [withoutSources(index), others.length ? `Also in the book (not in INDEX.md): ${others.join(', ')}` : ''].filter(Boolean).join('\n\n');
}

export async function memoryText() {
  const a = await readConfig();
  if (!storesReady(a)) return null;
  const files = await bookFiles(a);
  return files ? indexText(files) : '(The shop book could not be read just now: its INDEX.md is missing here, so read_book has no list to go by.)';
}

// read_book: up to 6 book files, Source lines left out
const READ_MAX = 6;
async function readBook(a, rawPaths) {
  const files = await bookFiles(a);
  if (!files) throw Object.assign(new Error('The shop book could not be read just now.'), { status: 502 });
  const out = { files: [], missing: [] };
  for (const p of rawPaths) {
    const rel = p.slice(1);
    if (files.has(p)) out.files.push({ path: rel, content: withoutSources(files.get(p)) });
    else out.missing.push(rel);
  }
  return out;
}

// --------------------------------------------------------------------------
// lessons inbox: one file per proposal, /proposed/<yyyy-mm-dd>-<slug>.md, written as the book entry it would become
// --------------------------------------------------------------------------
const SOURCES = { user: 'Filip', simulation: 'Filip (approved; shown by a CNC Studio simulation)', claude: 'Filip (approved; proposed by Claude)' };
const clean = (v, max, oneLine) => {
  let s = typeof v === 'string' ? v.trim() : '';
  if (oneLine) s = s.replace(/\s*\n\s*/g, ' ');
  return s.slice(0, max);
};
const today = () => new Date().toISOString().slice(0, 10);
const slugOf = (s) => s.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60).replace(/-+$/, '') || 'lesson';

function proposalContent({ title, lesson, why, topic, source }) {
  const entry = [`## ${title}`, `- **Rule:** ${lesson}`, `- **Why:** ${why || '—'}`, `- **Source:** ${SOURCES[source]}`, ...(source === 'user' ? ['- **By:** Filip'] : [])].join('\n');
  return `${entry}\n- **Topic:** ${topic || '—'}\n- **Proposed:** ${today()} by Claude (from: ${source})\n`;
}
function parseProposal(content = '') {
  const field = (k) => new RegExp(`^- \\*\\*${k}:\\*\\* ?(.*)$`, 'm').exec(content)?.[1]?.trim() ?? '';
  const topic = field('Topic').replace(/^—$/, '');
  const rel = topic.replace(/^\/+/, '').replace(/\.md$/, '');
  const suggestedPath = BOOK_PATH.test(`/${rel}.md`) ? `/${rel}.md` : null;
  return {
    title: /^## +(.+)$/m.exec(content)?.[1]?.trim() ?? '',
    lesson: field('Rule'),
    why: field('Why').replace(/^—$/, ''),
    topic,
    source: /\(from: (\w+)\)/.exec(field('Proposed'))?.[1] ?? '',
    suggestedPath,
    entry: content.split('\n').filter((l) => !/^- \*\*(Topic|Proposed):\*\*/.test(l)).join('\n').trim(),
  };
}

// --------------------------------------------------------------------------
// /api/memory routes
// --------------------------------------------------------------------------
export async function handleMemory(req, res, url) {
  const m = /^\/api\/memory(?:\/(book|inbox|read)(?:\/([^/]+))?(\/approve)?)?$/.exec(url.pathname);
  if (!m) return false;
  const { sendJson, readJson, describeError } = ctx;
  const a = await readConfig();
  if (!storesReady(a)) return sendJson(res, 404, { enabled: false });
  const [, kind, rawId, approve] = m;
  const id = rawId ? decodeURIComponent(rawId) : null;
  if (id !== null && !API_ID.test(id)) return sendJson(res, 400, { error: 'bad id' });
  const body = async () => { try { return (await readJson(req, 1024 * 1024)) || {}; } catch { return null; } };
  const bookId = a.bookStoreId, inboxId = a.inboxStoreId;
  try {
    if (!kind) {
      if (req.method !== 'GET') return sendJson(res, 405, { error: 'method not allowed' });
      const gen = bookGen;
      const [files, proposals] = await Promise.all([listStore(bookId), listStore(inboxId)]);
      bookCacheFrom(bookId, files, gen);
      return sendJson(res, 200, {
        enabled: true,
        bookStoreName: a.bookStoreName || null,
        book: files.map((f) => ({ id: f.id, path: f.path, content: f.content ?? '', sha: f.content_sha256 })),
        inbox: proposals.map((f) => ({ id: f.id, path: f.path, content: f.content ?? '', sha: f.content_sha256, ...parseProposal(f.content ?? '') })),
      });
    }
    if (kind === 'read') { // GET /api/memory/read?paths=mill/face-milling.md,filip/tricks.md (the read_book tool)
      if (req.method !== 'GET' || id) return sendJson(res, 405, { error: 'method not allowed' });
      const paths = [...new Set(url.searchParams.getAll('paths').flatMap((v) => v.split(',')).map((v) => v.trim()).filter(Boolean).map((v) => (v.startsWith('/') ? v : `/${v}`)))];
      if (!paths.length || paths.length > READ_MAX) return sendJson(res, 400, { error: `give 1 to ${READ_MAX} book paths` });
      const bad = paths.filter((p) => !BOOK_PATH.test(p));
      if (bad.length) return sendJson(res, 400, { error: `bad path: ${bad.map((p) => p.slice(1)).join(', ')} (folder/file.md, as INDEX.md lists them)` });
      return sendJson(res, 200, await readBook(a, paths));
    }
    if (kind === 'book') {
      if (req.method === 'PUT' && !id) {
        const b = await body();
        if (!b) return sendJson(res, 400, { error: 'bad JSON' });
        if (typeof b.path !== 'string' || !BOOK_PATH.test(b.path)) return sendJson(res, 400, { error: 'bad path: /folder/file.md, lowercase folders' });
        if (typeof b.content !== 'string' || Buffer.byteLength(b.content) > 102_400) return sendJson(res, 400, { error: 'content must be text of at most 100 kB' });
        invalidateBook();
        if (!b.id) {
          const created = await memories().create(bookId, { path: b.path, content: b.content }, WRITE);
          await addToIndex(bookId, b.path, b.content);
          return sendJson(res, 200, { id: created.id, path: created.path, sha: created.content_sha256 });
        }
        if (typeof b.id !== 'string' || !API_ID.test(b.id) || typeof b.sha !== 'string' || !b.sha) return sendJson(res, 400, { error: 'an update needs the id and the sha it was read at' });
        const updated = await memories().update(b.id, { memory_store_id: bookId, content: b.content, precondition: { type: 'content_sha256', content_sha256: b.sha } }, WRITE);
        return sendJson(res, 200, { id: updated.id, path: updated.path, sha: updated.content_sha256 });
      }
      if (req.method === 'DELETE' && id) {
        const sha = url.searchParams.get('sha');
        invalidateBook();
        await memories().delete(id, { memory_store_id: bookId, ...(sha ? { expected_content_sha256: sha } : {}) }, WRITE);
        return sendJson(res, 200, { ok: true });
      }
      return sendJson(res, 405, { error: 'method not allowed' });
    }
    // inbox
    if (req.method === 'POST' && !id) {
      const b = await body();
      if (!b) return sendJson(res, 400, { error: 'bad JSON' });
      const p = { title: clean(b.title, 200, true), lesson: clean(b.lesson, 4000), why: clean(b.why, 4000), topic: clean(b.topic, 120, true), source: SOURCES[b.source] ? b.source : 'claude' };
      if (!p.title || !p.lesson) return sendJson(res, 400, { error: 'a lesson needs a title and the lesson' });
      const content = proposalContent(p);
      const base = `/proposed/${today()}-${slugOf(p.title)}`;
      for (let n = 1; n <= 20; n++) {
        try {
          const created = await memories().create(inboxId, { path: `${base}${n > 1 ? `-${n}` : ''}.md`, content }, WRITE);
          return sendJson(res, 200, { id: created.id, path: created.path });
        } catch (e) { if (!conflict(e)) throw e; }
      }
      return sendJson(res, 409, { error: 'too many lessons with this title today' });
    }
    if (req.method === 'POST' && id && approve) {
      const b = await body();
      if (!b) return sendJson(res, 400, { error: 'bad JSON' });
      if (typeof b.path !== 'string' || !BOOK_PATH.test(b.path)) return sendJson(res, 400, { error: 'bad path: /folder/file.md, lowercase folders' });
      let entry = typeof b.entry === 'string' ? b.entry.trim() : '';
      if (!entry) entry = parseProposal((await retrieve(inboxId, id)).content ?? '').entry;
      if (!entry) return sendJson(res, 400, { error: 'nothing to append' });
      invalidateBook();
      const done = await appendToBook(bookId, b.path, entry);
      await memories().delete(id, { memory_store_id: inboxId }, WRITE);
      return sendJson(res, 200, { ok: true, ...done });
    }
    if (req.method === 'DELETE' && id && !approve) {
      await memories().delete(id, { memory_store_id: inboxId }, WRITE);
      return sendJson(res, 200, { ok: true });
    }
    return sendJson(res, 405, { error: 'method not allowed' });
  } catch (e) {
    if (conflict(e)) return sendJson(res, 409, { error: 'Changed elsewhere (in Claude Console or another tab): refresh and try again.' });
    const err = describeError(e);
    console.error(`[memory] ${err.status} ${err.message}`);
    return sendJson(res, err.status >= 400 && err.status < 600 ? err.status : 500, { error: err.message, kind: err.kind });
  } finally {
    if (req.method !== 'GET') invalidateBook(); // also after the write: a fetch that ran during it is not fresh
  }
}
// a full listing is a fresh copy of the book: keep it for the built-in chat
function bookCacheFrom(storeId, files, gen) { if (gen === bookGen) book = { storeId, at: Date.now(), files: new Map(files.map((m) => [m.path, m.content ?? ''])), gen }; }

// --------------------------------------------------------------------------
// /api/agent: one turn on a Console session
// body {sessionId?, model, effort, content, shopBook?}: content is the browser's last user turn (text, image, document,
// tool_result blocks). Tool results answer the session's pending custom tool uses; the rest goes in as one
// user.message, sent only after the results' echo (a message while the session waits on results is a 400).
// --------------------------------------------------------------------------
const sessionModels = new Map(); // session id -> the model it resolved to at creation

const textBlock = (text) => ({ type: 'text', text: String(text ?? '') || '(empty)' });
function blocksOf(content) {
  if (typeof content === 'string') return [textBlock(content)];
  if (!Array.isArray(content)) return [textBlock('')];
  const out = [];
  for (const b of content) {
    if (b?.type === 'text') out.push(textBlock(b.text));
    else if ((b?.type === 'image' || b?.type === 'document') && b.source) { const { cache_control, ...rest } = b; out.push(rest); }
  }
  return out.length ? out : [textBlock('')];
}

export async function handleAgent(req, res) {
  const { sendJson, readJson, describeError, MODELS, EFFORTS } = ctx;
  let body;
  try { body = await readJson(req); } catch (e) { return sendJson(res, 400, { error: `Bad request: ${e.message}` }); }
  const a = await readConfig();
  if (!agentReady(a)) return sendJson(res, 409, { error: 'The Console agent is not set up' });
  const content = typeof body?.content === 'string' ? [{ type: 'text', text: body.content }] : body?.content;
  if (!Array.isArray(content) || !content.length) return sendJson(res, 400, { error: 'content must be a non-empty array' });
  const model = (MODELS.find((m) => m.id === body.model) || MODELS[0]).id;
  const effort = (EFFORTS || ['low', 'medium', 'high', 'xhigh', 'max']).includes(body.effort) ? body.effort : 'high';

  res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no' });
  const send = (o) => { if (!res.writableEnded) res.write(JSON.stringify(o) + '\n'); };
  ctx.heartbeat(res);
  const turn = { sid: null, stream: null, sent: false, finished: false, closed: false, notify: () => {} };
  res.on('close', () => {
    if (turn.finished) return;
    turn.closed = true; // the browser went away (Stop): interrupt the session and stop reading
    if (turn.sid && turn.sent) api().beta.sessions.events.send(turn.sid, { events: [{ type: 'user.interrupt' }] }).catch((e) => console.error(`[agent] interrupt: ${describeError(e).message}`));
    try { turn.stream?.controller.abort(); } catch { /* already closed */ }
    turn.notify();
  });
  try {
    await agentTurn(a, { sessionId: body.sessionId, model, effort, content, shopBook: body.shopBook !== false }, send, turn);
  } catch (e) {
    const err = describeError(e);
    if (!turn.closed) {
      if (err.kind !== 'aborted') console.error(`[agent] ${err.status} ${err.message}`);
      send({ t: 'error', ...err });
    }
  }
  turn.finished = true;
  res.end();
}

// Settings → Shop book off: the session gets no mount, and the agent's prompt and tools without the book (the file tools
// are only there to read it). The agent itself stays as it is in Console.
function withoutBook() {
  const features = { iteration2: true, console: true };
  return {
    system: ctx.systemPromptFor(features),
    tools: ctx.toolsFor(features).map(({ name, description, input_schema }) => ({ type: 'custom', name, description, input_schema })),
  };
}

async function agentTurn(a, { sessionId, model, effort, content, shopBook }, send, turn) {
  const S = api().beta.sessions;
  let sid = typeof sessionId === 'string' && API_ID.test(sessionId) ? sessionId : null;
  let resolved;
  let pending = [];
  if (!sid) {
    const params = {
      agent: { type: 'agent_with_overrides', id: a.agentId, model: { id: model, effort }, ...(shopBook ? {} : withoutBook()) },
      environment_id: a.environmentId,
      ...(shopBook ? { resources: [{ type: 'memory_store', memory_store_id: a.bookStoreId, access: 'read_only', instructions: 'The shop book. Read INDEX.md at the start of a chat and the topic files before programming.' }] } : {}),
      title: `CNC Studio ${stamp()}`,
      metadata: { app: 'cnc-studio' },
    };
    const cents = Math.round(Number(process.env.CNC_AGENT_BUDGET_CENTS));
    if (process.env.CNC_AGENT_BUDGET_CENTS && cents > 0) params.budget = { type: 'limit', max_list_cost: { amount: String(cents), currency: 'USD' } };
    const session = await S.create(params);
    sid = turn.sid = session.id;
    resolved = session.agent?.model?.id || model;
    sessionModels.set(sid, resolved);
    send({ t: 'session', id: sid, model: resolved });
  } else {
    turn.sid = sid;
    let session, lastIdle;
    try {
      [session, lastIdle] = await Promise.all([
        S.retrieve(sid),
        S.events.list(sid, { order: 'desc', types: ['session.status_idle'], limit: 1 }).then((page) => page.data?.[0] ?? null),
      ]);
    } catch (e) {
      if (e?.status === 404) return send({ t: 'error', status: 404, kind: 'terminated', message: GONE });
      throw e;
    }
    if (session.status === 'terminated' || session.archived_at) return send({ t: 'error', status: 410, kind: 'terminated', message: GONE });
    if (lastIdle?.stop_reason?.type === 'budget_reached') return send({ t: 'error', status: 402, kind: 'budget', message: BUDGET });
    resolved = session.agent?.model?.id || sessionModels.get(sid) || model;
    if (lastIdle?.stop_reason?.type === 'requires_action') pending = (lastIdle.stop_reason.event_ids || []).filter((x) => typeof x === 'string');
  }

  // tool results only for the custom tool uses the session waits on (a merged turn after a Stop can carry
  // results it already has); a pending one without a result was stopped by the user
  const given = new Map(content.filter((b) => b?.type === 'tool_result').map((b) => [b.tool_use_id, b]));
  const results = pending.map((id) => {
    const b = given.get(id);
    if (!b) return { type: 'user.custom_tool_result', custom_tool_use_id: id, content: [textBlock(NOT_RUN)], is_error: true };
    return { type: 'user.custom_tool_result', custom_tool_use_id: id, content: blocksOf(b.content), is_error: Boolean(b.is_error) };
  });
  const rest = content.filter((b) => b?.type !== 'tool_result');
  const message = rest.length ? { type: 'user.message', content: blocksOf(rest) } : null;
  if (!results.length && !message) return send({ t: 'error', status: 400, kind: 'bad_request', message: 'Nothing to send: the session already has these tool results.' });

  const { createRelay } = await import('./agent/relay.js');
  const relay = createRelay({ model: resolved });
  const reader = new SessionReader(S, sid, relay, send, turn);
  await reader.open(); // the stream does not replay: open it (headers back) before anything is sent
  if (turn.closed) return reader.close();
  try {
    // The stream is read into a queue meanwhile; the relay is fed only after every send of this turn is
    // expected: a stale idle can arrive before a send returns, and with nothing expected it would end the turn.
    if (results.length) {
      const ids = idsOf(await S.events.send(sid, { events: results }));
      turn.sent = true;
      reader.sent(ids);
      relay.expect(ids);
      if (message) await reader.echoed(ids);
    }
    if (message && !turn.closed) {
      const r2 = await sendMessage(S, sid, message);
      turn.sent = true;
      if (r2) { reader.sent(idsOf(r2)); relay.expect(idsOf(r2)); }
    }
    await reader.done();
  } finally {
    reader.close();
  }
}

const idsOf = (r) => (r?.data ?? []).map((e) => e?.id).filter((x) => typeof x === 'string' && x);
const stamp = () => {
  try { return new Date().toLocaleString('sv-SE', { timeZone: 'Europe/Stockholm' }).slice(0, 16); } catch { return new Date().toISOString().slice(0, 16).replace('T', ' '); }
};

// the results' echo was seen, but the session may take a moment to accept a message: retry that 400 briefly.
// If it never accepts it (the agent asked for another tool first), the turn ends on that request and the
// message is dropped with a warning.
async function sendMessage(S, sid, message) {
  for (let attempt = 0; ; attempt++) {
    try { return await S.events.send(sid, { events: [message] }); } catch (e) {
      if (e?.status === 400 && /waiting on responses/i.test(String(e?.message)) && attempt < 5) { await sleep(300); continue; }
      if (e?.status === 400 && /waiting on responses/i.test(String(e?.message))) { console.warn(`[agent] ${sid}: the session did not take the message: ${e.message}`); return null; }
      throw e;
    }
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Reads the session's stream into a queue (from before the first send) and, in done(), feeds the relay from it.
// A drop is survived once by reconnecting and fetching what was missed (the events after the last one seen); a
// silent stream is checked against the event history every WATCHDOG_MS.
class SessionReader {
  constructor(S, sid, relay, send, turn) {
    Object.assign(this, { S, sid, relay, send, turn });
    this.queue = [];
    this.seen = new Set();
    this.firstSent = null;
    this.finished = false;
    this.failure = null;
    this.waiters = new Set();
    this.lastEventAt = Date.now();
    this.silentSince = Date.now();
    turn.notify = () => this.wake();
  }
  wake() { for (const w of [...this.waiters]) w(); }
  wait(ms) {
    return new Promise((resolve) => {
      const w = () => { clearTimeout(t); this.waiters.delete(w); resolve(); };
      const t = setTimeout(w, ms);
      this.waiters.add(w);
    });
  }
  async open() {
    this.stream = this.turn.stream = await this.S.events.stream(this.sid, { event_deltas: DELTAS });
    this.pumping = this.pumpLoop();
    this.watchdog = setInterval(() => this.check().catch((e) => this.fail(e)), Math.max(250, Math.min(WATCHDOG_MS / 4, 10_000)));
  }
  push(ev) {
    if (!ev || typeof ev !== 'object') return;
    if (typeof ev.id === 'string') { if (this.seen.has(ev.id)) return; this.seen.add(ev.id); }
    this.lastEventAt = this.silentSince = Date.now();
    this.queue.push(ev);
    this.wake();
  }
  async pumpLoop() {
    let reconnected = false;
    for (;;) {
      let dropped = null;
      try { for await (const ev of this.stream) this.push(ev); } catch (e) { dropped = e; }
      if (this.finished || this.turn.closed) return;
      if (reconnected) return this.fail(dropped || new Error('The connection to the Console agent dropped.'));
      reconnected = true;
      console.warn(`[agent] ${this.sid}: stream dropped${dropped ? ` (${dropped.message})` : ''}; reconnecting`);
      try {
        this.stream = this.turn.stream = await this.S.events.stream(this.sid, { event_deltas: DELTAS });
        await this.catchUp();
      } catch (e) { return this.fail(e); }
    }
  }
  // events in the history after the last one this stream delivered (or from the first one this turn sent)
  async catchUp() {
    if (!this.firstSent && !this.seen.size) return;
    const missed = [];
    for await (const ev of this.S.events.list(this.sid, { order: 'desc', limit: 100 })) {
      if (this.seen.has(ev.id)) break;
      missed.push(ev);
      if (ev.id === this.firstSent || missed.length >= 2000) break;
    }
    for (const ev of missed.reverse()) this.push(ev);
  }
  async check() {
    if (this.finished || this.turn.closed || this.checking || Date.now() - this.lastEventAt < WATCHDOG_MS) return;
    this.checking = true;
    try {
      await this.catchUp();
      if (Date.now() - this.lastEventAt < WATCHDOG_MS) return; // it caught up
      const s = await this.S.retrieve(this.sid);
      if (s.status === 'running' && Date.now() - this.silentSince < 15 * 60_000) { this.lastEventAt = Date.now(); return; } // long model request: keep waiting
      this.fail(new Error(`The Console agent stopped answering (session ${s.status}).`));
    } finally { this.checking = false; }
  }
  sent(ids) { if (!this.firstSent && ids.length) this.firstSent = ids[0]; }
  async echoed(ids) {
    const until = Date.now() + ECHO_WAIT_MS;
    while (!ids.every((id) => this.seen.has(id))) {
      if (this.turn.closed || this.finished || this.failure) return;
      if (Date.now() > until) throw new Error('The Console agent did not take the tool results in time.');
      await this.wait(1000);
    }
  }
  fail(e) { if (!this.failure) { this.failure = e; this.wake(); } }
  // feed the relay until it says the turn is done
  async done() {
    while (!this.finished) {
      if (this.turn.closed) return;
      if (this.failure) throw this.failure;
      if (!this.queue.length) { await this.wait(1000); continue; }
      const { emit, done } = this.relay.onEvent(this.queue.shift());
      for (const o of emit || []) this.send(o);
      if (done) { this.finished = true; break; }
    }
  }
  close() {
    this.finished = true;
    clearInterval(this.watchdog);
    try { this.stream?.controller.abort(); } catch { /* closed */ }
    this.wake();
  }
}
