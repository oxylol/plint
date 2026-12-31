// Strand's server: the page, the Claude API as a stream, and the work kept on the server so every device has the same.
//   PORT 5300 · HOST 127.0.0.1 · ANTHROPIC_API_KEY · DATA_DIR ./data · THEME_DIR (tests only: serves /_plint) · MOCK_CLAUDE=1
import http from 'node:http';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises';
import { gzipSync, gunzipSync } from 'node:zlib';
import { dirname, extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import Anthropic from '@anthropic-ai/sdk';
import { fetchProfiles } from './scripts/fetch-profiles.mjs';
import { TOOLS } from './prompts/tools.js';

const ROOT = dirname(fileURLToPath(import.meta.url)), PORT = Number(process.env.PORT) || 5300, HOST = process.env.HOST || '127.0.0.1', DATA = process.env.DATA_DIR || join(ROOT, 'data'), MOCK = process.env.MOCK_CLAUDE === '1';
const data = (...p) => join(DATA, ...p), MB = 1024 * 1024;

// US$ per million tokens: input, output, read from the cache (writing to it costs 1.25 × input)
export const MODELS = [
  { id: 'claude-opus-5-6', label: 'Opus 5.6', fallbacks: true, price: { in: 4, out: 20, cache: 0.2 } },
  { id: 'claude-opus-5-5', label: 'Opus 5.5', fallbacks: true, price: { in: 4, out: 20, cache: 0.2 } },
  { id: 'claude-fable-5-2', label: 'Fable 5.2', fallbacks: true, price: { in: 8, out: 40, cache: 0.2 } },
  { id: 'claude-sonnet-5-6', label: 'Sonnet 5.6', fallbacks: true, price: { in: 2, out: 10, cache: 0.1 } },
  { id: 'claude-sonnet-5-5', label: 'Sonnet 5.5', fallbacks: true, price: { in: 2, out: 10, cache: 0.1 } },
  { id: 'claude-haiku-5-5', label: 'Haiku 5.5', fallbacks: false, price: { in: 0.1, out: 0.5, cache: 0.01 } },
];
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];

// ------------------------------------------------------------------ small things
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.webmanifest': 'application/manifest+json' };
const STATIC = [['/vendor/three/', 'node_modules/three'], ['/vendor/codemirror/', 'node_modules/codemirror'], ['/vendor/clipper-lib/', 'node_modules/clipper-lib'], ['/', 'public']].map(([p, d]) => [p, join(ROOT, d)]);
if (process.env.THEME_DIR) STATIC.unshift(['/_plint/', process.env.THEME_DIR]);
const json = (res, status, body) => { res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }); res.end(JSON.stringify(body)); return true; };
class Bad extends Error { constructor(status, msg) { super(msg); this.status = status; } }
function body(req, limit = 40 * MB) {
  return new Promise((ok, no) => { let n = 0; const c = []; req.on('data', (d) => { n += d.length; if (n > limit) { no(new Bad(413, 'Too large')); req.destroy(); return; } c.push(d); }); req.on('end', () => ok(Buffer.concat(c))); req.on('error', no); });
}
// the page sends its programs gzipped: a few MB of text become a few hundred KB
async function jsonBody(req, limit = 40 * MB) {
  const b = await body(req, limit); try { return JSON.parse((req.headers['x-packed'] === 'gzip' ? gunzipSync(b, { maxOutputLength: 200 * MB }) : b).toString('utf8')); } catch { throw new Bad(400, 'Not JSON'); }
}
async function put(file, buf) { const t = `${file}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`; await writeFile(t, buf); await rename(t, file); }
const read = async (file, d = null) => { try { return JSON.parse(await readFile(file, 'utf8')); } catch { return d; } };
const ID = /^[a-z0-9][a-z0-9-]{3,60}$/;
const id = (s) => { if (!ID.test(s || '')) throw new Bad(400, 'Bad id'); return s; };
// what is packed on disk goes out as it lies there
async function sendPacked(res, file) { let b; try { b = await readFile(file); } catch { throw new Bad(404, 'Not there'); } res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Encoding': 'gzip', 'Cache-Control': 'no-store' }); res.end(b); return true; }
let queue = Promise.resolve(); const inTurn = (f) => { const p = queue.then(f); queue = p.catch(() => {}); return p; };

// ------------------------------------------------------------------ the work
// work.gz: what is open now · versions/<id>.gz: every program that was, written once · projects/<id>/ meta.json + project.gz
// files/<id>: opened models · log.json + pics/<id>.jpg: how prints went · settings.json · profiles.json: Bambu's own
let rev = Date.now();
async function init() {
  for (const d of ['', 'versions', 'projects', 'files', 'pics']) await mkdir(data(d), { recursive: true });
  try { rev = Math.max(rev, Math.floor((await stat(data('work.gz'))).mtimeMs)); } catch { /* nothing yet */ }
  await prune();
}
// versions and models that neither the open work nor a project nor the log mentions any more
async function prune() {
  const used = new Set(), look = (w) => { for (const v of w?.versions || []) used.add(v.id); if (w?.version) used.add(w.version); if (w?.mesh?.id) used.add(w.mesh.id); };
  const un = async (f) => { try { return JSON.parse(gunzipSync(await readFile(f)).toString('utf8')); } catch { return null; } };
  const now = await un(data('work.gz')); if (!now) return; look(now);
  for (const p of await readdir(data('projects'))) { const w = await un(data('projects', p, 'project.gz')); if (!w) return; look(w); }
  for (const e of await read(data('log.json'), [])) if (e.version) used.add(e.version);
  const old = Date.now() - 7 * 86400_000;
  for (const [d, end] of [['versions', '.gz'], ['files', '']]) for (const f of await readdir(data(d))) if (!used.has(f.slice(0, f.length - end.length)) && (await stat(data(d, f))).mtimeMs < old) await rm(data(d, f), { force: true });
}

async function api(req, res, url) {
  const [, , kind, key, sub] = url.pathname.split('/'), M = req.method;
  if (M !== 'GET' && (req.headers['sec-fetch-site'] || 'same-origin') === 'cross-site') throw new Bad(403, 'Not from another site');
  if (kind === 'status' && M === 'GET') {
    const p = await read(data('profiles.json'));
    return json(res, 200, { ok: true, mock: MOCK, serverKey: MOCK || !!process.env.ANTHROPIC_API_KEY, models: MODELS.map(({ id: i, label, price }) => ({ id: i, label, price })), efforts: EFFORTS, rev, profiles: p?.version === 2 ? { commit: p.commit, fetched: p.fetched } : null });
  }
  if (kind === 'chat' && M === 'POST') return chat(req, res);
  if (kind === 'rev' && M === 'GET') return json(res, 200, { rev });
  if (kind === 'work') {
    if (M === 'GET') { try { await stat(data('work.gz')); } catch { return json(res, 200, { empty: true }); } return sendPacked(res, data('work.gz')); }
    if (M === 'PUT') { const w = await jsonBody(req); if (!w || typeof w !== 'object' || Array.isArray(w)) throw new Bad(400, 'No work in it'); return inTurn(async () => { await put(data('work.gz'), gzipSync(JSON.stringify(w))); rev = Math.max(Date.now(), rev + 1); return json(res, 200, { rev }); }); }
  }
  if (kind === 'settings') {
    if (M === 'GET') return json(res, 200, await read(data('settings.json'), {}));
    if (M === 'PUT') { const s = await jsonBody(req, MB); delete s.apiKey; await put(data('settings.json'), JSON.stringify(s)); return json(res, 200, { ok: true }); }
  }
  if (kind === 'versions') {
    const f = data('versions', `${id(key)}.gz`);
    if (M === 'GET') return sendPacked(res, f);
    if (M === 'PUT') { const v = await jsonBody(req); await put(f, gzipSync(JSON.stringify(v))); return json(res, 200, { ok: true }); }
  }
  if (kind === 'files') {
    const f = data('files', id(key));
    if (M === 'GET') { try { await stat(f); } catch { throw new Bad(404, 'Not there'); } res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' }); createReadStream(f).pipe(res); return true; }
    if (M === 'PUT') { await put(f, await body(req, 120 * MB)); return json(res, 200, { ok: true }); }
  }
  if (kind === 'projects') return projects(req, res, key);
  if (kind === 'log') return log(req, res, key);
  if (kind === 'pics' && M === 'GET') { const f = data('pics', `${id(key)}.jpg`); try { await stat(f); } catch { throw new Bad(404, 'Not there'); } res.writeHead(200, { 'Content-Type': 'image/jpeg', 'Cache-Control': 'private, max-age=31536000, immutable' }); createReadStream(f).pipe(res); return true; }
  if (kind === 'profiles') {
    if (M === 'POST') { const p = await fetchProfiles({}).catch((e) => { throw new Bad(502, `Bambu's profiles could not be fetched: ${e.message}`); }); await put(data('profiles.json'), JSON.stringify(p)); return json(res, 200, { commit: p.commit, fetched: p.fetched }); }
    const p = await read(data('profiles.json')); if (p?.version !== 2) throw new Bad(404, "Bambu's start code has not been fetched yet");
    const n = url.searchParams.get('nozzle'), f = url.searchParams.get('filament'), m = p.machines[n], fil = p.filaments[n]?.[f]; if (!m || !fil) throw new Bad(404, `Bambu has no profile for ${f} through the ${n} nozzle`);
    return json(res, 200, { model_id: p.model_id, commit: p.commit, machine: m, process: p.processes[n], filament: fil });
  }
  void sub; throw new Bad(404, 'Not there');
}

const clean = (v, n = 120) => String(v ?? '').replace(/\s+/g, ' ').trim().slice(0, n);
async function projects(req, res, key) {
  const M = req.method;
  if (!key) { const out = []; for (const p of await readdir(data('projects'))) { const m = await read(data('projects', p, 'meta.json')); if (m) out.push({ ...m, id: p }); } return json(res, 200, { projects: out.sort((a, b) => String(b.savedAt).localeCompare(String(a.savedAt))) }); }
  const dir = data('projects', id(key)), meta = join(dir, 'meta.json');
  if (M === 'GET') return sendPacked(res, join(dir, 'project.gz'));
  if (M === 'PUT') {
    const { meta: m, work } = await jsonBody(req), name = clean(m?.name); if (!name || !work) throw new Bad(400, 'A project needs a name');
    const now = new Date().toISOString(), old = await read(meta), pic = typeof m.pic === 'string' && /^data:image\/(jpeg|webp|png);base64,[A-Za-z0-9+/=]+$/.test(m.pic) && m.pic.length < 200_000 ? m.pic : old?.pic || null;
    const next = { name, createdAt: old?.createdAt || now, savedAt: now, line: clean(m.line, 160), pic };
    await mkdir(dir, { recursive: true }); await put(join(dir, 'project.gz'), gzipSync(JSON.stringify(work))); await put(meta, JSON.stringify(next)); return json(res, 200, { id: key, ...next, pic: undefined });
  }
  if (M === 'PATCH') { const old = await read(meta); if (!old) throw new Bad(404, 'No such project'); const name = clean((await jsonBody(req, MB)).name); if (!name) throw new Bad(400, 'A project needs a name'); await put(meta, JSON.stringify({ ...old, name })); return json(res, 200, { id: key, name }); }
  if (M === 'DELETE') { await rm(dir, { recursive: true, force: true }); return json(res, 200, { ok: true }); }
  throw new Bad(405, 'Not that way');
}

async function log(req, res, key) {
  const M = req.method, file = data('log.json');
  if (M === 'GET') return json(res, 200, { log: await read(file, []) });
  const b = M === 'DELETE' ? {} : await jsonBody(req, 4 * MB);
  return inTurn(async () => {
    let L = await read(file, []);
    if (M === 'POST') {
      const e = { id: `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, at: new Date().toISOString(), name: clean(b.name) || 'Print', verdict: ['good', 'partly', 'failed'].includes(b.verdict) ? b.verdict : 'partly', note: String(b.note ?? '').slice(0, 2000), setup: clean(b.setup, 200), what: String(b.what ?? '').slice(0, 1200), version: ID.test(b.version || '') ? b.version : null, pic: false };
      const p = /^data:image\/jpeg;base64,([A-Za-z0-9+/=]+)$/.exec(b.pic || ''); if (p) { await put(data('pics', `${e.id}.jpg`), Buffer.from(p[1], 'base64')); e.pic = true; }
      L = [e, ...L].slice(0, 1000); await put(file, JSON.stringify(L)); return json(res, 200, e);
    }
    const e = L.find((x) => x.id === key); if (!e) throw new Bad(404, 'Not there');
    if (M === 'PATCH') { if (['good', 'partly', 'failed'].includes(b.verdict)) e.verdict = b.verdict; if (typeof b.note === 'string') e.note = b.note.slice(0, 2000); await put(file, JSON.stringify(L)); return json(res, 200, e); }
    if (M === 'DELETE') { await put(file, JSON.stringify(L.filter((x) => x !== e))); await rm(data('pics', `${e.id}.jpg`), { force: true }); return json(res, 200, { ok: true }); }
    throw new Bad(405, 'Not that way');
  });
}

// ------------------------------------------------------------------ Claude
function describe(e) {
  if (e instanceof Anthropic.APIUserAbortError) return { kind: 'aborted', message: 'Stopped' };
  if (e instanceof Anthropic.AuthenticationError) return { kind: 'auth', message: 'The Claude API key is missing or wrong. Put one in Settings.' };
  if (e instanceof Anthropic.PermissionDeniedError) return { kind: 'permission', message: `This API key may not use that model: ${e.message}` };
  if (e instanceof Anthropic.RateLimitError) { const s = e.headers?.get?.('retry-after'); return { kind: 'rate', message: `Too much at once for the API${s ? `: try again in ${s} s` : ''}.` }; }
  if (e instanceof Anthropic.BadRequestError) return { kind: 'bad', message: e.message };
  if (e instanceof Anthropic.APIConnectionError) return { kind: 'network', message: 'Plint could not reach the Claude API.' };
  if (e instanceof Anthropic.APIError) return { kind: 'api', message: (e.status || 500) >= 500 ? 'The Claude API had an error. Try again in a moment.' : e.message };
  const m = String(e?.message || e); return /api key|apikey|credential|auth/i.test(m) ? { kind: 'auth', message: 'There is no Claude API key. Put one in Settings.' } : { kind: 'internal', message: m };
}
let own = null; const client = (req) => { const k = req.headers['x-anthropic-key']; if (typeof k === 'string' && k.trim()) return new Anthropic({ apiKey: k.trim() }); own ||= new Anthropic(); return own; };
// the two whole programs in the prompt are the page's own examples, which the simulator has passed
let system = null;
async function prompt() {
  let t = await readFile(join(ROOT, 'prompts', 'system.md'), 'utf8');
  for (const [all, name] of [...t.matchAll(/\{\{(\w+)\}\}/g)]) { const g = (await readFile(join(ROOT, 'public', 'examples', `${name}.gcode`), 'utf8')).trim(); t = t.replace(all, () => g); }
  return t;
}
async function chat(req, res) {
  const b = await jsonBody(req), model = MODELS.find((m) => m.id === b.model) || MODELS[0], effort = EFFORTS.includes(b.effort) ? b.effort : 'high';
  if (!Array.isArray(b.messages) || !b.messages.length) throw new Bad(400, 'No messages');
  res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no' });
  const send = (o) => { if (!res.writableEnded) res.write(`${JSON.stringify(o)}\n`); };
  // Claude can be silent for minutes: a line every ten seconds tells the page the connection is alive
  const beat = setInterval(() => { if (!res.writableEnded && !res.destroyed) res.write('{"t":"ping"}\n'); }, 10_000); res.on('close', () => clearInterval(beat));
  if (MOCK) { await (await import('./test/mock.js')).mockStream(b, send); res.end(); return true; }
  system ||= await prompt();
  const messages = structuredClone(b.messages), end = messages.at(-1)?.content?.at?.(-1); if (end && typeof end === 'object') end.cache_control = { type: 'ephemeral' };
  const p = { model: model.id, max_tokens: 128000, system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }], tools: TOOLS, thinking: { type: 'adaptive', display: 'summarized' }, output_config: { effort }, messages };
  if (model.fallbacks) { p.betas = ['server-side-fallback-2026-07-01']; p.fallbacks = 'default'; }
  let s = null; res.on('close', () => { if (!res.writableEnded && s) s.abort(); });
  try {
    s = client(req).beta.messages.stream(p);
    for await (const ev of s) {
      if (ev.type === 'message_start') send({ t: 'start', model: ev.message.model });
      else if (ev.type === 'content_block_start') { const k = ev.content_block; send({ t: 'block', i: ev.index, type: k.type, name: k.name, id: k.id, from: k.from?.model, to: k.to?.model }); } else if (ev.type === 'content_block_delta') { const d = ev.delta, v = d.text ?? d.thinking ?? d.partial_json; if (v !== undefined) send({ t: 'delta', i: ev.index, v }); } else if (ev.type === 'content_block_stop') send({ t: 'stop', i: ev.index });
    }
    const f = await s.finalMessage(); send({ t: 'final', message: { model: f.model, content: f.content, stop_reason: f.stop_reason, stop_details: f.stop_details ?? null, usage: f.usage } });
  } catch (e) { const d = describe(e); if (d.kind !== 'aborted') console.error(`[chat] ${d.kind} ${d.message}`); send({ t: 'error', ...d }); }
  res.end(); return true;
}

// ------------------------------------------------------------------ files
async function files(req, res, path) {
  for (const [prefix, dir] of STATIC) {
    if (!path.startsWith(prefix)) continue;
    let rel; try { rel = decodeURIComponent(path.slice(prefix.length)); } catch { break; } if (!rel || rel.endsWith('/')) rel += 'index.html';
    const f = normalize(join(dir, rel)); if (!f.startsWith(dir + sep)) break;
    let st; try { st = await stat(f); } catch { continue; } if (!st.isFile()) break;
    const tag = `"${st.size.toString(36)}-${Math.floor(st.mtimeMs).toString(36)}"`, head = { 'Content-Type': MIME[extname(f).toLowerCase()] || 'application/octet-stream', 'Cache-Control': 'no-cache', ETag: tag };
    if (req.headers['if-none-match'] === tag) { res.writeHead(304, head); res.end(); return; }
    res.writeHead(200, { ...head, 'Content-Length': st.size }); if (req.method === 'HEAD') res.end(); else createReadStream(f).pipe(res); return;
  }
  res.writeHead(404, { 'Content-Type': 'text/plain' }); res.end('Not there');
}

const server = http.createServer({ requestTimeout: 30 * 60_000 }, async (req, res) => {
  const url = new URL(req.url, 'http://x');
  try {
    if (url.pathname.startsWith('/api/')) { await api(req, res, url); return; }
    if (req.method !== 'GET' && req.method !== 'HEAD') throw new Bad(405, 'Not that way');
    await files(req, res, url.pathname);
  } catch (e) { if (!(e instanceof Bad)) console.error(e); if (!res.headersSent) json(res, e.status || 500, { error: e instanceof Bad ? e.message : 'Something went wrong on the server' }); else res.end(); }
});
await init(); server.listen(PORT, HOST, () => console.log(`Strand on http://${HOST}:${PORT}${MOCK ? ' (Claude is a stand-in)' : ''}, work in ${DATA}`));
for (const s of ['SIGTERM', 'SIGINT']) process.on(s, () => { server.close(() => process.exit(0)); setTimeout(() => process.exit(0), 2000).unref(); });
