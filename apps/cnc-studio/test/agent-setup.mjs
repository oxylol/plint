// agent/setup.mjs against a local fake of the Managed Agents API (environments, memory stores, memories, agents):
// what it creates, adopts, seeds and updates, and where it stops. node test/agent-setup.mjs
import http from 'node:http';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const SETUP = join(ROOT, 'agent', 'setup.mjs');

// what the agent must carry: the same calls setup makes, from server.js (imported without listening)
process.env.CNC_SETUP = '1';
const { toolsFor, systemPromptFor } = await import('../server.js');
const FEATURES = { iteration2: true, memory: true, console: true };
const WANT_SYSTEM = systemPromptFor(FEATURES);
const WANT_TOOLS = toolsFor(FEATURES).map((t) => t.name);
const walk = (dir, rel = '') => readdirSync(dir, { withFileTypes: true }).filter((e) => !e.name.startsWith('.')).flatMap((e) =>
  e.isDirectory() ? walk(join(dir, e.name), `${rel}/${e.name}`) : [`${rel}/${e.name}`]);
const BOOK = walk(join(ROOT, 'agent', 'book')).sort();

// ---------- the fake API ----------
const db = { environments: [], memory_stores: [], agents: [], memories: new Map() }; // memories: store id → [{id, path, content}]
const requests = []; // {method, path, query, body, status}
let seq = 0;
const newId = (prefix) => `${prefix}_fake${String(++seq).padStart(4, '0')}`;
const PAGE = 2; // small pages, so setup must follow next_page
const now = () => new Date().toISOString();
const resolveTools = (tools = []) => tools.map((t) => t.type !== 'agent_toolset_20260401' ? t : {
  type: t.type,
  default_config: { enabled: t.default_config?.enabled ?? true, permission_policy: { type: 'always_allow' } },
  configs: (t.configs ?? []).map((c) => ({ type: c.name, ...c })),
});
const agentFrom = (body, base = {}) => ({
  ...base,
  type: 'agent',
  name: body.name ?? base.name,
  model: body.model ? { id: body.model.id ?? body.model, effort: { type: body.model.effort ?? 'medium' }, speed: 'standard' } : base.model,
  system: body.system !== undefined ? body.system : base.system,
  tools: body.tools !== undefined ? resolveTools(body.tools) : base.tools,
  metadata: { ...(base.metadata ?? {}), ...(body.metadata ?? {}) },
  updated_at: now(),
});

function answer(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json', 'request-id': 'req_fake' });
  res.end(JSON.stringify(body));
}
const err = (res, status, type, message, extra = {}) => answer(res, status, { type: 'error', error: { type, message, ...extra } });
const page = (items, query) => {
  const start = Number(query.get('page') || 0);
  return { data: items.slice(start, start + PAGE), next_page: start + PAGE < items.length ? String(start + PAGE) : null };
};

function route(req, url, body, res) {
  const p = url.pathname;
  const live = (list) => list.filter((x) => !x.archived_at || url.searchParams.get('include_archived') === 'true');
  let m;
  // environments and memory stores: list, create, retrieve
  for (const kind of ['environments', 'memory_stores']) {
    const prefix = kind === 'environments' ? 'env' : 'memstore';
    if (p === `/v1/${kind}` && req.method === 'GET') return answer(res, 200, page(live(db[kind]), url.searchParams));
    if (p === `/v1/${kind}` && req.method === 'POST') {
      const obj = { id: newId(prefix), type: kind === 'environments' ? 'environment' : 'memory_store', archived_at: null, created_at: now(), updated_at: now(), metadata: {}, ...body };
      db[kind].push(obj);
      if (kind === 'memory_stores') db.memories.set(obj.id, []);
      return answer(res, 200, obj);
    }
    if ((m = p.match(new RegExp(`^/v1/${kind}/([^/]+)$`))) && req.method === 'GET') {
      const obj = db[kind].find((x) => x.id === m[1]);
      return obj ? answer(res, 200, obj) : err(res, 404, 'not_found_error', 'not found');
    }
  }
  // memories: create only (a path that exists is a 409, as the real API answers)
  if ((m = p.match(/^\/v1\/memory_stores\/([^/]+)\/memories$/)) && req.method === 'POST') {
    const list = db.memories.get(m[1]);
    if (!list) return err(res, 404, 'not_found_error', 'no such store');
    const hit = list.find((x) => x.path === body.path);
    if (hit) return err(res, 409, 'memory_path_conflict_error', `a memory exists at ${body.path}`, { conflicting_memory_id: hit.id });
    const mem = { id: newId('mem'), type: 'memory', path: body.path, content: body.content, memory_store_id: m[1], created_at: now() };
    list.push(mem);
    return answer(res, 200, { ...mem, content: undefined });
  }
  // agents: list, create, retrieve, update (version must match: 409 otherwise)
  if (p === '/v1/agents' && req.method === 'GET') return answer(res, 200, page(live(db.agents), url.searchParams));
  if (p === '/v1/agents' && req.method === 'POST') {
    const a = agentFrom(body, { id: newId('agent'), archived_at: null, created_at: now(), version: 1 });
    db.agents.push(a);
    return answer(res, 200, a);
  }
  if ((m = p.match(/^\/v1\/agents\/([^/]+)$/))) {
    const i = db.agents.findIndex((x) => x.id === m[1]);
    if (i < 0) return err(res, 404, 'not_found_error', 'no such agent');
    if (req.method === 'GET') return answer(res, 200, db.agents[i]);
    if (req.method === 'POST') {
      const a = db.agents[i];
      if (body.version !== undefined && body.version !== a.version) return err(res, 409, 'invalid_request_error', `version ${body.version} is not the current version ${a.version}`);
      const { version, ...fields } = body;
      db.agents[i] = { ...agentFrom(fields, a), version: a.version + 1 };
      return answer(res, 200, db.agents[i]);
    }
  }
  return err(res, 404, 'not_found_error', `the fake has no ${req.method} ${p}`);
}

const fake = http.createServer((req, res) => {
  let raw = '';
  req.on('data', (c) => (raw += c));
  req.on('end', () => {
    const url = new URL(req.url, 'http://fake');
    const body = raw ? JSON.parse(raw) : undefined;
    const rec = { method: req.method, path: url.pathname, query: url.searchParams.toString(), body };
    requests.push(rec);
    const end = res.end.bind(res);
    res.end = (...a) => { rec.status = res.statusCode; return end(...a); };
    route(req, url, body, res);
  });
});
await new Promise((r) => fake.listen(0, '127.0.0.1', r)); // a free port
const BASE = `http://127.0.0.1:${fake.address().port}`;

// ---------- running setup ----------
const tmp = mkdtempSync(join(tmpdir(), 'cnc-agent-setup-'));
function setup(args, dataDir) {
  const env = { ...process.env, ANTHROPIC_BASE_URL: BASE, ANTHROPIC_API_KEY: 'sk-ant-test', DATA_DIR: dataDir, CNC_SETUP: '', PORT: '5293', HOST: '127.0.0.1' };
  delete env.ANTHROPIC_AUTH_TOKEN;
  const from = requests.length;
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [SETUP, ...args], { env, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '', errText = '';
    child.stdout.on('data', (d) => (out += d));
    child.stderr.on('data', (d) => (errText += d));
    // setup sets CNC_SETUP itself: without it server.js would listen and the process would never end
    const timer = setTimeout(() => child.kill('SIGKILL'), 60000);
    child.on('close', (code, signal) => { clearTimeout(timer); resolve({ code, signal, out, err: errText, reqs: requests.slice(from) }); });
  });
}
const creates = (reqs) => reqs.filter((r) => r.method === 'POST' && ['/v1/environments', '/v1/memory_stores', '/v1/agents'].includes(r.path));
const agentUpdates = (reqs) => reqs.filter((r) => r.method === 'POST' && /^\/v1\/agents\/[^/]+$/.test(r.path));
const memCreates = (reqs) => reqs.filter((r) => r.method === 'POST' && /\/memories$/.test(r.path));
const readJson = (f) => JSON.parse(readFileSync(f, 'utf8'));
const show = (r) => `exit ${r.code}${r.signal ? ' ' + r.signal : ''}\n       ${(r.out + r.err).trim().split('\n').slice(-6).join('\n       ')}`;

let fails = 0;
const ok = (c, m) => { console.log(c ? 'ok  ' : 'FAIL', m); if (!c) fails++; };

try {
  // the workspace already holds things that are not ours (the real one has another agent): paging must pass them
  db.agents.push(agentFrom({ name: 'Someone else\'s agent', model: { id: 'claude-haiku-5-5' }, system: 'x', tools: [] }, { id: 'agent_other1', version: 4, archived_at: null }));
  db.agents.push(agentFrom({ name: 'CNC Studio (test)', model: { id: 'claude-haiku-5-5' }, system: 'old', tools: [] }, { id: 'agent_archived', version: 2, archived_at: now() }));
  db.agents.push(agentFrom({ name: 'Another', model: { id: 'claude-haiku-5-5' }, system: 'y', tools: [] }, { id: 'agent_other2', version: 1, archived_at: null }));
  db.agents.push(agentFrom({ name: 'CNC Studio', model: { id: 'claude-haiku-5-5' }, system: 'z', tools: [] }, { id: 'agent_other3', version: 1, archived_at: null }));
  db.environments.push({ id: 'env_other', name: 'default', archived_at: null }, { id: 'env_other2', name: 'cnc-studio', archived_at: null }, { id: 'env_other3', name: 'x', archived_at: null });
  db.memory_stores.push({ id: 'memstore_other', name: 'Notes', archived_at: null }, { id: 'memstore_other2', name: 'CNC Studio shop book', archived_at: null }, { id: 'memstore_other3', name: 'z', archived_at: null });

  const d1 = join(tmp, 'd1');
  const file1 = join(d1, 'agent.json');
  // ---- 1. first run: creates the environment, both stores and the agent, seeds every book file ----
  mkdirSync(d1);
  const r1 = await setup(['--suffix', ' (test)'], d1);
  ok(r1.code === 0, `first run exits 0 (${show(r1)})`);
  const c1 = creates(r1.reqs);
  ok(c1.map((r) => r.path).join(',') === '/v1/environments,/v1/memory_stores,/v1/memory_stores,/v1/agents', `first run creates environment, two stores, agent: ${c1.map((r) => r.path).join(', ')}`);
  ok(r1.reqs.some((r) => r.path === '/v1/agents' && r.method === 'GET' && r.query.includes('page=2')), 'agent list followed next_page');
  const envBody = c1[0]?.body;
  ok(envBody?.name === 'cnc-studio (test)' && envBody.config?.type === 'cloud' && envBody.config.networking?.type === 'limited' &&
    !envBody.config.networking.allowed_hosts?.length && envBody.config.networking.allow_package_managers === false, 'environment "cnc-studio (test)": cloud, limited network, no hosts, no package managers');
  ok(c1[1]?.body?.name === 'CNC Studio shop book (test)' && /^Read-only shop book of CNC machining facts and tricks for this shop: INDEX\.md lists the topic files$/.test(c1[1].body.description), 'book store name and description');
  ok(c1[2]?.body?.name === 'CNC Studio lessons inbox (test)' && c1[2].body.description === 'Lessons Claude proposed, waiting for Filip', 'inbox store name and description');
  const a = c1[3]?.body ?? {};
  ok(a.name === 'CNC Studio (test)' && a.model?.id === 'claude-opus-5-5' && a.model.effort === 'high', 'agent "CNC Studio (test)", claude-opus-5-5 at high effort');
  ok(a.system === WANT_SYSTEM && a.system.includes('mounted read-only under /mnt/memory/') && !a.system.includes('under "## The book"'), `agent system prompt = systemPromptFor(iteration2, memory, console) (${WANT_SYSTEM.length} chars, console paragraph)`);
  const custom = (a.tools ?? []).filter((t) => t.type === 'custom');
  ok(custom.map((t) => t.name).join(',') === WANT_TOOLS.join(',') && WANT_TOOLS.includes('propose_lesson') && WANT_TOOLS.includes('view_simulation'), `custom tools: ${custom.map((t) => t.name).join(', ')}`);
  ok(custom.every((t) => Object.keys(t).sort().join(',') === 'description,input_schema,name,type' && t.input_schema?.type === 'object'), 'custom tools are {type, name, description, input_schema}, no eager_input_streaming');
  const sets = (a.tools ?? []).filter((t) => t.type === 'agent_toolset_20260401');
  const enabled = (sets[0]?.configs ?? []).filter((c) => c.enabled !== false).map((c) => c.name).sort();
  ok(sets.length === 1 && sets[0].default_config?.enabled === false && enabled.join(',') === 'glob,grep,read' &&
    sets[0].configs.every((c) => c.permission_policy?.type === 'always_allow'), `toolset: default off, only read/glob/grep on (always_allow): ${enabled.join(', ')}`);
  ok((a.tools ?? []).length === WANT_TOOLS.length + 1, 'no other tools (no MCP, no second toolset)');
  ok(a.metadata?.source === 'plint/apps/cnc-studio', 'agent metadata.source');
  const book1 = memCreates(r1.reqs);
  const bookStore = db.memory_stores.find((s) => s.name === 'CNC Studio shop book (test)');
  ok(BOOK.length >= 20 && book1.length === BOOK.length && book1.every((r) => r.status === 200) && book1.every((r) => r.path === `/v1/memory_stores/${bookStore?.id}/memories`), `every book file seeded into the book store: ${book1.length} of ${BOOK.length}`);
  ok(book1.map((r) => r.body.path).sort().join() === BOOK.join() && book1.every((r) => r.body.content === readFileSync(join(ROOT, 'agent', 'book', r.body.path), 'utf8')), 'paths are /<file under agent/book>, content as in the repo');
  ok(r1.out.includes(`book: ${BOOK.length} created, 0 skipped`), 'prints created/skipped counts');
  const j1 = existsSync(file1) ? readJson(file1) : {};
  const agent1 = db.agents.find((x) => x.name === 'CNC Studio (test)' && !x.archived_at);
  const agentNow = () => db.agents.find((x) => x.id === agent1?.id); // the fake replaces the object on update
  ok(j1.agentId === agent1?.id && j1.agentVersion === 1 && /^[0-9a-f]{64}$/.test(j1.definitionHash ?? '') && j1.environmentId === db.environments.find((e) => e.name === 'cnc-studio (test)')?.id &&
    j1.bookStoreId === bookStore?.id && j1.bookStoreName === 'CNC Studio shop book (test)' && j1.inboxStoreId === db.memory_stores.find((s) => s.name === 'CNC Studio lessons inbox (test)')?.id &&
    j1.suffix === ' (test)' && !Number.isNaN(Date.parse(j1.updatedAt)), 'agent.json: agentId, agentVersion, definitionHash, environmentId, book/inbox store ids, bookStoreName, suffix, updatedAt');
  ok(!readFileSync(file1, 'utf8').includes('sk-ant') && readdirSync(d1).join() === 'agent.json', 'agent.json holds no key; no temp file left');

  // ---- 2. second run: nothing created, agent up to date; a book file edited in Console is a 409, skipped, not updated ----
  const tricks = db.memories.get(bookStore.id).find((x) => x.path === '/filip/tricks.md');
  tricks.content = 'edited in Console';
  const r2 = await setup(['--suffix', ' (test)'], d1);
  ok(r2.code === 0 && r2.out.includes('agent up to date'), `second run: agent up to date (${show(r2)})`);
  ok(!creates(r2.reqs).length && !agentUpdates(r2.reqs).length, 'second run creates and updates nothing');
  const book2 = memCreates(r2.reqs);
  ok(book2.length === BOOK.length && book2.every((r) => r.status === 409) && r2.out.includes(`book: 0 created, ${BOOK.length} skipped`), `every book path answered 409 once and was skipped (${book2.length})`);
  ok(tricks.content === 'edited in Console' && !r2.reqs.some((r) => /\/memories\/[^/]+$/.test(r.path)), 'the edited book file was left as it is (no memory update or delete)');
  const j2 = readJson(file1);
  ok(j2.agentId === j1.agentId && j2.agentVersion === 1 && j2.definitionHash === j1.definitionHash && j2.bookStoreId === j1.bookStoreId, 'agent.json keeps the same ids, version and hash');

  // ---- 3. the agent was edited in Console (version moved): diff, exit 1, nothing updated ----
  const edited = agentNow();
  edited.version += 1;
  edited.system = edited.system.replace('\n', '\nA LINE ADDED IN CONSOLE\n');
  edited.tools = edited.tools.map((t) => t.type === 'agent_toolset_20260401' ? { ...t, configs: [...t.configs, { type: 'bash', name: 'bash', enabled: true, permission_policy: { type: 'always_allow' } }] } : t);
  const r3 = await setup(['--suffix', ' (test)'], d1);
  ok(r3.code === 1, `Console edit: exit 1 (${show(r3)})`);
  ok(/edited in Console/.test(r3.out) && /- 2: A LINE ADDED IN CONSOLE/.test(r3.out) && /tools added in Console: bash \(built-in\)/.test(r3.out) && /--force/.test(r3.err), 'prints the system prompt diff and the tool added in Console, points to --force');
  ok(!agentUpdates(r3.reqs).length && agentNow().system.includes('A LINE ADDED IN CONSOLE') && readJson(file1).agentVersion === 1, 'agent not updated, agent.json unchanged');

  // ---- 4. --force: replaced with the repo's definition, at the version Console left ----
  const r4 = await setup(['--suffix', ' (test)', '--force'], d1);
  const u4 = agentUpdates(r4.reqs);
  ok(r4.code === 0 && u4.length === 1 && u4[0].body.version === 2 && u4[0].status === 200, `--force updates once with version 2 (${show(r4)})`);
  ok(u4[0]?.body.system === WANT_SYSTEM && agentNow().system === WANT_SYSTEM && !agentNow().tools.some((t) => t.configs?.some((c) => c.name === 'bash')) && agentNow().version === 3, 'the agent is back to the repo definition (version 3)');
  ok(readJson(file1).agentVersion === 3, 'agent.json stores version 3');
  const r5 = await setup(['--suffix', ' (test)'], d1);
  ok(r5.code === 0 && r5.out.includes('agent up to date') && !agentUpdates(r5.reqs).length, 'the run after --force is up to date');

  // ---- 5. the definition changed since the last setup (hash differs): updated with the stored version, no diff ----
  writeFileSync(file1, JSON.stringify({ ...readJson(file1), definitionHash: 'older' }, null, 2));
  const r6 = await setup(['--suffix', ' (test)'], d1);
  const u6 = agentUpdates(r6.reqs);
  ok(r6.code === 0 && u6.length === 1 && u6[0].body.version === 3 && !r6.out.includes('edited in Console') && readJson(file1).agentVersion === 4 && readJson(file1).definitionHash === j1.definitionHash, `changed definition: one update at version 3, agent.json at 4 with the new hash (${show(r6)})`);

  // ---- 6. agent.json lost: every resource adopted by its exact name, nothing created ----
  unlinkSync(file1);
  const r7 = await setup(['--suffix', ' (test)'], d1);
  ok(r7.code === 0 && !creates(r7.reqs).length, `agent.json missing: nothing created (${show(r7)})`);
  ok(['adopted environment "cnc-studio (test)"', 'adopted memory store "CNC Studio shop book (test)"', 'adopted memory store "CNC Studio lessons inbox (test)"', 'adopted agent "CNC Studio (test)"'].every((s) => r7.out.includes(s)) && !r7.out.includes('agent_archived'), 'adopted environment, both stores and the agent (not the archived namesake)');
  const j7 = existsSync(file1) ? readJson(file1) : {};
  ok(j7.agentId === j1.agentId && j7.environmentId === j1.environmentId && j7.bookStoreId === j1.bookStoreId && j7.inboxStoreId === j1.inboxStoreId && j7.agentVersion === agentNow().version && j7.agentVersion === 5, 'agent.json rewritten with the same ids and the current version');
  ok(memCreates(r7.reqs).every((r) => r.status === 409), 'adopted book: nothing re-seeded');

  // ---- 7. two stores with the same name: stop and list them, create nothing of that set ----
  db.memory_stores.push({ id: 'memstore_dupA', name: 'CNC Studio shop book (dup)', archived_at: null }, { id: 'memstore_dupB', name: 'CNC Studio shop book (dup)', archived_at: null });
  const d2 = join(tmp, 'd2');
  mkdirSync(d2);
  const r8 = await setup(['--suffix=' + ' (dup)'], d2);
  ok(r8.code === 1 && /more than one memory store/.test(r8.err) && r8.err.includes('memstore_dupA') && r8.err.includes('memstore_dupB'), `same name twice: stops and lists both (${show(r8)})`);
  ok(!creates(r8.reqs).some((r) => r.path !== '/v1/environments') && !memCreates(r8.reqs).length && !existsSync(join(d2, 'agent.json')), 'no store, agent or memory created, no agent.json');

  // ---- 8. agent.json of another set: refuses ----
  const r9 = await setup([], d1);
  ok(r9.code === 1 && /suffix " \(test\)"/.test(r9.err) && !creates(r9.reqs).length, `agent.json of the test set, run without --suffix: refuses (${show(r9)})`);

  // ---- never: archive, delete, memory update ----
  ok(!requests.some((r) => r.method === 'DELETE' || /\/archive$/.test(r.path) || /\/memories\/[^/]+$/.test(r.path)), `no archive, delete or memory update in ${requests.length} requests`);
  ok(!requests.some((r) => r.status === 404), 'setup only called endpoints the fake knows');
} finally {
  fake.close();
  rmSync(tmp, { recursive: true, force: true });
}
process.exitCode = fails ? 1 : 0;
