// CNC Studio's Console agent, from the repo (plan-cnc-agent.md §3.2). Creates or updates, in the workspace of the
// server's key: the environment, the shop book and lessons inbox memory stores, and the agent "CNC Studio" (system
// prompt and tools from server.js); seeds the book from agent/book/ (only files the store does not have yet: never
// overwrites); writes $DATA_DIR/agent.json (ids, no secrets). Never archives or deletes anything.
//
//   docker exec cnc-studio node agent/setup.mjs [--suffix " (test)"] [--force]
//   --suffix  appended to every resource name (the test set: " (test)", with a DATA_DIR of its own)
//   --force   update the agent even when it was edited in Console since the last setup (the edit is replaced)
//
// A resource agent.json has no id for is looked up by its exact name and adopted; it is created only when none has
// that name, and setup stops when more than one does. The agent is updated when its definition (name, model, system,
// tools as sent) changed since the last setup; when its version moved (edited in Console), setup prints the
// difference and stops unless --force.
import Anthropic from '@anthropic-ai/sdk';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

// server.js listens unless CNC_SETUP=1 is set before it is imported
process.env.CNC_SETUP = '1';
const { toolsFor, systemPromptFor, MODELS } = await import('../server.js');

const USAGE = 'usage: node agent/setup.mjs [--suffix " (test)"] [--force]';
const BOOK_DIR = join(dirname(fileURLToPath(import.meta.url)), 'book');
const MODEL = 'claude-opus-5-5'; // the agent's default; sessions override model and effort from Settings
const FEATURES = { iteration2: true, memory: true, console: true };
const TOOLSET_TOOLS = ['read', 'glob', 'grep']; // read-only file tools for the mounted book; bash, write, edit, web off
const BUILT_IN = ['bash', 'edit', 'read', 'write', 'glob', 'grep', 'web_fetch', 'web_search'];

class Stop extends Error {}
const say = (line) => console.log(line);

function parseArgs(argv) {
  const opts = { suffix: '', force: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--force') opts.force = true;
    else if (a === '--suffix' && i + 1 < argv.length) opts.suffix = argv[++i];
    else if (a.startsWith('--suffix=')) opts.suffix = a.slice('--suffix='.length);
    else if (a === '--help' || a === '-h') { say(USAGE); process.exit(0); }
    else { console.error(`unknown argument: ${a}\n${USAGE}`); process.exit(2); }
  }
  return opts;
}

// JSON with sorted keys, so the hash does not depend on key order
const stable = (v) => Array.isArray(v) ? `[${v.map(stable).join(',')}]`
  : v && typeof v === 'object' ? `{${Object.keys(v).filter((k) => v[k] !== undefined).sort().map((k) => `${JSON.stringify(k)}:${stable(v[k])}`).join(',')}}`
  : JSON.stringify(v);
const sha256 = (s) => createHash('sha256').update(s).digest('hex');

function definition(suffix) {
  if (!MODELS.some((m) => m.id === MODEL)) throw new Stop(`${MODEL} is not in server.js MODELS`);
  const custom = toolsFor(FEATURES).map(({ name, description, input_schema }) => ({ type: 'custom', name, description, input_schema }));
  return {
    name: `CNC Studio${suffix}`,
    model: { id: MODEL, effort: 'high' },
    system: systemPromptFor(FEATURES),
    tools: [
      ...custom,
      {
        type: 'agent_toolset_20260401',
        default_config: { enabled: false },
        configs: TOOLSET_TOOLS.map((name) => ({ name, enabled: true, permission_policy: { type: 'always_allow' } })),
      },
    ],
  };
}

// every file under agent/book/ (dotfiles aside), as store paths ('/INDEX.md', '/mill/face-milling.md', …), sorted
function bookFiles(dir = BOOK_DIR, rel = '') {
  const out = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    if (e.name.startsWith('.')) continue;
    if (e.isDirectory()) out.push(...bookFiles(join(dir, e.name), `${rel}/${e.name}`));
    else if (e.isFile()) out.push({ path: `${rel}/${e.name}`, file: join(dir, e.name) });
  }
  return out.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
}

const all = async (page) => { const out = []; for await (const x of page) out.push(x); return out; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// for calls made with maxRetries 0 (a 409 is an answer there, not a lock to wait out): retry only what is transient
async function transientRetry(fn) {
  for (let attempt = 0; ; attempt++) {
    try { return await fn(); } catch (e) {
      const transient = e instanceof Anthropic.APIConnectionError || e?.status === 429 || e?.status >= 500;
      if (!transient || attempt >= 2) throw e;
      await sleep(1000 * 2 ** attempt);
    }
  }
}

// the stored id when it still exists, else the one resource with this exact name, else a new one
async function resolve({ label, id, name, retrieve, list, create }) {
  if (id) {
    try {
      const found = await retrieve(id);
      if (!found.archived_at) return { obj: found, how: 'kept' };
      say(`${label} ${id} in agent.json is archived: looking for "${name}" by name`);
    } catch (e) {
      if (e?.status !== 404) throw e;
      say(`${label} ${id} in agent.json no longer exists: looking for "${name}" by name`);
    }
  }
  const named = (await all(list())).filter((x) => x.name === name && !x.archived_at);
  if (named.length > 1) {
    throw new Stop(`more than one ${label} is named "${name}": ${named.map((x) => x.id).join(', ')}. ` +
      'Rename or archive the extra ones in Console (or put the right id in agent.json), then run again.');
  }
  if (named.length === 1) { say(`adopted ${label} "${name}" ${named[0].id}`); return { obj: named[0], how: 'adopted' }; }
  const created = await create();
  say(`created ${label} "${name}" ${created.id}`);
  return { obj: created, how: 'created' };
}

// a line diff without context: "- n: line" from the old text, "+ n: line" from the new one
function lineDiff(oldText, newText, max = 150) {
  const A = (oldText ?? '').split('\n');
  const B = (newText ?? '').split('\n');
  let p = 0;
  while (p < A.length && p < B.length && A[p] === B[p]) p++;
  let s = 0;
  while (s < A.length - p && s < B.length - p && A[A.length - 1 - s] === B[B.length - 1 - s]) s++;
  const a = A.slice(p, A.length - s);
  const b = B.slice(p, B.length - s);
  const L = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { i++; j++; } else if (j < b.length && (i >= a.length || L[i][j + 1] >= L[i + 1][j])) { out.push(`+ ${p + j + 1}: ${b[j]}`); j++; } else { out.push(`- ${p + i + 1}: ${a[i]}`); i++; }
  }
  return out.length > max ? [...out.slice(0, max), `… ${out.length - max} more lines`] : out;
}

// tool names of an agent as sent or as returned: custom tools by name, built-in ones as "read (built-in)"
function toolNames(tools = []) {
  const names = [];
  for (const t of tools ?? []) {
    if (t.type === 'custom') names.push(t.name);
    else if (t.type === 'agent_toolset_20260401') {
      const byDefault = t.default_config?.enabled ?? true;
      for (const n of BUILT_IN) {
        const c = (t.configs ?? []).find((x) => x.name === n);
        if (c ? (c.enabled ?? byDefault) : byDefault) names.push(`${n} (built-in)`);
      }
    } else names.push(`${t.type}${t.mcp_server_name ? ` ${t.mcp_server_name}` : ''}`);
  }
  return names;
}

function printConsoleDiff(current, desired) {
  say(`--- the agent in Console (version ${current.version})`);
  say('+++ the agent from the repo');
  if (current.name !== desired.name) say(`name: - ${current.name}  + ${desired.name}`);
  const curModel = typeof current.model === 'string' ? current.model : current.model?.id;
  const curEffort = typeof current.model?.effort === 'string' ? current.model.effort : current.model?.effort?.type;
  if (curModel !== desired.model.id || (curEffort && curEffort !== desired.model.effort)) {
    say(`model: - ${curModel}${curEffort ? ` (${curEffort})` : ''}  + ${desired.model.id} (${desired.model.effort})`);
  }
  const now = toolNames(current.tools);
  const want = toolNames(desired.tools);
  const added = now.filter((n) => !want.includes(n));
  const removed = want.filter((n) => !now.includes(n));
  if (added.length) say(`tools added in Console: ${added.join(', ')}`);
  if (removed.length) say(`tools removed in Console: ${removed.join(', ')}`);
  const sys = lineDiff(current.system ?? '', desired.system);
  if (sys.length) { say('system prompt:'); for (const line of sys) say(line); }
  if (!added.length && !removed.length && !sys.length) say('(no difference in the system prompt or tool names: another field was changed)');
}

async function main() {
  const { suffix, force } = parseArgs(process.argv.slice(2));
  const DATA_DIR = process.env.DATA_DIR;
  if (!DATA_DIR) throw new Stop('DATA_DIR is not set: agent.json is written there (the container has DATA_DIR=/data)');
  if (!process.env.ANTHROPIC_API_KEY && !process.env.ANTHROPIC_AUTH_TOKEN) throw new Stop('no ANTHROPIC_API_KEY in the environment');
  const file = join(DATA_DIR, 'agent.json');
  let state = {};
  if (existsSync(file)) {
    try { state = JSON.parse(readFileSync(file, 'utf8')); } catch (e) { throw new Stop(`${file} is not valid JSON (${e.message}): fix or remove it, then run again`); }
    if ((state.suffix ?? '') !== suffix) {
      throw new Stop(`${file} is for the set with suffix "${state.suffix ?? ''}", not "${suffix}": use the DATA_DIR of that set`);
    }
  }

  const client = new Anthropic();
  const beta = client.beta;
  const desired = definition(suffix);
  const definitionHash = sha256(stable(desired));

  const env = await resolve({
    label: 'environment', id: state.environmentId, name: `cnc-studio${suffix}`,
    retrieve: (id) => beta.environments.retrieve(id), list: () => beta.environments.list(),
    create: () => beta.environments.create({
      name: `cnc-studio${suffix}`,
      config: { type: 'cloud', networking: { type: 'limited', allowed_hosts: [], allow_package_managers: false, allow_mcp_servers: false } },
    }),
  });
  const store = (id, name, description) => resolve({
    label: 'memory store', id, name,
    retrieve: (sid) => beta.memoryStores.retrieve(sid), list: () => beta.memoryStores.list(),
    create: () => beta.memoryStores.create({ name, description }),
  });
  const book = await store(state.bookStoreId, `CNC Studio shop book${suffix}`,
    'Read-only shop book of CNC machining facts and tricks for this shop: INDEX.md lists the topic files');
  const inbox = await store(state.inboxStoreId, `CNC Studio lessons inbox${suffix}`, 'Lessons Claude proposed, waiting for Filip');

  // the agent: create, or update when the definition changed; stop on an edit made in Console
  const agent = await resolve({
    label: 'agent', id: state.agentId, name: desired.name,
    retrieve: (id) => beta.agents.retrieve(id), list: () => beta.agents.list(),
    create: () => beta.agents.create({ ...desired, metadata: { source: 'plint/apps/cnc-studio' } }),
  });
  let agentVersion = agent.obj.version;
  if (agent.how !== 'created') {
    const current = agent.obj;
    const knownVersion = agent.how === 'kept' ? state.agentVersion : undefined; // an adopted agent's history is unknown
    const knownHash = agent.how === 'kept' ? state.definitionHash : undefined;
    if (knownVersion != null && current.version !== knownVersion) {
      say(`agent "${desired.name}" was edited in Console: it is at version ${current.version}, setup left it at version ${knownVersion}`);
      printConsoleDiff(current, desired);
      if (!force) {
        throw new Stop('agent not updated. Bring the Console change into the repo (prompts/, server.js) and run again, ' +
          'or run with --force to replace it with the repo\'s definition.');
      }
      say('--force: replacing it with the repo\'s definition');
    }
    if (knownHash === definitionHash && current.version === knownVersion) say(`agent up to date (version ${current.version})`);
    else {
      try {
        const updated = await beta.agents.update(current.id, { ...desired, metadata: { source: 'plint/apps/cnc-studio' }, version: current.version }, { maxRetries: 0 });
        agentVersion = updated.version;
        say(`updated agent "${desired.name}": version ${current.version} → ${updated.version}`);
      } catch (e) {
        if (e?.status === 409) throw new Stop('the agent changed in Console while setup ran: run setup again to see the difference');
        throw e;
      }
    }
  }

  // the book: create each file the store does not have; a 409 means the path exists, and it is left as it is
  let created = 0, skipped = 0;
  for (const { path, file: src } of bookFiles()) {
    const content = readFileSync(src, 'utf8');
    try {
      await transientRetry(() => beta.memoryStores.memories.create(book.obj.id, { path, content }, { maxRetries: 0 }));
      created++;
      say(`book: created ${path}`);
    } catch (e) {
      if (e?.status !== 409) throw e;
      skipped++;
    }
  }
  say(`book: ${created} created, ${skipped} skipped (already in the store, left as they are)`);

  const out = {
    agentId: agent.obj.id,
    agentVersion,
    definitionHash,
    environmentId: env.obj.id,
    bookStoreId: book.obj.id,
    bookStoreName: book.obj.name,
    inboxStoreId: inbox.obj.id,
    suffix,
    updatedAt: new Date().toISOString(),
    agentName: desired.name,
  };
  const tmp = join(DATA_DIR, `.agent.json.${process.pid}.tmp`);
  writeFileSync(tmp, JSON.stringify(out, null, 2) + '\n');
  renameSync(tmp, file);
  say(`wrote ${file}`);
}

// the error's status, type and message only: never the request (its headers hold the key)
const describe = (e) => e?.status ? `${e.status} ${e.error?.error?.type ?? ''} ${e.error?.error?.message ?? e.message}`.replace(/\s+/g, ' ') : String(e?.message ?? e);

try {
  await main();
} catch (e) {
  console.error(e instanceof Stop ? `stopped: ${e.message}` : `failed: ${describe(e)}`);
  process.exitCode = 1;
}
