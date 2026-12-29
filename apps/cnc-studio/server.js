// CNC Studio server: static files + Claude API streaming proxy.
// Run: npm start  (reads ANTHROPIC_API_KEY, or a key entered in the app's settings)
// Environment: PORT (5178), HOST (127.0.0.1), ANTHROPIC_API_KEY, APP_PASSWORD / APP_USER (password-protect
// the whole site — use it whenever the site is reachable from other machines), CNCSIM_TOOLS_DIR (a folder
// with TurnTools.ini / MillTools.millreg to offer in "Import from CncSimulator5"), DATA_DIR (keep the work
// — programs, jobs, settings, tool libraries, the target model — and the saved projects on the server
// instead of in each browser), PYTHON (python3: reads Fusion and DXF files, cad/requirements.txt).
import http from 'node:http';
import { spawn } from 'node:child_process';
import { timingSafeEqual, createHash } from 'node:crypto';
import { createReadStream, createWriteStream, readFileSync } from 'node:fs';
import { mkdir, readFile, readdir, rename, rm, stat, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import Anthropic from '@anthropic-ai/sdk';
import { initAgent, agentStatus, memoryReady, memoryText, handleAgent, handleMemory } from './agent.js';

const ROOT = dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 5178;
const HOST = process.env.HOST || '127.0.0.1';
const MOCK = process.env.MOCK_CLAUDE === '1';
const APP_USER = process.env.APP_USER || 'cnc';
const APP_PASSWORD = process.env.APP_PASSWORD || '';

// HTTP basic auth for the whole site when APP_PASSWORD is set (the browser asks once and
// sends it with every request, including the model-reader worker)
const digest = (v) => createHash('sha256').update(v).digest();
function authorized(req) {
  if (!APP_PASSWORD) return true;
  const m = /^Basic\s+(.+)$/i.exec(req.headers.authorization || '');
  if (!m) return false;
  const given = Buffer.from(m[1], 'base64').toString('utf8');
  return timingSafeEqual(digest(given), digest(`${APP_USER}:${APP_PASSWORD}`));
}

// price: US$ per million tokens — input, output, cache read (cache writes cost 1.25 × input)
export const MODELS = [
  { id: 'claude-opus-5-6', label: 'Claude Opus 5.6', fallbacks: true, price: { in: 4, out: 20, cacheRead: 0.2 } },
  { id: 'claude-opus-5-5', label: 'Claude Opus 5.5', fallbacks: true, price: { in: 4, out: 20, cacheRead: 0.2 } },
  { id: 'claude-sonnet-5-6', label: 'Claude Sonnet 5.6', fallbacks: true, price: { in: 2, out: 10, cacheRead: 0.1 } },
  { id: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5', fallbacks: true, price: { in: 2, out: 10, cacheRead: 0.1 } },
  { id: 'claude-fable-5-2', label: 'Claude Fable 5.2', fallbacks: true, price: { in: 8, out: 40, cacheRead: 0.2 } },
  { id: 'claude-fable-5-1', label: 'Claude Fable 5.1', fallbacks: true, price: { in: 10, out: 50, cacheRead: 0.25 } },
  { id: 'claude-haiku-5-5', label: 'Claude Haiku 5.5', fallbacks: false, price: { in: 0.1, out: 0.5, cacheRead: 0.01 } }, // no server-side fallback for Haiku
];
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];

const TOOLS = [
  {
    name: 'write_program',
    description:
      'Write a complete NC program into an operation of the job (replacing its program) and run the simulation. ' +
      'Returns the simulation report: errors, warnings, collisions (rapids into material, shank, holder, chuck, vise), cycle time, ' +
      'removed volume, the cut envelope and engagement (width/depth of cut, removal rate) of each tool, the measured geometry of the result (features, sizes, positions in work ' +
      'coordinates) and, with a target model, what is still to remove or gouged. Always pass the whole program, never a fragment.',
    input_schema: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Short program name shown in the version history, e.g. "Pocket 40x30 + 4 holes".' },
        operation: { type: 'string', description: 'Operation to write, e.g. "OP20". Default: the active operation. A name that does not exist yet adds a new operation at the end of the job.' },
        machine: { type: 'string', enum: ['mill', 'lathe'], description: 'Machine for this operation, when it differs from the current one (e.g. a mill operation after turning).' },
        gcode: { type: 'string', description: 'The complete program text, starting with % and ending with M30 and %.' },
      },
      required: ['gcode'],
    },
    eager_input_streaming: true,
  },
  {
    name: 'inspect_part',
    description:
      'Measure the simulated part of an operation — exact numbers instead of pictures, in that operation\'s work coordinates. ' +
      'query "summary": size, outline and all features (pockets, holes with diameter along the depth, slots, steps, islands; lathe: profile). ' +
      '"view": features seen from one side plus a character depth map. "section": the exact material outline in a plane. ' +
      '"probe": material or air at given points. "compare": deviations from the target model (material still to remove, gouges). ' +
      '"target": the target model\'s own features in this operation\'s coordinates. "engagement": how much of each tool is in the ' +
      'material, line by line (mill: radial width of cut ae, contact arc, axial depth ap; lathe: depth of cut, feed per rev; removal rate; feed moves in air).',
    input_schema: {
      type: 'object',
      properties: {
        query: { type: 'string', enum: ['summary', 'view', 'section', 'probe', 'compare', 'target', 'engagement'] },
        operation: { type: 'string', description: 'Operation whose result to measure, e.g. "OP10". Default: the active operation.' },
        view: { type: 'string', enum: ['top', 'bottom', 'front', 'back', 'left', 'right'], description: 'For "view": the side to look from (front = from −Y).' },
        axis: { type: 'string', enum: ['x', 'y', 'z'], description: 'For "section": the axis the cutting plane is perpendicular to.' },
        at: { type: 'number', description: 'For "section": position of the plane along that axis (mm).' },
        points: { type: 'array', items: { type: 'array', items: { type: 'number' } }, description: 'For "probe": points as [x, y, z] in work coordinates (max 200).' },
      },
      required: ['query'],
    },
    eager_input_streaming: true,
  },
  {
    name: 'view_simulation',
    description:
      'Render pictures of the fully machined result of an operation. Slow, and rarely needed: the reports and inspect_part ' +
      'already give exact measurements. Use it only for what numbers cannot show (engraved text, 3D surfaces). Grey is untouched ' +
      'stock; surfaces cut by each tool are tinted in that tool\'s colour; dashed red lines are rapids, solid lines feed moves.',
    input_schema: {
      type: 'object',
      properties: {
        operation: { type: 'string', description: 'Operation to show, e.g. "OP20". Default: the active operation.' },
        views: {
          type: 'array',
          items: { type: 'string', enum: ['iso', 'top', 'front', 'side'] },
          description: 'Camera views to render. Default: iso + top for the mill, iso + front for the lathe.',
        },
      },
    },
    eager_input_streaming: true,
  },
];

// Iteration 2 (Settings → Iteration 2 in the app): changes to an existing program are made in place
const EDIT_TOOL = {
  name: 'edit_program',
  description:
    'Change the existing program of an operation in place with exact text replacements, then run the simulation and return the same report as write_program. ' +
    'Use it for every change to a program that already exists; use write_program for a new program, a new operation, or when more than about a third of the lines change. ' +
    'Each edit replaces exactly one occurrence of `old` (copied verbatim from the program, usually one to four lines) with `new`; an empty `new` deletes it. ' +
    'If any `old` does not match exactly once, nothing is applied and the error names the closest lines.',
  input_schema: {
    type: 'object',
    properties: {
      title: { type: 'string', description: 'What the change does, for the version history, e.g. "Feed 600 on T3".' },
      operation: { type: 'string', description: 'Operation to edit, e.g. "OP20". Default: the active operation. It must exist.' },
      edits: {
        type: 'array',
        minItems: 1,
        items: {
          type: 'object',
          properties: {
            old: { type: 'string', description: 'Exact text to replace; it must occur once in the program.' },
            new: { type: 'string', description: 'The replacement (an empty string deletes the old text).' },
          },
          required: ['old', 'new'],
        },
      },
    },
    required: ['edits'],
  },
};
// the brief of an operation travels with every write and edit (Iteration 2)
const BRIEF_SCHEMA = {
  type: 'object',
  description: 'The brief of this operation after this change: every requirement from the user, the drawing or the target model, and every choice you made yourself, each with the program lines it concerns. Send the complete list; it replaces the stored brief (unchanged items keep their ids and the user\'s locks).',
  properties: {
    items: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          text: { type: 'string', description: 'One requirement or decision in a few words, e.g. "Material: S355" or "T8 Ø50 face mill, one pass, offset 12 mm".' },
          by: { type: 'string', enum: ['user', 'drawing', 'model', 'claude'], description: 'Who decided it: the user said it, the drawing shows it, it follows from the target model, or you chose it.' },
          fixed: { type: 'boolean', description: 'Do not change without asking. Default: true for user and drawing, false for model and claude.' },
          lines: { type: 'string', description: 'Lines of the program (as it is after this call) that implement it, e.g. "6, 21-25".' },
        },
        required: ['text', 'by'],
      },
    },
  },
  required: ['items'],
};
const withBrief = (tool) => ({ ...tool, input_schema: { ...tool.input_schema, properties: { ...tool.input_schema.properties, brief: BRIEF_SCHEMA } } });
// only the active operation's program is in the context: the others are read on demand
const READ_TOOL = {
  name: 'read_program',
  description: 'Return the full program of another operation of the job (its text, its brief and its latest simulation report). The context only carries the active operation\'s program; read another one before editing it or when its details matter.',
  input_schema: { type: 'object', properties: { operation: { type: 'string', description: 'Operation name, e.g. "OP10".' } }, required: ['operation'] },
};
// a Fusion design or a DXF holds more than its shape (public/js/model/cad.js)
const READ_CAD_TOOL = {
  name: 'read_cad_file',
  description:
    'Look up what a Fusion design (.f3d, .f3z) or DXF drawing from the user holds besides the shape. The message carries a summary with its sections. ' +
    'Fusion: "parameters" (names, values and the expressions behind them), "timeline" (features in order with their dimensions), "sketches" (lines, arcs and circles with coordinates), ' +
    '"components" (bodies, sizes, materials), "cam" (setups, operations and tools with feeds, speeds, stepdowns and heights). ' +
    'DXF: "contours" (every line and arc in travelling order), "circles", "dimensions", "texts", "points". ' +
    'Without section: the summary again. Lengths are in mm.',
  input_schema: {
    type: 'object',
    properties: {
      section: { type: 'string', enum: ['components', 'parameters', 'timeline', 'sketches', 'cam', 'contours', 'circles', 'dimensions', 'texts', 'points'] },
      item: { type: 'string', description: 'One entry in full, by name ("Sketch 3", "Contour 1", "T2", an operation) or any text it contains (a parameter name).' },
      file: { type: 'string', description: 'File name, when there is more than one.' },
      from: { type: 'integer', description: 'Where to go on in a long section or a long entry, as the last answer said.' },
    },
  },
  eager_input_streaming: true,
};
// the shop book (Iteration 2): lessons Claude proposes go to Filip's inbox, never straight into the book
const PROPOSE_TOOL = {
  name: 'propose_lesson',
  description:
    'Propose a lesson for the shop book. It goes to Filip\'s inbox, not into the book: he approves, edits or rejects it. ' +
    'Use it when the user teaches you a trick or corrects you in a way that will matter again, or when a simulation shows something ' +
    'non-obvious about this shop\'s tools or machine. Not for what the book already says, and not for one-off choices for this part. ' +
    'At most two per chat.',
  input_schema: {
    type: 'object',
    properties: {
      title: { type: 'string', description: 'The lesson as a short title, e.g. "Leave 0.2 mm on walls for the finishing pass".' },
      lesson: { type: 'string', description: 'The rule, in one or two sentences, as it should stand in the book.' },
      why: { type: 'string', description: 'Why it holds: what the user said or what the simulation showed.' },
      topic: { type: 'string', description: 'The book file it belongs in, without .md, e.g. "mill/face-milling" or "filip/tricks".' },
      source: { type: 'string', enum: ['user', 'simulation', 'claude'], description: 'Where it comes from: the user taught it, a simulation showed it, or your own conclusion.' },
    },
    required: ['title', 'lesson', 'why', 'topic', 'source'],
  },
};
// the built-in chat opens book files on demand (its prompt carries only INDEX.md); the Console agent reads its mount
const READ_BOOK_TOOL = {
  name: 'read_book',
  description:
    'Open files of the shop book: before you program a job, the topic files it needs (its operations, tools and material). ' +
    'INDEX.md, in the system prompt under "## The book", lists them; Filip\'s own tricks are in filip/tricks.md. Returns each file\'s entries.',
  input_schema: {
    type: 'object',
    properties: {
      paths: { type: 'array', minItems: 1, maxItems: 6, items: { type: 'string' }, description: 'One to six book files as INDEX.md names them, e.g. "mill/face-milling.md".' },
    },
    required: ['paths'],
  },
};
// features: iteration2 (from the browser); memory, memoryText (set by the server: the book's INDEX.md in the built-in
// chat); console (the Console agent's definition, agent/setup.mjs). With none of them set: today's tools and prompt.
export function toolsFor(features) {
  let tools = features?.iteration2 ? [withBrief(TOOLS[0]), withBrief(EDIT_TOOL), READ_TOOL, ...TOOLS.slice(1), READ_CAD_TOOL] : TOOLS;
  if (features?.memory) tools = [...tools, ...(features.console ? [] : [READ_BOOK_TOOL]), PROPOSE_TOOL];
  if (features?.console) tools = tools.map(({ eager_input_streaming, ...tool }) => tool); // Managed Agents do not stream tool input
  return tools;
}
// prompts/memory.md has a paragraph for each chat: <!-- console -->…<!-- /console --> and <!-- builtin -->…<!-- /builtin -->
const memoryPrompt = (md, consoleAgent) => md
  .replace(consoleAgent ? /<!-- builtin -->[\s\S]*?<!-- \/builtin -->\n?/g : /<!-- console -->[\s\S]*?<!-- \/console -->\n?/g, '')
  .replace(/<!-- \/?(console|builtin) -->\n?/g, '')
  .trim();
export function systemPromptFor(features) {
  const prompt = (name) => readFileSync(join(ROOT, 'prompts', name), 'utf8');
  let text = prompt('system.md');
  if (features?.iteration2) text += `\n\n${prompt('iteration2.md')}`;
  if (features?.memory) text += `\n\n${memoryPrompt(prompt('memory.md'), features.console)}`;
  if (features?.memoryText) text += `\n\n## The book\n\n${features.memoryText}`;
  return text;
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.ico': 'image/x-icon', '.wasm': 'application/wasm', '.nc': 'text/plain; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '.woff2': 'font/woff2',
};

const STATIC_ROOTS = [
  { prefix: '/vendor/three/', dir: join(ROOT, 'node_modules', 'three') },
  { prefix: '/vendor/codemirror/', dir: join(ROOT, 'node_modules', 'codemirror') },
  { prefix: '/vendor/occt/', dir: join(ROOT, 'node_modules', 'occt-import-js', 'dist') },
  { prefix: '/', dir: join(ROOT, 'public') },
];

async function serveStatic(req, res, pathname) {
  for (const { prefix, dir } of STATIC_ROOTS) {
    if (!pathname.startsWith(prefix)) continue;
    let rel = decodeURIComponent(pathname.slice(prefix.length));
    if (!rel || rel.endsWith('/')) rel += 'index.html';
    const file = normalize(join(dir, rel));
    if (!file.startsWith(dir + sep)) break;
    try {
      const st = await stat(file);
      if (!st.isFile()) break;
      res.writeHead(200, { 'Content-Type': MIME[extname(file).toLowerCase()] || 'application/octet-stream', 'Cache-Control': 'no-cache' });
      createReadStream(file).pipe(res);
      return;
    } catch {
      break;
    }
  }
  res.writeHead(404, { 'Content-Type': 'text/plain' });
  res.end('Not found');
}

function readJson(req, limit = 40 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) { reject(new Error('Request too large')); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))); } catch (e) { reject(e); }
    });
    req.on('error', reject);
  });
}

// cache breakpoint on the last block of the conversation (system prompt + tools carry the other one)
function withCacheBreakpoint(messages) {
  const out = structuredClone(messages);
  const last = out[out.length - 1];
  if (last && Array.isArray(last.content) && last.content.length) {
    const blk = last.content[last.content.length - 1];
    if (blk && typeof blk === 'object') blk.cache_control = { type: 'ephemeral' };
  }
  return out;
}

function describeError(e) {
  if (e instanceof Anthropic.APIUserAbortError) return { status: 499, kind: 'aborted', message: 'Request cancelled' };
  if (e instanceof Anthropic.AuthenticationError) return { status: 401, kind: 'auth', message: 'Authentication failed — the Anthropic API key is missing or invalid. Add one in Settings or set ANTHROPIC_API_KEY.' };
  if (e instanceof Anthropic.PermissionDeniedError) return { status: 403, kind: 'permission', message: `This API key cannot use that model or feature: ${e.message}` };
  if (e instanceof Anthropic.NotFoundError) return { status: 404, kind: 'not_found', message: `Model or endpoint not found: ${e.message}` };
  if (e instanceof Anthropic.RateLimitError) {
    const ra = e.headers?.get?.('retry-after');
    return { status: 429, kind: 'rate_limit', message: `Rate limited by the API${ra ? ` — retry in ${ra}s` : ''}.`, retryAfter: ra ? Number(ra) : null };
  }
  if (e instanceof Anthropic.BadRequestError) return { status: 400, kind: 'bad_request', message: e.message };
  if (e instanceof Anthropic.InternalServerError) return { status: e.status || 500, kind: 'server', message: 'Anthropic API error — try again in a moment.' };
  if (e instanceof Anthropic.APIConnectionError) return { status: 502, kind: 'network', message: 'Could not reach the Anthropic API (network error).' };
  if (e instanceof Anthropic.APIError) return { status: e.status || 500, kind: 'api', message: e.message };
  const msg = String(e?.message || e);
  if (/auth|api key|apikey|credential/i.test(msg)) return { status: 401, kind: 'auth', message: 'No Anthropic API key configured. Add one in Settings or set ANTHROPIC_API_KEY before `npm start`.' };
  return { status: 500, kind: 'internal', message: msg };
}

let defaultClient = null;
function clientFor(req) {
  const key = req.headers['x-anthropic-key'];
  if (typeof key === 'string' && key.trim()) return new Anthropic({ apiKey: key.trim() });
  defaultClient ||= new Anthropic();
  return defaultClient;
}

// a line every ten seconds while an answer is on its way: Claude can be silent for minutes, and without it the browser
// could not tell that from a dead connection (claude.js ALIVE_MS)
export function heartbeat(res) {
  const timer = setInterval(() => { if (!res.writableEnded && !res.destroyed) res.write('{"t":"ping"}\n'); }, 10_000);
  res.on('close', () => clearInterval(timer));
}

async function handleChat(req, res) {
  let body;
  try {
    body = await readJson(req);
  } catch (e) {
    res.writeHead(400, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: `Bad request: ${e.message}` }));
    return;
  }
  const model = MODELS.find((m) => m.id === body.model) || MODELS[0];
  const effort = EFFORTS.includes(body.effort) ? body.effort : 'high';
  // from the browser only iteration2; memory and the book are the server's to add
  const features = { iteration2: Boolean(body.features && typeof body.features === 'object' && body.features.iteration2) };
  if (!Array.isArray(body.messages) || !body.messages.length) {
    res.writeHead(400, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'messages must be a non-empty array' }));
    return;
  }
  res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no' });
  const send = (o) => { if (!res.writableEnded) res.write(JSON.stringify(o) + '\n'); };

  heartbeat(res);

  if (MOCK) { await mockStream(body, send); res.end(); return; }

  // Iteration 2 with the shop book set up (agent/setup.mjs): its INDEX.md goes into the system prompt, the files are
  // opened with read_book, lessons go to the inbox. Settings → Shop book off: Claude gets none of it
  if (features.iteration2 && body.features.shopBook !== false && await memoryReady()) {
    features.memory = true;
    features.memoryText = await memoryText();
  }
  const system = systemPromptFor(features);
  const params = {
    model: model.id,
    max_tokens: 128000, // thinking counts: one step of a big job at xhigh has used 62,000
    system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
    tools: toolsFor(features),
    thinking: { type: 'adaptive', display: 'summarized' },
    output_config: { effort },
    messages: withCacheBreakpoint(body.messages),
  };
  if (model.fallbacks) {
    // retry a safety-classifier decline on Anthropic's recommended fallback model, inside the same call
    params.betas = ['server-side-fallback-2026-07-01'];
    params.fallbacks = 'default';
  }

  let stream = null;
  res.on('close', () => { if (!res.writableEnded && stream) stream.abort(); });
  try {
    stream = clientFor(req).beta.messages.stream(params);
    for await (const ev of stream) {
      switch (ev.type) {
        case 'message_start':
          send({ t: 'start', model: ev.message.model });
          break;
        case 'content_block_start': {
          const b = ev.content_block;
          send({ t: 'block_start', i: ev.index, type: b.type, name: b.name, id: b.id, from: b.from?.model ?? b.from_?.model, to: b.to?.model });
          break;
        }
        case 'content_block_delta': {
          const d = ev.delta;
          if (d.type === 'text_delta') send({ t: 'delta', i: ev.index, kind: 'text', v: d.text });
          else if (d.type === 'thinking_delta') send({ t: 'delta', i: ev.index, kind: 'thinking', v: d.thinking });
          else if (d.type === 'input_json_delta') send({ t: 'delta', i: ev.index, kind: 'input', v: d.partial_json });
          break;
        }
        case 'content_block_stop':
          send({ t: 'block_stop', i: ev.index });
          break;
        default:
          break;
      }
    }
    const final = await stream.finalMessage();
    send({ t: 'final', message: { id: final.id, model: final.model, role: final.role, content: final.content, stop_reason: final.stop_reason, stop_details: final.stop_details ?? null, usage: final.usage } });
  } catch (e) {
    const err = describeError(e);
    if (err.kind !== 'aborted') console.error(`[chat] ${err.status} ${err.message}`);
    send({ t: 'error', ...err });
  }
  res.end();
}

// --------------------------------------------------------------------------
// Mock mode (MOCK_CLAUDE=1): replays a scripted tool-use conversation so the
// whole agent loop can be exercised without an API key.
// --------------------------------------------------------------------------
const MOCK_PROGRAM = `%
O1001 (MOCK POCKET 40X30)
(STOCK X-40:40 Y-30:30 Z-15:0)
(TOOL T1 FLAT D8 L25 "END MILL D8")
G90 G17 G21 G40 G49 G80 G94
T1 M06
S6000 M03
G54
G00 X0. Y0.
G43 Z25. H01 M08
G00 Z2.
G01 Z0. F300
G03 X0. Y0. Z-2. I2. J0. F800
G03 X0. Y0. Z-4. I2. J0.
G01 X-14. Y-9.
X14.
Y9.
X-14.
Y-9.
G00 Z25.
M05
M09
G28 G91 Z0.
G90
M30
%`;

async function mockStream(body, send) {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const last = body.messages[body.messages.length - 1];
  const results = Array.isArray(last.content) ? last.content.filter((b) => b.type === 'tool_result') : [];
  const prevAssistant = [...body.messages].reverse().find((m) => m.role === 'assistant');
  const lastToolName = prevAssistant?.content?.find?.((b) => b.type === 'tool_use')?.name;
  send({ t: 'start', model: 'mock-claude' });
  const content = [];
  let idx = 0;
  const text = async (s, kind = 'text') => {
    send({ t: 'block_start', i: idx, type: kind === 'text' ? 'text' : 'thinking' });
    for (const chunk of s.match(/.{1,12}/gs)) { send({ t: 'delta', i: idx, kind, v: chunk }); await sleep(15); }
    send({ t: 'block_stop', i: idx });
    content.push(kind === 'text' ? { type: 'text', text: s } : { type: 'thinking', thinking: s, signature: 'mock' });
    idx++;
  };
  const tool = async (name, input) => {
    const id = `toolu_mock_${Date.now()}_${idx}`;
    send({ t: 'block_start', i: idx, type: 'tool_use', name, id });
    const json = JSON.stringify(input);
    for (const chunk of json.match(/.{1,24}/gs)) { send({ t: 'delta', i: idx, kind: 'input', v: chunk }); await sleep(8); }
    send({ t: 'block_stop', i: idx });
    content.push({ type: 'tool_use', id, name, input });
    idx++;
  };
  let stop = 'end_turn';
  const lastText = Array.isArray(last.content) ? last.content.filter((b) => b.type === 'text').map((b) => b.text).join('\n') : String(last.content || '');
  const request = /<user_request>([\s\S]*?)<\/user_request>/.exec(lastText)?.[1] || '';
  if (!results.length && /feed|edit/i.test(request)) {
    await text('Lowering the feed with an edit.');
    await tool('edit_program', { title: 'Feed 600', edits: [{ old: 'G03 X0. Y0. Z-2. I2. J0. F800', new: 'G03 X0. Y0. Z-2. I2. J0. F600' }], brief: { items: [
      { text: 'Pocket 40×30 mm, 4 deep, R4 corners, centred', by: 'user', lines: '2-4' },
      { text: 'Entry feed F600', by: 'user', lines: '13' },
      { text: 'Ø8 end mill T1, helical entry 2 mm per turn', by: 'claude', lines: '4, 13-14' },
      { text: 'Aluminium assumed: S6000, F800', by: 'claude', lines: '7, 13' },
    ] } });
    stop = 'tool_use';
  } else if (!results.length) {
    await text('Planning a 40×30 pocket, 4 mm deep, helical entry with an Ø8 end mill in aluminium.', 'thinking');
    await text('I will write the program and simulate it.');
    await tool('write_program', { title: 'Mock pocket 40x30', gcode: MOCK_PROGRAM, brief: { items: [
      { text: 'Pocket 40×30 mm, 4 deep, R4 corners, centred', by: 'user', lines: '2-4' },
      { text: 'Ø8 end mill T1, helical entry 2 mm per turn', by: 'claude', lines: '4, 13-14' },
      { text: 'Aluminium assumed: S6000, F800', by: 'claude', lines: '7, 13' },
    ] } });
    stop = 'tool_use';
  } else if (lastToolName === 'edit_program') {
    await text('Done — the entry feed is now F600.');
  } else if (lastToolName === 'write_program') {
    await text('Report looks clean — checking the shape visually.');
    await tool('view_simulation', { views: ['iso', 'top'] });
    stop = 'tool_use';
  } else {
    await text('Done. **Pocket 40×30×4** with a helical entry (Ø8 end mill, S6000 F800, aluminium assumed). Check the corner radius R4 is acceptable.');
  }
  send({ t: 'final', message: { id: 'msg_mock', model: 'mock-claude', role: 'assistant', content, stop_reason: stop, stop_details: null, usage: { input_tokens: 0, output_tokens: 0 } } });
}

// --------------------------------------------------------------------------
// The work kept on the server (DATA_DIR): one JSON file per browser-storage key, binary blobs
// (the target model's triangles) and backups of a browser's older work. `rev` changes on every
// write so a page can tell that another device saved something since it loaded.
// --------------------------------------------------------------------------
const DATA_DIR = process.env.DATA_DIR || '';
const PYTHON = process.env.PYTHON || 'python3';
const STORE_KEY = /^[A-Za-z0-9._-]{1,80}$/;
const BLOB_LIMIT = 300 * 1024 * 1024;
let storeRev = 0;
const dataPath = (...p) => join(DATA_DIR, ...p);
const bumpRev = () => (storeRev = Math.max(Date.now(), storeRev + 1));

async function initStore() {
  for (const d of ['store', 'blob', 'backup', 'projects']) await mkdir(dataPath(d), { recursive: true });
  for (const d of ['store', 'blob']) for (const f of await readdir(dataPath(d))) storeRev = Math.max(storeRev, (await stat(dataPath(d, f))).mtimeMs);
}

// write next to the file, then rename: a reader never sees half a file
async function writeAtomic(file, data) {
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(tmp, data);
  await rename(tmp, file);
}

function saveBody(req, file, limit) {
  return new Promise((resolve, reject) => {
    const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
    const ws = createWriteStream(tmp);
    let size = 0;
    req.on('data', (c) => { size += c.length; if (size > limit) { req.unpipe(ws); ws.destroy(); unlink(tmp).catch(() => {}); reject(new Error('Request too large')); } });
    ws.on('finish', () => rename(tmp, file).then(resolve, reject));
    ws.on('error', reject);
    req.pipe(ws);
  });
}

const sendJson = (res, status, o) => { res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }); res.end(JSON.stringify(o)); };
initAgent({ DATA_DIR, describeError, sendJson, readJson, toolsFor, systemPromptFor, heartbeat, MODELS, EFFORTS });

// --------------------------------------------------------------------------
// Fusion and DXF files: cad/read.py turns the body of POST /api/cad?name=… into JSON (a design's bodies as STEP and the
// rest of it as text). One at a time, in a process of its own: a file can be large, and it is only data to read.
// --------------------------------------------------------------------------
const CAD_LIMIT = 280 * 1024 * 1024; // Caddy lets 300 MB through
const cadDir = DATA_DIR ? dataPath('tmp') : join(tmpdir(), 'cnc-studio-cad'); // on disk: /tmp is memory in the container
let cadQueue = Promise.resolve();
function readCadFile(name, file) {
  return new Promise((resolve) => {
    const child = spawn(PYTHON, ['-I', join(ROOT, 'cad', 'read.py'), file, name], { stdio: ['ignore', 'pipe', 'pipe'], env: { PATH: process.env.PATH, HOME: '/tmp', LANG: 'C.UTF-8', PYTHONDONTWRITEBYTECODE: '1', OPENBLAS_NUM_THREADS: '1', CAD_MEMORY_MB: process.env.CAD_MEMORY_MB || '1400' } });
    const out = [];
    let err = '', late = false;
    const timer = setTimeout(() => { late = true; child.kill('SIGKILL'); }, 600_000);
    child.stdout.on('data', (c) => out.push(c));
    child.stderr.on('data', (c) => { err = (err + c).slice(-2000); });
    child.on('error', (e) => { clearTimeout(timer); resolve({ error: e.code === 'ENOENT' ? 'this server cannot read Fusion and DXF files (Python is missing)' : e.message }); });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (err) console.error(`[cad] ${name}: ${err.trim().split('\n').pop()}`);
      if (late) return resolve({ error: 'reading it took more than ten minutes' });
      try { resolve(JSON.parse(Buffer.concat(out).toString('utf8'))); } catch { resolve({ error: code ? 'the file is too large or damaged' : 'the reader gave no answer' }); }
    });
  });
}
async function handleCad(req, res, url) {
  const name = String(url.searchParams.get('name') || '').replace(/[\u0000-\u001f/\\]/g, '_').slice(-200);
  if (!/\.(f3d|f3z|dxf)$/i.test(name)) return sendJson(res, 400, { error: 'not a Fusion or DXF file' });
  if (Number(req.headers['content-length']) > CAD_LIMIT) return sendJson(res, 413, { error: 'larger than 280 MB' });
  await mkdir(cadDir, { recursive: true });
  const file = join(cadDir, `${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
  try {
    await saveBody(req, file, CAD_LIMIT);
    const turn = cadQueue.then(() => readCadFile(name, file));
    cadQueue = turn.catch(() => {});
    const r = await turn;
    return sendJson(res, r.error ? 422 : 200, r);
  } catch (e) {
    return sendJson(res, 413, { error: /too large/i.test(e.message) ? 'larger than 280 MB' : e.message });
  } finally {
    await rm(file, { force: true });
  }
}

async function handleStore(req, res, url) {
  const m = /^\/api\/(store|blob)(?:\/([^/]+))?$/.exec(url.pathname);
  if (url.pathname === '/api/backup' && req.method === 'POST') {
    const body = await readJson(req, 40 * 1024 * 1024);
    await writeAtomic(dataPath('backup', `${new Date().toISOString().replace(/[:.]/g, '-')}.json`), JSON.stringify(body));
    return sendJson(res, 200, { ok: true });
  }
  if (!m) return false;
  const [, kind, raw] = m;
  if (kind === 'store' && !raw && req.method === 'GET') {
    const values = {};
    for (const f of await readdir(dataPath('store'))) {
      if (!f.endsWith('.json')) continue;
      try { values[f.slice(0, -5)] = JSON.parse(await readFile(dataPath('store', f), 'utf8')); } catch { /* skip a damaged file */ }
    }
    return sendJson(res, 200, { rev: storeRev, values });
  }
  if (kind === 'store' && raw === 'rev' && req.method === 'GET') return sendJson(res, 200, { rev: storeRev });
  const key = decodeURIComponent(raw || '');
  if (!STORE_KEY.test(key)) return sendJson(res, 400, { error: 'bad key' });
  const file = kind === 'store' ? dataPath('store', `${key}.json`) : dataPath('blob', key);
  if (req.method === 'GET' && kind === 'blob') {
    try { await stat(file); } catch { res.writeHead(404); res.end(); return true; }
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' });
    createReadStream(file).pipe(res);
    return true;
  }
  if (req.method === 'PUT' && kind === 'store') {
    const value = await readJson(req, 20 * 1024 * 1024);
    // a key typed into Settings stays in that browser
    if (key === 'settings' && value && typeof value === 'object') delete value.apiKey;
    if (value === null) await rm(file, { force: true });
    else await writeAtomic(file, JSON.stringify(value));
    return sendJson(res, 200, { rev: bumpRev() });
  }
  if (req.method === 'PUT' && kind === 'blob') {
    await saveBody(req, file, BLOB_LIMIT);
    return sendJson(res, 200, { rev: bumpRev() });
  }
  if (req.method === 'DELETE' && kind === 'blob') {
    await rm(file, { force: true });
    return sendJson(res, 200, { rev: bumpRev() });
  }
  return sendJson(res, 405, { error: 'method not allowed' });
}

// --------------------------------------------------------------------------
// Projects: a job (operations, subprograms, target model and its placement) saved under a name
// in DATA_DIR/projects/<id>/ — project.json, plus model.bin for the model's triangles — so it
// can be opened again from any device. GET /api/projects lists them (newest first); a project is
// PUT whole, PATCHed to rename, DELETEd with its folder; its model is PUT/GET/DELETEd as a blob.
// --------------------------------------------------------------------------
const projectPath = (id, ...p) => dataPath('projects', id, ...p);
const projectName = (v) => String(v ?? '').trim().slice(0, 120);
async function readProject(id) {
  try { return JSON.parse(await readFile(projectPath(id, 'project.json'), 'utf8')); } catch { return null; }
}
const projectSummary = (id, p) => ({
  id, name: p.name, createdAt: p.createdAt, savedAt: p.savedAt,
  ops: (p.ops || []).length, machines: [...new Set((p.ops || []).map((o) => o.machine))],
  model: p.model?.name || null, subprograms: (p.subprograms || []).length,
});

async function handleProjects(req, res, url) {
  const m = /^\/api\/projects(?:\/([^/]+))?(\/model)?$/.exec(url.pathname);
  if (!m) return false;
  const [, raw, wantModel] = m;
  if (!raw) {
    if (req.method !== 'GET') return sendJson(res, 405, { error: 'method not allowed' });
    const projects = [];
    for (const id of await readdir(dataPath('projects'))) {
      const p = await readProject(id);
      if (p) projects.push(projectSummary(id, p));
    }
    projects.sort((a, b) => String(b.savedAt || '').localeCompare(String(a.savedAt || '')));
    return sendJson(res, 200, { projects });
  }
  const id = decodeURIComponent(raw);
  if (!STORE_KEY.test(id)) return sendJson(res, 400, { error: 'bad project id' });
  if (wantModel) {
    const file = projectPath(id, 'model.bin');
    if (req.method === 'GET') {
      try { await stat(file); } catch { res.writeHead(404); res.end(); return true; }
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' });
      createReadStream(file).pipe(res);
      return true;
    }
    if (req.method === 'PUT') { // may arrive before project.json on a first save
      await mkdir(projectPath(id), { recursive: true });
      await saveBody(req, file, BLOB_LIMIT);
      return sendJson(res, 200, { ok: true });
    }
    if (req.method === 'DELETE') { await rm(file, { force: true }); return sendJson(res, 200, { ok: true }); }
    return sendJson(res, 405, { error: 'method not allowed' });
  }
  const file = projectPath(id, 'project.json');
  if (req.method === 'GET') {
    const p = await readProject(id);
    return p ? sendJson(res, 200, { id, ...p }) : sendJson(res, 404, { error: 'no such project' });
  }
  if (req.method === 'PUT') {
    const body = await readJson(req, 40 * 1024 * 1024);
    const name = projectName(body?.name);
    if (!name || !Array.isArray(body.ops) || !body.ops.length) return sendJson(res, 400, { error: 'a project needs a name and at least one operation' });
    const old = await readProject(id);
    const now = new Date().toISOString();
    const project = {
      format: 'cnc-studio-project', version: 1, name, createdAt: old?.createdAt || now, savedAt: now,
      ops: body.ops.map((o) => ({ fileName: String(o?.fileName || 'untitled.nc'), machine: o?.machine === 'lathe' ? 'lathe' : 'mill', text: String(o?.text || ''), ...(o?.brief && typeof o.brief === 'object' ? { brief: o.brief } : {}) })),
      subprograms: Array.isArray(body.subprograms) ? body.subprograms.map((s) => ({ name: String(s?.name || ''), text: String(s?.text || '') })) : [],
      model: body.model && typeof body.model === 'object' ? body.model : null,
    };
    await mkdir(projectPath(id), { recursive: true });
    await writeAtomic(file, JSON.stringify(project));
    if (!project.model) await rm(projectPath(id, 'model.bin'), { force: true });
    return sendJson(res, 200, { id, savedAt: now, createdAt: project.createdAt });
  }
  if (req.method === 'PATCH') { // rename
    const p = await readProject(id);
    if (!p) return sendJson(res, 404, { error: 'no such project' });
    const name = projectName((await readJson(req, 1024 * 1024))?.name);
    if (!name) return sendJson(res, 400, { error: 'a project needs a name' });
    p.name = name;
    await writeAtomic(file, JSON.stringify(p));
    return sendJson(res, 200, { id, name });
  }
  if (req.method === 'DELETE') {
    await rm(projectPath(id), { recursive: true, force: true });
    return sendJson(res, 200, { ok: true });
  }
  return sendJson(res, 405, { error: 'method not allowed' });
}

// --------------------------------------------------------------------------
// Installed CncSimulator5 tool registers, in the simulator's own search order
// (%appdata%\CamModul6\Tools, %appdata%\CncSimulator5UserFiles\Tools, [ExeDir]\CncSimulator5UserFiles\Tools)
// --------------------------------------------------------------------------
function registerCandidates() {
  const appdata = process.env.APPDATA || join(process.env.USERPROFILE || '', 'AppData', 'Roaming');
  const pf86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
  const exeDir = join(pf86, 'MicroTech StellaData', 'CncSimulator5', 'CncSimulator5UserFiles', 'Tools');
  const dirs = [
    ...(process.env.CNCSIM_TOOLS_DIR ? [{ dir: process.env.CNCSIM_TOOLS_DIR, where: 'tool registers on this server (CNCSIM_TOOLS_DIR)' }] : []),
    { dir: join(appdata, 'CamModul6', 'Tools'), where: 'CamModul6 (AppData)' },
    { dir: join(appdata, 'CncSimulator5UserFiles', 'Tools'), where: 'CncSimulator5 user files (AppData) — what the simulator uses' },
    { dir: exeDir, where: 'CncSimulator5 install folder (factory copy)' },
  ];
  const out = [];
  for (const { dir, where } of dirs) {
    out.push({ kind: 'lathe', path: join(dir, 'TurnTools.ini'), where });
    out.push({ kind: 'lathe', path: join(dir, 'TurnTools_25.ini'), where: `${where}, alternative register` });
    out.push({ kind: 'mill', path: join(dir, 'MillTools.millreg'), where });
  }
  return out;
}

async function findRegisters() {
  const found = [];
  for (const c of registerCandidates()) {
    try {
      const st = await stat(c.path);
      if (!st.isFile() || st.size > 2_000_000) continue;
      const bytes = await readFile(c.path);
      found.push({ ...c, mtime: st.mtime.toISOString(), size: st.size, b64: bytes.toString('base64') });
    } catch { /* not there */ }
  }
  return found;
}

// a 280 MB file over a slow line takes longer than Node's five minutes
const server = http.createServer({ requestTimeout: 30 * 60_000 }, async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  if (!authorized(req)) {
    res.writeHead(401, { 'WWW-Authenticate': 'Basic realm="CNC Studio", charset="UTF-8"', 'Content-Type': 'text/plain' });
    res.end('Password required');
    return;
  }
  try {
    if (url.pathname === '/api/cncsim/registers' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' });
      res.end(JSON.stringify({ registers: await findRegisters() }));
      return;
    }
    if (url.pathname === '/api/status' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' });
      res.end(JSON.stringify({
        ok: true,
        mock: MOCK,
        serverKey: Boolean(process.env.ANTHROPIC_API_KEY || process.env.ANTHROPIC_AUTH_TOKEN),
        models: MODELS.map(({ id, label, price }) => ({ id, label, price })),
        efforts: EFFORTS,
        ...(await agentStatus()),
      }));
      return;
    }
    if (url.pathname === '/api/chat' && req.method === 'POST') {
      await handleChat(req, res);
      return;
    }
    if (url.pathname === '/api/agent' && req.method === 'POST') {
      await handleAgent(req, res);
      return;
    }
    if (url.pathname.startsWith('/api/memory') && await handleMemory(req, res, url) !== false) return;
    if (url.pathname === '/api/cad' && req.method === 'POST') { await handleCad(req, res, url); return; }
    if (url.pathname.startsWith('/api/store') || url.pathname.startsWith('/api/blob') || url.pathname === '/api/backup') {
      if (!DATA_DIR) { sendJson(res, url.pathname === '/api/store' && req.method === 'GET' ? 200 : 404, { enabled: false }); return; }
      if (await handleStore(req, res, url) !== false) return;
    }
    if (url.pathname.startsWith('/api/projects')) {
      if (!DATA_DIR) { sendJson(res, 404, { enabled: false }); return; }
      if (await handleProjects(req, res, url) !== false) return;
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      res.writeHead(405); res.end(); return;
    }
    await serveStatic(req, res, url.pathname);
  } catch (e) {
    console.error(e);
    if (!res.headersSent) res.writeHead(500);
    res.end();
  }
});

// agent/setup.mjs imports this file for toolsFor/systemPromptFor/MODELS with CNC_SETUP=1: no server then
if (process.env.CNC_SETUP !== '1') {
  if (DATA_DIR) await initStore();
  await rm(cadDir, { recursive: true, force: true }).catch(() => {}); // what a stop in the middle left
  server.listen(PORT, HOST, () => {
    console.log(`CNC Studio running at http://${HOST === '0.0.0.0' ? 'localhost' : HOST}:${PORT}${MOCK ? '  (mock Claude)' : ''}${APP_PASSWORD ? `  (password protected, user "${APP_USER}")` : ''}`);
    if (!APP_PASSWORD && !['127.0.0.1', 'localhost', '::1'].includes(HOST)) {
      console.log(`WARNING: listening on ${HOST} without APP_PASSWORD — anyone who can reach this port can use the app${process.env.ANTHROPIC_API_KEY ? ' and your API key' : ''}.`);
    }
    if (!MOCK && !process.env.ANTHROPIC_API_KEY && !process.env.ANTHROPIC_AUTH_TOKEN) {
      console.log('No ANTHROPIC_API_KEY in the environment — enter a key in the app (Settings), or restart with the variable set.');
    }
    if (DATA_DIR) console.log(`Work is kept on the server in ${DATA_DIR}`);
  });
}
