// Claude agent loop (browser side) + chat rendering.
// The server streams NDJSON events; tools run here against the simulator.

// tool rounds per request before Claude pauses (a multi-operation job easily needs 15+); "continue" carries on
const MAX_TOOL_TURNS = 25;
const ALIVE_MS = 45_000; // the server sends something every 10 s (server.js heartbeat): silence this long is a lost connection

// Decode the (possibly incomplete) JSON string value of `key` from a partial JSON object.
export function partialJsonString(json, key) {
  const m = new RegExp(`"${key}"\\s*:\\s*"`).exec(json);
  if (!m) return null;
  let i = m.index + m[0].length;
  let out = '';
  while (i < json.length) {
    const ch = json[i];
    if (ch === '"') return { value: out, complete: true };
    if (ch === '\\') {
      const n = json[i + 1];
      if (n === undefined) break;
      const map = { n: '\n', t: '\t', r: '\r', b: '\b', f: '\f', '"': '"', '\\': '\\', '/': '/' };
      if (n === 'u') {
        const hex = json.slice(i + 2, i + 6);
        if (hex.length < 4) break;
        out += String.fromCharCode(parseInt(hex, 16));
        i += 6;
        continue;
      }
      out += map[n] ?? n;
      i += 2;
      continue;
    }
    out += ch;
    i++;
  }
  return { value: out, complete: false };
}

// After a mid-output refusal fallback, model-internal blocks before the last fallback marker must not be echoed back.
function sanitizeAssistant(content) {
  const lastFb = content.map((b) => b.type).lastIndexOf('fallback');
  if (lastFb < 0) return content;
  return content.filter((b, i) => i > lastFb || !['thinking', 'redacted_thinking', 'tool_use', 'server_tool_use'].includes(b.type));
}

export class ClaudeAgent {
  constructor({ getSettings, buildContext, tools, view }) {
    this.getSettings = getSettings;
    this.buildContext = buildContext;
    this.tools = tools; // { write_program(input, ui) -> {content, summary}, view_simulation(input) -> {content} }
    this.view = view;
    this.history = [];
    this.busy = false;
    this.abort = null;
    this.usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
    this.sessionId = null; // Console agent: the Managed Agents session of this chat (the server's first line names it)
  }

  reset() {
    if (this.busy) this.stop();
    this.history = [];
    this.sessionId = null;
    this.view.clear();
  }

  stop() {
    this.stopped = true;
    this.abort?.abort();
  }

  // images: [{ mediaType, data }], documents: [{ name, data }] (PDF drawings, base64), cads: [{ name, text }] (DXF, Fusion)
  async send(text, { images = [], documents = [], cads = [] } = {}) {
    if (this.busy) return;
    this.busy = true;
    this.stopped = false;
    this.view.setBusy(true);
    this.view.working?.('Sending', '');
    const context = this.buildContext();
    const content = [];
    for (const d of documents) content.push({ type: 'document', source: { type: 'base64', media_type: 'application/pdf', data: d.data }, title: d.name });
    for (const img of images) content.push({ type: 'image', source: { type: 'base64', media_type: img.mediaType, data: img.data } });
    for (const c of cads) content.push({ type: 'text', text: `<cad_file name="${c.name.replace(/["<>]/g, '_')}">\n${c.text}\n</cad_file>` });
    content.push({ type: 'text', text: `${context}\n\n<user_request>\n${text}\n</user_request>` });
    // after a stop or an error the history can end with our own turn (tool results): add to it
    const last = this.history[this.history.length - 1];
    const merged = last?.role === 'user';
    const keep = merged ? last.content.length : 0;
    if (merged) last.content.push(...content); else this.history.push({ role: 'user', content });
    const turnStart = this.history.length - 1;
    // the request never got an answer: take it back out so a retry starts clean
    const dropRequest = () => {
      if (this.history.length - 1 !== turnStart) return;
      if (merged) this.history[turnStart].content.length = keep; else this.history.pop();
    };
    this.view.addUser(text, images, [...documents, ...cads.map((c) => ({ name: c.name, kind: c.name.split('.').pop().toUpperCase() }))]);
    try {
      for (let turn = 1; ; turn++) {
        const final = await this.streamTurn();
        if (!final) { dropRequest(); break; }
        this.history.push({ role: 'assistant', content: sanitizeAssistant(final.content) });
        this.addUsage(final.usage);
        const uses = final.content.filter((b) => b.type === 'tool_use');
        if (final.stop_reason === 'refusal') {
          this.view.notice('Claude declined this request' + (final.stop_details?.explanation ? `: ${final.stop_details.explanation}` : '.'), 'error');
          this.answerUnrun(uses, 'Not run: the reply was declined.');
          break;
        }
        if (final.stop_reason === 'max_tokens') {
          this.view.notice('The response hit the output limit before finishing.', 'warning');
          // truncated tool input: never run it, but answer it so the conversation can continue
          if (uses.length) { this.answerUnrun(uses, 'Not run: the output limit cut this call off before its input was complete.'); break; }
        }
        if (final.stop_reason !== 'tool_use' || !uses.length) break;
        const results = [];
        this.view.working?.('Running it in the simulator', '');
        for (const u of uses) results.push(await this.runTool(u));
        this.history.push({ role: 'user', content: results });
        if (this.stopped) break;
        if (turn >= MAX_TOOL_TURNS) {
          this.view.notice(`Paused after ${MAX_TOOL_TURNS} tool rounds — everything so far is applied. Send “continue” to let Claude carry on.`, 'warning');
          break;
        }
      }
    } catch (e) {
      dropRequest();
      if (e.name !== 'AbortError') this.view.notice(e.message || String(e), 'error');
    } finally {
      this.busy = false;
      this.abort = null;
      // a program that was streamed but never run must not stay in the editor, nor a card keep spinning
      this.tools.abandonWrite?.();
      this.view.finishPendingCards?.('Not run — the reply stopped before this step.');
      this.view.setBusy(false);
      this.view.setUsage(this.usage);
    }
  }

  // tool calls that will not run still need an answer, or the next request is rejected
  answerUnrun(uses, why) {
    if (!uses.length) return;
    this.history.push({ role: 'user', content: uses.map((u) => ({ type: 'tool_result', tool_use_id: u.id, content: why, is_error: true })) });
  }

  addUsage(u) {
    if (!u) return;
    this.usage.input += u.input_tokens || 0;
    this.usage.output += u.output_tokens || 0;
    this.usage.cacheRead += u.cache_read_input_tokens || 0;
    this.usage.cacheWrite += u.cache_creation_input_tokens || 0;
  }

  async runTool(use) {
    const card = this.view.toolCard(use.id);
    let input = use.input;
    if (typeof input === 'string') { try { input = JSON.parse(input); } catch { input = null; } }
    const fn = this.tools[use.name];
    if (!fn) return { type: 'tool_result', tool_use_id: use.id, content: `Unknown tool ${use.name}`, is_error: true };
    const QUERIES = ['summary', 'view', 'section', 'probe', 'compare', 'target', 'engagement']; // same list as server.js TOOLS
    const bad = !input || typeof input !== 'object'
      ? 'Invalid input: expected a JSON object'
      : use.name === 'write_program' && typeof input.gcode !== 'string' ? 'Invalid input: expected {"gcode": "<complete program>"}'
      : use.name === 'read_program' && typeof input.operation !== 'string' ? 'Invalid input: expected {"operation": "OP10"}'
      : use.name === 'edit_program' && !(Array.isArray(input.edits) && input.edits.length && input.edits.every((e) => e && typeof e === 'object' && typeof e.old === 'string' && typeof e.new === 'string')) ? 'Invalid input: expected {"edits": [{"old": "<exact text>", "new": "<replacement>"}, …]}'
      : use.name === 'inspect_part' && !QUERIES.includes(input.query) ? `Invalid input: query must be one of ${QUERIES.join(', ')}`
      : use.name === 'inspect_part' && input.query === 'section' && (!['x', 'y', 'z'].includes(String(input.axis).toLowerCase()) || !Number.isFinite(Number(input.at))) ? 'Invalid input: a section needs axis (x, y or z) and at (mm)'
      : use.name === 'inspect_part' && input.query === 'probe' && (!Array.isArray(input.points) || !input.points.every((p) => Array.isArray(p) && p.length === 3 && p.every((v) => Number.isFinite(Number(v))))) ? 'Invalid input: probe needs points as [[x, y, z], …]'
      : use.name === 'read_book' && !(Array.isArray(input.paths) && input.paths.length && input.paths.every((p) => typeof p === 'string')) ? 'Invalid input: expected {"paths": ["mill/face-milling.md", …]}'
      : use.name === 'propose_lesson' && (typeof input.title !== 'string' || typeof input.lesson !== 'string') ? 'Invalid input: expected {"title": "<short title>", "lesson": "<the lesson>", …}'
      : null;
    if (bad) {
      card?.done({ error: bad });
      return { type: 'tool_result', tool_use_id: use.id, content: bad, is_error: true };
    }
    try {
      const r = await fn(input, card);
      return { type: 'tool_result', tool_use_id: use.id, content: r.content, ...(r.isError ? { is_error: true } : {}) };
    } catch (e) {
      card?.done({ error: e.message });
      return { type: 'tool_result', tool_use_id: use.id, content: `Tool failed: ${e.message}`, is_error: true };
    }
  }

  async streamTurn() {
    const s = this.getSettings();
    const consoleAgent = !!s.features?.consoleAgent;
    this.abort = new AbortController();
    // what the chat's last line says while nothing else moves
    const slow = ['xhigh', 'max'].includes(s.effort) ? `Effort ${s.effort}: several minutes for one step are normal on a big job.` : 'A big step can take some minutes.';
    const quiet = () => this.view.working?.(consoleAgent ? 'Claude is thinking or writing' : 'Claude is working', consoleAgent ? `The Console agent shows nothing until the step is done. ${slow}` : slow);
    quiet();
    const headers = { 'Content-Type': 'application/json' };
    // the Console agent lives in the workspace of the server's key: a key typed into Settings never goes there
    if (s.apiKey && !consoleAgent) headers['x-anthropic-key'] = s.apiKey;
    // Console agent: the session keeps the conversation, so only the last user turn goes (the server drops tool
    // results the session already has, e.g. those of a turn merged after a Stop)
    const resp = await fetch(consoleAgent ? '/api/agent' : '/api/chat', {
      method: 'POST',
      headers,
      body: JSON.stringify(consoleAgent
        ? { sessionId: this.sessionId, model: s.model, effort: s.effort, shopBook: s.features?.shopBook !== false, content: this.history[this.history.length - 1].content }
        : { model: s.model, effort: s.effort, features: s.features || {}, messages: this.history }),
      signal: this.abort.signal,
    });
    if (!resp.ok || !resp.body) {
      let msg = `Server error ${resp.status}`;
      try { msg = (await resp.json()).error || msg; } catch { /* not json */ }
      throw new Error(msg);
    }
    const msgView = this.view.startAssistant();
    const blocks = new Map();
    const body = resp.body.getReader();
    // counted in ticks, not by the clock: a computer that slept is not a lost connection
    let ticks = 0, lost = null;
    const gone = new Promise((_, reject) => { lost = reject; });
    gone.catch(() => {});
    const pulse = setInterval(() => { if (++ticks * 5000 >= ALIVE_MS) lost(Object.assign(new Error('The connection to the server was lost. What Claude had finished is kept: send “continue”, or your message again if it had not started.'), { lost: true })); }, 5000);
    const reader = { read: () => Promise.race([body.read().then((r) => { ticks = 0; return r; }), gone]) };
    const dec = new TextDecoder();
    let buf = '';
    let final = null;
    try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        let ev;
        try { ev = JSON.parse(line); } catch { continue; }
        switch (ev.t) {
          case 'session': this.sessionId = ev.id; break;
          case 'start': msgView.setModel(ev.model); break;
          case 'block_start': {
            const b = { type: ev.type, name: ev.name, id: ev.id, text: '', json: '' };
            blocks.set(ev.i, b);
            if (ev.type === 'thinking') { b.ui = msgView.thinking(); this.view.working?.('Claude is thinking', slow); }
            else if (ev.type === 'text') { b.ui = msgView.text(); this.view.working?.('Claude is writing', ''); }
            else if (ev.type === 'agent_tool') b.ui = msgView.bookLine(ev.name, ev.v); // display only, never in the turn
            else if (ev.type === 'tool_use') {
              b.ui = msgView.tool(ev.name, ev.id);
              if (ev.name === 'write_program') this.tools.beginWrite?.();
              this.view.working?.(/^(write|edit)_program$/.test(ev.name) ? 'Claude is writing the program' : 'Claude is working', slow);
            } else if (ev.type === 'fallback') msgView.fallback(ev.from, ev.to);
            break;
          }
          case 'delta': {
            const b = blocks.get(ev.i);
            if (!b) break;
            if (ev.kind === 'input') {
              b.json += ev.v;
              if (b.name === 'write_program') {
                const g = partialJsonString(b.json, 'gcode');
                if (g && !b.prepared) {
                  // the program is starting: switch to (or create) the operation it is for first
                  b.prepared = true;
                  const op = partialJsonString(b.json, 'operation'), mc = partialJsonString(b.json, 'machine');
                  this.tools.prepareWrite?.({ operation: op?.complete ? op.value : undefined, machine: mc?.complete ? mc.value : undefined });
                }
                if (g) { this.tools.streamWrite?.(g.value); b.ui?.progress(g.value); }
                const t = partialJsonString(b.json, 'title');
                if (t) b.ui?.title(t.value);
              }
            } else if (b.type === 'agent_tool') {
              b.ui?.failed(); // the only delta a book line gets: its read or search failed
            } else {
              b.text += ev.v;
              b.ui?.append(ev.v);
            }
            break;
          }
          case 'block_stop': {
            const b = blocks.get(ev.i);
            b?.ui?.finish?.();
            quiet();
            if (b?.type === 'tool_use' && b.name === 'write_program') this.tools.endWrite?.();
            break;
          }
          case 'final': final = ev.message; break;
          case 'error':
            msgView.finish();
            msgView.discardIfEmpty();
            if (ev.kind === 'aborted') return null;
            // the Console session ended or reached its cap: the next message starts a new one
            if (ev.kind === 'budget' || ev.kind === 'terminated') this.sessionId = null;
            this.view.notice(ev.message, 'error', ev.kind);
            if (ev.kind === 'auth') this.view.needKey?.();
            return null;
        }
      }
    }
    } catch (e) {
      if (e.lost) { msgView.finish(); msgView.discardIfEmpty(); this.abort.abort(); }
      throw e;
    } finally { clearInterval(pulse); }
    msgView.finish(final?.usage);
    if (!final) { if (!this.stopped) this.view.notice('The stream ended unexpectedly.', 'error'); return null; }
    return final;
  }
}

// ---------------------------------------------------------------------------
// Chat rendering
// ---------------------------------------------------------------------------

function esc(s) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function renderMarkdown(src) {
  const lines = src.replace(/\r/g, '').split('\n');
  let html = '';
  let inCode = false, code = [];
  let list = null;
  let para = [];
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\s][^*]*)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(' '))}</p>`; para = []; } };
  const flushList = () => { if (list) { html += `<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join('')}</${list.tag}>`; list = null; } };
  for (const line of lines) {
    if (/^```/.test(line)) {
      if (inCode) { html += `<pre><code>${esc(code.join('\n'))}</code></pre>`; code = []; inCode = false; }
      else { flushPara(); flushList(); inCode = true; }
      continue;
    }
    if (inCode) { code.push(line); continue; }
    if (/^\s*\|.*\|\s*$/.test(line)) {
      flushPara(); flushList();
      const cells = line.trim().slice(1, -1).split('|').map((c) => c.trim());
      if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
      html += `<div class="md-row">${cells.map((c) => `<span>${inline(c)}</span>`).join('')}</div>`;
      continue;
    }
    let m;
    if ((m = /^\s*[-*•]\s+(.*)$/.exec(line))) { flushPara(); if (!list || list.tag !== 'ul') { flushList(); list = { tag: 'ul', items: [] }; } list.items.push(m[1]); continue; }
    if ((m = /^\s*\d+[.)]\s+(.*)$/.exec(line))) { flushPara(); if (!list || list.tag !== 'ol') { flushList(); list = { tag: 'ol', items: [] }; } list.items.push(m[1]); continue; }
    if ((m = /^#{1,4}\s+(.*)$/.exec(line))) { flushPara(); flushList(); html += `<p class="md-h">${inline(m[1])}</p>`; continue; }
    if (!line.trim()) { flushPara(); flushList(); continue; }
    flushList();
    para.push(line.trim());
  }
  if (inCode) html += `<pre><code>${esc(code.join('\n'))}</code></pre>`;
  flushPara(); flushList();
  return html;
}

export class ChatView {
  constructor(root, { onRestoreVersion, onIssueClick, onImageClick }) {
    this.root = root;
    this.onRestoreVersion = onRestoreVersion;
    this.onIssueClick = onIssueClick;
    this.onImageClick = onImageClick;
    this.cards = new Map();
    this.clear();
  }

  clear() {
    this.root.innerHTML = '';
    this.cards.clear();
    this.empty = document.createElement('div');
    this.empty.className = 'chat-empty';
    this.empty.innerHTML = `<div class="chat-empty-title">Describe the toolpath you want</div>
      <div class="chat-empty-sub">Claude writes the G-code into the editor, runs the simulation, reads the report, looks at the result and fixes its own mistakes.</div>`;
    this.root.appendChild(this.empty);
  }

  scroll() {
    const el = this.root;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 160 || this.stick) el.scrollTop = el.scrollHeight;
  }

  // the last line of the chat while Claude has the turn: what it is doing and for how long. The clock starts over when
  // that changes; the hint comes after half a minute
  working(what, hint) {
    if (!this.work) {
      this.work = document.createElement('div');
      this.work.className = 'working';
      this.work.setAttribute('role', 'status');
      this.work.innerHTML = '<span class="spin"></span><span class="what"></span><span class="for" aria-hidden="true"></span><span class="hint"></span>';
      this.workTimer = setInterval(() => this.tickWork(), 1000);
    }
    if (this.workWhat !== what) { this.workWhat = what; this.workSince = Date.now(); }
    this.workHint = hint;
    this.tickWork();
    if (this.root.lastElementChild !== this.work) this.root.appendChild(this.work);
    this.scroll();
  }
  tickWork() {
    const s = Math.floor((Date.now() - this.workSince) / 1000);
    this.work.querySelector('.what').textContent = this.workWhat;
    this.work.querySelector('.for').textContent = s >= 3 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` : '';
    this.work.querySelector('.hint').textContent = s >= 30 ? this.workHint : '';
    if (this.root.lastElementChild !== this.work) this.root.appendChild(this.work); // messages are added above it
  }
  stopWorking() {
    clearInterval(this.workTimer);
    this.work?.remove();
    this.work = this.workWhat = null;
  }

  setBusy(b) {
    if (!b) this.stopWorking();
    this.root.classList.toggle('busy', b);
    this.onBusy?.(b);
    this.stick = b;
  }

  setUsage(u) { this.onUsage?.(u); }

  addUser(text, images, documents = []) {
    this.empty?.remove();
    const el = document.createElement('div');
    el.className = 'msg user';
    el.innerHTML = `<div class="bubble">${esc(text).replace(/\n/g, '<br>')}</div>`;
    for (const d of documents) {
      const c = document.createElement('span');
      c.className = 'msg-doc';
      c.textContent = `${d.kind || 'PDF'} · ${d.name}`;
      el.appendChild(c);
    }
    for (const img of images || []) {
      const i = document.createElement('img');
      i.src = `data:${img.mediaType};base64,${img.data}`;
      i.className = 'msg-thumb';
      el.appendChild(i);
    }
    this.root.appendChild(el);
    this.root.scrollTop = this.root.scrollHeight;
  }

  notice(text, level = 'info', kind) {
    const el = document.createElement('div');
    el.className = `msg notice ${level}`;
    el.innerHTML = esc(text);
    if (kind === 'auth') {
      const b = document.createElement('button');
      b.className = 'btn small';
      b.textContent = 'Open settings';
      b.onclick = () => this.onOpenSettings?.();
      el.appendChild(b);
    }
    this.root.appendChild(el);
    this.scroll();
  }

  startAssistant() {
    this.empty?.remove();
    const el = document.createElement('div');
    el.className = 'msg assistant streaming';
    const head = document.createElement('div');
    head.className = 'msg-head';
    head.innerHTML = '<span class="dot"></span><span class="who">Claude</span><span class="model"></span>';
    el.appendChild(head);
    const body = document.createElement('div');
    body.className = 'msg-body';
    el.appendChild(body);
    this.root.appendChild(el);
    this.scroll();
    const self = this;
    return {
      setModel(m) { head.querySelector('.model').textContent = m.replace(/^claude-/, ''); },
      thinking() {
        const d = document.createElement('details');
        d.className = 'thinking';
        d.innerHTML = '<summary><span class="spin"></span>Thinking</summary><div class="thinking-text"></div>';
        body.appendChild(d);
        const t = d.querySelector('.thinking-text');
        let raw = '';
        return {
          append(s) { raw += s; t.textContent = raw; self.scroll(); },
          finish() { d.querySelector('summary').innerHTML = raw.trim() ? 'Thought process' : 'Thought'; if (!raw.trim()) d.classList.add('empty'); },
        };
      },
      text() {
        const d = document.createElement('div');
        d.className = 'md';
        body.appendChild(d);
        let raw = '';
        let pending = false;
        return {
          append(s) {
            raw += s;
            if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; d.innerHTML = renderMarkdown(raw); self.scroll(); }); }
          },
          finish() { d.innerHTML = renderMarkdown(raw); if (!raw.trim()) d.remove(); self.scroll(); },
        };
      },
      tool(name, id) {
        const c = self.makeToolCard(name, id);
        body.appendChild(c.el);
        self.scroll();
        return c;
      },
      // Console agent: a read (or a glob/grep search) of the shop book on its mount, shown book-relative
      bookLine(name, target) {
        const d = document.createElement('div');
        d.className = 'book-line';
        const t = String(target ?? '').replace(/^\/mnt\/memory\/[^/]+\/?/, '') || 'the book';
        d.textContent = name === 'read' ? `Book · read ${t}` : `Book · searched ${t}`;
        body.appendChild(d);
        self.scroll();
        return {
          failed() { d.classList.add('failed'); d.title = 'This failed'; },
          finish() { /* nothing streams into a book line */ },
        };
      },
      fallback(from, to) {
        const d = document.createElement('div');
        d.className = 'fallback-note';
        d.textContent = `Switched model${from ? ` from ${from}` : ''}${to ? ` to ${to}` : ''} (safety fallback).`;
        body.appendChild(d);
      },
      discardIfEmpty() { if (!body.children.length) el.remove(); },
      finish(usage) {
        el.classList.remove('streaming');
        if (usage) {
          const u = document.createElement('div');
          u.className = 'msg-usage';
          const cache = usage.cache_read_input_tokens ? ` · ${(usage.cache_read_input_tokens / 1000).toFixed(1)}k cached` : '';
          u.textContent = `${((usage.input_tokens || 0) / 1000).toFixed(1)}k in${cache} · ${((usage.output_tokens || 0) / 1000).toFixed(1)}k out`;
          head.appendChild(u);
        }
      },
    };
  }

  makeToolCard(name, id) {
    const el = document.createElement('div');
    el.className = `tool-card ${name}`;
    const label = name === 'write_program' ? 'Writing program' : name === 'edit_program' ? 'Editing program' : name === 'read_program' ? 'Reading program' : name === 'view_simulation' ? 'Looking at the simulation' : name === 'inspect_part' ? 'Measuring the part' : name === 'read_cad_file' ? 'Looking in the CAD file'
      : name === 'read_book' ? 'Reading the book' : name === 'propose_lesson' ? 'Proposing a lesson' : name;
    el.innerHTML = `<div class="tool-top"><span class="spin"></span><span class="tool-label">${label}</span><span class="tool-title"></span><span class="tool-meta"></span></div><div class="tool-detail"></div>`;
    const meta = el.querySelector('.tool-meta');
    const detail = el.querySelector('.tool-detail');
    const card = {
      el,
      title(t) { el.querySelector('.tool-title').textContent = t ? `— ${t}` : ''; },
      progress(gcode) { meta.textContent = `${gcode.split('\n').length} lines`; },
      finish() { /* input complete; result comes from done() */ },
      done: (r) => {
        el.classList.add('done');
        el.querySelector('.spin')?.remove();
        if (r.error) { el.classList.add('error'); detail.textContent = r.error; return; }
        if (name === 'write_program' || name === 'edit_program') {
          const edit = name === 'edit_program';
          el.querySelector('.tool-label').textContent = edit ? 'Edited program' : 'Wrote program';
          const s = r.summary;
          const badge = (n, cls, word) => (n ? `<span class="badge ${cls}">${n} ${word}${n > 1 ? 's' : ''}</span>` : '');
          const d = s.diff;
          detail.innerHTML = `<div class="tool-result">
            ${d ? `<span class="badge diffn"><span class="add">+${d.added}</span> <span class="del">−${d.removed}</span></span>` : ''}
            ${s.errors || s.warnings ? '' : '<span class="badge ok">✓ clean</span>'}
            ${badge(s.errors, 'error', 'error')}${badge(s.warnings, 'warning', 'warning')}
            <span class="muted">${s.lines} lines · ${s.time}</span>
            <button class="link restore">restore</button>
            <button class="link details">report</button>${d ? '<button class="link showdiff">diff</button>' : ''}</div>
            <pre class="report" hidden></pre>${d ? '<pre class="report diff" hidden></pre>' : ''}`;
          detail.querySelector('.report').textContent = s.report;
          detail.querySelector('.details').onclick = () => { const p = detail.querySelector('.report:not(.diff)'); p.hidden = !p.hidden; };
          detail.querySelector('.restore').onclick = () => this.onRestoreVersion?.(s.versionId);
          if (d) {
            const pre = detail.querySelector('.diff');
            pre.innerHTML = d.text.split('\n').map((l) => `<span class="${l[0] === '+' ? 'add' : l[0] === '-' ? 'del' : l[0] === '@' ? 'hunk' : ''}">${esc(l)}</span>`).join('\n');
            detail.querySelector('.showdiff').onclick = () => { pre.hidden = !pre.hidden; };
          }
        } else if (name === 'read_program' || name === 'read_book') {
          el.querySelector('.tool-label').textContent = name === 'read_book' ? 'Read the book' : 'Read program';
          el.querySelector('.tool-title').textContent = r.title ? `— ${r.title}` : '';
        } else if (name === 'propose_lesson') {
          el.querySelector('.tool-label').textContent = 'Proposed a lesson';
          el.querySelector('.tool-title').textContent = r.title ? `— ${r.title}` : '';
          detail.textContent = 'Saved to the inbox for Filip';
        } else if (name === 'inspect_part' || name === 'read_cad_file') {
          el.querySelector('.tool-label').textContent = name === 'read_cad_file' ? 'Looked in the CAD file' : 'Measured the part';
          el.querySelector('.tool-title').textContent = r.title ? `— ${r.title}` : '';
          detail.innerHTML = '<div class="tool-result"><button class="link details">show</button></div><pre class="report" hidden></pre>';
          detail.querySelector('.report').textContent = r.text || '';
          detail.querySelector('.details').onclick = () => { const p = detail.querySelector('.report'); p.hidden = !p.hidden; };
        } else if (name === 'view_simulation') {
          el.querySelector('.tool-label').textContent = 'Checked the simulation';
          detail.innerHTML = '';
          for (const img of r.images || []) {
            const i = document.createElement('img');
            i.src = img.dataUrl;
            i.title = img.view;
            i.onclick = () => this.onImageClick?.(img.dataUrl);
            detail.appendChild(i);
          }
        }
        this.scroll();
      },
    };
    this.cards.set(id, card);
    return card;
  }

  toolCard(id) { return this.cards.get(id); }

  finishPendingCards(why) {
    for (const card of this.cards.values()) if (!card.el.classList.contains('done')) card.done({ error: why });
  }
}
