// Talking with Claude: the loop of replies and tools, and how the talk is shown. The server passes the stream on line by
// line (server.js); the tools run here, on the program in the editor and the simulator.
import { el, esc, btn, lamp } from './ui.js';

const MAX_ROUNDS = 25, SILENT = 45_000;   // the server sends something every 10 s: this long without a word is a lost line

/** reads the text of one key out of a JSON object that is still coming in, only what is new each time */
export class PartOf {
  constructor(key) { this.re = new RegExp(`"${key}"\\s*:\\s*"`); this.raw = ''; this.at = -1; this.done = false; }
  feed(s) {
    if (this.done) return ''; this.raw += s;
    if (this.at < 0) { const m = this.re.exec(this.raw); if (!m) return ''; this.at = m.index + m[0].length; }
    let out = '', i = this.at; const r = this.raw, map = { n: '\n', t: '\t', r: '\r', b: '\b', f: '\f' };
    while (i < r.length) {
      const c = r[i]; if (c === '"') { this.done = true; i++; break; }
      if (c === '\\') { const n = r[i + 1]; if (n === undefined) break; if (n === 'u') { if (r.length < i + 6) break; out += String.fromCharCode(parseInt(r.slice(i + 2, i + 6), 16)); i += 6; } else { out += map[n] ?? n; i += 2; } continue; }
      let j = i; while (j < r.length && r[j] !== '"' && r[j] !== '\\') j++; out += r.slice(i, j); i = j;
    }
    this.raw = r.slice(i); this.at = 0; return out;
  }
}

// after a switch of model in the middle of a reply, what the first model thought and called must not go back
function cleanReply(content) { const k = content.map((b) => b.type).lastIndexOf('fallback'); return k < 0 ? content : content.filter((b, i) => i > k || !['thinking', 'redacted_thinking', 'tool_use', 'server_tool_use'].includes(b.type)); }

const wrong = (name, q) => (!q || typeof q !== 'object' ? 'The input is not an object.'
  : name === 'write_program' && typeof q.gcode !== 'string' ? 'write_program needs gcode, the whole program as text.'
  : name === 'edit_program' && !(Array.isArray(q.edits) && q.edits.length && q.edits.every((e) => e && typeof e.old === 'string' && typeof e.new === 'string')) ? 'edit_program needs edits: [{ "old": "…", "new": "…" }].'
  : name === 'read_program' && !(Number.isFinite(q.from) && Number.isFinite(q.to)) ? 'read_program needs from and to, line numbers.'
  : name === 'inspect_print' && !['summary', 'air', 'hits', 'layers', 'moves'].includes(q.what) ? 'inspect_print needs what: summary, air, hits, layers or moves.'
  : name === 'view_print' && !(Array.isArray(q.views) && q.views.length) ? 'view_print needs views, such as ["iso"].'
  : name === 'run_generator' && typeof q.design !== 'string' ? 'run_generator needs a design.' : null);

export class Claude {
  /** o: { settings(), models(), context(first), tools, view, save(state), key() } */
  constructor(o) { Object.assign(this, o); this.history = []; this.used = { in: 0, out: 0, read: 0, write: 0, cost: 0 }; this.busy = false; }
  load(s) { this.history = s.history || []; this.used = { ...this.used, ...(s.used || {}) }; }
  state() { return { history: this.history, used: this.used }; }
  reset() { this.stop(); this.history = []; this.used = { in: 0, out: 0, read: 0, write: 0, cost: 0 }; this.view.clear(); this.save(); }
  stop() { this.stopped = true; this.abort?.abort(); }

  async send(text, files = []) {
    if (this.busy) return; this.busy = true; this.stopped = false; this.view.setBusy(true); this.view.user(text, files); this.view.working('Waiting for the simulator');
    // Claude is told what the print is now, so a simulation that is running ends first
    try { await this.ready?.(); } catch { /* the report then says that there is none */ } if (this.stopped) { this.busy = false; this.view.closeCards('Stopped'); this.view.setBusy(false); this.back?.(text); return; } this.view.working('Sending');
    const content = files.map((f) => (f.type === 'pdf' ? { type: 'document', source: { type: 'base64', media_type: 'application/pdf', data: f.data }, title: f.name } : { type: 'image', source: { type: 'base64', media_type: f.media, data: f.data } }));
    const seen = this.view.mark(), ctx = this.context(!this.history.length); content.push({ type: 'text', text: `${ctx}\n\n${text}` });
    // after a stop the talk can end with our own turn (answers of tools): it is added to that one
    const last = this.history.at(-1), joined = last?.role === 'user', keep = joined ? last.content.length : 0; if (joined) last.content.push(...content); else this.history.push({ role: 'user', content });
    const at = this.history.length - 1; let answered = false;
    const takeBack = () => { if (answered || this.history.length - 1 !== at) return; if (joined) last.content.length = keep; else this.history.pop(); this.forget?.(); this.view.failed(seen); this.back?.(text); };
    try {
      for (let round = 1; ; round++) {
        const f = await this.turn(); if (!f) { takeBack(); break; } answered = true;
        this.history.push({ role: 'assistant', content: cleanReply(f.content) }); this.count(f); const uses = f.content.filter((b) => b.type === 'tool_use');
        if (f.stop_reason === 'refusal') { this.view.notice(`Claude declined this${f.stop_details?.explanation ? `: ${f.stop_details.explanation}` : '.'}`, 'fault'); this.unrun(uses, 'Not run: the reply was declined.'); if (!f.content.length) { this.history.pop(); answered = false; takeBack(); } break; }
        if (f.stop_reason === 'max_tokens') { this.view.notice('The reply reached its longest length before it was done.', 'warn'); if (uses.length) { this.unrun(uses, 'Not run: the reply was cut off at its longest length before this was complete. Write it shorter, with loops.'); break; } }
        if (f.stop_reason !== 'tool_use' || !uses.length) break;
        const out = []; for (const u of uses) out.push(this.stopped ? { type: 'tool_result', tool_use_id: u.id, content: 'Not run: the user pressed Stop.', is_error: true } : await this.run(u)); this.history.push({ role: 'user', content: out }); this.save(); if (this.stopped) break;
        if (round >= MAX_ROUNDS) { this.view.notice(`Paused after ${MAX_ROUNDS} rounds. What is done stays. Send "go on" and Claude carries on.`, 'warn'); break; }
      }
    } catch (e) { takeBack(); if (e.name !== 'AbortError') this.view.notice(e.message || String(e), 'fault'); } finally { this.busy = false; this.abort = null; this.tools.dropWrite(); this.view.closeCards(this.stopped ? 'Stopped' : 'Not run'); this.view.setBusy(false); this.save(); }
  }
  // every call needs an answer, or the next message is refused
  unrun(uses, why) { if (uses.length) this.history.push({ role: 'user', content: uses.map((u) => ({ type: 'tool_result', tool_use_id: u.id, content: why, is_error: true })) }); }
  count(f) {
    const u = f.usage; if (!u) return; const p = this.models().find((m) => m.id === f.model)?.price || this.models().find((m) => m.id === this.settings().model)?.price, a = this.used;
    a.in += u.input_tokens || 0; a.out += u.output_tokens || 0; a.read += u.cache_read_input_tokens || 0; a.write += u.cache_creation_input_tokens || 0;
    if (p) a.cost += ((u.input_tokens || 0) * p.in + (u.output_tokens || 0) * p.out + (u.cache_read_input_tokens || 0) * p.cache + (u.cache_creation_input_tokens || 0) * p.in * 1.25) / 1e6; this.view.cost?.(a);
  }
  async run(u) {
    const card = this.view.card(u.id), no = (t) => { card?.done({ error: t }); return { type: 'tool_result', tool_use_id: u.id, content: t, is_error: true }; }; let q = u.input; if (typeof q === 'string') { try { q = JSON.parse(q); } catch { q = null; } }
    const f = this.tools[u.name]; if (!f) return no(`There is no tool ${u.name}.`); const bad = wrong(u.name, q); if (bad) return no(bad);
    this.view.working(u.name === 'view_print' ? 'Taking pictures' : 'Simulating');
    try { const r = await f(q); card?.done(r.card || {}); return { type: 'tool_result', tool_use_id: u.id, content: r.content, ...(r.error ? { is_error: true } : {}) }; } catch (e) { return no(e.message); }
  }

  async turn() {
    const s = this.settings(); this.abort = new AbortController(); const calm = () => this.view.working('Claude is thinking', ['xhigh', 'max'].includes(s.effort) ? 'With this much effort a step can take several minutes.' : 'A big step can take a few minutes.'); calm();
    const headers = { 'Content-Type': 'application/json' }, key = this.key(); if (key) headers['x-anthropic-key'] = key;
    const r = await fetch('/api/chat', { method: 'POST', headers, body: JSON.stringify({ model: s.model, effort: s.effort, messages: this.history }), signal: this.abort.signal }).catch((e) => { throw e.name === 'AbortError' ? e : new Error('Plint does not answer. Is the network there?'); });
    if (!r.ok || !r.body) { let m = `The server answered ${r.status}.`; try { m = (await r.json()).error || m; } catch { /* no JSON */ } throw new Error(m); }
    const bits = new Map(), rd = r.body.getReader(), dec = new TextDecoder(); let buf = '', final = null, quiet = 0, lose; const lost = new Promise((_, no) => { lose = no; }); lost.catch(() => {});
    // counted in ticks, not by the clock: a computer that slept has not lost its line
    const pulse = setInterval(() => { if ((quiet += 5000) >= SILENT) lose(new Error('The line to Plint was lost. What was done is kept: send "go on", or your message again.')); }, 5000);
    const end = () => { for (const b of bits.values()) b.ui?.end?.(); };
    try {
      for (;;) {
        const { value, done } = await Promise.race([rd.read(), lost]); quiet = 0; if (done) break; buf += dec.decode(value, { stream: true });
        for (let n; (n = buf.indexOf('\n')) >= 0;) {
          const line = buf.slice(0, n); buf = buf.slice(n + 1); let ev; try { ev = JSON.parse(line); } catch { continue; }
          if (ev.t === 'block') {
            const b = { type: ev.type, name: ev.name, id: ev.id }; bits.set(ev.i, b);
            if (b.type === 'thinking') { b.ui = this.view.thinking(); calm(); } else if (b.type === 'text') { b.ui = this.view.text(); this.view.working('Claude is answering'); } else if (b.type === 'fallback') this.view.notice(`Another model took over${ev.to ? `: ${ev.to}` : ''}.`); else if (b.type === 'tool_use') { b.ui = this.view.tool(b.name, b.id); if (b.name === 'write_program') { b.code = new PartOf('gcode'); b.title = new PartOf('title'); b.name_ = ''; b.lines = 1; this.tools.beginWrite(); } this.view.working(/^(write|edit)_program$/.test(b.name) ? 'Claude is writing' : 'Claude is thinking'); }
          } else if (ev.t === 'delta') {
            const b = bits.get(ev.i); if (!b) continue;
            if (b.code) { const add = b.code.feed(ev.v); if (!b.title.done) { b.name_ += b.title.feed(ev.v); if (b.name_) b.ui.title(b.name_); } if (add) { this.tools.streamWrite(add); for (const c of add) if (c === '\n') b.lines++; b.ui.lines(b.lines); } } else if (b.type !== 'tool_use') b.ui?.add(ev.v);
          } else if (ev.t === 'stop') { bits.get(ev.i)?.ui?.end?.(); calm(); } else if (ev.t === 'final') final = ev.message; else if (ev.t === 'error') { end(); if (ev.kind === 'aborted') return null; this.view.notice(ev.message, 'fault', ev.kind === 'auth' ? 'key' : ''); return null; }
        }
      }
    } catch (e) { this.abort?.abort(); throw e; } finally { clearInterval(pulse); end(); }
    if (!final && !this.stopped) this.view.notice('The reply broke off. Send your message again.', 'fault'); return final;
  }
}

// ------------------------------------------------------------------ how it is shown
export function md(src) {
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>').replace(/(^|[\s(])\*([^*\s][^*]*)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  let out = '', para = [], list = null, code = null; const flush = () => { if (para.length) out += `<p>${inline(para.join(' '))}</p>`; para = []; if (list) out += `<${list.t}>${list.i.map((x) => `<li>${inline(x)}</li>`).join('')}</${list.t}>`; list = null; };
  for (const l of src.replace(/\r/g, '').split('\n')) {
    if (/^\s*```/.test(l)) { if (code) { out += `<pre>${esc(code.join('\n'))}</pre>`; code = null; } else { flush(); code = []; } continue; } if (code) { code.push(l); continue; }
    if (/^\s*\|.*\|\s*$/.test(l)) { const c = l.trim().slice(1, -1).split('|').map((x) => x.trim()); if (c.every((x) => /^:?-+:?$/.test(x))) continue; flush(); out += `<div class="trow">${c.map((x) => `<span>${inline(x)}</span>`).join('')}</div>`; continue; }
    let m; if ((m = /^\s*(?:([-*•])|\d+[.)])\s+(.*)$/.exec(l))) { const t = m[1] ? 'ul' : 'ol'; if (list?.t !== t) { flush(); list = { t, i: [] }; } else if (para.length) flush(); list.i.push(m[2]); continue; }
    if ((m = /^#{1,5}\s+(.*)$/.exec(l))) { flush(); out += `<p class="h">${inline(m[1])}</p>`; continue; } if (!l.trim()) { flush(); continue; } if (list) { if (/^\s+/.test(l)) { list.i[list.i.length - 1] += ` ${l.trim()}`; continue; } flush(); } para.push(l.trim());
  }
  if (code) out += `<pre>${esc(code.join('\n'))}</pre>`; flush(); return out;
}

const DOES = { write_program: ['Writing the program', 'Wrote the program'], edit_program: ['Changing the program', 'Changed the program'], read_program: ['Reading the program', 'Read the program'], inspect_print: ['Looking closer', 'Looked closer'], view_print: ['Looking at the print', 'Looked at the print'], run_generator: ['Using the generator', 'Used the generator'] };

/** The talk as a list of items that can be stored and drawn again. */
export class Talk {
  constructor(root, { onRestore, onKey, onPicture, onStart }) { Object.assign(this, { root, onRestore, onKey, onPicture, onStart }); this.items = []; this.cards = new Map(); root.addEventListener('scroll', () => { this.stick = root.scrollHeight - root.scrollTop - root.clientHeight < 90; }, { passive: true }); this.stick = true; this.draw(); }
  clear() { this.items = []; this.draw(); }
  load(items) { this.items = items || []; for (const i of this.items) { if (i.k === 'tool' && !i.state) { i.state = 'error'; i.sub = 'Not run'; } } this.draw(); }
  mark() { return this.items.length - 1; }
  /** the message never got an answer: it says so, and can be sent again */
  failed(i) { const m = this.items[i]; if (m?.k === 'user') { m.failed = true; this.items[i].node?.classList.add('failed'); } }
  draw() { this.cards.clear(); this.root.replaceChildren(); if (!this.items.length) this.empty(); else for (const i of this.items) this.root.append(this.node(i)); this.down(true); }
  empty() {
    this.root.append(el('div', { class: 'hello' }, el('p', { class: 'big', text: 'Say what you want to print.' }), el('p', { text: 'Claude writes the G-code into the editor, runs it in the simulator and fixes what it finds. Give a size, a feeling, a picture or a mad idea.' }), el('div', { class: 'ideas' }, ...['A pen holder that looks knitted, 90 mm tall', 'A small wire frame ball that stands by itself', 'Change this print so that it twists the other way'].map((t) => btn(t, () => this.onStart?.(t), 'idea')))));
  }
  add(item) { this.root.querySelector('.hello')?.remove(); this.items.push(item); const n = this.node(item); this.root.append(n); if (this.work) this.root.append(this.work); this.down(); return n; }
  down(force) { if (force || this.stick) this.root.scrollTop = this.root.scrollHeight; }
  user(text, files) { this.stick = true; this.add({ k: 'user', text, files: files.map((f) => ({ name: f.name, type: f.type, thumb: f.thumb })) }); this.down(true); }
  notice(text, level = 'note', kind = '') { this.add({ k: 'say', text, level, kind }); }
  thinking() { const i = { k: 'think', text: '' }, n = this.add(i), t = n.querySelector('.th'); return { add: (s) => { i.text += s; t.textContent = i.text; n.hidden = !i.text.trim(); this.down(); }, end: () => { n.classList.remove('now'); if (!i.text.trim()) { this.items = this.items.filter((x) => x !== i); n.remove(); } } }; }
  text() { const i = { k: 'claude', text: '' }, n = this.add(i); let asked = false; const paint = () => { asked = false; n.innerHTML = md(i.text); this.down(); }; return { add: (s) => { i.text += s; if (!asked) { asked = true; requestAnimationFrame(paint); } }, end: () => { if (!i.text.trim()) { this.items = this.items.filter((x) => x !== i); n.remove(); } else paint(); } }; }
  tool(name, id) { const i = { k: 'tool', name, id, title: '', sub: '', state: '' }, n = this.add(i); return { title: (t) => { i.title = t; n.querySelector('.tl').textContent = t; }, lines: (c) => { n.querySelector('.sub').textContent = `${c} lines`; this.down(); } }; }
  card(id) { return this.cards.get(id); }
  closeCards(why) { for (const c of this.cards.values()) if (!c.item.state) c.done({ error: why }); }
  setBusy(b) { document.body.classList.toggle('busy', b); if (!b) { clearInterval(this.tick); this.work?.remove(); this.work = null; } this.onBusy?.(b); }
  working(what, hint = '') {
    if (!this.work) { this.work = el('div', { class: 'work', role: 'status', html: `<span class="scan" aria-hidden="true">${'<i></i>'.repeat(6)}</span><span class="w"></span><span class="t" aria-hidden="true"></span><span class="hint"></span>` }); this.tick = setInterval(() => this.clock(), 1000); this.root.append(this.work); }
    if (this.what !== what) { this.what = what; this.since = Date.now(); } this.hint = hint; this.clock(); if (this.root.lastElementChild !== this.work) this.root.append(this.work); this.down();
  }
  clock() { const s = Math.floor((Date.now() - this.since) / 1000), w = this.work; if (!w) return; w.querySelector('.w').textContent = this.what; w.querySelector('.t').textContent = s >= 3 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` : ''; w.querySelector('.hint').textContent = s >= 30 ? this.hint : ''; }

  node(i) {
    if (i.k === 'user') { i.node = null; const n = el('div', { class: `m user${i.failed ? ' failed' : ''}` }, ...i.files.map((f) => (f.thumb ? el('img', { src: f.thumb, alt: f.name }) : el('span', { class: 'doc', text: f.name }))), el('div', { class: 'u', text: i.text })); Object.defineProperty(i, 'node', { value: n, enumerable: false, configurable: true, writable: true }); return n; }
    if (i.k === 'claude') return el('div', { class: 'm md', html: md(i.text) });
    if (i.k === 'think') return el('details', { class: `m think${i.text ? '' : ' now'}`, hidden: !i.text }, el('summary', {}, 'Thoughts'), el('div', { class: 'th', text: i.text }));
    if (i.k === 'say') return el('div', { class: `m say ${i.level}` }, i.level !== 'note' ? lamp(i.level === 'fault' ? 'alarm' : true) : null, el('span', { text: i.text }), i.kind === 'key' ? btn('Settings', () => this.onKey?.(), 't') : null);
    // a tool
    const n = el('div', { class: 'm tool' }), draw = () => {
      const w = DOES[i.name] || [i.name, i.name], open = i.state === '';
      n.className = `m tool ${i.state || 'now'}`; n.replaceChildren(el('div', { class: 'top' }, lamp(open ? 'alarm' : i.state !== 'error'), el('b', { text: w[open ? 0 : 1] }), el('span', { class: 'tl', text: i.title }), el('span', { class: 'sub k', text: i.sub || '' })));
      if (i.badges?.length) n.append(el('div', { class: 'bad' }, ...i.badges.map(([t, l]) => el('span', { class: `bdg ${l}`, text: t }))));
      if (i.pics?.length) n.append(el('div', { class: 'shots' }, ...i.pics.map((p) => el('button', { type: 'button', 'aria-label': 'Bigger', onclick: () => this.onPicture?.(p) }, el('img', { src: p, alt: '' })))));
      const more = []; if (i.report) more.push(['Report', i.report]); if (i.diff) more.push(['Changes', i.diff]); if (i.version) more.push(['Restore']);
      if (more.length) { const pre = el('pre', { hidden: true }); n.append(el('div', { class: 'row' }, ...more.map(([t, x]) => btn(t, (e) => { if (t === 'Restore') { this.onRestore?.(i.version); return; } const same = pre.dataset.of === t && !pre.hidden; pre.hidden = same; pre.dataset.of = t; if (t === 'Changes') pre.innerHTML = x.split('\n').map((l) => `<span class="${l[0] === '+' ? 'add' : l[0] === '-' ? 'del' : l[0] === '@' ? 'at' : ''}">${esc(l)}</span>`).join('\n'); else pre.textContent = x; for (const b of e.target.parentNode.children) b.setAttribute('aria-pressed', String(!same && b === e.target)); }, 't'))), pre); }
    };
    draw(); this.cards.set(i.id, { item: i, done: (r) => { Object.assign(i, r.error ? { state: 'error', sub: String(r.error).split('\n')[0].slice(0, 160) } : { state: 'done', ...r }); draw(); this.down(); } }); return n;
  }
}
