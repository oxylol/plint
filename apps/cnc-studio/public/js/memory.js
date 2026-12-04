// The Memory tab (Iteration 2): the shop book Claude reads before it programs, and the lessons it proposed, waiting
// for Filip in the inbox. Both are memory stores in Claude Console ("CNC Studio shop book", "CNC Studio lessons
// inbox"); the server reads and writes them with its own key (agent.js handleMemory, /api/memory*), so a change made
// here shows in Console and one made in Console shows here after a refresh. Plan: .scratch/plan-cnc-agent.md §3.4.
//   initMemory({ root, toast, onCount, escapeHtml }) → { refresh() }
// root is #memoryPane; onCount(n) gets the inbox count on every load. No side effects at import.
import { renderMarkdown } from './claude.js';

const BOOK_PATH = /^\/([a-z0-9_-]+\/)*[A-Za-z0-9_-]+\.md$/; // the server's rule (agent.js)
const NEW = 'new:'; // the "New file…" choice of a file select (book paths start with /)
const CONFLICT = 'Changed elsewhere (Claude Console or another tab) — reloaded';
const SOURCES = {
  user: ['you', 'You taught it in a chat'],
  simulation: ['simulation', 'A simulation showed it'],
  claude: ['Claude', 'Claude proposed it on its own'],
};

const rel = (p) => p.replace(/^\/+/, '');
const nameOf = (p) => rel(p).split('/').pop();
const folderOf = (p) => { const r = rel(p); const i = r.lastIndexOf('/'); return i < 0 ? '' : r.slice(0, i); };
const titleOf = (content) => /^# +(.+)$/m.exec(content || '')?.[1]?.trim() || '';
const titleFromPath = (p) => nameOf(p).replace(/\.md$/, '').replace(/[-_]+/g, ' ').trim().replace(/^./, (c) => c.toUpperCase());
const oneLine = (s) => String(s || '').trim().replace(/\s*\n\s*/g, ' ');
// what was typed as a new file: a leading / and .md are added when left out
function normPath(s) {
  s = String(s || '').trim();
  if (!s) return '';
  if (!s.startsWith('/')) s = `/${s}`;
  if (!s.endsWith('.md')) s += '.md';
  return s;
}
// a book file's entries: one per line that starts with "## ", up to the next one
function entriesOf(file) {
  const out = [];
  let cur = null;
  for (const line of (file.content || '').replace(/\r/g, '').split('\n')) {
    if (/^## /.test(line)) { cur = { path: file.path, title: line.slice(3).trim(), lines: [line] }; out.push(cur); }
    else if (/^# /.test(line)) cur = null;
    else if (cur) cur.lines.push(line);
  }
  return out.map((e) => ({ ...e, text: e.lines.join('\n').trim() }));
}
// INDEX.md (and any other top-level file) first, then filip/, then the other folders alphabetically
const folderRank = (d) => (d === '' ? 0 : d === 'filip' || d.startsWith('filip/') ? 1 : 2);
function groupsOf(book) {
  const map = new Map();
  for (const f of book) { const d = folderOf(f.path); if (!map.has(d)) map.set(d, []); map.get(d).push(f); }
  const fileRank = (f) => (f.path === '/INDEX.md' ? 0 : 1);
  return [...map.keys()]
    .sort((a, b) => folderRank(a) - folderRank(b) || a.localeCompare(b))
    .map((d) => ({ folder: d, files: map.get(d).sort((a, b) => fileRank(a) - fileRank(b) || a.path.localeCompare(b.path)) }));
}

export function initMemory({ root, toast = () => {}, onCount = () => {}, escapeHtml } = {}) {
  const esc = escapeHtml || ((s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])));
  const md = (s) => renderMarkdown(String(s || '')); // renderMarkdown escapes every character it is given
  if (!root) return { refresh: async () => {} };

  let data = null;        // the last good GET /api/memory
  let notSetUp = false;   // 404 {enabled:false}
  let error = null;       // the last load's error text
  let loading = false;
  let seq = 0;
  const ui = {
    open: null,           // the book file shown open (path)
    edit: null,           // {path, id, sha, text, orig, conflict}: the file being edited, at the sha it was read at
    query: '',
    hitOpen: new Set(),   // search hits shown whole (path#title)
    drafts: new Map(),    // proposal id → {target, newPath, editing, text}
  };

  root.classList.add('memory-pane');
  root.innerHTML = `
    <div class="memory-where"><p class="hint" data-el="where">Also in Claude Console → Managed Agents → Memory stores</p>
      <button type="button" class="btn small ghost" data-act="refresh" title="Read the book and the inbox again (after a change in Claude Console)">Refresh</button></div>
    <div class="memory-status" data-el="status" hidden></div>
    <div class="memory-body" data-el="body" hidden>
      <section class="memory-inbox">
        <h4>Inbox <span class="count" data-el="inboxCount">0</span><span class="memory-sum">lessons Claude proposed, for you to approve</span></h4>
        <div class="memory-cards" data-el="inbox"></div>
      </section>
      <section class="memory-book">
        <h4>Shop book <span class="memory-sum" data-el="bookSum"></span></h4>
        <div class="memory-bar">
          <input type="search" data-el="search" placeholder="Search the book…" aria-label="Search the shop book" autocomplete="off" spellcheck="false">
          <button type="button" class="btn small" data-act="trick" title="Add a trick of your own to the book">+ Your trick</button>
        </div>
        <form class="memory-trick" data-el="trick" hidden>
          <label class="field">Title<input type="text" name="title" maxlength="200" placeholder="e.g. Spot drill before every drill" autocomplete="off"></label>
          <label class="field">Rule<textarea name="rule" rows="2" placeholder="What to do, in your words"></textarea></label>
          <label class="field">Why<textarea name="why" rows="2" placeholder="Why it works (optional)"></textarea></label>
          <label class="field">File<select class="select small" name="file"></select></label>
          <input type="text" name="newPath" placeholder="/filip/fixtures.md" aria-label="New file path" autocomplete="off" spellcheck="false" hidden>
          <div class="memory-acts"><button type="submit" class="btn small primary">Add to the book</button><button type="button" class="btn small ghost" data-act="trick-cancel">Cancel</button></div>
        </form>
        <div class="memory-hits" data-el="hits" hidden></div>
        <div class="memory-files" data-el="files"></div>
      </section>
    </div>`;
  const el = (name) => root.querySelector(`[data-el="${name}"]`);
  const trickForm = el('trick');
  // empty again, and back to the default file (/filip/tricks.md) at the next render
  const resetTrick = () => { trickForm.reset(); trickForm.elements.file.value = ''; };

  // ---------------------------------------------------------------- server
  async function call(method, url, body) {
    let r;
    try {
      r = await fetch(url, { method, cache: 'no-store', headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined });
    } catch {
      throw new Error('The CNC Studio server could not be reached');
    }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(j.error || (j.enabled === false ? 'The shop book is not set up on this server' : `Server error ${r.status}`)), { status: r.status });
    return j;
  }

  async function load() {
    const my = ++seq;
    loading = true;
    renderStatus();
    try {
      const r = await fetch('/api/memory', { cache: 'no-store' });
      const j = await r.json().catch(() => ({}));
      if (my !== seq) return;
      if (r.status === 404 && j.enabled === false) { notSetUp = true; data = null; error = null; onCount(0); }
      else if (!r.ok || !Array.isArray(j.book) || !Array.isArray(j.inbox)) { error = j.error || `Server error ${r.status}`; notSetUp = false; }
      else { data = j; notSetUp = false; error = null; onCount(j.inbox.length); }
    } catch {
      if (my === seq) { error = 'The CNC Studio server could not be reached'; notSetUp = false; }
    } finally {
      if (my === seq) { loading = false; render(); }
    }
  }

  // a write: its buttons off while it runs, the result in a toast, the listing read again
  async function write(buttons, run, done, { onOk, onFail } = {}) {
    buttons = buttons.filter(Boolean);
    buttons.forEach((b) => { b.disabled = true; });
    let ok = false;
    try {
      const r = await run();
      ok = true;
      onOk?.(r);
      toast(done, 3000);
    } catch (e) {
      onFail?.(e);
      toast(e.status === 409 ? CONFLICT : e.message, e.status === 409 ? 4500 : 6000);
    } finally {
      await load();
      buttons.forEach((b) => { if (b.isConnected) b.disabled = false; });
    }
    return ok;
  }

  // ---------------------------------------------------------------- render
  function renderStatus() {
    const s = el('status');
    const btn = root.querySelector('[data-act="refresh"]');
    btn.disabled = loading;
    btn.textContent = loading && data ? 'Refreshing…' : 'Refresh';
    let html = '', cls = 'memory-status';
    if (loading && !data && !notSetUp) html = '<span class="spin"></span><span>Reading the shop book and the inbox…</span>';
    else if (notSetUp) { html = '<span>The shop book is not set up on this server: <code>docker exec cnc-studio node agent/setup.mjs</code></span>'; cls += ' setup'; }
    else if (error && !loading) { html = `<span class="memory-err-text">${esc(error)}</span><button type="button" class="btn small" data-act="refresh">Retry</button>`; cls += ' error'; }
    s.className = cls;
    s.innerHTML = html;
    s.hidden = !html;
  }

  function render() {
    renderStatus();
    el('body').hidden = !data || notSetUp;
    if (!data || notSetUp) { el('where').textContent = 'Also in Claude Console → Managed Agents → Memory stores'; return; }
    const bookName = data.bookStoreName || 'CNC Studio shop book';
    const suffix = bookName.startsWith('CNC Studio shop book') ? bookName.slice('CNC Studio shop book'.length) : '';
    el('where').innerHTML = `Also in Claude Console → Managed Agents → Memory stores → <b>${esc(bookName)}</b> (and “${esc(`CNC Studio lessons inbox${suffix}`)}”)`;
    // a file that is gone (deleted here or in Console) is no longer open or edited
    const paths = new Set(data.book.map((f) => f.path));
    if (ui.open && !paths.has(ui.open)) ui.open = null;
    if (ui.edit && !paths.has(ui.edit.path)) ui.edit = null;
    for (const id of [...ui.drafts.keys()]) if (!data.inbox.some((p) => p.id === id)) ui.drafts.delete(id);
    renderInbox();
    renderBook();
    // "+ Your trick" goes to /filip/tricks.md unless another file is picked (a new one when it is gone)
    const tf = trickForm.elements;
    const want = tf.file.value || '/filip/tricks.md';
    fillFileSelect(tf.file, want === NEW || targets().includes(want) ? want : NEW);
    if (tf.file.value === NEW && !tf.newPath.value) tf.newPath.value = '/filip/tricks.md';
    tf.newPath.hidden = tf.file.value !== NEW;
  }

  // the book files a lesson or a trick can go into: INDEX.md is the list of files, not a place for entries
  const targets = () => data.book.filter((f) => f.path !== '/INDEX.md').map((f) => f.path);

  function fillFileSelect(select, value, { suggested = null, placeholder = false } = {}) {
    const files = targets();
    let html = '';
    if (placeholder) html += '<option value="">Choose the book file…</option>';
    if (suggested) html += `<option value="${esc(suggested)}">${esc(rel(suggested))} — suggested${files.includes(suggested) ? '' : ', new file'}</option>`;
    html += files.filter((p) => p !== suggested).map((p) => `<option value="${esc(p)}">${esc(rel(p))}</option>`).join('');
    html += `<option value="${esc(NEW)}">New file…</option>`;
    select.innerHTML = html;
    select.value = value;
    if (select.value !== value) select.selectedIndex = 0;
  }

  function renderInbox() {
    const list = data.inbox;
    el('inboxCount').textContent = String(list.length);
    el('inboxCount').classList.toggle('warn', list.length > 0);
    const box = el('inbox');
    if (!list.length) {
      box.innerHTML = '<div class="memory-empty">No lessons waiting. Claude proposes one when you teach it a trick or correct it, or when a simulation shows something worth keeping.</div>';
      return;
    }
    box.innerHTML = list.map((p) => {
      const d = ui.drafts.get(p.id) || {};
      const [srcLabel, srcTitle] = SOURCES[p.source] || [p.source || 'Claude', 'Where the lesson came from'];
      const suggested = p.suggestedPath || null;
      const exists = suggested && data.book.some((f) => f.path === suggested);
      return `<div class="memory-card" data-id="${esc(p.id)}">
        <div class="memory-card-top"><b>${esc(p.title || nameOf(p.path))}</b><span class="memory-src ${esc(p.source || '')}" title="${esc(srcTitle)}">${esc(srcLabel)}</span></div>
        ${p.lesson ? `<div class="md memory-lesson">${md(p.lesson)}</div>` : ''}
        ${p.why ? `<div class="memory-why"><span class="memory-k">Why</span>${esc(p.why)}</div>` : ''}
        <div class="memory-meta">Suggested file: ${suggested ? `<code>${esc(rel(suggested))}</code>${exists ? '' : ' (new file)'}` : (p.topic ? `${esc(p.topic)} (not a book path)` : 'none')}</div>
        <textarea class="memory-entry" data-field="text" rows="10" aria-label="The entry as it goes into the book" ${d.editing ? '' : 'hidden'}></textarea>
        <div class="memory-target-row">
          <select class="select small" data-field="target" aria-label="Book file to approve it into"></select>
          <input type="text" data-field="newPath" placeholder="/folder/file.md" aria-label="New file path" autocomplete="off" spellcheck="false" value="${esc(d.newPath || '')}" hidden>
        </div>
        <div class="memory-acts">
          <button type="button" class="btn small primary" data-act="approve" title="Append it to the chosen book file and take it out of the inbox">Approve</button>
          <button type="button" class="btn small" data-act="edit-lesson">${d.editing ? 'Discard edit' : 'Edit'}</button>
          <button type="button" class="btn small ghost" data-act="reject" title="Take it out of the inbox without adding it">Reject</button>
        </div>
      </div>`;
    }).join('');
    for (const card of box.querySelectorAll('.memory-card')) {
      const p = list.find((x) => x.id === card.dataset.id);
      const d = ui.drafts.get(p.id) || {};
      const sel = card.querySelector('[data-field="target"]');
      fillFileSelect(sel, d.target ?? (p.suggestedPath || ''), { suggested: p.suggestedPath || null, placeholder: !p.suggestedPath });
      card.querySelector('[data-field="newPath"]').hidden = sel.value !== NEW;
      card.querySelector('[data-field="text"]').value = d.editing ? d.text ?? p.entry ?? '' : p.entry || '';
    }
  }

  function renderBook() {
    const entries = data.book.reduce((n, f) => n + entriesOf(f).length, 0);
    el('bookSum').textContent = `${entries} ${entries === 1 ? 'entry' : 'entries'} in ${data.book.length} ${data.book.length === 1 ? 'file' : 'files'}`;
    renderHits();
    el('files').innerHTML = groupsOf(data.book).map((g) => `<div class="memory-group">
        ${g.folder ? `<div class="memory-folder">${esc(g.folder)}/</div>` : ''}
        ${g.files.map(fileHtml).join('')}
      </div>`).join('') || '<div class="memory-empty">The book is empty.</div>';
    const editor = el('files').querySelector('[data-field="file-text"]');
    if (editor && ui.edit) editor.value = ui.edit.text;
  }

  function fileHtml(f) {
    const open = ui.open === f.path;
    const n = entriesOf(f).length;
    const title = titleOf(f.content);
    let body = '';
    if (open) {
      const editing = ui.edit?.path === f.path;
      body = editing
        ? `<div class="memory-file-body">
            ${ui.edit.conflict ? '<div class="memory-warn">This file changed elsewhere since you opened it. Save replaces that version with your text; Cancel keeps it.</div>' : ''}
            <textarea class="memory-editor" data-field="file-text" rows="18" aria-label="${esc(rel(f.path))}"></textarea>
            <div class="memory-acts"><button type="button" class="btn small primary" data-act="save"${loading ? ' disabled' : ''}>Save</button><button type="button" class="btn small ghost" data-act="cancel-edit">Cancel</button><span class="memory-meta">Markdown: one <code>## </code> heading per entry</span></div>
          </div>`
        : `<div class="memory-file-body">
            <div class="memory-file-acts"><code class="memory-path">${esc(f.path)}</code><span class="spacer"></span>
              <button type="button" class="btn small" data-act="edit-file">Edit</button>
              <button type="button" class="btn small ghost" data-act="delete-file">Delete</button></div>
            <div class="md memory-doc">${md(f.content)}</div>
          </div>`;
    }
    return `<div class="memory-file${open ? ' open' : ''}" data-path="${esc(f.path)}">
      <button type="button" class="memory-file-row" data-act="toggle" aria-expanded="${open}"><span class="name">${esc(nameOf(f.path))}</span><span class="title">${esc(title)}</span>${n ? `<span class="count">${n}</span>` : ''}</button>
      ${body}
    </div>`;
  }

  function renderHits() {
    const words = ui.query.toLowerCase().split(/\s+/).filter(Boolean);
    const hitsBox = el('hits');
    el('files').hidden = words.length > 0;
    hitsBox.hidden = !words.length;
    if (!words.length) { hitsBox.innerHTML = ''; return; }
    const hits = [];
    for (const f of groupsOf(data.book).flatMap((g) => g.files)) {
      for (const e of entriesOf(f)) {
        const hay = `${e.text}\n${rel(f.path)}`.toLowerCase();
        if (words.every((w) => hay.includes(w))) hits.push(e);
      }
    }
    const files = new Set(hits.map((h) => h.path)).size;
    // each hit: its title and its rule; a click on the title shows the whole entry
    hitsBox.innerHTML = `<div class="memory-meta">${hits.length ? `${hits.length} ${hits.length === 1 ? 'entry' : 'entries'} in ${files} ${files === 1 ? 'file' : 'files'}` : 'No entry matches.'}</div>`
      + hits.map((h) => {
        const key = `${h.path}#${h.title}`, open = ui.hitOpen.has(key);
        const body = h.lines.slice(1).join('\n').trim();
        const rule = body.split('\n').find((l) => /^\s*-\s+\*\*Rule:\*\*/.test(l)) || body.split('\n').find((l) => l.trim()) || '';
        return `<div class="memory-hit${open ? ' open' : ''}" data-key="${esc(key)}">
          <div class="memory-hit-top"><button type="button" class="memory-hit-title" data-act="hit" aria-expanded="${open}">${esc(h.title)}</button><button type="button" class="link memory-hit-file" data-act="open-file" data-path="${esc(h.path)}" title="Open the file">${esc(rel(h.path))}</button></div>
          <div class="md memory-doc">${md(open ? body : rule)}</div>
        </div>`;
      }).join('');
    mark(hitsBox, words);
  }

  // the search words marked in the hits' text (text nodes only: nothing from the book becomes markup)
  function mark(box, words) {
    const re = new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'gi');
    const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT, { acceptNode: (n) => (n.parentElement.closest('.memory-hit .memory-doc, .memory-hit-title') ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT) });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const n of nodes) {
      const text = n.nodeValue;
      re.lastIndex = 0;
      if (!re.test(text)) continue;
      re.lastIndex = 0;
      const frag = document.createDocumentFragment();
      let at = 0;
      for (const m of text.matchAll(re)) {
        if (m.index > at) frag.append(text.slice(at, m.index));
        const mk = document.createElement('mark');
        mk.textContent = m[0];
        frag.append(mk);
        at = m.index + m[0].length;
      }
      if (at < text.length) frag.append(text.slice(at));
      n.replaceWith(frag);
    }
  }

  // ---------------------------------------------------------------- actions
  const cardOf = (node) => node.closest('.memory-card');
  const proposalOf = (card) => data?.inbox.find((p) => p.id === card?.dataset.id);
  const draftOf = (id) => { if (!ui.drafts.has(id)) ui.drafts.set(id, {}); return ui.drafts.get(id); };
  const fileOf = (path) => data?.book.find((f) => f.path === path);
  const disableIn = (box) => [...box.querySelectorAll('button')];

  // the file a select points at: an existing path, or the typed new one (checked), or null with a toast
  function chosenPath(select, input) {
    if (!select.value) { toast('Choose the book file first'); select.focus(); return null; }
    if (select.value !== NEW) return select.value;
    const p = normPath(input.value);
    if (!BOOK_PATH.test(p)) { toast('A new file needs a path like /mill/fixtures.md: lowercase folders, letters, digits, - and _'); input.focus(); return null; }
    return p;
  }

  async function approve(card) {
    const p = proposalOf(card);
    if (!p) return;
    const path = chosenPath(card.querySelector('[data-field="target"]'), card.querySelector('[data-field="newPath"]'));
    if (!path) return;
    const d = ui.drafts.get(p.id);
    const body = { path };
    if (d?.editing) {
      const entry = card.querySelector('[data-field="text"]').value.trim();
      if (!entry) { toast('The entry is empty'); return; }
      body.entry = entry;
    }
    await write(disableIn(card), () => call('POST', `/api/memory/inbox/${encodeURIComponent(p.id)}/approve`, body), `Approved into ${rel(path)}`);
  }

  async function reject(card) {
    const p = proposalOf(card);
    if (!p || !confirm(`Reject “${p.title || nameOf(p.path)}”? It is taken out of the inbox and not added to the book.`)) return;
    await write(disableIn(card), () => call('DELETE', `/api/memory/inbox/${encodeURIComponent(p.id)}`), 'Rejected — taken out of the inbox');
  }

  async function saveFile(box) {
    const e = ui.edit;
    if (!e) return;
    e.text = box.querySelector('[data-field="file-text"]').value;
    let conflict = false;
    await write(disableIn(box), () => call('PUT', '/api/memory/book', { id: e.id, path: e.path, content: e.text, sha: e.sha }), `Saved ${rel(e.path)}`, {
      onOk: () => { ui.edit = null; },
      onFail: (err) => {
        if (err.status !== 409) return;
        conflict = true;
        e.conflict = true;
        if (ui.edit !== e) return;
        renderBook(); // the warning at once; Save waits for the fresh listing
        const save = root.querySelector('[data-act="save"]');
        if (save) save.disabled = true;
      },
    });
    // changed elsewhere: the text stays in the editor, and Save again replaces the version just read
    if (conflict && ui.edit === e) { const f = fileOf(e.path); if (f) e.sha = f.sha; }
  }

  async function deleteFile(box, path) {
    const f = fileOf(path);
    if (!f) return;
    const warn = path === '/INDEX.md' ? ' INDEX.md is how Claude finds the other files.' : '';
    if (!confirm(`Delete ${rel(path)} from the shop book?${warn}`)) return;
    await write(disableIn(box), () => call('DELETE', `/api/memory/book/${encodeURIComponent(f.id)}?sha=${encodeURIComponent(f.sha)}`), `Deleted ${rel(path)}`, {
      onOk: () => { if (ui.open === path) ui.open = null; if (ui.edit?.path === path) ui.edit = null; },
    });
  }

  async function addTrick() {
    const els = trickForm.elements;
    const title = oneLine(els.title.value), rule = oneLine(els.rule.value), why = oneLine(els.why.value) || '—';
    if (!title || !rule) { toast('A trick needs a title and the rule'); (title ? els.rule : els.title).focus(); return; }
    const path = chosenPath(els.file, els.newPath);
    if (!path) return;
    const entry = `## ${title}\n- **Rule:** ${rule}\n- **Why:** ${why}\n- **Source:** Filip\n- **By:** Filip`;
    const old = fileOf(path);
    const body = old
      ? { id: old.id, path, content: `${(old.content || '').trimEnd()}\n\n${entry}\n`, sha: old.sha }
      : { path, content: `# ${titleFromPath(path)}\n\n${entry}\n` };
    await write(disableIn(trickForm), () => call('PUT', '/api/memory/book', body), `Added to ${rel(path)}`, {
      onOk: () => {
        resetTrick();
        trickForm.hidden = true;
        ui.open = path; // the file opens with the new entry at its end
        ui.query = '';
        el('search').value = '';
      },
    });
  }

  root.addEventListener('click', (ev) => {
    const b = ev.target.closest('[data-act]');
    if (!b || !root.contains(b) || b.disabled) return;
    const act = b.dataset.act;
    const fileBox = b.closest('.memory-file');
    const path = fileBox?.dataset.path;
    if (act === 'refresh') load();
    else if (act === 'approve') approve(cardOf(b));
    else if (act === 'reject') reject(cardOf(b));
    else if (act === 'edit-lesson') {
      const card = cardOf(b), p = proposalOf(card);
      if (!p) return;
      const d = draftOf(p.id);
      d.editing = !d.editing;
      d.text = p.entry || '';
      const ta = card.querySelector('[data-field="text"]');
      ta.value = d.text;
      ta.hidden = !d.editing;
      b.textContent = d.editing ? 'Discard edit' : 'Edit';
      if (d.editing) ta.focus();
    } else if (act === 'hit') {
      const key = b.closest('.memory-hit').dataset.key;
      if (ui.hitOpen.has(key)) ui.hitOpen.delete(key); else ui.hitOpen.add(key);
      renderHits();
    } else if (act === 'toggle') {
      const next = ui.open === path ? null : path;
      if (ui.edit && ui.edit.path !== next) {
        if (ui.edit.text !== ui.edit.orig && !confirm(`Discard your changes to ${rel(ui.edit.path)}?`)) return;
        ui.edit = null;
      }
      ui.open = next;
      renderBook();
    } else if (act === 'open-file') {
      if (ui.edit && ui.edit.path !== b.dataset.path) {
        if (ui.edit.text !== ui.edit.orig && !confirm(`Discard your changes to ${rel(ui.edit.path)}?`)) return;
        ui.edit = null;
      }
      ui.open = b.dataset.path;
      ui.query = '';
      el('search').value = '';
      renderBook();
      root.querySelector(`.memory-file[data-path="${CSS.escape(ui.open)}"]`)?.scrollIntoView({ block: 'start' });
    } else if (act === 'edit-file') {
      const f = fileOf(path);
      if (!f) return;
      ui.edit = { path, id: f.id, sha: f.sha, text: f.content || '', orig: f.content || '', conflict: false };
      renderBook();
      const ta = root.querySelector('[data-field="file-text"]');
      if (ta) { ta.focus({ preventScroll: true }); ta.setSelectionRange(0, 0); ta.scrollTop = 0; }
    } else if (act === 'cancel-edit') { ui.edit = null; renderBook(); }
    else if (act === 'save') saveFile(fileBox);
    else if (act === 'delete-file') deleteFile(fileBox, path);
    else if (act === 'trick') {
      trickForm.hidden = !trickForm.hidden;
      if (!trickForm.hidden) trickForm.elements.title.focus();
    } else if (act === 'trick-cancel') { resetTrick(); trickForm.hidden = true; if (data) render(); }
  });

  // drafts survive a reload of the listing (Claude may propose a lesson while one is being edited)
  root.addEventListener('input', (ev) => {
    const t = ev.target;
    if (t === el('search')) { ui.query = t.value; renderHits(); return; }
    if (t.dataset.field === 'file-text' && ui.edit) { ui.edit.text = t.value; return; }
    const card = cardOf(t), p = proposalOf(card);
    if (!p) return;
    if (t.dataset.field === 'text') draftOf(p.id).text = t.value;
    if (t.dataset.field === 'newPath') draftOf(p.id).newPath = t.value;
  });
  root.addEventListener('change', (ev) => {
    const t = ev.target;
    if (t === trickForm.elements.file) { trickForm.elements.newPath.hidden = t.value !== NEW; if (t.value === NEW) trickForm.elements.newPath.focus(); return; }
    if (t.dataset.field !== 'target') return;
    const card = cardOf(t), p = proposalOf(card);
    if (!p) return;
    draftOf(p.id).target = t.value;
    const input = card.querySelector('[data-field="newPath"]');
    input.hidden = t.value !== NEW;
    if (t.value === NEW) input.focus();
  });
  el('search').addEventListener('keydown', (ev) => { if (ev.key === 'Escape' && ui.query) { ev.preventDefault(); ev.stopPropagation(); ui.query = ''; ev.target.value = ''; renderHits(); } });
  trickForm.addEventListener('submit', (ev) => { ev.preventDefault(); addTrick(); });

  load();
  return { refresh: () => load() };
}
