// CNC Studio · the Console agent switch and the Memory tab in a browser, against the scratch server with the TEST
// agent and stores (plan .scratch/plan-cnc-agent.md, CP3-H). Not in `npm run check`: it needs the scratch server,
// a real key on it and Playwright. No chat turn reaches the API: /api/agent and /api/chat are answered here with
// canned NDJSON turns. Memory-store calls are real (free) and go only to the store the server is set up with,
// which must be the test set ("… (test)"); the test refuses any other.
//
//   scratch server on :5999 (plan §5: DATA_DIR=/opt/plint/.scratch/cnc-agent/data, agent.json of the test set)
//   docker run --rm --network host -v /opt/plint/apps/cnc-studio/test:/t:ro \
//     -v /tmp/plint-sketch/node_modules:/nm:ro -e NODE_PATH=/nm -e BASE=http://127.0.0.1:5999 \
//     mcr.microsoft.com/playwright:v1.48.2-jammy node /t/agent-page.cjs
//
// /tmp/plint-sketch/node_modules holds playwright 1.48.2 (if /tmp was emptied: npm i playwright@1.48.2 in any
// folder and mount its node_modules instead). One ok/FAIL line per check, exit 1 on any failure.
// Leaves the test store as it found it, also when a check fails: /filip/tricks.md is put back to its content (and
// so its sha), the proposals it made are deleted, it writes only into /filip/tricks.md (INDEX.md is untouched),
// and the scratch server's stored settings are put back.
const { chromium } = require('playwright');

const BASE = process.env.BASE || 'http://127.0.0.1:5999';
const TRICKS = '/filip/tricks.md';
const MARK = `PT${Date.now().toString(36)}`; // in every title this run writes
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let fails = 0;
const ok = (c, m, detail) => { console.log(c ? 'ok  ' : 'FAIL', m + (!c && detail !== undefined ? `  — ${String(detail).slice(0, 300)}` : '')); if (!c) fails++; return !!c; };

async function api(method, path, body) {
  const r = await fetch(BASE + path, { method, headers: body !== undefined ? { 'Content-Type': 'application/json' } : {}, body: body !== undefined ? JSON.stringify(body) : undefined });
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not json */ }
  return { status: r.status, body: json };
}
const memory = async () => {
  const r = await api('GET', '/api/memory');
  if (r.status !== 200) throw new Error(`GET /api/memory: ${r.status} ${JSON.stringify(r.body)}`);
  return r.body;
};
const fileIn = (mem, path) => mem.book.find((f) => f.path === path);

// the book's entries, split as the Memory tab says it splits them: a line starting "## " up to the next one
function entries(mem) {
  const out = [];
  for (const f of mem.book) {
    let cur = null;
    for (const line of (f.content || '').split('\n')) {
      if (line.startsWith('## ')) { cur = { path: f.path, title: line.slice(3).trim(), text: line }; out.push(cur); }
      else if (line.startsWith('# ')) cur = null;
      else if (cur) cur.text += `\n${line}`;
    }
  }
  return out;
}
const matching = (mem, q) => {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  return entries(mem).filter((e) => { const hay = `${e.text}\n${e.path.slice(1)}`.toLowerCase(); return words.every((w) => hay.includes(w)); });
};

// canned turns in the NDJSON protocol: /api/chat's, and /api/agent's as agent/relay.js emits it
const usage = { input_tokens: 12, output_tokens: 6, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 };
const ndjson = (events) => `${events.map((e) => JSON.stringify(e)).join('\n')}\n`;
const AGENT_REPLY = `Canned Console agent reply ${MARK}.`;
const CHAT_REPLY = `Canned built-in chat reply ${MARK}.`;
const agentTurn = () => ndjson([
  { t: 'session', id: 'sesn_page_test', model: 'claude-opus-5-5' },
  { t: 'start', model: 'claude-opus-5-5' },
  { t: 'block_start', i: 0, type: 'agent_tool', name: 'read', id: 'sevt_page_1', v: '/mnt/memory/cnc-studio-shop-book-test/mill/face-milling.md' },
  { t: 'block_stop', i: 0 },
  { t: 'block_start', i: 1, type: 'text' },
  { t: 'delta', i: 1, kind: 'text', v: AGENT_REPLY },
  { t: 'block_stop', i: 1 },
  { t: 'final', message: { id: 'sevt_page_2', model: 'claude-opus-5-5', role: 'assistant', content: [{ type: 'text', text: AGENT_REPLY }], stop_reason: 'end_turn', stop_details: null, usage } },
]);
const chatTurn = () => ndjson([
  { t: 'start', model: 'claude-opus-5-5' },
  { t: 'block_start', i: 0, type: 'text' },
  { t: 'delta', i: 0, kind: 'text', v: CHAT_REPLY },
  { t: 'block_stop', i: 0 },
  { t: 'final', message: { id: 'msg_page_test', model: 'claude-opus-5-5', role: 'assistant', content: [{ type: 'text', text: CHAT_REPLY }], stop_reason: 'end_turn', stop_details: null, usage } },
]);

(async () => {
  // ---------------------------------------------------------------- preflight: the scratch server and its TEST store
  const status = (await api('GET', '/api/status')).body;
  if (!ok(status?.agent?.ready && status?.memory?.ready, 'the scratch server has the agent and the stores set up', JSON.stringify(status?.agent) + JSON.stringify(status?.memory))) { process.exitCode = 1; return; }
  const start = await memory();
  if (!ok(/\(test\)$/.test(start.bookStoreName || ''), `the server's book is the test store (${start.bookStoreName})`)) { process.exitCode = 1; return; }
  const tricks0 = fileIn(start, TRICKS);
  if (!ok(tricks0, `${TRICKS} is in the test book`)) { process.exitCode = 1; return; }
  const index0 = fileIn(start, '/INDEX.md');
  const inbox0 = start.inbox.map((p) => p.id);
  const store0 = (await api('GET', '/api/store')).body?.values || {};
  console.log(`(test store ${start.bookStoreName}: ${start.book.length} files, ${entries(start).length} entries, inbox ${start.inbox.length}; ${TRICKS} sha ${tricks0.sha.slice(0, 12)})`);

  const created = new Set(); // proposal ids this run made
  const propose = async (title, topic, extra = {}) => {
    const r = await api('POST', '/api/memory/inbox', { title, lesson: `Lesson of ${title}: always leave 0.2 mm per side on walls for the finishing pass.`, why: `So the finish pass ${MARK} cuts the same load every time.`, topic, source: 'user', ...extra });
    if (r.body?.id) created.add(r.body.id);
    return r;
  };

  const browser = await chromium.launch();
  const errors = [];
  const sent = { agent: [], chat: [] };
  const writes = []; // every memory write the page made: {method, url, body}
  const storeKeys = new Set(); // keys the page saved to the scratch server's store (put back at the end)
  let page;
  try {
    // the stored settings decide how the page opens: Iteration 2 off, Claude shown, the switch off
    await api('PUT', '/api/store/settings', { ...(store0.settings || {}), iteration2: false, hideClaude: false, consoleAgent: false });
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    page = await ctx.newPage();
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('request', (req) => { const m = /\/api\/store\/([^/?]+)$/.exec(new URL(req.url()).pathname); if (m && req.method() === 'PUT') storeKeys.add(decodeURIComponent(m[1])); });
    page.on('dialog', (d) => d.accept());
    // no chat turn ever reaches the API
    await page.route('**/api/agent', async (route) => { sent.agent.push(route.request().postDataJSON()); await route.fulfill({ status: 200, contentType: 'application/x-ndjson', body: agentTurn() }); });
    await page.route('**/api/chat', async (route) => { sent.chat.push(route.request().postDataJSON()); await route.fulfill({ status: 200, contentType: 'application/x-ndjson', body: chatTurn() }); });
    // the page may write only into /filip/tricks.md: anything else is stopped here (and fails below)
    await page.route('**/api/memory/**', async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      if (req.method() === 'GET') return route.continue();
      const body = req.postDataJSON?.() ?? null;
      writes.push({ method: req.method(), path: url.pathname, search: url.search, body });
      const bookPath = body?.path;
      const allowed = req.method() === 'DELETE' ? /^\/api\/memory\/inbox\/[^/]+$/.test(url.pathname) && created.has(decodeURIComponent(url.pathname.split('/').pop()))
        : /\/approve$/.test(url.pathname) || url.pathname === '/api/memory/book' ? bookPath === TRICKS && (!body.id || body.id === tricks0.id)
        : false;
      if (!allowed) return route.abort();
      return route.continue();
    });

    const settings = async (change) => {
      await page.click('#btnSettings');
      await page.waitForSelector('#settingsDlg[open]');
      const r = await change();
      await page.click('#settingsDlg .dialog-actions .btn.primary');
      await page.waitForSelector('#settingsDlg:not([open])', { state: 'attached' });
      await sleep(300);
      return r;
    };
    const visible = (sel) => page.isVisible(sel);
    const toastSays = async (text, ms = 25000) => {
      try { await page.waitForFunction((t) => { const el = document.querySelector('#toast'); return el && !el.hidden && el.textContent.includes(t); }, text, { timeout: ms }); return true; } catch { return false; }
    };
    const pill = () => page.textContent('#claudeStatus .label');
    const sendChat = async (text) => { await page.fill('#prompt', text); await page.click('#btnSend'); };
    const idle = () => page.waitForSelector('#btnSend:not([hidden])', { timeout: 15000 }).catch(() => {});

    await page.goto(`${BASE}/`);
    await page.waitForFunction(() => !!window.cncStudio, null, { timeout: 30000 });
    await sleep(500);

    // ---------------------------------------------------------------- 1. the switch in Settings follows Iteration 2
    ok(!(await visible('.tab[data-tab="memory"]')), '4. Iteration 2 off: no Memory tab');
    const offShown = await settings(async () => visible('#setConsoleAgent'));
    ok(!offShown, '1. Iteration 2 off: Settings hides the Console agent switch');
    await settings(async () => { await page.check('#setIteration2'); });
    const on = await settings(async () => ({ shown: await visible('#setConsoleAgent'), enabled: await page.isEnabled('#setConsoleAgent') }));
    ok(on.shown && on.enabled, '1. Iteration 2 on: Settings shows the Console agent switch, enabled (the agent is set up)', JSON.stringify(on));
    ok(await visible('.tab[data-tab="memory"]'), '4. Iteration 2 on: the Memory tab is there');

    // ---------------------------------------------------------------- 2. switch on → /api/agent, pill; off → /api/chat
    await settings(async () => { await page.check('#setConsoleAgent'); });
    await page.waitForFunction(() => document.querySelector('#claudeStatus .label')?.textContent === 'Claude · Console agent', null, { timeout: 5000 }).catch(() => {});
    ok((await pill()) === 'Claude · Console agent', '2. switch on: the status pill reads "Claude · Console agent"', await pill());
    await page.click('.tab[data-tab="claude"]');
    await sendChat('Hello from the page test (Console agent)');
    await page.waitForFunction((t) => document.querySelector('#chat')?.textContent.includes(t), AGENT_REPLY, { timeout: 15000 }).catch(() => {});
    await idle();
    const a = sent.agent[0];
    ok(sent.agent.length === 1 && sent.chat.length === 0, '2. switch on: the message is POSTed to /api/agent, not /api/chat', `agent ${sent.agent.length}, chat ${sent.chat.length}`);
    ok(a && Array.isArray(a.content) && !('messages' in a) && a.content.some((b) => b.type === 'text' && b.text.includes('Hello from the page test')), '2. /api/agent body: the last user turn as content blocks (no messages)', JSON.stringify(a)?.slice(0, 200));
    ok(await page.isVisible(`.msg.assistant :text("${AGENT_REPLY}")`), '2. the canned Console turn is shown in the chat');
    const bookLine = await page.$('.book-line');
    ok(bookLine && (await bookLine.textContent()) === 'Book · read mill/face-milling.md', '2. the agent_tool block shows as a book line', bookLine && await bookLine.textContent());
    await sendChat('A second message in the same chat');
    await page.waitForFunction(() => document.querySelectorAll('.msg.assistant').length >= 2, null, { timeout: 15000 }).catch(() => {});
    await idle();
    ok(sent.agent[1]?.sessionId === 'sesn_page_test', '2. the next message carries the session id the server named', sent.agent[1]?.sessionId);

    await settings(async () => { await page.uncheck('#setConsoleAgent'); });
    ok((await pill()) === 'Claude ready', '2. switch off: the status pill reads "Claude ready"', await pill());
    await sendChat('Hello from the page test (built-in chat)');
    await page.waitForFunction((t) => document.querySelector('#chat')?.textContent.includes(t), CHAT_REPLY, { timeout: 15000 }).catch(() => {});
    await idle();
    const c = sent.chat[0];
    ok(sent.chat.length === 1 && sent.agent.length === 2, '2. switch off: the message is POSTed to /api/chat', `agent ${sent.agent.length}, chat ${sent.chat.length}`);
    ok(c?.features?.iteration2 === true && c?.features?.consoleAgent === false && Array.isArray(c?.messages), '2. /api/chat body: features {iteration2: true, consoleAgent: false} and messages', JSON.stringify(c?.features));

    // ---------------------------------------------------------------- 3. the Memory tab
    await page.click('.tab[data-tab="memory"]');
    await page.waitForSelector('#memoryPane .memory-body:not([hidden])', { timeout: 20000 }).catch(() => {});
    let mem = await memory();
    const rows = await page.$$eval('#memoryPane .memory-file', (els) => els.map((e) => e.dataset.path));
    ok(rows.length === mem.book.length && mem.book.every((f) => rows.includes(f.path)), `3. the tab lists every book file (${mem.book.length})`, `${rows.length} rows`);
    ok(rows[0] === '/INDEX.md', '3. INDEX.md comes first', rows[0]);
    const folders = await page.$$eval('#memoryPane .memory-folder', (els) => els.map((e) => e.textContent));
    ok(folders[0] === 'filip/', '3. filip/ is the first folder', folders.join(' '));
    const sum = await page.textContent('#memoryPane [data-el="bookSum"]');
    ok(sum === `${entries(mem).length} entries in ${mem.book.length} files`, '3. the book summary counts entries and files', sum);
    ok((await page.textContent('#memoryPane [data-el="inboxCount"]')) === String(mem.inbox.length), `3. the inbox count is the store's (${mem.inbox.length})`);
    const where = await page.textContent('#memoryPane [data-el="where"]');
    ok(where.includes(`Memory stores → ${mem.bookStoreName}`) && where.includes('CNC Studio lessons inbox (test)'), '3. the top line names the stores in Claude Console', where);

    // a file opens rendered
    await page.click(`#memoryPane .memory-file[data-path="${TRICKS}"] .memory-file-row`);
    const doc = await page.textContent(`#memoryPane .memory-file[data-path="${TRICKS}"] .memory-doc`).catch(() => '');
    ok(doc.includes('Keep the face mill out of the dead centre') && !doc.includes('## '), '3. clicking a file opens it, rendered', doc.slice(0, 80));
    await page.click(`#memoryPane .memory-file[data-path="${TRICKS}"] .memory-file-row`);

    // search
    for (const q of ['chatter', 'face centre', 'lathe threading']) {
      await page.fill('#memoryPane [data-el="search"]', q);
      await sleep(150);
      const want = matching(mem, q);
      const hits = await page.$$eval('#memoryPane .memory-hit', (els) => els.map((e) => ({ title: e.querySelector('.memory-hit-title').textContent, file: e.querySelector('.memory-hit-file').textContent })));
      const filesHidden = await page.$eval('#memoryPane [data-el="files"]', (e) => e.hidden);
      ok(want.length > 0 && hits.length === want.length && want.every((w, i) => hits[i]?.title === w.title || hits.some((h) => h.title === w.title && h.file === w.path.slice(1))) && filesHidden,
        `3. search "${q}" shows the ${want.length} matching entries with their files, the file list hidden`, `${hits.length} hits`);
    }
    await page.fill('#memoryPane [data-el="search"]', `${MARK}nothing`);
    ok((await page.$$('#memoryPane .memory-hit')).length === 0 && (await page.textContent('#memoryPane [data-el="hits"]')).includes('No entry matches'), '3. a search without hits says so');
    await page.fill('#memoryPane [data-el="search"]', '');
    ok(await page.isVisible('#memoryPane [data-el="files"]'), '3. an empty search shows the files again');

    // Approve: a proposal made through the API shows after Refresh and goes into /filip/tricks.md
    const t1 = `Page test lesson ${MARK}`;
    const p1 = await propose(t1, 'filip/tricks');
    ok(p1.status === 200 && p1.body?.id, '3. a proposal is created in the test inbox (POST /api/memory/inbox)', JSON.stringify(p1));
    await page.click('#memoryPane .memory-where [data-act="refresh"]');
    const card1 = `#memoryPane .memory-card[data-id="${p1.body?.id}"]`;
    await page.waitForSelector(card1, { timeout: 20000 }).catch(() => {});
    const c1 = await page.$eval(card1, (e) => ({ text: e.textContent, src: e.querySelector('.memory-src')?.textContent, target: e.querySelector('[data-field="target"]').value })).catch(() => null);
    ok(c1 && c1.text.includes(t1) && c1.text.includes('Lesson of') && c1.text.includes('So the finish pass') && c1.src === 'you' && c1.text.includes('filip/tricks.md'),
      '3. the inbox card shows title, lesson, why, source and the suggested file', JSON.stringify(c1)?.slice(0, 200));
    ok(c1?.target === TRICKS, '3. Approve picks the suggested file first', c1?.target);
    ok((await page.textContent('#memoryCount')) === String(inbox0.length + 1) && await page.isVisible('#memoryCount'), '3. the tab count shows the new proposal', await page.textContent('#memoryCount'));
    await page.click(`${card1} [data-act="approve"]`);
    ok(await toastSays('Approved into filip/tricks.md'), '3. Approve says where it went');
    await page.waitForSelector(card1, { state: 'detached', timeout: 20000 }).catch(() => {});
    mem = await memory();
    ok(fileIn(mem, TRICKS)?.content.includes(`## ${t1}\n- **Rule:** Lesson of ${t1}`), `3. Approve appended the entry to ${TRICKS} in the test store`);
    ok(!mem.inbox.some((p) => p.id === p1.body?.id), '3. ... and took it out of the inbox');
    ok(!(await page.$(card1)), '3. ... and the card is gone from the tab');

    // Edit, then Approve into a file other than the suggestion: the edited entry goes in
    const t2 = `Page test edited lesson ${MARK}`;
    const p2 = await propose(`Page test unedited ${MARK}`, 'zz-page-test/new-topic');
    await page.click('#memoryPane .memory-where [data-act="refresh"]');
    const card2 = `#memoryPane .memory-card[data-id="${p2.body?.id}"]`;
    await page.waitForSelector(card2, { timeout: 20000 }).catch(() => {});
    const opts = await page.$$eval(`${card2} [data-field="target"] option`, (els) => els.map((o) => [o.value, o.textContent]));
    ok(opts[0]?.[0] === '/zz-page-test/new-topic.md' && /suggested, new file/.test(opts[0]?.[1]) && opts.some((o) => o[0] === TRICKS) && /New file/.test(opts[opts.length - 1]?.[1]) && !opts.some((o) => o[0] === '/INDEX.md'),
      '3. the file choice: the suggestion (a new file), then the book files, then "New file…"', JSON.stringify(opts.slice(0, 2)));
    await page.click(`${card2} [data-act="edit-lesson"]`);
    const entry2 = await page.inputValue(`${card2} [data-field="text"]`);
    ok(entry2.startsWith(`## Page test unedited ${MARK}`), '3. Edit shows the entry as it would go into the book', entry2.slice(0, 60));
    await page.fill(`${card2} [data-field="text"]`, entry2.replace(`## Page test unedited ${MARK}`, `## ${t2}`));
    await page.selectOption(`${card2} [data-field="target"]`, TRICKS);
    if (ok((await page.inputValue(`${card2} [data-field="target"]`)) === TRICKS, '3. a book file is picked for the edited lesson')) {
      await page.click(`${card2} [data-act="approve"]`);
      await toastSays('Approved into filip/tricks.md');
      await page.waitForSelector(card2, { state: 'detached', timeout: 20000 }).catch(() => {});
    }
    mem = await memory();
    const tricksNow = fileIn(mem, TRICKS)?.content || '';
    ok(tricksNow.includes(`## ${t2}`) && !tricksNow.includes(`## Page test unedited ${MARK}`) && !mem.inbox.some((p) => p.id === p2.body?.id), '3. Approve after Edit appends the edited entry and empties its inbox slot');
    ok(!fileIn(mem, '/zz-page-test/new-topic.md') && fileIn(mem, '/INDEX.md')?.sha === index0?.sha, '3. no new file, INDEX.md unchanged');

    // Reject
    const t3 = `Page test rejected ${MARK}`;
    const p3 = await propose(t3, 'filip/tricks');
    await page.click('#memoryPane .memory-where [data-act="refresh"]');
    const card3 = `#memoryPane .memory-card[data-id="${p3.body?.id}"]`;
    await page.waitForSelector(card3, { timeout: 20000 }).catch(() => {});
    await page.click(`${card3} [data-act="reject"]`);
    ok(await toastSays('Rejected'), '3. Reject (after the confirm) says so');
    await page.waitForSelector(card3, { state: 'detached', timeout: 20000 }).catch(() => {});
    mem = await memory();
    ok(!mem.inbox.some((p) => p.id === p3.body?.id) && !fileIn(mem, TRICKS).content.includes(t3), '3. Reject removes the proposal and adds nothing to the book');
    ok((await page.textContent('#memoryCount')) === String(inbox0.length) || (inbox0.length === 0 && !(await page.isVisible('#memoryCount'))), '3. the tab count is back');

    // + Your trick: appended to /filip/tricks.md (the default file)
    const t4 = `Page test trick ${MARK}`;
    await page.click('#memoryPane [data-act="trick"]');
    ok((await page.inputValue('#memoryPane [data-el="trick"] select[name="file"]')) === TRICKS, '3. "+ Your trick" goes to /filip/tricks.md unless told otherwise');
    await page.fill('#memoryPane [data-el="trick"] input[name="title"]', t4);
    await page.fill('#memoryPane [data-el="trick"] textarea[name="rule"]', 'Spot drill every hole before the drill.');
    await page.fill('#memoryPane [data-el="trick"] textarea[name="why"]', 'The drill starts true and does not walk.');
    await page.click('#memoryPane [data-el="trick"] button[type="submit"]');
    ok(await toastSays('Added to filip/tricks.md'), '3. "+ Your trick" says where it went');
    await page.waitForSelector('#memoryPane [data-el="trick"][hidden]', { state: 'attached', timeout: 20000 }).catch(() => {});
    mem = await memory();
    ok(fileIn(mem, TRICKS)?.content.endsWith(`\n\n## ${t4}\n- **Rule:** Spot drill every hole before the drill.\n- **Why:** The drill starts true and does not walk.\n- **Source:** Filip\n- **By:** Filip\n`),
      `3. "+ Your trick" appended the entry, By: Filip, to ${TRICKS} of the test store`, JSON.stringify(fileIn(mem, TRICKS)?.content.slice(-200)));
    ok((await page.textContent(`#memoryPane .memory-file[data-path="${TRICKS}"] .memory-doc`).catch(() => '')).includes(t4), '3. ... and the tab shows the file with it');

    // a bad new path is refused in the page
    const before = writes.length;
    await page.click('#memoryPane [data-act="trick"]');
    await page.fill('#memoryPane [data-el="trick"] input[name="title"]', `Page test bad path ${MARK}`);
    await page.fill('#memoryPane [data-el="trick"] textarea[name="rule"]', 'Never written.');
    await page.selectOption('#memoryPane [data-el="trick"] select[name="file"]', 'new:');
    await page.fill('#memoryPane [data-el="trick"] input[name="newPath"]', 'Bad Folder/x y');
    await page.click('#memoryPane [data-el="trick"] button[type="submit"]');
    ok(await toastSays('A new file needs a path', 4000) && writes.length === before, '3. a new file with a bad path is refused before any request');
    await page.click('#memoryPane [data-act="trick-cancel"]');

    // Edit a file and Save
    const fileSel = `#memoryPane .memory-file[data-path="${TRICKS}"]`;
    if (!(await page.isVisible(`${fileSel} .memory-file-body`))) await page.click(`${fileSel} .memory-file-row`);
    await page.click(`${fileSel} [data-act="edit-file"]`);
    const whole = await page.inputValue(`${fileSel} [data-field="file-text"]`);
    ok(whole === fileIn(mem, TRICKS).content, '3. Edit shows the whole file');
    await page.fill(`${fileSel} [data-field="file-text"]`, `${whole.trimEnd()}\n\nPage test edit ${MARK}\n`);
    await page.click(`${fileSel} [data-act="save"]`);
    ok(await toastSays('Saved filip/tricks.md'), '3. Save says so');
    await page.waitForSelector(`${fileSel} .memory-doc`, { timeout: 20000 }).catch(() => {});
    mem = await memory();
    ok(fileIn(mem, TRICKS).content.endsWith(`Page test edit ${MARK}\n`), '3. Save wrote the file to the test store');

    // changed elsewhere while editing: 409, the text stays, a warning
    await page.click(`${fileSel} [data-act="edit-file"]`);
    const cur = fileIn(mem, TRICKS);
    const behind = await api('PUT', '/api/memory/book', { id: cur.id, path: TRICKS, content: `${cur.content}Changed behind the tab ${MARK}\n`, sha: cur.sha });
    ok(behind.status === 200, '3. (the file is changed behind the tab through the API)', JSON.stringify(behind));
    await page.fill(`${fileSel} [data-field="file-text"]`, `${cur.content}Typed in the tab ${MARK}\n`);
    await page.click(`${fileSel} [data-act="save"]`);
    ok(await toastSays('Changed elsewhere (Claude Console or another tab) — reloaded'), '3. Save on a file changed elsewhere: "Changed elsewhere … reloaded"');
    await page.waitForSelector(`${fileSel} .memory-warn`, { timeout: 5000 }).catch(() => {});
    await page.waitForSelector('#memoryPane .memory-where [data-act="refresh"]:not([disabled])', { timeout: 20000 }).catch(() => {}); // the listing read again
    ok(await page.isVisible(`${fileSel} .memory-warn`) && (await page.inputValue(`${fileSel} [data-field="file-text"]`)).includes(`Typed in the tab ${MARK}`), '3. ... the typed text stays in the editor with a warning');
    mem = await memory();
    ok(fileIn(mem, TRICKS).content.includes(`Changed behind the tab ${MARK}`) && !fileIn(mem, TRICKS).content.includes(`Typed in the tab ${MARK}`), '3. ... and the other change was not overwritten');
    await page.click(`${fileSel} [data-act="cancel-edit"]`);

    // Delete sends the file's id and sha (answered here: the test book keeps its files)
    let deleted = null;
    await page.route('**/api/memory/book/*', async (route) => {
      if (route.request().method() !== 'DELETE') return route.continue();
      deleted = new URL(route.request().url());
      await route.fulfill({ status: 200, contentType: 'application/json', body: '{"ok":true}' });
    });
    await page.click(`${fileSel} [data-act="delete-file"]`);
    await toastSays('Deleted filip/tricks.md', 5000);
    const shaNow = fileIn(mem, TRICKS).sha;
    ok(deleted && deleted.pathname === `/api/memory/book/${tricks0.id}` && deleted.searchParams.get('sha') === shaNow, '3. Delete (after the confirm) sends DELETE /api/memory/book/<id>?sha=<sha>', deleted && deleted.href);
    await page.unroute('**/api/memory/book/*');
    await sleep(1500); // the listing is read again after the write

    // ---------------------------------------------------------------- 4. hidden with Hide Claude on and with Iteration 2 off
    await settings(async () => { await page.check('#setHideClaude'); });
    ok(!(await visible('.tab[data-tab="memory"]')) && !(await visible('.tab-panel[data-panel="memory"]')), '4. Hide Claude on: no Memory tab and no Memory panel');
    const hiddenSwitch = await settings(async () => !(await visible('#consoleAgentField')));
    ok(hiddenSwitch, '4. Hide Claude on: no Console agent switch in Settings either');
    await settings(async () => { await page.uncheck('#setHideClaude'); });
    ok(await visible('.tab[data-tab="memory"]'), '4. Hide Claude off again: the Memory tab is back');
    await page.click('.tab[data-tab="memory"]');
    await settings(async () => { await page.uncheck('#setIteration2'); });
    ok(!(await visible('.tab[data-tab="memory"]')) && !(await visible('.tab-panel[data-panel="memory"]')), '4. Iteration 2 off: no Memory tab and no Memory panel');

    // every write the page made went to /filip/tricks.md or to a proposal this run made
    const stray = writes.filter((w) => !(w.body?.path === TRICKS || (w.method === 'DELETE' && created.has(decodeURIComponent(w.path.split('/').pop())))));
    ok(stray.length === 0, '3. the page wrote only to /filip/tricks.md and this run\'s proposals', JSON.stringify(stray));
  } catch (e) {
    ok(false, 'the test ran to the end', e.stack || e.message);
  } finally {
    // ---------------------------------------------------------------- 5. page errors; then put everything back
    ok(errors.length === 0, '5. no page errors', errors.join(' | '));
    await browser.close().catch(() => {});
    await sleep(1200); // a settings write the page sent while closing lands before the ones below
    storeKeys.add('settings');
    for (const k of storeKeys) await api('PUT', `/api/store/${encodeURIComponent(k)}`, k in store0 ? store0[k] : null);
    try {
      let mem = await memory();
      for (const p of mem.inbox) if (created.has(p.id) || (p.title || '').includes(MARK)) await api('DELETE', `/api/memory/inbox/${encodeURIComponent(p.id)}`);
      const t = fileIn(mem, TRICKS);
      if (!t) await api('PUT', '/api/memory/book', { path: TRICKS, content: tricks0.content });
      else if (t.content !== tricks0.content) {
        const r = await api('PUT', '/api/memory/book', { id: t.id, path: TRICKS, content: tricks0.content, sha: t.sha });
        if (r.status !== 200) console.log(`could not put ${TRICKS} back: ${r.status} ${JSON.stringify(r.body)}`);
      }
      mem = await memory();
      const t2 = fileIn(mem, TRICKS);
      const valuesNow = (await api('GET', '/api/store')).body?.values || {};
      ok(t2?.content === tricks0.content && t2?.sha === tricks0.sha, `the test store is as found: ${TRICKS} sha ${tricks0.sha.slice(0, 12)} → ${t2?.sha?.slice(0, 12)}`);
      ok(mem.inbox.length === inbox0.length && mem.inbox.every((p) => inbox0.includes(p.id)), `the test inbox is as found (${inbox0.length} → ${mem.inbox.length})`);
      ok(fileIn(mem, '/INDEX.md')?.sha === index0?.sha && mem.book.length === start.book.length, 'INDEX.md and the file count are as found');
      const changed = [...storeKeys].filter((k) => JSON.stringify(valuesNow[k] ?? null) !== JSON.stringify(store0[k] ?? null));
      ok(changed.length === 0, `the scratch server's stored settings are as found (keys the page saved, put back: ${[...storeKeys].join(', ')})`, changed.join(', '));
    } catch (e) {
      ok(false, 'the test store was put back', e.message);
    }
    process.exitCode = fails ? 1 : 0;
  }
})();
