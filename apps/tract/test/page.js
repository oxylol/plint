// Tract · browser checks of the page at two sizes (phone 390x844, PC 1440x900), against a scratch tract-serve:
// never the live one. Type, SPEAK, the stepped indicator, the figures against the server's own answer, the sound
// from a blob URL playing and pausing, the WAV download, the pitch line and its words, the examples, a song error
// with its line and column, busy and too long, this visit's list, the song format fold, nothing wider than the
// screen, touch targets. Screenshots go to /shots.
//
//   cd /opt/plint                                                  (or the worktree)
//   HOST=127.0.0.1 PORT=5281 TRACT_SITE=$PWD/apps/tract/site TRACT_DEV_THEME=$PWD/theme TRACT_STANDIN_MS=400 \
//     /mnt/storage/plint/tract/target-serve/debug/tract-serve &    (TRACT_DEV_THEME slips the theme in as Caddy does)
//   docker run --rm --network host -v "$PWD/apps/tract/test":/t:ro -v /tmp/plint-sketch/node_modules:/nm:ro \
//     -v /mnt/storage/plint/tract/shots:/shots -e NODE_PATH=/nm mcr.microsoft.com/playwright:v1.48.2-jammy node /t/page.js
//   kill %1
//
// The server is built by `cargo build -p tract-serve` (CARGO_TARGET_DIR as above); with the stand-in voice
// TRACT_STANDIN_MS makes each render slow enough to see the indicator and to fill the line for the busy check.
// /tmp/plint-sketch/node_modules holds playwright 1.48.2 (if /tmp was emptied: npm i playwright@1.48.2 in any
// folder and mount its node_modules instead). SIZES=phone or SIZES=pc picks one size; BASE and SHOTS move them.
// The one request expected to fail is /_plint/health: the Plint strip asks Uptime Kuma for it through Caddy.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const BASE = process.env.BASE || 'http://127.0.0.1:5281';
const SHOTS = process.env.SHOTS || '/shots';
const SIZES = (process.env.SIZES || 'phone,pc').split(',');
const VIEW = {
  phone: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
  pc: { viewport: { width: 1440, height: 900 } },
};
const LINE = 'There are no strings on me. Everyone creates the thing they dread.';
const BAD_SONG = 'Hello.\n<sing tempo=90>\nday(G3) hold(C3 D3)\n</sing>';
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const until = async (f, ms = 10000) => { const t0 = Date.now(); for (;;) { if (await f()) return true; if (Date.now() - t0 > ms) return false; await sleep(50); } };

const results = [];
const check = (name, ok, detail) => { results.push([!!ok, name]); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${!ok && detail != null ? '  — ' + String(detail).slice(0, 300) : ''}`); };
const shot = (page, name, full = true) => page.screenshot({ path: path.join(SHOTS, name + '.png'), fullPage: full });
const expected = (u) => /\/_plint\/health/.test(u || '') || /\/api\/say/.test(u || '');

async function open(browser, size) {
  const ctx = await browser.newContext({ ...VIEW[size], reducedMotion: 'reduce', acceptDownloads: true });
  const page = await ctx.newPage();
  const seen = { errors: [], away: [] };
  page.on('console', (m) => { if (m.type() === 'error' && !expected((m.location() || {}).url)) seen.errors.push(m.text()); });
  page.on('pageerror', (e) => seen.errors.push('pageerror: ' + e.message));
  page.on('request', (r) => { const u = r.url(); if (!u.startsWith(BASE + '/') && !/^(blob|data):/.test(u)) seen.away.push(u); });
  page.on('response', (r) => { if (r.status() >= 400 && !expected(r.url())) seen.errors.push(r.status() + ' ' + r.url()); });
  return { ctx, page, seen };
}

// SPEAK, and the server's answer to it
async function speak(page) {
  const [resp] = await Promise.all([page.waitForResponse((r) => r.url().includes('/api/say'), { timeout: 30000 }), page.click('#speak')]);
  let body = null;
  try { body = await resp.json(); } catch (e) {}
  return { status: resp.status(), body };
}
const sideways = (page) => page.evaluate(() => ({ sw: document.documentElement.scrollWidth, iw: innerWidth }));
const wide = (page) => page.evaluate(() => [...document.querySelectorAll('body *')].filter((e) => {
  const r = e.getBoundingClientRect(); return r.width && r.right > innerWidth + 0.5 && !e.closest('.sc') && getComputedStyle(e).position !== 'fixed';
}).slice(0, 4).map((e) => e.tagName.toLowerCase() + '.' + e.className).join(' | '));

async function run(browser, size) {
  const tag = `[${size}]`;
  const { ctx, page, seen } = await open(browser, size);
  await page.goto(BASE + '/');
  await page.waitForSelector('#examples .chip');

  // the theme is on and the strip sits in the page's header
  const look = await page.evaluate(() => ({ bg: getComputedStyle(document.body).backgroundColor, font: getComputedStyle(document.body).fontFamily }));
  check(`${tag} the theme is on (ground and Geist Mono)`, look.bg === 'rgb(15, 14, 17)' && /Geist Mono/.test(look.font), JSON.stringify(look));
  check(`${tag} the Plint strip is in the header`, await until(() => page.$('header.tr-head #plint-pill').then(Boolean), 3000));

  // empty: SPEAK is off, nothing said yet, the list hidden, the song format folded
  check(`${tag} SPEAK is off while the box is empty`, await page.$eval('#speak', (b) => b.disabled));
  check(`${tag} the counter reads 0 / 1000`, (await page.textContent('#count')) === '0 / 1000');
  check(`${tag} nothing said yet, no list`, (await page.$('#result .empty')) && (await page.$eval('#hist', (e) => e.hidden)));
  check(`${tag} the song format starts folded`, !(await page.$eval('#cheat', (d) => d.open)));
  if (size === 'phone') await shot(page, 'tract-phone-empty');

  // type
  await page.fill('#text', LINE);
  check(`${tag} typing counts the characters`, (await page.textContent('#count')) === `${LINE.length} / 1000`);
  check(`${tag} SPEAK is on once there is text`, !(await page.$eval('#speak', (b) => b.disabled)));

  // speak: the stepped indicator, then the result
  const p1 = speak(page);
  const scanning = await until(() => page.$('#state.on .scan i').then(Boolean), 3000);
  check(`${tag} a stepped indicator while it renders`, scanning && (await page.$$('#state .scan i')).length === 12);
  check(`${tag} SPEAK is off while it renders`, await page.$eval('#speak', (b) => b.disabled));
  if (size === 'phone') await shot(page, 'tract-phone-rendering', false);
  const a1 = await p1;
  check(`${tag} the server rendered it`, a1.status === 200 && a1.body && typeof a1.body.wav === 'string', a1.status);
  await page.waitForSelector('#pitch svg', { timeout: 10000 });
  check(`${tag} the indicator goes when it is done`, await until(() => page.$eval('#state', (s) => !s.classList.contains('on') && s.textContent === ''), 3000));

  // the figures say what the server said
  const figs = await page.evaluate(() => ['f-aud', 'f-ren', 'f-rtf'].map((id) => { const e = document.getElementById(id); return (e.dataset.k || e.textContent).split('|')[0].trim(); }));
  const want = [(a1.body.duration_ms / 1000).toFixed(2), (a1.body.render_ms / 1000).toFixed(2), (a1.body.render_ms / a1.body.duration_ms).toFixed(2)];
  check(`${tag} audio, render time and real-time factor match the answer`, JSON.stringify(figs) === JSON.stringify(want), JSON.stringify([figs, want]));
  check(`${tag} the figures are dot-matrix`, await page.$eval('#f-aud', (e) => e.classList.contains('p-num') && /Doto/.test(getComputedStyle(e).fontFamily)));

  // the sound: a blob URL, playing, and it pauses and plays again
  check(`${tag} the sound is a blob URL`, await page.$eval('#audio', (a) => a.src.startsWith('blob:')));
  const plays = await until(() => page.$eval('#audio', (a) => !a.paused && a.currentTime > 0.15), 6000);
  check(`${tag} it plays by itself after SPEAK`, plays, await page.$eval('#audio', (a) => `paused=${a.paused} t=${a.currentTime} err=${a.error && a.error.code}`));
  check(`${tag} the button says PAUSE while it plays`, (await page.textContent('#play .lb')) === 'Pause');
  check(`${tag} the playhead walks along`, await until(() => page.$eval('#pitch .ph', (l) => /translate\((\d+)/.test(l.getAttribute('transform') || '') && +RegExp.$1 > 0), 3000));
  await page.click('#play');
  check(`${tag} PAUSE pauses`, await until(() => page.$eval('#audio', (a) => a.paused), 2000) && (await page.textContent('#play .lb')) === 'Play');
  const tPaused = await page.$eval('#audio', (a) => a.currentTime);
  await page.click('#play');
  check(`${tag} PLAY goes on from there`, await until(() => page.$eval('#audio', (a, t) => !a.paused && a.currentTime > t, tPaused), 3000));
  const playable = await page.evaluate(async () => {
    const r = await fetch(document.getElementById('audio').src); const b = new Uint8Array(await r.arrayBuffer());
    return String.fromCharCode(...b.slice(0, 4)) + ' ' + b.length;
  });
  check(`${tag} the blob is the WAV the server sent`, playable === `RIFF ${atobLen(a1.body.wav)}`, playable);

  // the download
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 10000 }), page.click('#dl')]);
  const file = await dl.path();
  const head = file ? fs.readFileSync(file) : Buffer.alloc(0);
  check(`${tag} WAV downloads as a tract-….wav file`, /^tract-there-are-no-strings-\d{6}\.wav$/.test(dl.suggestedFilename()), dl.suggestedFilename());
  check(`${tag} the download is the whole 16-bit WAV`, head.slice(0, 4).toString() === 'RIFF' && head.readUInt16LE(34) === 16 && head.readUInt32LE(24) === 44100 && head.length === atobLen(a1.body.wav), head.length);

  // the pitch line and the words under it
  const plot = await page.evaluate(() => {
    const svg = document.querySelector('#pitch svg'), d = svg.querySelector('.ln').getAttribute('d') || '';
    const base = +svg.querySelector('.bs').getAttribute('y1');
    const words = [...svg.querySelectorAll('text.w')].map((t) => ({ w: t.textContent, y: +t.getAttribute('y') }));
    return { points: (d.match(/[ML]/g) || []).length, breaks: (d.match(/M/g) || []).length, base, words, w: svg.getBoundingClientRect().width, box: document.getElementById('pitch').clientWidth, ys: document.querySelectorAll('#pitch .yax span').length };
  });
  check(`${tag} the pitch line is drawn`, plot.points > 30 && plot.breaks >= 2, JSON.stringify(plot).slice(0, 200));
  const said = plot.words.map((x) => x.w.toLowerCase());
  check(`${tag} the words hang under the line`, ['there', 'strings', 'dread'].every((w) => said.includes(w)) && plot.words.every((x) => x.y > plot.base), said.join(' '));
  check(`${tag} the line fills the width and has its Hz marks`, plot.w >= plot.box - 1 && plot.ys >= 2, JSON.stringify([plot.w, plot.box, plot.ys]));
  check(`${tag} the list has the render`, (await page.$$('#history .h')).length === 1 && !(await page.$eval('#hist', (e) => e.hidden)));

  // the examples: each fills the box and shows which is in it
  const chips = await page.$$('#examples .chip');
  check(`${tag} four examples`, chips.length === 4);
  await page.click('#examples .chip[data-i="2"]');
  const val = await page.$eval('#text', (t) => t.value);
  const pressed = await page.$$eval('#examples .chip', (cs) => cs.map((c) => c.getAttribute('aria-pressed')));
  check(`${tag} tapping the song fills the box with it`, val.startsWith('<sing tempo=100 time=3/4>') && val.includes('Dai-sy'), val.slice(0, 40));
  check(`${tag} the example in the box is marked`, JSON.stringify(pressed) === JSON.stringify(['false', 'false', 'true', 'false']), pressed);

  // a song: sung words get their band; the list grows
  await page.click('#play').catch(() => {});
  const a2 = await speak(page);
  check(`${tag} the song renders`, a2.status === 200, a2.status);
  await until(() => page.$$('#history .h').then((h) => h.length === 2), 5000);
  check(`${tag} sung stretches are marked`, (await page.$$('#pitch .sb')).length >= 1 && (await page.$$('#pitch text.w.sg')).length >= 4);
  check(`${tag} "Daisy, Daisy" is two words`, (await page.$$eval('#pitch text.w', (ts) => ts.filter((t) => t.textContent.toLowerCase() === 'daisy').length)) === 2);
  await page.$eval('#audio', (a) => a.pause());
  await shot(page, `tract-${size}`);

  // nothing wider than the screen, even with a long line that scrolls inside its own box
  let sw = await sideways(page);
  check(`${tag} nothing wider than the screen`, sw.sw <= sw.iw, `${sw.sw} > ${sw.iw}: ${await wide(page)}`);
  const scrolls = await page.$eval('#pitch .sc', (s) => s.scrollWidth > s.clientWidth);
  check(`${tag} a long pitch line scrolls in its own box`, scrolls || size === 'pc');

  // this visit's list: the older one plays again
  const firstUrl = await page.$eval('#history li:last-child .h', (b) => b.dataset.id);
  await page.click('#history li:last-child .h');
  check(`${tag} the list plays an older render again`, await until(() => page.$eval('#audio', (a) => !a.paused), 4000) &&
    (await page.$eval('#result .said', (p) => p.textContent)) === LINE &&
    (await page.$eval('#history li:last-child .h', (b) => b.getAttribute('aria-current'))) === 'true', firstUrl);
  await page.$eval('#audio', (a) => a.pause());

  // a song that cannot be sung: its line and column, the line itself with a caret under the place
  await page.fill('#text', BAD_SONG);
  const a3 = await speak(page);
  check(`${tag} the server refuses the song with its place`, a3.status === 400 && a3.body.line === 3 && a3.body.column === 9, JSON.stringify(a3.body));
  await page.waitForSelector('#fault:not([hidden])', { timeout: 5000 });
  const f = await page.evaluate(() => ({ h: document.querySelector('#fault .f-h').textContent, x: document.querySelector('#fault .f-x').textContent, m: document.querySelector('#fault .f-m').textContent }));
  const [l1, l2] = f.x.split('\n');
  check(`${tag} the song error says line 3, column 9`, /Song error · line 3, column 9/.test(f.h), f.h);
  check(`${tag} the caret is under the place`, l1 === 'day(G3) hold(C3 D3)' && l1[l2.indexOf('^')] === 'h', JSON.stringify(f.x));
  check(`${tag} the error says what to do, without its place again`, /hold.*1 syllable but 2 notes/.test(f.m) && !/^line \d/.test(f.m), f.m);
  check(`${tag} SPEAK is back after an error`, !(await page.$eval('#speak', (b) => b.disabled)));
  await page.click('#cheat summary');
  check(`${tag} the song format unfolds`, await page.$eval('#cheat', (d) => d.open) && (await page.$$('#cheat .cheat dt')).length >= 8);
  await shot(page, `tract-${size}-error`);
  sw = await sideways(page);
  check(`${tag} nothing wider than the screen with the error and the fold open`, sw.sw <= sw.iw, `${sw.sw} > ${sw.iw}: ${await wide(page)}`);
  await page.fill('#text', LINE);
  check(`${tag} the error goes when an example is tapped or a new line is spoken`, await (async () => { await page.click('#examples .chip[data-i="0"]'); return page.$eval('#fault', (e) => e.hidden); })());

  // too long: the server's 413 is shown
  await page.$eval('#text', (t) => { t.value = 'a '.repeat(500) + 'b'; t.dispatchEvent(new Event('input')); });
  check(`${tag} the counter marks a full box`, await page.$eval('#count', (c) => c.classList.contains('full') && c.textContent === '1001 / 1000'));
  const a4 = await speak(page);
  check(`${tag} too long is said as such`, a4.status === 413 && /Too long/.test(await page.textContent('#fault .f-h')), a4.status);

  // busy: five renders ahead (one rendering, four waiting) and the sixth gets a 503
  await page.fill('#text', 'One more.');
  await page.evaluate(() => { window.__ahead = Array.from({ length: 5 }, (_, i) => fetch('/api/plan', { method: 'POST', body: JSON.stringify({ text: 'Ahead number ' + i + '.' }) }).then((r) => r.status)); });
  await sleep(150);
  const a5 = await speak(page);
  check(`${tag} a full line is said as busy`, a5.status === 503 && /Busy/.test(await page.textContent('#fault .f-h')), a5.status);
  const ahead = await page.evaluate(() => Promise.all(window.__ahead));
  check(`${tag} the five ahead were all rendered`, ahead.every((s) => s === 200), ahead);

  // touch: every control is a finger's size on a phone
  if (size === 'phone') {
    const small = await page.evaluate(() => [...document.querySelectorAll('#speak, .chip, #play, #dl, #cheat summary, .h')].map((e) => [e.id || e.className, e.getBoundingClientRect().height]).filter((x) => x[1] < 44));
    check(`${tag} controls are 44 px tall or more`, !small.length, JSON.stringify(small));
    const fs16 = await page.$eval('#text', (t) => parseFloat(getComputedStyle(t).fontSize));
    check(`${tag} the box's text is 16 px (no zoom on focus)`, fs16 >= 16, fs16);
  }

  check(`${tag} no script error, no failed request (bar the strip's health call and the refused renders)`, !seen.errors.length, seen.errors.join(' | '));
  check(`${tag} every request went to the page's own host`, !seen.away.length, seen.away.join(' '));
  await ctx.close();
}

function atobLen(b64) { return Buffer.from(b64, 'base64').length; }

(async () => {
  fs.mkdirSync(SHOTS, { recursive: true });
  const browser = await chromium.launch({ args: ['--autoplay-policy=user-gesture-required'] });
  try {
    for (const s of SIZES) await run(browser, s);
  } catch (e) {
    check('the run finished', false, e.stack);
  }
  await browser.close();
  const bad = results.filter((r) => !r[0]);
  console.log(`\n${results.length - bad.length} of ${results.length} passed`);
  process.exit(bad.length ? 1 : 0);
})();
