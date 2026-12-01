// Tract · browser checks of the page at two sizes (phone 390x844, PC 1440x900), against a scratch tract-serve:
// never the live one. Type, SPEAK, the stepped indicator, the pitch line there before the sound, the figures against
// the server's own answer, the sound played with Web Audio as it arrives (starting before the render has ended, the
// play head moving while more comes), pausing, jumping, the EFFECT switch (which channel is heard, with no new
// request, while it plays and afterwards, and remembered), both WAV downloads against the stream's two channels,
// the examples, a song error with its line and column, busy and too long, this visit's list, a server slower than
// it plays, a server that stalls, a render cut short, a browser that cannot read an answer as it arrives, a context
// at another rate, the iPhone's loop of silence, nothing wider than the screen, touch targets. Screenshots to /shots.
//
//   cd /opt/plint                                                  (or the worktree)
//   HOST=127.0.0.1 PORT=5281 TRACT_SITE=$PWD/apps/tract/site TRACT_DEV_THEME=$PWD/theme TRACT_STANDIN_MS=400 \
//     /mnt/storage/plint/tract/target-serve/debug/tract-serve &    (TRACT_DEV_THEME slips the theme in as Caddy does)
//   docker run --rm --network host -v "$PWD/apps/tract/test":/t:ro -v /tmp/plint-sketch/node_modules:/nm:ro \
//     -v /mnt/storage/plint/tract/shots:/shots -e NODE_PATH=/nm mcr.microsoft.com/playwright:v1.48.2-jammy node /t/page.js
//   kill %1
//
// The server is built with the stand-in voice: `cargo build -p tract-serve --no-default-features --features standin`
// (CARGO_TARGET_DIR as above). TRACT_STANDIN_MS makes each render wait before its first sample, long enough to see
// the indicator and to fill the line for the busy check; the marks the stand-in takes out of a text
// (<standin-rtf=…>, <standin-stall=…>, <standin-panic-mid>: crates/serve/src/standin.rs) make single renders slow,
// stall or fail, and its "effect" is a 1 kHz tone on the hum, which is how these checks hear which channel plays.
// Against the real voice (VOICE=real) the checks that need those marks are left out and the timing is printed.
// /tmp/plint-sketch/node_modules holds playwright 1.48.2 (if /tmp was emptied: npm i playwright@1.48.2 in any
// folder and mount its node_modules instead). SIZES=phone or SIZES=pc picks one size; BASE and SHOTS move them.
// The one request expected to fail is /_plint/health: the Plint strip asks Uptime Kuma for it through Caddy.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const http = require('http');

const BASE = process.env.BASE || 'http://127.0.0.1:5281';
const SHOTS = process.env.SHOTS || '/shots';
const SIZES = (process.env.SIZES || 'phone,pc').split(',');
const REAL = process.env.VOICE === 'real';
const VIEW = {
  phone: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
  pc: { viewport: { width: 1440, height: 900 } },
};
const LINE = 'There are no strings on me. Everyone creates the thing they dread.';
const LONG = 'Everyone creates the thing they dread. Men of peace create engines of war. Invaders create avengers.';
const BAD_SONG = 'Hello.\n<sing tempo=90>\nday(G3) hold(C3 D3)\n</sing>';
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const until = async (f, ms = 10000) => { const t0 = Date.now(); for (;;) { if (await f()) return true; if (Date.now() - t0 > ms) return false; await sleep(40); } };

const results = [];
const check = (name, ok, detail) => { results.push([!!ok, name]); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${!ok && detail != null ? '  — ' + String(detail).slice(0, 300) : ''}`); };
const shot = (page, name, full = true) => page.screenshot({ path: path.join(SHOTS, name + '.png'), fullPage: full });
const expected = (u) => /\/_plint\/health/.test(u || '') || /\/api\/say/.test(u || '');

async function open(browser, size, more = {}, init = null) {
  const ctx = await browser.newContext({ ...VIEW[size], reducedMotion: 'reduce', acceptDownloads: true, ...more });
  const page = await ctx.newPage();
  if (init) await page.addInitScript(init);
  const seen = { errors: [], away: [], says: 0 };
  page.on('console', (m) => { if (m.type() === 'error' && !expected((m.location() || {}).url)) seen.errors.push(m.text()); });
  page.on('pageerror', (e) => seen.errors.push('pageerror: ' + e.message));
  page.on('request', (r) => { const u = r.url(); if (u.includes('/api/')) seen.says++; if (!u.startsWith(BASE + '/') && !/^(blob|data):/.test(u)) seen.away.push(u); });
  page.on('response', (r) => { if (r.status() >= 400 && !expected(r.url())) seen.errors.push(r.status() + ' ' + r.url()); });
  await page.goto(BASE + '/');
  await page.waitForSelector('#examples .chip');
  return { ctx, page, seen };
}

// a stream's body in its parts: the first line, the PCM, the last line (null if it was cut)
function parts(buf) {
  const nl = buf.indexOf(10), first = JSON.parse(buf.slice(0, nl).toString());
  const want = first.frames * 4, rest = buf.slice(nl + 1), pcm = rest.slice(0, want);
  let last = null;
  try { last = JSON.parse(rest.slice(want).toString()); } catch (e) {}
  return { first, pcm, last };
}
const channel = (pcm, ch) => { const out = Buffer.alloc(pcm.length / 2); for (let i = 0, o = 0; i < pcm.length; i += 4, o += 2) pcm.copy(out, o, i + ch * 2, i + ch * 2 + 2); return out; };
// the same stream, asked for from here
const streamOf = (text) => new Promise((ok, no) => {
  const req = http.request(BASE + '/api/say?stream=1', { method: 'POST', headers: { 'content-type': 'application/json' } }, (res) => {
    const got = []; res.on('data', (c) => got.push(c)); res.on('end', () => ok(parts(Buffer.concat(got))));
  });
  req.on('error', no); req.end(JSON.stringify({ text }));
});

// SPEAK: the answer's head as soon as it is there; `whole()` waits for its end
async function speak(page) {
  const text = await page.$eval('#text', (t) => t.value);
  const [resp] = await Promise.all([page.waitForResponse((r) => r.url().includes('/api/say'), { timeout: 30000 }), page.click('#speak')]);
  const status = resp.status();
  const whole = async () => {
    const buf = await resp.body().catch(() => null);
    if (status !== 200) { try { return JSON.parse(buf.toString()); } catch (e) { return null; } }
    // the browser does not always keep a streamed body for us: the same text gives the same sound again
    // (`again`: its times are those of this second render, not the page's)
    if (buf) return parts(buf);
    console.log('      (the browser kept no body for this stream; asked the server again)');
    return { ...(await streamOf(text)), again: true };
  };
  return { status, whole };
}
const say = async (page, text) => { await page.fill('#text', text); return speak(page); };
// the Render figure is the answer's own time (or near it, if the answer had to be asked for again)
// (the real voice on a busy box takes a different time each time: then only that there is a figure)
const took = (fig, a) => !a.again ? fig === (a.last.render_ms / 1000).toFixed(2) : REAL ? fig > 0 : Math.abs(fig * 1000 - a.last.render_ms) < 300;
const look = (page) => page.evaluate(() => window.tract.look());
const idle = (page, ms = 20000) => until(() => page.$eval('#speak', (b) => !b.disabled), ms);
// what comes out of the speakers: how much of the stand-in's 1 kHz tone (its "effect"), and how loud
const heard = (page) => page.evaluate(() => {
  const au = window.tract.audio();
  if (!au) return { tone: -1, rms: -1 };
  const n = au.tap.fftSize, b = new Float32Array(n), w = 2 * Math.PI * 1000 / au.ctx.sampleRate;
  au.tap.getFloatTimeDomainData(b);
  let re = 0, im = 0, e = 0;
  for (let i = 0; i < n; i++) { const h = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)); re += b[i] * h * Math.cos(w * i); im += b[i] * h * Math.sin(w * i); e += b[i] * b[i]; }
  return { tone: 4 * Math.hypot(re, im) / n, rms: Math.sqrt(e / n), end: au.end.gain.value };
});
const wet = (h) => h.tone > 0.012, dry = (h) => h.tone >= 0 && h.tone < 0.004;
const playing = (page, ms = 6000) => until(async () => { const l = await look(page); return l && l.state === 'running' && l.pos > 0.1; }, ms);
// with the real voice a short line may have played out while its render was awaited: start it again
const again = async (page) => { const l = await look(page); if (l.state === 'idle' || l.pos > l.total - 2.5) { if (l.state !== 'idle') await page.click('#play'); await page.$eval('#pitch .sc', (s) => { s.scrollLeft = 0; }); await page.click('#pitch .sc', { position: { x: 2, y: 30 } }); await page.click('#play'); await playing(page); } };
const figs = (page) => page.evaluate(() => ['f-aud', 'f-fst', 'f-ren', 'f-rtf'].map((id) => { const e = document.getElementById(id); return (e.dataset.k || e.textContent).split('|')[0].trim(); }));
const sideways = (page) => page.evaluate(() => ({ sw: document.documentElement.scrollWidth, iw: innerWidth }));
const wide = (page) => page.evaluate(() => [...document.querySelectorAll('body *')].filter((e) => {
  const r = e.getBoundingClientRect(); return r.width && r.right > innerWidth + 0.5 && !e.closest('.sc') && getComputedStyle(e).position !== 'fixed';
}).slice(0, 4).map((e) => e.tagName.toLowerCase() + '.' + e.className).join(' | '));
const headX = (page) => page.$eval('#pitch .ph', (l) => +((l.getAttribute('transform') || '').match(/translate\((\d+)/) || [0, 0])[1]);

async function run(browser, size) {
  const tag = `[${size}]`;
  const { ctx, page, seen } = await open(browser, size);

  // the theme is on and the strip sits in the page's header
  const lk = await page.evaluate(() => ({ bg: getComputedStyle(document.body).backgroundColor, font: getComputedStyle(document.body).fontFamily }));
  check(`${tag} the theme is on (ground and Geist Mono)`, lk.bg === 'rgb(15, 14, 17)' && /Geist Mono/.test(lk.font), JSON.stringify(lk));
  check(`${tag} the Plint strip is in the header`, await until(() => page.$('header.tr-head #plint-pill').then(Boolean), 3000));
  check(`${tag} the Cyrillic twin is in the subtitle`, /ТРАКТ/.test(await page.textContent('.tr-head .sub')));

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

  // speak: the stepped indicator and, at once, the pitch line with its words, before any sound has come
  const s1 = await speak(page);
  check(`${tag} the server answers with a stream`, s1.status === 200, s1.status);
  const scanning = await until(() => page.$('#state.on .scan i').then(Boolean), 3000);
  check(`${tag} a stepped indicator while it renders`, scanning && (await page.$$('#state .scan i')).length === 12);
  check(`${tag} SPEAK is off while it renders`, await page.$eval('#speak', (b) => b.disabled));
  await page.waitForSelector('#pitch svg', { timeout: 10000 });
  const early = await page.evaluate(() => ({ ...window.tract.look(), words: document.querySelectorAll('#pitch text.w').length, wav: document.getElementById('dl').getAttribute('aria-disabled') }));
  if (!REAL) check(`${tag} the pitch line and its words are there before the first sound`, early.arrived === 0 && early.state === 'waiting' && early.words > 5, JSON.stringify(early));
  check(`${tag} the WAV waits for the whole render`, early.wav === 'true' || early.done, early.wav);
  if (size === 'phone') await shot(page, 'tract-phone-rendering', false);
  const a1 = await s1.whole();
  check(`${tag} the stream is the plan, the announced frames and the last line`, a1 && a1.pcm.length === a1.first.frames * 4 && a1.first.channels === 2 && a1.last && a1.last.render_ms >= 0, a1 && JSON.stringify([a1.pcm.length, a1.first.frames, a1.last]));
  check(`${tag} the indicator goes when it is done`, await until(() => page.$eval('#state', (s) => !s.classList.contains('on') && s.textContent === ''), 20000));

  // the figures say what the server said, and when the sound began
  const f = await figs(page), l1 = await look(page);
  const want = [(a1.first.duration_ms / 1000).toFixed(2), (l1.first / 1000).toFixed(2), (a1.last.render_ms / 1000).toFixed(2), (a1.last.render_ms / a1.first.duration_ms).toFixed(2)];
  check(`${tag} audio, first sound, render time and real-time factor match the answer`, f[0] === want[0] && f[1] === want[1] && took(f[2], a1) && (a1.again || f[3] === want[3]) && f[3] === (f[2] * 1000 / a1.first.duration_ms).toFixed(2), JSON.stringify([f, want]));
  check(`${tag} the first sound came within a second of SPEAK`, REAL ? l1.first > 0 : l1.first > 380 && l1.first < 1000, l1.first);
  check(`${tag} the figures are dot-matrix`, await page.$eval('#f-aud', (e) => e.classList.contains('p-num') && /Doto/.test(getComputedStyle(e).fontFamily)));
  check(`${tag} the context runs at the render's rate, nothing resampled`, l1.rate === 44100 && l1.context === 'running', JSON.stringify(l1));

  // the sound: playing by itself, and it pauses and plays again
  check(`${tag} it plays by itself after SPEAK`, l1.first > 0 && (REAL || await playing(page)), JSON.stringify(await look(page)));
  await again(page);
  check(`${tag} the button says PAUSE while it plays`, (await page.textContent('#play .lb')) === 'Pause');
  check(`${tag} the playhead walks along`, await until(async () => (await headX(page)) > 0, 3000));
  await page.click('#play');
  check(`${tag} PAUSE pauses`, (await look(page)).state === 'idle' && (await page.textContent('#play .lb')) === 'Play');
  const tPaused = (await look(page)).pos;
  await sleep(250);
  const quiet = await heard(page);
  check(`${tag} paused is silent and stays put`, (await look(page)).pos === tPaused && quiet.rms < 0.0005, JSON.stringify(quiet));
  await page.click('#play');
  check(`${tag} PLAY goes on from there`, await until(async () => { const l = await look(page); return l.state === 'running' && l.pos > tPaused + 0.05; }, 3000));

  // a tap on the pitch line moves the play head there, and it goes on playing
  const box = await page.$eval('#pitch .sc', (s) => ({ pps: +s.dataset.pps, left: s.scrollLeft }));
  await page.click('#pitch .sc', { position: { x: 40, y: 30 } });
  const jumped = (40 + box.left) / box.pps;
  check(`${tag} a tap on the pitch line jumps there and plays on`, await until(async () => { const l = await look(page); return l.state === 'running' && l.pos >= jumped && l.pos < jumped + 0.6; }, 2000), JSON.stringify([jumped, await look(page)]));

  // EFFECT: on at first, and it flips what is heard at once, with no new request
  await again(page);
  const before = seen.says;
  check(`${tag} EFFECT is a switch, on at first`, await page.$eval('#fx', (b) => b.getAttribute('role') === 'switch' && b.getAttribute('aria-checked') === 'true' && /Effect\s*On/i.test(b.textContent) && !b.classList.contains('o') && !b.querySelector('.p-blk').classList.contains('off')));
  await until(async () => wet(await heard(page)), 1500);
  const h1 = await heard(page);
  await page.click('#fx');
  await sleep(120);
  const h2 = await heard(page), sw2 = await page.$eval('#fx', (b) => [b.getAttribute('aria-checked'), b.textContent.replace(/\s+/g, ' ').trim(), b.classList.contains('o'), b.querySelector('.p-blk').classList.contains('off')]);
  const still = await look(page);
  await page.click('#fx');
  await sleep(120);
  const h3 = await heard(page);
  if (!REAL) check(`${tag} the switch flips the heard channel while it plays: effect, throat, effect`, wet(h1) && dry(h2) && wet(h3) && still.state === 'running', JSON.stringify([h1, h2, h3, still.state]));
  check(`${tag} off is an outline with a hollow lamp`, JSON.stringify(sw2) === JSON.stringify(['false', 'EffectOff', true, true]) || JSON.stringify(sw2) === JSON.stringify(['false', 'Effect Off', true, true]), JSON.stringify(sw2));
  check(`${tag} flipping asked the server for nothing`, seen.says === before, `${seen.says} != ${before}`);

  // both downloads: what the switch says, named for it, and each the stream's own channel
  await until(async () => (await look(page)).state === 'idle', 15000);
  check(`${tag} at the end the button is PLAY and the head is at the end`, (await page.textContent('#play .lb')) === 'Play' && Math.abs((await look(page)).pos - a1.first.frames / 44100) < 0.01, JSON.stringify(await look(page)));
  for (const [on, name, ch] of [[true, 'effect', 1], [false, 'throat', 0]]) {
    if ((await page.$eval('#fx', (b) => b.getAttribute('aria-checked') === 'true')) !== on) await page.click('#fx');
    const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 10000 }), page.click('#dl')]);
    const file = await dl.path(), data = file ? fs.readFileSync(file) : Buffer.alloc(0);
    check(`${tag} WAV with EFFECT ${on ? 'on' : 'off'} downloads as tract-…-${name}.wav`, new RegExp(`^tract-there-are-no-strings-\\d{6}-${name}\\.wav$`).test(dl.suggestedFilename()), dl.suggestedFilename());
    check(`${tag} … a whole 16-bit mono WAV, the stream's ${ch ? 'right' : 'left'} channel to the sample`, data.slice(0, 4).toString() === 'RIFF' && data.readUInt16LE(22) === 1 && data.readUInt16LE(34) === 16 && data.readUInt32LE(24) === 44100 && data.slice(44).equals(channel(a1.pcm, ch)), data.length);
  }
  if (!REAL) check(`${tag} the two downloads differ`, !channel(a1.pcm, 0).equals(channel(a1.pcm, 1)));
  // off now: played again it is the throat alone, and a new visit remembers
  await page.click('#play');
  await playing(page);
  await sleep(150);
  if (!REAL) check(`${tag} played again with the switch off: the throat alone`, dry(await heard(page)) && (await heard(page)).rms >= 0, JSON.stringify(await heard(page)));
  check(`${tag} the switch is kept for the next visit`, (await page.evaluate(() => localStorage.getItem('tract.effect'))) === '0');
  await page.click('#fx');
  await sleep(120);
  if (!REAL) check(`${tag} … and on again after the render is whole: the effect`, wet(await heard(page)), JSON.stringify(await heard(page)));
  check(`${tag} still nothing asked of the server`, seen.says === before, `${seen.says} != ${before}`);
  await page.click('#play');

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
  check(`${tag} five examples`, chips.length === 5);
  await page.click('#examples .chip[data-i="2"]');
  const val = await page.$eval('#text', (t) => t.value);
  const pressed = await page.$$eval('#examples .chip', (cs) => cs.map((c) => c.getAttribute('aria-pressed')));
  check(`${tag} tapping the song fills the box with it`, val.startsWith('<sing tempo=100 time=3/4>') && val.includes('Dai-sy'), val.slice(0, 40));
  check(`${tag} the example in the box is marked`, JSON.stringify(pressed) === JSON.stringify(['false', 'false', 'true', 'false', 'false']), pressed);

  // a song: sung words get their band; the list grows; it plays while the rest is made
  const s2 = await speak(page);
  check(`${tag} the song renders`, s2.status === 200, s2.status);
  check(`${tag} the song plays`, await playing(page, REAL ? 30000 : 6000), JSON.stringify(await look(page)));
  if (REAL) {
    const mid = await look(page);
    console.log(`      real voice, the song: first sound ${Math.round(mid.first)} ms after SPEAK; ${mid.done ? 'the render had ended' : `${mid.have.toFixed(1)} of ${mid.total.toFixed(1)} s had arrived`} when it began`);
  }
  check(`${tag} sung stretches are marked`, (await page.$$('#pitch .sb')).length >= 1 && (await page.$$('#pitch text.w.sg')).length >= 4);
  check(`${tag} "Daisy, Daisy" is two words`, (await page.$$eval('#pitch text.w', (ts) => ts.filter((t) => t.textContent.toLowerCase() === 'daisy').length)) === 2);
  await idle(page, 120000);
  check(`${tag} the list has both`, await until(() => page.$$('#history .h').then((h) => h.length === 2), 5000));
  if (REAL) {
    const end = await look(page), fg = await figs(page);
    console.log(`      real voice, the song: ${fg[0]} s of audio rendered in ${fg[2]} s (${fg[3]} s a second); ${end.under} hold(s), ${Math.round(end.held)} ms held in all`);
  }
  await page.click('#play');
  await sleep(100);
  await shot(page, `tract-${size}`);

  // nothing wider than the screen, even with a long line that scrolls inside its own box
  let sw = await sideways(page);
  check(`${tag} nothing wider than the screen`, sw.sw <= sw.iw, `${sw.sw} > ${sw.iw}: ${await wide(page)}`);
  const scrolls = await page.$eval('#pitch .sc', (s) => s.scrollWidth > s.clientWidth);
  check(`${tag} a long pitch line scrolls in its own box`, scrolls || size === 'pc');

  // this visit's list: the older one plays again
  await page.click('#history li:last-child .h');
  check(`${tag} the list plays an older render again`, (await playing(page)) &&
    (await page.$eval('#result .said', (p) => p.textContent)) === LINE &&
    (await page.$eval('#history li:last-child .h', (b) => b.getAttribute('aria-current'))) === 'true', JSON.stringify(await look(page)));
  check(`${tag} … with its figures, the first sound among them`, JSON.stringify(await figs(page)) === JSON.stringify(f), JSON.stringify(await figs(page)));
  await page.click('#play');

  // a song that cannot be sung: its line and column, the line itself with a caret under the place
  const s3 = await say(page, BAD_SONG), a3 = await s3.whole();
  check(`${tag} the server refuses the song with its place`, s3.status === 400 && a3.line === 3 && a3.column === 9, JSON.stringify(a3));
  await page.waitForSelector('#fault:not([hidden])', { timeout: 5000 });
  const ft = await page.evaluate(() => ({ h: document.querySelector('#fault .f-h').textContent, x: document.querySelector('#fault .f-x').textContent, m: document.querySelector('#fault .f-m').textContent }));
  const [x1, x2] = ft.x.split('\n');
  check(`${tag} the song error says line 3, column 9`, /Song error · line 3, column 9/.test(ft.h), ft.h);
  check(`${tag} the caret is under the place`, x1 === 'day(G3) hold(C3 D3)' && x1[x2.indexOf('^')] === 'h', JSON.stringify(ft.x));
  check(`${tag} the error says what to do, without its place again`, /hold.*1 syllable but 2 notes/.test(ft.m) && !/^line \d/.test(ft.m), ft.m);
  check(`${tag} SPEAK is back after an error`, await idle(page, 3000));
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
  const s4 = await speak(page);
  await idle(page, 3000);
  check(`${tag} too long is said as such`, s4.status === 413 && /Too long/.test(await page.textContent('#fault .f-h')), s4.status);

  if (!REAL) {
    // busy: five renders ahead (one rendering, four waiting) and the sixth gets a 503
    await page.evaluate(() => { window.__ahead = Array.from({ length: 5 }, (_, i) => fetch('/api/plan', { method: 'POST', body: JSON.stringify({ text: 'Ahead number ' + i + '.' }) }).then((r) => r.status)); });
    await sleep(150);
    const s5 = await say(page, 'One more.');
    await idle(page, 3000);
    check(`${tag} a full line is said as busy`, s5.status === 503 && /Busy/.test(await page.textContent('#fault .f-h')), s5.status);
    const ahead = await page.evaluate(() => Promise.all(window.__ahead));
    check(`${tag} the five ahead were all rendered`, ahead.every((s) => s === 200), ahead);
    await streaming(page, tag, size, seen);
  }

  // touch: every control is a finger's size on a phone
  if (size === 'phone') {
    const small = await page.evaluate(() => [...document.querySelectorAll('#speak, .chip, #play, #dl, #fx, #cheat summary, .h')].map((e) => [e.id || e.className, e.getBoundingClientRect().height]).filter((x) => x[1] < 44));
    check(`${tag} controls are 44 px tall or more`, !small.length, JSON.stringify(small));
    const fs16 = await page.$eval('#text', (t) => parseFloat(getComputedStyle(t).fontSize));
    check(`${tag} the box's text is 16 px (no zoom on focus)`, fs16 >= 16, fs16);
  }
  sw = await sideways(page);
  check(`${tag} nothing wider than the screen at the end`, sw.sw <= sw.iw, `${sw.sw} > ${sw.iw}: ${await wide(page)}`);

  check(`${tag} no script error, no failed request (bar the strip's health call and the refused renders)`, !seen.errors.length, seen.errors.join(' | '));
  check(`${tag} every request went to the page's own host`, !seen.away.length, seen.away.join(' '));
  await ctx.close();
}

// the stream as it is made, with renders the stand-in paces, stalls and breaks
async function streaming(page, tag, size, seen) {
  // twice as fast as it plays: the sound starts long before the render has ended and the play head moves on
  const s = await say(page, '<standin-rtf=0.5>' + LONG);
  check(`${tag} [stream] the sound starts`, await playing(page), JSON.stringify(await look(page)));
  const m1 = await look(page), x1 = await headX(page), b1 = await page.$eval('#pitch .bf', (l) => +l.getAttribute('x2'));
  check(`${tag} [stream] … before the render has ended, within a second of SPEAK`, !m1.done && m1.arrived < m1.frames * 0.6 && m1.first < 1000 && (await page.$eval('#speak', (b) => b.disabled)), JSON.stringify(m1));
  check(`${tag} [stream] the WAV is not offered yet, and the note says the rest is being made`, (await page.$eval('#dl', (a) => a.getAttribute('aria-disabled'))) === 'true' && /still being made/i.test(await page.textContent('#note')));
  // the switch, while it is still arriving
  const before = seen.says;
  await page.click('#fx');
  await sleep(120);
  const off = await heard(page);
  await page.click('#fx');
  await sleep(120);
  const on = await heard(page), m2 = await look(page), x2 = await headX(page), b2 = await page.$eval('#pitch .bf', (l) => +l.getAttribute('x2'));
  check(`${tag} [stream] the play head moves while more is still arriving`, !m2.done && m2.arrived > m1.arrived && m2.pos > m1.pos + 0.15 && x2 > x1 && b2 > b1, JSON.stringify([m1.pos, m2.pos, x1, x2, b1, b2, m2.done]));
  check(`${tag} [stream] the switch flips the heard channel while it arrives, with no new request`, dry(off) && wet(on) && seen.says === before, JSON.stringify([off, on, seen.says - before]));
  await shot(page, `tract-${size}-streaming`);
  const a = await s.whole();
  await idle(page);
  const m3 = await look(page), fg = await figs(page);
  check(`${tag} [stream] it played through without a hold`, m3.under === 0 && m3.held === 0 && m3.done && m3.pos > m2.pos + 1, JSON.stringify(m3));
  check(`${tag} [stream] when it is whole: the figures, the WAV, the list`, took(fg[2], a) && (await page.$eval('#dl', (x) => x.getAttribute('aria-disabled'))) === 'false' &&
    (await page.$eval('#history li:first-child .h', (b) => b.getAttribute('aria-current'))) === 'true' && /faster than it plays/i.test(await page.textContent('#note')), JSON.stringify(fg));
  await page.click('#play');

  // slower than it plays: it waits as long as it must at the start, and then never stalls
  const slow = await say(page, '<standin-rtf=1.3>' + LINE);
  check(`${tag} [slow] the sound starts while it is still being made`, (await playing(page, 8000)) && !(await look(page)).done, JSON.stringify(await look(page)));
  await idle(page);
  const sl = await slow.whole();
  check(`${tag} [slow] it plays to the end`, await until(async () => { const l = await look(page); return l.state === 'idle' && l.pos > l.total - 0.01; }, 15000), JSON.stringify(await look(page)));
  // it cannot end before the render does, so it cannot start sooner than that much before
  const n1 = await look(page), needed = sl.last.render_ms - sl.first.duration_ms;
  check(`${tag} [slow] it waited at the start (as long as it had to, and little more) and did not stall in the middle`, n1.under === 0 && n1.held === 0 && n1.first > needed && n1.first < needed + 700, JSON.stringify([n1.first, needed, n1.under, n1.held]));
  check(`${tag} [slow] the note says it was slower`, /slower than it plays/i.test(await page.textContent('#note')));

  // a stall halfway: the sound fades out, waits, says so quietly, and goes on
  const st = await say(page, '<standin-rtf=0.6><standin-stall=2500>' + LONG);
  check(`${tag} [stall] the sound starts`, await playing(page));
  const helds = [];
  const holding = await until(async () => { const l = await look(page); return l.state === 'waiting' && l.under === 1; }, 10000);
  if (holding) { await sleep(120); helds.push(await heard(page)); }
  check(`${tag} [stall] it holds when the sound runs out, faded to silence`, holding && helds[0].rms < 0.0005 && helds[0].end < 0.01, JSON.stringify(helds));
  check(`${tag} [stall] the status says so, quietly`, /waits for the render/i.test(await page.textContent('#state')) && (await page.$eval('#held', (h) => !h.hidden)) && (await page.$eval('#fault', (e) => e.hidden)));
  check(`${tag} [stall] it goes on by itself`, await until(async () => { const l = await look(page); return l.state === 'running' && l.under === 1; }, 10000), JSON.stringify(await look(page)));
  await st.whole();
  check(`${tag} [stall] … and plays to the end with that one hold`, await until(async () => { const l = await look(page); return l.state === 'idle' && l.pos > l.total - 0.01; }, 20000) && (await look(page)).under === 1, JSON.stringify(await look(page)));
  const held = (await look(page)).held;
  check(`${tag} [stall] the note says how long the sound waited`, held > 500 && new RegExp(`the sound waited ${(held / 1000).toFixed(1)} s`).test(await page.textContent('#note')), `${held} / ${await page.textContent('#note')}`);

  // the voice fails halfway: said as a fault, what came still plays, nothing is listed
  const listed = (await page.$$('#history .h')).length;
  const cut = await say(page, '<standin-panic-mid>' + LINE), c = await cut.whole();
  await idle(page);
  check(`${tag} [cut] a render cut short is said as such`, cut.status === 200 && c && c.last === null && /The voice stopped/.test(await page.textContent('#fault .f-h')) && /ended after \d+\.\d of \d+\.\d s/.test(await page.textContent('#fault .f-m')), await page.textContent('#fault'));
  const cl = await look(page);
  check(`${tag} [cut] what came is kept and played, with no WAV and no place in the list`, cl.cut && cl.total > 1 && cl.total < c.first.frames / 44100 - 1 && (cl.state === 'running' || cl.pos > 0) &&
    (await page.$eval('#dl', (x) => x.getAttribute('aria-disabled'))) === 'true' && (await page.$$('#history .h')).length === listed && /Cut short/i.test(await page.textContent('#note')), JSON.stringify(cl));
  check(`${tag} [cut] SPEAK is back`, !(await page.$eval('#speak', (b) => b.disabled)));
  await page.click('#examples .chip[data-i="1"]');
}

// one size is enough for these: other browsers than the one the rest runs in
async function others(browser) {
  // a browser that cannot read an answer as it arrives: the same answer, whole, and then everything as before
  {
    const { ctx, page, seen } = await open(browser, 'pc', {}, () => { Object.defineProperty(Response.prototype, 'body', { get() { return undefined; } }); });
    const s = await say(page, '<standin-rtf=0.5>' + LINE);
    await sleep(700);
    const mid = await look(page);
    check('[whole] without a readable stream nothing is shown or played until the answer is whole', s.status === 200 && mid === null && (await page.$eval('#state', (x) => x.classList.contains('on'))), JSON.stringify(mid));
    check('[whole] then it plays', (await playing(page, 10000)) && (await look(page)).done, JSON.stringify(await look(page)));
    const a = await s.whole(), fg = await figs(page);
    check('[whole] the figures and the list are as ever', fg[0] === (a.first.duration_ms / 1000).toFixed(2) && took(fg[2], a) && (await page.$$('#history .h')).length === 1, JSON.stringify(fg));
    const h1 = await heard(page);
    await page.click('#fx');
    await sleep(120);
    const h2 = await heard(page);
    check('[whole] the switch works there too', wet(h1) && dry(h2), JSON.stringify([h1, h2]));
    check('[whole] no script error', !seen.errors.length, seen.errors.join(' | '));
    await ctx.close();
  }
  // a context that will not run at 44.1 kHz: the sound is resampled, at the right pitch and length
  {
    const { ctx, page, seen } = await open(browser, 'pc', {}, () => { const AC = window.AudioContext; window.AudioContext = function () { return new AC({ sampleRate: 48000 }); }; });
    const s = await say(page, '<standin-rtf=0.5>' + LINE);
    check('[48 kHz] it plays as it arrives', (await playing(page)) && !(await look(page)).done, JSON.stringify(await look(page)));
    await sleep(200);
    const h = await heard(page), l = await look(page), a = await s.whole();
    await idle(page);
    check('[48 kHz] the context is at 48 kHz and the tone is still at 1 kHz', l.rate === 48000 && wet(h), JSON.stringify([l.rate, h]));
    check('[48 kHz] the length is the render\'s', Math.abs((await look(page)).total - a.first.frames / 44100) < 0.001, JSON.stringify(await look(page)));
    check('[48 kHz] it plays to the end without a hold', await until(async () => { const k = await look(page); return k.state === 'idle' && k.pos > k.total - 0.01 && k.under === 0; }, 15000), JSON.stringify(await look(page)));
    check('[48 kHz] no script error', !seen.errors.length, seen.errors.join(' | '));
    await ctx.close();
  }
  // an iPhone (by its name only: this is still Chromium): the loop of silence runs while there is sound to hear
  {
    const ua = 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1';
    const { ctx, page, seen } = await open(browser, 'phone', { userAgent: ua });
    const hush = () => page.$eval('#hush', (a) => ({ paused: a.paused, loop: a.loop, src: (a.getAttribute('src') || '').slice(0, 5), t: a.currentTime }));
    check('[iPhone] the loop of silence is not started before a tap', (await hush()).paused && (await hush()).src === '');
    await say(page, 'There are no strings on me.');
    const early = await hush();
    await playing(page);
    const mid = await hush();
    check('[iPhone] it starts in the tap on SPEAK and runs while the sound plays', !early.paused && early.loop && early.src === 'blob:' && !mid.paused, JSON.stringify([early, mid]));
    check('[iPhone] it stops when the sound has ended', await until(async () => (await look(page)).state === 'idle' && (await hush()).paused, 10000), JSON.stringify(await hush()));
    await page.click('#play');
    check('[iPhone] PLAY starts it again, PAUSE stops it', (await until(async () => !(await hush()).paused, 2000)) && (await page.click('#play'), await until(async () => (await hush()).paused, 2000)));
    check('[iPhone] no script error', !seen.errors.length, seen.errors.join(' | '));
    await ctx.close();
  }
  // the next visit: the switch is as it was left
  {
    const { ctx, page } = await open(browser, 'pc');
    await say(page, 'Hello there.');
    await playing(page);
    await page.click('#fx');
    await page.reload();
    await page.waitForSelector('#examples .chip');
    await say(page, 'Hello there.');
    await playing(page);
    await sleep(150);
    const h = await heard(page);
    check('[next visit] the switch comes back off, and the throat alone is heard', (await page.$eval('#fx', (b) => b.getAttribute('aria-checked'))) === 'false' && dry(h), JSON.stringify(h));
    await ctx.close();
  }
}

(async () => {
  fs.mkdirSync(SHOTS, { recursive: true });
  const browser = await chromium.launch({ args: ['--autoplay-policy=user-gesture-required'] });
  try {
    for (const s of SIZES) await run(browser, s);
    if (!REAL) await others(browser);
  } catch (e) {
    check('the run finished', false, e.stack);
  }
  await browser.close();
  const bad = results.filter((r) => !r[0]);
  console.log(`\n${results.length - bad.length} of ${results.length} passed`);
  process.exit(bad.length ? 1 : 0);
})();
