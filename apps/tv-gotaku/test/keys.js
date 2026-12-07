// Run against the live site in a desktop browser (it cannot play the film: no H.264 in Playwright's Chromium):
//   mkdir -p /opt/plint/.scratch/gotaku; docker run --rm -v /opt/plint/apps/tv-gotaku:/app:ro -v /opt/plint/apps/tv-gotaku/test:/t \
//     -v /tmp/plint-sketch/node_modules:/nm:ro -v /opt/plint/.scratch/gotaku:/shots -e NODE_PATH=/nm mcr.microsoft.com/playwright:v1.48.2-jammy node /t/keys.js
const { chromium } = require('playwright');
const fs = require('fs');
const nav = fs.readFileSync('/app/assets/nav.js', 'utf8');
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 960, height: 540 } });
  await ctx.addInitScript(() => { window.PlintTV = { mode: m => console.log('MODE ' + m), playing: x => {}, get: k => localStorage.getItem('mock-' + k) || '', put: (k, v) => v ? localStorage.setItem('mock-' + k, v) : localStorage.removeItem('mock-' + k) }; });
  const p = await ctx.newPage();
  p.on('console', m => { if (/MODE|rror/.test(m.text())) console.log('  console:', m.text().slice(0, 120)); });
  p.on('framenavigated', f => { if (f === p.mainFrame()) { console.log('NAV', f.url().slice(0, 90)); f.evaluate(nav).catch(() => {}); } });
  await p.goto('https://gotaku.to/', { waitUntil: 'networkidle', timeout: 45000 });
  await p.evaluate(nav);
  const ring = () => p.evaluate(() => { const e = document.querySelector('.plint-ring'); if (!e) return 'none'; const r = e.getBoundingClientRect(); return `${e.tagName} ${Math.round(r.x)},${Math.round(r.y)} "${(e.innerText || e.getAttribute('aria-label') || e.placeholder || '').trim().replace(/\s+/g, ' ').slice(0, 40)}"`; });
  const keys = (process.env.KEYS || 'down down right right down down down left up up up right ok').split(' ');
  let i = 0;
  for (const k of keys) {
    const t = Date.now();
    await p.evaluate(k => __plint.key(k, 0), k).catch(e => console.log('ERR', e.message));
    await p.waitForTimeout(k === 'ok' ? 4000 : 250);
    console.log(k.padEnd(5), String(Date.now() - t).padStart(5) + 'ms', await ring().catch(() => '?'));
    await p.screenshot({ path: `/shots/k${String(i++).padStart(2, '0')}-${k}.png` });
  }
  console.log('END', p.url());
  await b.close();
})();
