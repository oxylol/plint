// Run against the live site in a desktop browser (it cannot play the film: no H.264 in Playwright's Chromium):
//   mkdir -p /opt/plint/.scratch/gotaku; docker run --rm -v /opt/plint/apps/tv-gotaku:/app:ro -v /opt/plint/apps/tv-gotaku/test:/t \
//     -v /tmp/plint-sketch/node_modules:/nm:ro -v /opt/plint/.scratch/gotaku:/shots -e NODE_PATH=/nm mcr.microsoft.com/playwright:v1.48.2-jammy node /t/episode.js
const { chromium } = require('playwright');
const fs = require('fs');
const nav = fs.readFileSync('/app/assets/nav.js', 'utf8');
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 960, height: 540 } });
  await ctx.addInitScript(() => { window.PlintTV = { mode: m => console.log('MODE ' + m), playing: x => console.log('PLAYING ' + x), get: k => localStorage.getItem('mock-' + k) || '', put: (k, v) => v ? localStorage.setItem('mock-' + k, v) : localStorage.removeItem('mock-' + k) }; });
  const p = await ctx.newPage();
  p.on('console', m => console.log('  console:', m.text().slice(0, 120))); p.on('dialog', d => console.log('DIALOG', d.type()));
  p.on('framenavigated', f => { if (f === p.mainFrame()) console.log('NAV', f.url().slice(0, 90)); }); p.on('load', () => p.evaluate(nav).catch(e => console.log('inject', e.message)));
  const ring = () => p.evaluate(() => { const e = document.querySelector('.plint-ring'); return e ? e.tagName + ' ' + (e.getAttribute('aria-label') || e.innerText || '').slice(0, 30) : 'none'; });
  await p.goto('https://gotaku.to/title/a5c0j6?ep=7&track=sub', { waitUntil: 'networkidle', timeout: 45000 });
  await p.waitForTimeout(1500);
  console.log('direct visit: url', p.url().slice(0, 60), 'ring', await ring(), 'iframe', await p.$eval('iframe', f => f.src + ' | ' + f.dataset.plintSrc.slice(0, 50)));
  await p.screenshot({ path: '/shots/w-direct.png' });
  await p.evaluate(() => __plint.key('ok', 0)); await p.waitForTimeout(3000);
  console.log('after OK:', p.url().slice(0, 60));
  await p.evaluate(() => __plint.key('right', 0)).catch(e => console.log('player key err', e.message));
  await p.goBack({ waitUntil: 'networkidle' }); await p.waitForTimeout(2000);
  console.log('after back:', p.url().slice(0, 70), 'ring', await ring());
  await p.screenshot({ path: '/shots/w-back.png' });
  for (const k of ['down', 'down', 'ok']) { await p.evaluate(k => __plint.key(k, 0), k); await p.waitForTimeout(300); console.log(k, await ring().catch(() => '-'), p.url().slice(0, 70)); }
  for (let i = 0; i < 10; i++) { await p.waitForTimeout(1000); console.log(i, p.url().slice(0, 50), await p.evaluate(() => [...document.querySelectorAll('iframe')].map(f => f.src.slice(30, 50) + '|' + (f.dataset.plintSrc || '').slice(30, 50)).join(' ') + ' ok=' + localStorage.getItem('mock-plint-ok')).catch(e => e.message.slice(0, 50))); }
  await b.close();
})();
