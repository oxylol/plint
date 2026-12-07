// node cdp.js "<js>": evaluate in the page on the stick (adb-forwarded to 127.0.0.1:9333 by stick.sh conn).
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.connectOverCDP('http://127.0.0.1:9333');
  const p = b.contexts()[0].pages()[0];
  console.log('URL', p.url());
  const r = await p.evaluate(process.argv[2] || 'document.title');
  console.log(typeof r === 'string' ? r : JSON.stringify(r, null, 1));
  if (process.env.SHOT) await p.screenshot({ path: '/shots/' + process.env.SHOT + '.png' });
  process.exit(0);
})().catch(e => { console.log('ERR', e.message); process.exit(1); });
