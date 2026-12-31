// Draws the pictures of the designs (public/img/d-<id>.png) and of the examples (e-<id>.png) from the page itself, so
// that they show what is printed. Run it after a design or an example has changed, against a scratch server:
//   PORT=5399 DATA_DIR=<scratch> THEME_DIR=/opt/plint/theme node server.js
//   docker run --rm --network host -v /tmp/plint-sketch/node_modules:/nm:ro -v "$PWD":/app -e NODE_PATH=/nm \
//     mcr.microsoft.com/playwright:v1.48.2-jammy node /app/scripts/thumbs.cjs [only,these,ids]
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const URL = process.env.URL || 'http://127.0.0.1:5399/', OUT = process.env.OUT || path.join(__dirname, '../public/img'), only = process.argv[2]?.split(',');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: 1200, height: 900 }, deviceScaleFactor: 2 });
  await p.goto(URL); await p.waitForSelector('body.ready', { timeout: 60000 }); fs.mkdirSync(OUT, { recursive: true });
  const list = await p.evaluate(async () => { const { DESIGNS } = await import('/js/gen/index.js'); const ex = await (await fetch('/examples/list.json')).json(); return [...DESIGNS.map((d) => ['d', d.id]), ...ex.map((x) => ['e', x.id])]; });
  for (const [k, id] of list) {
    if (only && !only.includes(id)) continue;
    const url = await p.evaluate(async ([kind, name]) => {
      const { full } = await import('/js/simclient.js'); const chosen = { material: 'PLA', nozzle: 0.4, plate: 'textured' };
      const o = await full.ask(kind === 'd' ? { type: 'generate', design: name, params: {}, chosen } : { type: 'program', text: await (await fetch(`/examples/${name}.gcode`)).text(), chosen }); const v = window.strand.viewer;
      v.moved = false; v.setData(o.view, o.setup); return v.capture({ w: 480, h: 360, bed: false, t: 1e12, zoom: 1 });
    }, [k, id]);
    const f = path.join(OUT, `${k}-${id}.png`); fs.writeFileSync(f, Buffer.from(url.slice(url.indexOf(',') + 1), 'base64')); console.log(path.basename(f), fs.statSync(f).size);
  }
  await b.close();
})();
