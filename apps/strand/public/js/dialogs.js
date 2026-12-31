// The dialogs: name and projects, examples, versions, settings, and the file for the printer.
import { $, el, btn, dialog, lamp, toast, twice, ago, num, uid } from './ui.js';
import { api, local } from './store.js';
import { diffLines, diffCounts, unifiedDiff } from './diff.js';
import { bytesOf, save } from './files.js';
import { full } from './simclient.js';
import { tally } from './check.js';
import { clock } from './core/report.js';

const oops = (e) => toast(e.message, { level: 'fault' });

// ------------------------------------------------------------------ projects
export function nameIt(app, title = 'Save this print') {
  return new Promise((ok) => {
    let answer = null; const d = dialog(title, { onclose: () => ok(answer) }), i = el('input', { type: 'text', maxlength: 80, value: app.fileTitle(), 'aria-label': 'Name', placeholder: 'Name' });
    const go = () => { const n = i.value.trim(); if (!n) { i.focus(); return; } answer = n; d.close(); }; i.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); go(); } });
    d.body.append(el('label', { class: 'fld wide' }, i)); d.foot.append(btn('Save', go, 'p-btn')); i.focus(); i.select();
  });
}
export async function projects(app) {
  const d = dialog('Projects', { wide: true }), list = el('div', { class: 'plist' }, el('p', { class: 'k pad', text: 'Loading' })), S = app.S;
  d.body.append(list); d.foot.append(...[btn('New print', () => { d.close(); app.fresh(); }, 'p-btn o'), el('span', { class: 'sp' }), S.project ? btn('Save as another', async () => { d.close(); const n = await nameIt(app, 'Save as another project'); if (n) app.saveProject(n, true); }, 'p-btn o') : null, btn(S.project ? 'Save' : 'Save this print', async () => { d.close(); await app.saveProject(); }, 'p-btn')].filter(Boolean));
  if (!d.foot.querySelectorAll('button')[1]) return; let all; try { all = (await api('projects')).projects; } catch (e) { list.replaceChildren(el('p', { class: 'k pad', text: e.message })); return; }
  const draw = () => list.replaceChildren(...(all.length ? all.map((p) => el('article', { class: 'proj', 'aria-current': S.project === p.id ? 'true' : undefined, 'data-id': p.id }, el('button', { type: 'button', class: 'open', onclick: () => { d.close(); app.openProject(p.id, p.name); } }, p.pic ? el('img', { src: p.pic, alt: '' }) : el('span', { class: 'nopic' }), el('span', { class: 'pt' }, el('b', { text: p.name }), el('span', { class: 'k', text: [p.line, ago(p.savedAt)].filter(Boolean).join(' · ') }))), el('div', { class: 'row' }, btn('Rename', async (e) => { const row = e.target.closest('.proj'), i = el('input', { type: 'text', value: p.name, maxlength: 80, 'aria-label': 'New name' }), b = row.querySelector('b'); b.replaceWith(i); i.focus(); i.select(); let done = false; const go = async (yes) => { if (done) return; done = true; const n = i.value.trim(); if (yes && n && n !== p.name) try { await api(`projects/${p.id}`, { method: 'PATCH', json: { name: n } }); p.name = n; if (S.project === p.id) app.rename(n); } catch (x) { oops(x); } draw(); }; i.addEventListener('keydown', (x) => { x.stopPropagation(); if (x.key === 'Enter') go(true); if (x.key === 'Escape') { x.preventDefault(); go(false); } }); i.addEventListener('click', (x) => { x.preventDefault(); x.stopPropagation(); }); i.addEventListener('blur', () => go(true)); }, 't'), twice('Delete', 'Delete it?', async () => { try { await api(`projects/${p.id}`, { method: 'DELETE' }); all = all.filter((x) => x !== p); if (S.project === p.id) app.unlink(); draw(); } catch (x) { oops(x); } })))) : [el('p', { class: 'k pad', text: 'Nothing saved yet' })])); draw();
}

// ------------------------------------------------------------------ examples
export async function examples(app) {
  const d = dialog('Examples', { wide: true }), grid = el('div', { class: 'grid' }); d.body.append(el('p', { class: 'say', text: 'Written by hand, with loops. Open one, change the numbers at the top, or ask Claude to.' }), grid); d.foot.remove();
  try { const r = await fetch('/examples/list.json'); for (const x of await r.json()) grid.append(el('button', { type: 'button', class: 'tile', 'data-example': x.id, onclick: async () => { d.close(); try { const t = await (await fetch(`/examples/${x.id}.gcode`)).text(); app.openText(t, { title: x.name, made: 'example' }); } catch (e) { oops(e); } } }, el('img', { src: `/img/e-${x.id}.png`, alt: '', width: 320, height: 240, loading: 'lazy' }), el('b', { text: x.name }), el('span', { text: x.line }))); } catch (e) { oops(e); }
}

// ------------------------------------------------------------------ versions
const BY = { claude: 'Claude', you: 'You', gen: 'Generator', file: 'Opened' };
export function versions(app) {
  const S = app.S, d = dialog('Versions', { wide: true }), list = el('div', { class: 'vlist' }), pre = el('pre', { class: 'diff', hidden: true }); d.body.append(list, pre); d.foot.remove();
  if (!S.versions.length) { list.append(el('p', { class: 'k pad', text: 'No versions yet. One is kept each time Claude writes, or something new takes the place of the program.' })); return; }
  for (const v of S.versions) list.append(el('article', { class: 'ver', 'aria-current': v.id === S.versionId ? 'true' : undefined }, lamp(v.id === S.versionId), el('div', { class: 'pt' }, el('b', { text: v.title || 'Program' }), el('span', { class: 'k', text: [BY[v.by] || v.by, v.line, ago(v.at)].filter(Boolean).join(' · ') })), el('div', { class: 'row' }, v.made === 'gen' ? null : btn('Compare', async () => {
    try { const w = await api(`versions/${v.id}`), a = w.text.split('\n'), b = (S.text || '').split('\n'); if (a.length + b.length > 60000) { pre.textContent = 'Too long to compare.'; } else { const ops = diffLines(a, b), c = diffCounts(ops), t = unifiedDiff(ops); pre.replaceChildren(el('span', { class: 'at', text: c.added + c.removed ? `From this version to the program now: ${c.added} lines more, ${c.removed} lines gone\n` : 'The same as the program now.\n' }), ...t.split('\n').slice(0, 1500).map((l) => el('span', { class: l[0] === '+' ? 'add' : l[0] === '-' ? 'del' : l[0] === '@' ? 'at' : '', text: `${l}\n` }))); } pre.hidden = false; pre.scrollIntoView({ block: 'nearest' }); } catch (e) { oops(e); }
  }, 't'), v.id === S.versionId ? null : btn('Restore', () => { d.close(); app.restore(v.id); }, 't'))));
}

// ------------------------------------------------------------------ settings
export function settings(app) {
  const s = app.settings, st = app.status, d = dialog('Settings'); const put = (o) => { Object.assign(s, o); app.saveSettings(); }; d.foot.remove();
  const pull = (label, value, opts, f, say) => el('div', { class: 'set' }, el('label', { class: 'ctl one' }, el('span', { class: 'c-l', text: label }), el('span', { class: 'pull' }, el('select', { 'data-set': label, onchange: (e) => f(e.target.value) }, ...opts.map(([v, t]) => el('option', { value: v, selected: v === value }, t))))), say ? el('p', { class: 'hint', text: say }) : null);
  const EFF = { low: 'Low: quick', medium: 'Medium', high: 'High', xhigh: 'Extra high: slow', max: 'Max: slowest' };
  const key = el('input', { type: 'password', autocomplete: 'off', spellcheck: 'false', value: local.get('key', '') || '', placeholder: st.serverKey ? 'Plint has one' : 'sk-ant-…', 'aria-label': 'Claude API key', onchange: () => { local.set('key', key.value.trim()); toast(key.value.trim() ? 'The key is kept in this browser' : 'The key is gone from this browser'); } });
  const flip = el('button', { type: 'button', class: 'p-btn sm o sw', 'aria-pressed': String(!s.hideClaude), 'data-set': 'claude', onclick: () => { put({ hideClaude: !s.hideClaude }); paint(); app.applySettings(); } }); const paint = () => { flip.setAttribute('aria-pressed', String(!s.hideClaude)); flip.replaceChildren(lamp(!s.hideClaude), document.createTextNode(s.hideClaude ? 'Off' : 'On')); }; paint();
  const pf = el('div', { class: 'set' }), bambu = () => { const p = app.status.profiles; pf.replaceChildren(el('div', { class: 'ctl one' }, el('span', { class: 'c-l', text: "Bambu's start code" }), btn(p ? 'Fetch again' : 'Fetch it', async (e) => { e.target.disabled = true; e.target.textContent = 'Fetching'; try { app.status.profiles = await api('profiles', { method: 'POST' }); toast("Bambu's profiles are here"); } catch (x) { oops(x); } bambu(); })), el('p', { class: 'hint', text: p ? `From Bambu Studio, fetched ${ago(p.fetched)}. Every file for the printer starts and ends with it.` : 'Needed for the file for the printer. It comes from Bambu Studio on GitHub.' })); }; bambu();
  d.body.append(
    el('div', { class: 'set' }, el('div', { class: 'ctl one' }, el('span', { class: 'c-l', text: 'Claude' }), flip), el('p', { class: 'hint', text: 'Off takes Claude out of the page.' })),
    pull('Model', s.model, st.models.map((m) => [m.id, `${m.label} · $${m.price.in} in, $${m.price.out} out`]), (v) => { put({ model: v }); app.applySettings(); }, 'US dollars for a million tokens. A long program is about 100,000 out.'),
    pull('Effort', s.effort, st.efforts.map((e) => [e, EFF[e] || e]), (v) => { put({ effort: v }); app.applySettings(); }, 'More effort thinks longer and costs more.'),
    el('div', { class: 'set' }, el('label', { class: 'ctl one' }, el('span', { class: 'c-l', text: 'API key' }), el('span', { class: 'fld' }, key)), el('p', { class: 'hint', text: 'Only if you want another one than Plint\'s. It stays in this browser.' })), pf);
}

// ------------------------------------------------------------------ the file for the printer
export async function exporter(app) {
  const d = dialog('File for the printer'), say = el('p', { class: 'say', text: 'Simulating' }); d.body.append(say); const out = await app.settled(); if (!d.el.open) return; say.remove();
  if (!out?.facts) { d.body.append(el('p', { class: 'say', text: 'There is nothing to print yet: the program has a fault or is empty.' })); d.foot.append(btn('See the check', () => { d.close(); app.tab('check'); }, 'p-btn')); return; }
  const f = out.facts, s = out.setup, t = tally(out.findings), fig = (v, u) => num(el('span', { class: 'fig' }), v, u), T = f.time + 422, notes = el('div', { class: 'notes' });
  d.body.append(el('div', { class: 'figs' }, el('div', {}, el('span', { class: 'k', text: 'Time' }), fig(T >= 3600 ? `${Math.floor(T / 3600)}:${String(Math.floor(T % 3600 / 60)).padStart(2, '0')}` : String(Math.round(T / 60)), T >= 3600 ? 'h' : 'min')), el('div', {}, el('span', { class: 'k', text: 'Weight' }), fig(f.grams.toFixed(1), 'g')), el('div', {}, el('span', { class: 'k', text: 'High' }), fig(f.size[2].toFixed(1), 'mm'))),
    el('p', { class: 'say', text: `Load ${s.name}, put in the ${s.nozzle} mm nozzle and the ${{ textured: 'textured PEI plate', smooth: 'smooth PEI plate', cool: 'Cool Plate SuperTack', engineering: 'engineering plate' }[s.plate]}. The time counts the 7 minutes the printer needs to get ready.` }));
  if (t.f) d.body.append(el('div', { class: 'warnbox' }, lamp('alarm'), el('div', {}, el('b', { text: `${t.f} fault${t.f > 1 ? 's' : ''} in the check` }), el('p', { text: out.findings.filter((x) => x.level === 'fault').map((x) => x.title).slice(0, 4).join('. ') + '. Printing it can fail or hurt the printer.' }))));
  d.body.append(notes, el('p', { class: 'hint', text: 'Put the file on a USB stick and pick it on the printer\'s screen, or open it in Bambu Studio and press Print plate. It is made for the P2S only.' }));
  const make = async (format, b) => {
    const was = b.textContent; b.disabled = true; b.textContent = 'Making it';
    try {
      const profiles = await api(`profiles?nozzle=${s.nozzle}&filament=${encodeURIComponent(s.profile)}`), thumbs = { big: bytesOf(app.viewer.capture({ w: 512, h: 512, bed: false, t: 1e12 })), small: bytesOf(app.viewer.capture({ w: 128, h: 128, bed: false, t: 1e12 })) };
      const r = await full.ask({ type: 'export', text: app.S.text, chosen: app.S.chosen, profiles, name: app.fileTitle(), format, thumbs }); save(r.bytes, r.name, r.mime);
      notes.replaceChildren(...r.notes.map((n) => el('p', { text: n }))); toast(`${r.name}, ${(r.bytes.length / 1048576).toFixed(1)} MB`, { action: app.settings.hideClaude ? null : 'Log it', run: () => app.tab('log'), ms: 9000 });
    } catch (e) { if (e.status === 404 && !app.status.profiles) { notes.replaceChildren(el('p', { text: "Bambu's start code is not on Plint yet." }), btn('Fetch it from Bambu Studio', async (x) => { x.target.disabled = true; try { app.status.profiles = await api('profiles', { method: 'POST' }); notes.replaceChildren(); make(format, b); } catch (y) { oops(y); x.target.disabled = false; } }, 'p-btn sm')); } else oops(e); }
    b.disabled = false; b.textContent = was;
  };
  d.foot.append(btn('Plain G-code', (e) => make('gcode', e.currentTarget), 'p-btn o', { 'data-x': 'gcode' }), el('span', { class: 'sp' }), btn('Download', (e) => make('3mf', e.currentTarget), 'p-btn', { 'data-x': '3mf' }));
}
export { clock, uid, $ };
