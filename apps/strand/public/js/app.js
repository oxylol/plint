// Strand's page: holds the print that is open, and ties the controls, the editor, the 3D view, the simulator and Claude.
import { $, $$, el, toast, uid, mobile, esc, num } from './ui.js';
import { api, local, big } from './store.js';
import { full, quick } from './simclient.js';
import { Viewer } from './viewer.js';
import { Player, hms } from './player.js';
import { Editor } from './editor.js';
import { GeneratorUI } from './generator-ui.js';
import { Claude, Talk } from './claude.js';
import { renderCheck, tally } from './check.js';
import { PrintLog, picture } from './log.js';
import { byId } from './gen/index.js';
import { parsePrintLine } from './core/gcode.js';
import { PLATES } from './core/machine.js';
import { applyEdits } from './edit.js';
import { diffLines, diffCounts, unifiedDiff, changedRanges } from './diff.js';
import { shrink, thumb, grey, toB64, fromB64, b64File } from './files.js';
import * as dialogs from './dialogs.js';

const blank = () => ({ v: 1, name: 'Untitled', title: '', project: null, saved: true, text: null, made: 'gen', gen: { design: 'vase', params: {} }, chosen: { material: 'PLA', nozzle: 0.4, plate: 'textured' }, image: null, mesh: null, versions: [], versionId: null });
const LONG = 60_000;   // letters of program that go with a message to Claude whole

const app = window.strand = { S: blank(), out: null, status: null, settings: { model: '', effort: 'high', hideClaude: false } };
const isGen = () => app.S.made === 'gen';
const hash = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return `${s.length}.${h >>> 0}`; };

// ------------------------------------------------------------------ simulate and show
let seq = 0, applied = 0, waits = 0, settled = Promise.resolve(null);
function job() { const S = app.S; if (!isGen()) return { type: 'program', text: S.text || '', chosen: S.chosen }; const d = S.gen.design; return { type: 'generate', design: d, chosen: S.chosen, params: { ...S.gen.params[d], ...(d === 'picture' ? { image: app.pixels } : {}), ...(d === 'model' ? { mesh: S.mesh } : {}) } }; }
function live() {
  if (!isGen() || app.S.gen.design === 'model') return; const my = ++seq;
  quick.latest('sim', { ...job(), quick: true }).then((o) => { if (o && my > applied) { applied = my; put(o); } }).catch(() => {});
}
/** the whole simulation. Gives its result, or null when something newer took its place */
function simulate({ refit = false, keepTime = false } = {}) {
  const my = ++seq; waits++; veil(true); if (refit) { app.viewer.moved = false; app.viewer.refit = true; }
  const p = full.latest('sim', job()).then((o) => { if (!o || my < applied || my !== seq) return null; applied = my; if (isGen()) { app.S.text = o.text; app.S.gen.notes = o.notes; } put(o, keepTime); return o; }).catch((e) => { if (my === seq) { app.out = null; app.viewer.setData(null); app.player.fresh(); report(null, e.message); } throw e; }).finally(() => { if (!--waits) veil(false); });
  settled = p.catch(() => null); return p;
}
app.settled = async () => { flushEdit(); let r; do { r = settled; await r; } while (r !== settled); return app.out?.facts ? app.out : null; };
let veilT = 0; function veil(on) { clearTimeout(veilT); const v = $('#veil'); if (on) veilT = setTimeout(() => { $('#veilText').textContent = 'Simulating'; v.hidden = false; }, 350); else v.hidden = true; }

function put(o, keepTime) {
  const t = app.player.t; app.setup = o.setup; app.viewer.setData(o.view, o.setup); if (keepTime && t < o.view.total) app.player.go(t, true); else app.player.fresh(); scale(app.viewer.scale); unpick(); app.lineShown = 0; if (keepTime && editor?.cm.hasFocus() && !editor.selection()) lineAt(editor.cm.getCursor().line + 1);
  if (o.quick) { facts({ quick: true, time: o.view.total }); return; }
  app.out = o; report(o); if (isGen()) app.gen.notes(o.notes || []); codeText();
}
function report(o, error) {
  const list = o?.findings || [], t = tally(list), marks = []; for (const f of list) if (f.level !== 'note') for (const p of f.places) if (p.x !== undefined && (p.x || p.y) && marks.length < 240) marks.push({ ...p, level: f.level, f });
  app.viewer.setFaults(marks); const st = error || t.f ? 'alarm' : t.w ? '' : 'off'; for (const i of ['#checkLamp', '#footLamp']) $(i).className = `p-blk ${st}`;
  facts(o?.facts, error || t.text, error ? 'bad' : t.f ? 'bad' : ''); if (!$('#check').hidden) check(); if (error) toast(error, { level: 'fault' });
  editor?.issues(list.filter((f) => f.level !== 'note' || f.id === 'code').flatMap((f) => f.places.filter((p) => p.line).slice(0, 60).map((p) => ({ line: p.line, level: f.level, text: `${f.title}${f.text ? `. ${f.text}` : ''}` })))); codeFacts();
}
function check() { renderCheck($('#check'), app.out, { place: (p, f) => goPlace(p, f), layer: (t) => { app.player.stop(); app.player.go(t); look(); } }); }
function facts(f, text, cls = '') {
  const box = $('#facts'); if (!box.children.length) box.append(...['time', 'grams', 'size', 'flow'].map((k) => el('div', { class: 'fact', 'data-f': k }, el('span', { class: 'k', text: { time: 'Time', grams: 'Weight', size: 'Size', flow: 'Most a second' }[k] }), el('b'))), el('button', { type: 'button', class: 'state', id: 'state', onclick: () => app.tab('check') }));
  const set = (k, v, u) => { const b = $(`[data-f="${k}"] b`, box); if (v === null) b.textContent = '–'; else { b.innerHTML = `${esc(v)}${u ? `<sub>${esc(u)}</sub>` : ''}`; } };
  if (f) { set('time', hms(f.time).replace(/:\d\d$/, (x) => (f.time >= 3600 ? '' : x)), f.time >= 3600 ? 'h' : 'min'); } else set('time', null);
  if (f?.quick) return; if (f) { set('grams', f.grams.toFixed(1), 'g'); set('size', f.size.map((v) => Math.round(v)).join('×'), 'mm'); set('flow', f.maxFlow.toFixed(1), 'mm³'); } else for (const k of ['grams', 'size', 'flow']) set(k, null);
  const b = $('#state'); b.className = `state ${cls}`; b.replaceChildren(el('i', { class: `p-blk ${cls ? 'alarm' : ''}` }), el('span', { text: text || '' }));
}
function scale(s) {
  const b = $('#scale'); b.hidden = !s; if (!s) return; if (s.words) b.replaceChildren(...s.words.map(([v, t]) => el('span', {}, el('i', { style: `opacity:${v}` }), t))); else b.replaceChildren(el('span', { text: s.lo.toFixed(s.digits) }), el('i', { class: 'ramp' }), el('span', { text: `${s.hi.toFixed(s.digits)} ${s.unit}` }));
}
// on a phone the picture has a page of its own
const look = () => { if (mobile() && document.body.dataset.tab !== 'gen') app.tab('view'); };

// ------------------------------------------------------------------ what is pointed at
const LIES = ['on the bed', 'on plastic', 'held from the side', 'half over the edge', 'in the air', 'a drop'];
function pointAt(p) {
  if (p?.fault) { goPlace(p.fault, p.fault.f, true); return; }
  if (!p) { unpick(); app.viewer.select(null); return; } app.picked = p; app.viewer.select(p.line);
  const n = (v, d = 1) => +v.toFixed(d), rows = [['Line', p.line.toLocaleString('en-GB')], ['At', `${n(p.x)} · ${n(p.y)} · ${n(p.z, 2)}`], ['Strand', `${n(p.w, 2)} × ${n(p.h, 2)} mm`], ['Speed', `${n(p.speed)} mm/s`], ['Flow', `${n(p.flow)} mm³/s`], ['Fan', `${Math.round(p.fan)} %`], ['Nozzle', `${Math.round(p.temp)} °C`]]; if (!app.out?.view || app.viewer.data === app.out.view) rows.push(['Lies', LIES[p.cls] ?? '']);
  const c = $('#pick'); c.replaceChildren(el('dl', {}, ...rows.flatMap(([a, b]) => [el('dt', { text: a }), el('dd', { text: b })])), el('div', { class: 'row' }, el('button', { type: 'button', class: 't', onclick: () => { app.player.stop(); app.player.go(p.t); } }, 'Play from here'), el('button', { type: 'button', class: 't', onclick: () => { unpick(); app.viewer.select(null); } }, 'Close'))); c.hidden = false;
  if (editor && !$('#code').hidden) editor.go(p.line, false);
}
function unpick() { app.picked = null; $('#pick').hidden = true; app.viewer?.select(null); }
function goPlace(p, f, fromView) {
  look(); if (p.x !== undefined && (p.x || p.y) && !fromView) { const v = app.viewer; v.ctl.target.set(p.x, p.y, p.z); const d = v.cam.position.clone().sub(v.ctl.target).normalize(); v.cam.position.copy(v.ctl.target).addScaledVector(d, 70); v.moved = true; v.ctl.update(); }
  const d = app.viewer.data; if (p.move !== undefined && d?.posT) { app.player.stop(); app.player.go(d.posT[Math.min(d.posT.length - 1, p.move + 1)], true); }
  if (p.line && !mobile()) { if (!$('#code').hidden) editor?.go(p.line, false); } if (fromView && f) toast(`${f.title}${f.text ? `. ${f.text}` : ''}`, { level: f.level === 'fault' ? 'fault' : 'note', ms: 7000 });
}

// ------------------------------------------------------------------ the editor
let editor = null, codeOld = true, editT = 0;
function codeText(keep = true) { codeOld = true; if ($('#code').hidden) return; if (!editor) { editor = new Editor($('#cm'), { onChange: edited, onLine: lineAt, onSelect: selected, onRunTo: runTo }); app.editor = editor; } if (app.writing) return; if (editor.value !== (app.S.text || '')) editor.set(app.S.text || '', keep); codeOld = false; codeFacts(); editor.refresh(); }
function codeFacts() { const t = app.S.text || '', n = t ? t.split('\n').length - (t.endsWith('\n') ? 1 : 0) : 0, m = app.out?.macro && app.out.facts ? ` · ${app.out.facts.moves.toLocaleString('en-GB')} moves` : ''; $('#codeFacts').textContent = `${n.toLocaleString('en-GB')} lines${m}`; }
function edited() { clearTimeout(editT); app.pending = true; const long = (app.S.text || '').length > 1e6; editT = setTimeout(flushEdit, long ? 1200 : 450); if (isGen() || app.S.made !== 'hand') { app.S.made = 'hand'; controls(); } app.S.versionId = null; touch(); }
function flushEdit() { if (!app.pending || !editor) return; clearTimeout(editT); app.pending = false; app.S.text = editor.value; touch(); simulate({ keepTime: true }).catch(() => {}); }
function lineAt(a, b, many) { const v = app.viewer; if (many) { v.select(a, b); return; } const d = v.data; if (!d) return; let has = false; if (a !== app.lineShown) { app.lineShown = a; has = d.line.includes(a); v.select(has ? a : null); } }
function selected(s) { app.sel = s; const n = $('#selNote'); n.hidden = !s; if (s) n.replaceChildren(el('span', { class: 'k', text: s.from === s.to ? `Line ${s.from} goes with your message` : `Lines ${s.from} to ${s.to} go with your message` }), el('button', { type: 'button', class: 't', onclick: () => { editor.clearSelection(); selected(null); app.viewer.select(null); } }, 'Leave out')); }
function runTo(line) { const d = app.viewer.data; if (!d) return; let i = d.posLine.lastIndexOf(line); if (i < 0) { for (i = d.posLine.length - 1; i > 0 && d.posLine[i] > line; i--); } app.player.stop(); app.player.go(d.posT[i], true); editor.run(line, false); }

/** another program takes the place of the one that is open */
async function replace(text, { made, title, by, keepGen = false } = {}) {
  await keep(); const S = app.S; S.text = text; S.made = made; if (title !== undefined) S.title = title; if (!keepGen) S.chosen = { plate: S.chosen.plate, ...pick(parsePrint(text), S.chosen) }; S.versionId = null; touch(); codeText(false);
}
const parsePrint = (text) => { let o = {}; for (const m of (text || '').slice(0, 20000).matchAll(/^\s*;\s*PRINT\b[:\s]*(.*)$/gm)) o = { ...o, ...parsePrintLine(m[1]) }; return o; };
const pick = (p, c) => ({ material: p.material ? String(p.material).toUpperCase() : c.material, nozzle: p.nozzle ?? c.nozzle });
app.openText = async (text, { title, made }) => { await replace(text.replace(/\r\n?/g, '\n'), { made, title }); controls(); simulate({ refit: true }).then(() => { if (!mobile() && made !== 'gen') app.left('code'); }).catch(() => {}); if (mobile()) app.tab('view'); };

// ------------------------------------------------------------------ versions
const label = () => (isGen() ? byId[app.S.gen.design].name : app.S.title || 'Program');
const line = () => { const f = app.out?.facts, s = app.setup; return f && s ? `${s.name}, ${f.timeText}, ${f.grams.toFixed(1)} g` : ''; };
/** keeps the program as it is now; the same program is kept once */
async function keep(by, title) {
  const S = app.S; if (S.versionId || (!S.text && !isGen())) return S.versionId; const id = uid('v'), v = { id, at: new Date().toISOString(), by: by || (isGen() ? 'gen' : S.made === 'claude' ? 'claude' : ['example', 'file'].includes(S.made) ? 'file' : 'you'), title: title || label(), line: line(), made: S.made };
  const g = isGen(), body = { text: g ? null : S.text, made: S.made, title: S.title, gen: { design: S.gen.design, params: { [S.gen.design]: S.gen.params[S.gen.design] || {} } }, chosen: S.chosen, image: g && S.gen.design === 'picture' ? S.image : null, mesh: g && S.gen.design === 'model' ? S.mesh : null };
  S.versions = [v, ...S.versions].slice(0, 80); S.versionId = id; try { await api(`versions/${id}`, { method: 'PUT', json: body }); } catch (e) { S.versions = S.versions.filter((x) => x !== v); S.versionId = null; toast(`This version could not be kept: ${e.message}`, { level: 'fault' }); return null; } touch(); return id;
}
app.restore = async (id) => {
  let w; try { w = await api(`versions/${id}`); } catch (e) { toast(e.message, { level: 'fault' }); return; } await keep(); const S = app.S; S.made = w.made; S.title = w.title; S.text = w.text; S.chosen = w.chosen; if (w.made === 'gen') { S.gen = { design: w.gen.design, params: { ...S.gen.params, ...w.gen.params } }; if (w.image) { S.image = w.image; pixels(); } if (w.mesh) { S.mesh = w.mesh; await loadMesh(); } }
  S.versionId = S.versions.some((v) => v.id === id) ? id : null; touch(); controls(); codeText(false); simulate({ refit: true }).catch(() => {}); look(); toast('Restored');
};

// ------------------------------------------------------------------ the generator
const undo = []; const snap = () => JSON.stringify({ gen: app.S.gen, chosen: app.S.chosen }); let before = null;
const remember = () => { if (before && before !== snap()) { undo.push(before); if (undo.length > 80) undo.shift(); } before = snap(); };
function controls() { const S = app.S; app.gen.render({ design: S.gen.design, params: S.gen.params[S.gen.design] || {}, chosen: S.chosen, setup: app.out && !isGen() ? app.out.setup : null, pristine: isGen(), image: S.image, mesh: S.mesh, notes: isGen() ? S.gen.notes : [], who: S.made }); before = snap(); }
const genOn = {
  params(id, v, isLive) { const S = app.S, d = S.gen.design; (S.gen.params[d] ||= {})[id] = v; if (!isGen()) { touch(); return; } S.versionId = null; if (isLive) { live(); return; } remember(); touch(); simulate().catch(() => {}); },
  design(id) { const S = app.S; S.gen.design = id; if (isGen()) { S.versionId = null; remember(); touch(); controls(); simulate({ refit: true }).catch(() => {}); } else genOn.make(); },
  async make() { await keep(); const S = app.S; S.made = 'gen'; S.title = ''; S.versionId = null; touch(); controls(); simulate({ refit: true }).catch(() => {}); },
  reset() { const S = app.S; S.gen.params[S.gen.design] = {}; if (isGen()) { S.versionId = null; remember(); } touch(); controls(); if (isGen()) simulate({ refit: true }).catch(() => {}); },
  file(kind) { const i = $('#fileOpen'); i.accept = kind === 'image' ? 'image/*' : '.stl,.obj,.3mf'; i.click(); },
  print(ch) {
    const S = app.S; for (const [k, v] of Object.entries(ch)) if (v === null) delete S.chosen[k]; else S.chosen[k] = v; S.versionId = null;
    if (isGen()) { remember(); touch(); controls(); simulate().catch(() => {}); return; }
    // a program that says itself what it is printed with is changed on that line
    if (Object.keys(ch).some((k) => k !== 'plate')) { const L = S.text.split('\n'), i = L.findIndex((l) => /^\s*;\s*PRINT\b/.test(l)), p = i >= 0 ? parsePrintLine(L[i]) : {}; if (ch.material) delete p.first; for (const [k, v] of Object.entries(ch)) if (v === null) delete p[k]; else if (k !== 'plate') p[k] = v; const s = `;PRINT ${Object.entries(p).map(([k, v]) => `${k}=${v}`).join(' ')}`; if (i >= 0) L[i] = s; else L.unshift(s); S.text = L.join('\n'); if (editor && !codeOld) editor.replace(S.text); }
    touch(); simulate().then(controls).catch(() => {});
  },
};
function takeBack() { const p = undo.pop(); if (!p) return; const o = JSON.parse(p); Object.assign(app.S, { gen: o.gen, chosen: o.chosen, versionId: null }); touch(); controls(); if (isGen()) simulate().catch(() => {}); }
function pixels() { const i = app.S.image; app.pixels = i ? { w: i.w, h: i.h, data: fromB64(i.data) } : null; }
async function loadMesh() { const m = app.S.mesh; if (!m || app.meshHere === m.id) return; try { const r = await api(`files/${m.id}`, { raw: true }), buf = await r.arrayBuffer(); await full.ask({ type: 'mesh', id: m.id, name: m.name, buf }, [buf]); app.meshHere = m.id; } catch { toast(`${m.name} is not on Plint any more. Open it again.`, { level: 'fault' }); app.S.mesh = null; } }
full.onrestart = () => { app.meshHere = null; loadMesh(); };

async function openFile(f) {
  const ext = f.name.toLowerCase().split('.').pop(), S = app.S;
  try {
    if (['stl', 'obj', '3mf'].includes(ext)) {
      if (f.size > 110e6) throw new Error('That model is over 110 MB. Make it coarser first.'); veil(true); const id = uid('m'), buf = await f.arrayBuffer(), up = new Blob([buf]); let m; try { m = await full.ask({ type: 'mesh', id, name: f.name, buf }, [buf]); } finally { if (!waits) veil(false); }
      await keep(); S.mesh = m; app.meshHere = id; S.gen.design = 'model'; S.made = 'gen'; S.versionId = null; touch(); app.left('gen'); controls(); simulate({ refit: true }).catch(() => {}); api(`files/${id}`, { method: 'PUT', body: up }).catch((e) => toast(`The model is not kept on Plint: ${e.message}`, { level: 'fault' }));
    } else if (['gcode', 'nc', 'txt', 'g'].includes(ext)) { if (f.size > 60e6) throw new Error('That program is over 60 MB.'); await app.openText(await f.text(), { title: f.name.replace(/(\.gcode)?\.\w+$/, ''), made: 'file' }); } else if (f.type.startsWith('image/')) { const g = await grey(f); await keep(); S.image = { name: f.name || 'Picture', w: g.w, h: g.h, data: toB64(g.data) }; pixels(); S.gen.design = 'picture'; S.made = 'gen'; S.versionId = null; touch(); app.left('gen'); controls(); simulate({ refit: true }).catch(() => {}); } else throw new Error('Strand opens STL, OBJ and 3MF models, G-code, and pictures.');
  } catch (e) { toast(e.message, { level: 'fault' }); }
}

// ------------------------------------------------------------------ keeping the work
let saveT = 0, unsent = false;
function touch() { app.S.saved = false; header(); unsent = true; clearTimeout(saveT); saveT = setTimeout(sendWork, 1200); }
const doc = (whole) => { const S = app.S; return { ...S, text: isGen() && !whole ? null : S.text }; };
async function sendWork() { clearTimeout(saveT); if (!unsent) return; unsent = false; try { app.rev = (await api('work', { method: 'PUT', json: doc() })).rev; app.offline = false; } catch (e) { unsent = true; if (!app.offline) toast(`Not saved on Plint: ${e.message}`, { level: 'fault' }); app.offline = true; saveT = setTimeout(sendWork, 10_000); } }
async function take(w, { refit = true } = {}) { const S = app.S = { ...blank(), ...w }; app.out = null; undo.length = 0; pixels(); if (S.gen.design === 'model' || S.mesh) await loadMesh(); header(); controls(); codeText(false); await simulate({ refit }).catch(() => {}); }
// a print without a name of its own goes by its program's title, or by the design
function header() { const S = app.S, n = app.fileTitle(), un = !!S.project && !S.saved; $('#nameText').textContent = n; $('#dirty').classList.toggle('off', !un); $('#name').title = un ? 'Changed since it was saved. Press to save' : S.project ? 'The projects' : 'Save this print as a project'; document.title = `${n} · Strand`; }
app.rename = (n) => { app.S.name = n || 'Untitled'; header(); };
app.unlink = () => { app.S.project = null; app.S.saved = false; header(); touch(); };
app.fresh = async () => { await keep(); const S = app.S, c = S.chosen; app.S = { ...blank(), chosen: { material: c.material, nozzle: c.nozzle, plate: c.plate }, gen: { design: S.gen.design, params: {} } }; undo.length = 0; header(); touch(); app.S.saved = true; header(); controls(); codeText(false); app.left('gen'); simulate({ refit: true }).catch(() => {}); };
app.saveProject = async (name, another) => {
  const S = app.S; await app.settled(); if (!S.project && !name) { name = await dialogs.nameIt(app); if (!name) return; } const id = S.project && !another ? S.project : uid('p'); name ||= S.name; const wasName = S.name, wasId = S.project; S.name = name; S.project = id; S.saved = true;
  try { let pic = null; try { pic = app.viewer.capture({ w: 240, h: 180, bed: false, t: 1e12, type: 'image/jpeg', quality: 0.8 }); } catch { /* a project without a picture */ } await api(`projects/${id}`, { method: 'PUT', json: { meta: { name, line: line(), pic }, work: doc(true) } }); header(); unsent = true; sendWork(); toast(`Saved: ${name}`); } catch (e) { S.name = wasName; S.project = wasId; S.saved = false; header(); toast(e.message, { level: 'fault' }); }
};
app.openProject = async (id, name) => { if (app.claude.busy) { toast('Claude is writing. Press Stop first.'); return; } try { const w = await api(`projects/${id}`); await keep(); await sendWork(); await take({ ...w, name: name || w.name, project: id, saved: true }); unsent = true; sendWork(); header(); look(); } catch (e) { toast(e.message, { level: 'fault' }); } };
app.fileTitle = () => (app.S.project ? app.S.name : label());
async function lookAgain() { if (document.hidden || unsent || app.pending || app.claude?.busy || !app.rev) return; try { const { rev } = await api('rev'); if (rev !== app.rev && !unsent) { const w = await api('work'); if (w.empty) return; app.rev = rev; await take(w); toast('Opened as you left it on the other device'); } } catch { /* the next look */ } }

// ------------------------------------------------------------------ Claude
app.saveSettings = () => { const { model, effort, hideClaude } = app.settings; api('settings', { method: 'PUT', json: { model, effort, hideClaude } }).catch((e) => toast(e.message, { level: 'fault' })); };
app.applySettings = () => { const s = app.settings, m = app.status.models.find((x) => x.id === s.model) || app.status.models[0]; s.model = m.id; if (!app.status.efforts.includes(s.effort)) s.effort = 'high'; $('#modelBtn').textContent = `${m.label} · ${s.effort}`; document.body.classList.toggle('alone', !!s.hideClaude); if (s.hideClaude && !$('#chat').hidden) app.right('check'); if (s.hideClaude && document.body.dataset.tab === 'chat') app.tab('view'); };
let seen = {}; const sure = {};
function context() {
  const S = app.S, s = app.setup, o = app.out, L = ['<printer_state>']; sure.seen = { ...seen };
  if (s) L.push(`Setup: ${s.name} (material=${s.material}), ${s.nozzle} mm nozzle, ${s.temp} °C, bed ${s.bed} °C, ${PLATES[s.plate]}.`);
  const t = S.text || '', h = hash(`${S.made}${t}`), n = t ? t.split('\n').length : 0;
  if (seen.text === h) L.push('The program is the same as when you last saw it.');
  else if (isGen()) L.push(`The program is the generator's: design=${S.gen.design}, ${JSON.stringify(S.gen.params[S.gen.design] || {})} (the rest is at its default). It has ${n} lines; read_program shows parts of it.`);
  else if (!t.trim()) L.push('The editor is empty.');
  else { const who = { claude: 'you wrote it', hand: 'the user has changed it by hand', example: 'one of the app\'s examples', file: 'the user opened it from a file' }[S.made] || ''; L.push(`The program "${label()}" (${who}), ${n} lines${t.length > LONG ? '. Too long to send whole; here are its first 60 and last 20 lines, read_program shows the rest' : ''}:`, '<program>', t.length > LONG ? `${t.split('\n').slice(0, 60).join('\n')}\n…\n${t.split('\n').slice(-20).join('\n')}` : t.replace(/\n+$/, ''), '</program>'); }
  if (seen.text !== h && o?.report) L.push('Report:', o.report); else if (!o) L.push('It has not been simulated: the app is still busy with it, or it failed.');
  if (app.sel && editor) { const q = editor.selection(); if (q) L.push(`The user has selected lines ${q.from} to ${q.to}:`, q.text.slice(0, 4000)); }
  if (app.picked) { const p = app.picked; L.push(`In the 3D view the user points at a strand of line ${p.line}, ending at X${p.x.toFixed(1)} Y${p.y.toFixed(1)} Z${p.z.toFixed(2)}.`); }
  const lg = app.log.forClaude(), lh = hash(lg); if (lg && seen.log !== lh) L.push('<log>', "The user's own notes on earlier prints, newest first:", lg, '</log>'); seen = { text: h, log: lh }; L.push('</printer_state>'); return L.join('\n');
}
/** after something Claude did: the report as the tool's answer */
async function answer(card, extra = '') {
  let o; try { o = await simulate({ refit: card.refit }); } catch (e) { return { content: `The program could not be simulated: ${e.message}`, error: true, card: { sub: e.message.slice(0, 120), state: 'error' } }; }
  if (!o) return { content: 'The user changed the print while you were working. Look at it again with inspect_print before you go on.', card: { sub: 'Changed meanwhile' } }; controls();
  const S = app.S, t = tally(o.findings), v = await keep('claude', card.title); seen.text = hash(`${S.made}${S.text}`); const pics = mobile() ? [app.viewer.capture({ w: 480, h: 360, t: 1e12, type: 'image/jpeg', quality: 0.8 })] : undefined;
  return { content: `${extra}${o.report}${o.macro ? `\nThe loops unroll to ${o.facts?.moves ?? 0} moves.` : ''}`, card: { title: card.title || '', sub: o.facts ? `${o.facts.timeText}, ${o.facts.grams.toFixed(1)} g` : '', badges: [[t.text, t.f ? 'fault' : t.w ? 'warn' : 'ok']], report: o.report, version: v, diff: card.diff, pics } };
}
const lines = (s) => s.split('\n').length;
const tools = {
  beginWrite() { app.writing = { buf: '', first: true }; if (!mobile()) app.left('code'); },
  streamWrite(add) { const w = app.writing; if (!w) return; w.buf += add; if (!w.asked) { w.asked = true; requestAnimationFrame(() => { w.asked = false; if (app.writing !== w || !editor || $('#code').hidden) return; const b = w.buf; if (!b) return; w.shown = (w.shown || '') + b; w.buf = ''; if (w.first) { w.first = false; editor.setStreaming(true); editor.stream(w.shown, true); } else editor.stream(b); }); } },
  dropWrite() { if (!app.writing) return; app.writing = null; editor?.setStreaming(false); codeText(false); },
  async write_program(q) {
    const S = app.S, code = q.gcode.replace(/\r\n?/g, '\n').replace(/^\s*```\w*\n/, '').replace(/\n```\s*$/, '\n'), old = isGen() ? '' : S.text || '', title = String(q.title || 'Program').slice(0, 60); if (!code.trim()) throw new Error('The program is empty.');
    app.writing = null; editor?.setStreaming(false); await replace(code, { made: 'claude', title }); 
    let diff; if (old && lines(old) + lines(code) < 6000) { const ops = diffLines(old.split('\n'), code.split('\n')), c = diffCounts(ops); if (c.removed + c.added < 2000) diff = unifiedDiff(ops); } return answer({ title, diff, refit: true });
  },
  async edit_program(q) {
    const S = app.S; flushEdit(); if (!S.text) throw new Error('There is no program yet: use write_program.'); const r = applyEdits(S.text, q.edits); if (!r.added && !r.removed) throw new Error('These edits change nothing.');
    await replace(r.text, { made: 'claude', title: isGen() ? label() : undefined }); if (editor && !$('#code').hidden) editor.flash(changedRanges(r.ops)); return answer({ title: `+${r.added} −${r.removed} lines`, diff: r.patch.slice(0, 60_000) });
  },
  async read_program(q) { flushEdit(); const L = (app.S.text || '').split('\n'), a = Math.max(1, Math.round(q.from)), b = Math.min(L.length, Math.round(q.to), a + 599); if (a > L.length) throw new Error(`The program has ${L.length} lines.`); const t = L.slice(a - 1, b).map((l, i) => `${a + i}: ${l}`).join('\n'); return { content: `Lines ${a} to ${b} of ${L.length}:\n${t.slice(0, 60_000)}`, card: { title: `Lines ${a} to ${b}` } }; },
  async inspect_print(q) { await app.settled(); const r = await full.ask({ type: 'inspect', ...q }); return { content: r.text, card: { title: { summary: 'The report', air: 'Strands in the air', hits: 'Where the nozzle touches', layers: 'The layers', moves: `Lines ${q.from ?? 1} to ${q.to ?? '…'}` }[q.what], report: r.text } }; },
  async view_print(q) {
    if (!await app.settled()) throw new Error('There is nothing to look at: the program did not run.'); const V = ['iso', 'front', 'side', 'back', 'left', 'top', 'below'], views = q.views.filter((v) => V.includes(v)).slice(0, 3); if (!views.length) throw new Error(`views must be some of ${V.join(', ')}.`); const near = Array.isArray(q.near) && q.near.length === 3 && q.near.every(Number.isFinite) ? q.near : undefined, show = ['plain', 'speed', 'flow', 'fan', 'support', 'height'].includes(q.show) ? q.show : 'plain';
    const pics = views.map((view) => app.viewer.capture({ view, show, near, w: 900, h: 700, marks: true, t: 1e12, layerZ: Number.isFinite(q.z) ? q.z : undefined, type: 'image/jpeg', quality: 0.86 }));
    return { content: pics.flatMap((p, i) => [{ type: 'text', text: `From ${views[i] === 'iso' ? 'the front left, above' : views[i]}${show !== 'plain' ? `, brightness shows ${show}` : ''}:` }, { type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data: p.slice(p.indexOf(',') + 1) } }]), card: { pics } };
  },
  async run_generator(q) {
    const S = app.S, d = byId[q.design]; if (!d) throw new Error(`There is no design "${q.design}". The designs are ${Object.keys(byId).join(', ')}.`); const given = q.params && typeof q.params === 'object' ? q.params : {}, known = new Map(d.params.map((p) => [p.id, p])), odd = Object.keys(given).filter((k) => !known.has(k)), good = Object.fromEntries(Object.entries(given).filter(([k]) => known.has(k) && !['image', 'mesh'].includes(known.get(k).kind)));
    await keep(); const same = S.gen.design === d.id; S.gen.design = d.id; S.gen.params[d.id] = { ...(same ? S.gen.params[d.id] : {}), ...good }; S.made = 'gen'; S.title = ''; S.versionId = null; touch(); app.left('gen'); controls();
    const r = await answer({ title: d.name, refit: true }); const said = [...(odd.length ? [`${d.name} has no ${odd.join(', ')}.`] : []), ...(S.gen.notes || [])]; if (typeof r.content === 'string' && said.length) r.content = `${said.join(' ')}\n${r.content}`; return r;
  },
};

// ------------------------------------------------------------------ tabs, sizes, keys
app.left = (t) => { for (const [k, b, p] of [['gen', '#tabGen', '#gen'], ['code', '#tabCode', '#code']]) { $(b).setAttribute('aria-selected', String(k === t)); $(p).hidden = k !== t; } if (t === 'code' && (codeOld || !editor)) codeText(false); else if (t === 'code') editor.refresh(); };
app.right = (t) => { for (const [k, b, p] of [['chat', '#tabChat', '#chat'], ['check', '#tabCheck', '#check'], ['log', '#tabLog', '#log']]) { $(b).setAttribute('aria-selected', String(k === t)); $(p).hidden = k !== t; } if (t === 'check') check(); if (t === 'log') app.log.render(); if (t === 'chat') app.talk.down(true); };
app.tab = (t) => { if (['chat', 'check', 'log'].includes(t)) app.right(t); if (t === 'gen') app.left('gen'); const m = t === 'log' ? 'check' : t; if (document.body.dataset.tab !== m) document.body.dataset.tab = m; for (const b of $$('#foot button')) b.setAttribute('aria-pressed', String(b.dataset.tab === m)); app.viewer?.size(); };
function splits() {
  const root = document.documentElement, set = (k, v) => { root.style.setProperty(k, `${v}px`); local.set(k, v); };
  for (const [id, k, sign, def] of [['#splitL', '--left', 1, 372], ['#splitR', '--right', -1, 392]]) {
    const n = $(id), lim = (v) => Math.round(Math.max(300, Math.min(v, innerWidth * 0.45))), w = local.get(k); if (w) root.style.setProperty(k, `${lim(w)}px`); const now = () => parseFloat(getComputedStyle(root).getPropertyValue(k)) || def;
    n.addEventListener('pointerdown', (e) => { if (e.button) return; const x = e.clientX, a = now(); n.setPointerCapture(e.pointerId); n.classList.add('on'); const mv = (q) => root.style.setProperty(k, `${lim(a + (q.clientX - x) * sign)}px`), up = () => { n.removeEventListener('pointermove', mv); n.classList.remove('on'); set(k, now()); editor?.refresh(); }; n.addEventListener('pointermove', mv); n.addEventListener('pointerup', up, { once: true }); n.addEventListener('pointercancel', up, { once: true }); });
    n.addEventListener('dblclick', () => { set(k, def); editor?.refresh(); }); n.addEventListener('keydown', (e) => { const s = e.key === 'ArrowLeft' ? -16 : e.key === 'ArrowRight' ? 16 : 0; if (s) { e.preventDefault(); set(k, lim(now() + s * sign)); } });
  }
}
const busyText = (t) => /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) && t.type !== 'range' || t.isContentEditable || t.closest?.('.CodeMirror');
function keys(e) {
  const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase(); if (mod && k === 's') { e.preventDefault(); if (!$('dialog[open]')) app.saveProject(); return; } if ($('dialog[open]')) return;
  if (mod && k === 'e') { e.preventDefault(); dialogs.exporter(app); return; } if (busyText(e.target)) return; if (mod && k === 'z') { e.preventDefault(); takeBack(); return; } if (mod || e.altKey) return;
  if (k === ' ' && !/^(BUTTON|SUMMARY)$/.test(e.target.tagName)) { e.preventDefault(); app.player.toggle(); } else if (e.target.type !== 'range' && (k === 'arrowleft' || k === 'arrowright' || k === 'arrowup' || k === 'arrowdown')) { if (e.target.closest?.('[role=separator],[role=tablist],dialog')) return; e.preventDefault(); app.player.step(k === 'arrowleft' || k === 'arrowdown' ? -1 : 1); } else if (k === 'escape') { unpick(); app.viewer.select(null); } else if (k === 'f') app.viewer.view('iso');
}

// ------------------------------------------------------------------ what goes with a message
let attached = [];
function pics() { const b = $('#pics'); b.hidden = !attached.length; b.replaceChildren(...attached.map((a, i) => el('button', { type: 'button', class: 'pic', title: `Remove ${a.name}`, 'aria-label': `Remove ${a.name}`, onclick: () => { attached.splice(i, 1); pics(); } }, a.thumb ? el('img', { src: a.thumb, alt: '' }) : el('span', { text: a.name }), el('i', { text: '×' })))); }
async function attach(files) { for (const f of files) { if (attached.length >= 6) { toast('Six at a time is the most.'); break; } try { if (f.type === 'application/pdf') { if (f.size > 20e6) throw new Error(`${f.name} is over 20 MB.`); attached.push({ type: 'pdf', name: f.name, data: await b64File(f) }); } else if (f.type.startsWith('image/')) { const s = await shrink(f); attached.push({ type: 'image', name: f.name || 'Picture', media: s.media, data: s.data, thumb: await thumb(f) }); } else throw new Error('Pictures and PDFs can go with a message.'); } catch (e) { toast(e.message, { level: 'fault' }); } } pics(); }
function ask(e) {
  e?.preventDefault(); const c = app.claude; if (c.busy) { c.stop(); return; } const ta = $('#say'), t = ta.value.trim(); if (!t && !attached.length) { ta.focus(); return; } const f = attached; attached = []; pics(); ta.value = ''; grow(); flushEdit(); if (mobile()) ta.blur();
  c.send(t || 'See what I attached.', f);
}
const grow = () => { const t = $('#say'); t.style.height = 'auto'; t.style.height = `${Math.min(220, t.scrollHeight + 2)}px`; };

// ------------------------------------------------------------------ start
async function start() {
  app.viewer = new Viewer($('#view'), { onPick: pointAt }); app.player = new Player(app.viewer, { onLine: (l) => { if (editor && !$('#code').hidden) editor.run(l); } }); app.gen = new GeneratorUI($('#gen'), genOn); splits();
  app.log = new PrintLog($('#log'), { now: () => ({ name: app.fileTitle(), setup: app.setup ? `${app.setup.name}, ${app.setup.nozzle} mm, ${app.setup.temp} °C, ${app.setup.plate}` : '', what: isGen() ? `generator ${app.S.gen.design} ${JSON.stringify(app.S.gen.params[app.S.gen.design] || {})}` : `${label()}, ${line()}`, version: () => keep() }), restore: (id) => app.restore(id) });
  app.talk = new Talk($('#msgs'), { onRestore: (id) => app.restore(id), onKey: () => dialogs.settings(app), onPicture: picture, onStart: (t) => { $('#say').value = t; grow(); $('#say').focus(); } });
  app.claude = new Claude({ settings: () => app.settings, models: () => app.status.models, key: () => local.get('key'), ready: () => app.settled(), context, tools, view: app.talk, forget: () => { seen = sure.seen || {}; }, back: (t) => { const s = $('#say'); if (!s.value) { s.value = t; grow(); } }, save: () => big.set('chat', { ...app.claude.state(), items: app.talk.items, seen }) });
  app.talk.onBusy = (b) => { $('#send').textContent = b ? 'Stop' : 'Send'; $('#newChat').disabled = b; for (const x of ['#gen', '#code']) $(x).inert = b; }; app.talk.cost = (u) => { const c = $('#tabChat'); c.dataset.cost = u.cost >= 0.005 ? `$${u.cost.toFixed(2)}` : ''; };
  const DO = { projects: () => dialogs.projects(app), examples: () => dialogs.examples(app), settings: () => dialogs.settings(app), export: () => dialogs.exporter(app), versions: () => dialogs.versions(app), open: () => { const i = $('#fileOpen'); i.accept = '.stl,.obj,.3mf,.gcode,.nc,.txt,image/*'; i.click(); }, find: () => editor?.cm.execCommand('findPersistent' in CodeMirror.commands ? 'findPersistent' : 'find'), copy: async () => { try { await navigator.clipboard.writeText(app.S.text || ''); toast('Copied'); } catch { toast('The browser did not let me copy.', { level: 'fault' }); } } };
  document.addEventListener('click', (e) => { const b = e.target.closest('[data-do]'); if (b) { closeMore(); DO[b.dataset.do]?.(); } else if (!e.target.closest('#acts, #more')) closeMore(); });
  const closeMore = () => { $('#acts').classList.remove('open'); $('#more').setAttribute('aria-expanded', 'false'); }; $('#more').onclick = () => { const o = $('#acts').classList.toggle('open'); $('#more').setAttribute('aria-expanded', String(o)); };
  $('#name').onclick = async () => { if (app.S.project && !app.S.saved) { app.saveProject(); return; } if (!app.S.project) app.saveProject(); else dialogs.projects(app); };
  for (const [b, f, t] of [['#tabGen', 'left', 'gen'], ['#tabCode', 'left', 'code'], ['#tabChat', 'right', 'chat'], ['#tabCheck', 'right', 'check'], ['#tabLog', 'right', 'log']]) $(b).onclick = () => app[f](t);
  for (const t of $$('[role=tablist]')) t.addEventListener('keydown', (e) => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (!d) return; const a = $$('[role=tab]', t).filter((x) => x.offsetParent), i = (a.indexOf(document.activeElement) + d + a.length) % a.length; a[i].focus(); a[i].click(); });
  $('#foot').onclick = (e) => { const b = e.target.closest('[data-tab]'); if (b) app.tab(b.dataset.tab); }; $('.views').onclick = (e) => { const b = e.target.closest('[data-view]'); if (b) app.viewer.view(b.dataset.view); };
  $('#show').onclick = (e) => { const b = e.target.closest('[data-show]'); if (!b) return; for (const x of $$('#show button')) x.setAttribute('aria-pressed', String(x === b)); scale(app.viewer.setShow(b.dataset.show)); };
  $('#also').onclick = (e) => { const b = e.target.closest('[data-also]'); if (!b) return; const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); ({ layer: () => app.player.setLayerOnly(on), travels: () => app.viewer.setTravels(on), head: () => app.viewer.setHead(on) })[b.dataset.also](); };
  $('#fileOpen').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openFile(f); }; $('#fileAttach').onchange = (e) => { const f = [...e.target.files]; e.target.value = ''; attach(f); }; $('#attach').onclick = () => $('#fileAttach').click(); $('#newChat').onclick = () => { seen = {}; app.claude.reset(); $('#tabChat').dataset.cost = ''; $('#say').focus(); }; $('#modelBtn').onclick = () => dialogs.settings(app);
  $('#ask').onsubmit = ask; $('#say').addEventListener('input', grow); $('#say').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && !mobile()) { e.preventDefault(); if (!app.claude.busy) ask(); } }); $('#say').addEventListener('paste', (e) => { const f = [...e.clipboardData.files]; if (f.length) { e.preventDefault(); attach(f); } });
  addEventListener('keydown', keys); addEventListener('dragover', (e) => { if (e.dataTransfer?.types.includes('Files')) e.preventDefault(); }); addEventListener('drop', (e) => { const f = [...(e.dataTransfer?.files || [])]; if (!f.length) return; e.preventDefault(); if (e.target.closest?.('#chat')) attach(f); else openFile(f[0]); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) sendWork(); else lookAgain(); }); addEventListener('pagehide', () => sendWork()); addEventListener('beforeunload', (e) => { if (app.claude.busy) e.preventDefault(); }); setInterval(lookAgain, 60_000);
  matchMedia('(max-width: 999px)').addEventListener('change', () => { app.viewer.size(); editor?.refresh(); if (!mobile()) codeText(); });

  try { const [st, set, chat] = await Promise.all([api('status'), api('settings'), big.get('chat')]); app.status = st; app.rev = st.rev; app.settings = { model: st.models[0].id, effort: 'high', hideClaude: false, ...set }; app.applySettings(); if (chat) { app.claude.load(chat); app.talk.load(chat.items); seen = chat.seen || {}; app.talk.cost(app.claude.used); } } catch (e) { toast(e.message, { level: 'fault', ms: 60_000 }); app.status = { models: [{ id: '', label: 'Claude', price: { in: 0, out: 0, cache: 0 } }], efforts: ['high'], serverKey: false }; app.applySettings(); }
  let w = null; try { w = await api('work'); } catch { /* a new print */ } await take(w && !w.empty ? w : blank()); app.log.load(); document.body.classList.add('ready');
}
start();   // a module runs once the page is read, after the editor's scripts
export { num };
