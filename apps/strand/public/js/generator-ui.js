// The left side: which design, what it is printed with, and its controls.
import { DESIGNS, FAMILIES, byId, paramsOf, fill } from './gen/index.js';
import { MATERIALS, NOZZLES, PLATES, setupFor } from './core/machine.js';
import { el, esc, btn, dialog, lamp } from './ui.js';

const PLATE_NAMES = { textured: 'Textured PEI', smooth: 'Smooth PEI', cool: 'Cool Plate SuperTack', engineering: 'Engineering' };
const show = (v, step) => { const d = step >= 1 ? 0 : Math.min(3, Math.max(1, Math.ceil(-Math.log10(step)))); return String(+Number(v).toFixed(d)); };

export class GeneratorUI {
  /** on: { params(design, id, value, live), design(id), print(changes), make(), file(kind), reset(), back() } */
  constructor(root, on) { this.root = root; this.on = on; this.folds = {}; }

  /** s: { design, params, chosen, setup, pristine, image, mesh, notes, who } */
  render(s) {
    this.s = s; const top = this.root.scrollTop, d = byId[s.design], setup = s.setup || setupFor({}, s.chosen);
    this.setup = setup; const list = paramsOf(d, setup), p = this.p = fill(d, { ...s.params, image: null, mesh: null }, setup), groups = [...new Set(list.map((q) => q.group))];
    this.rows = new Map(); const kids = [];
    if (!s.pristine) kids.push(el('div', { class: 'aside' }, el('p', {}, s.who === 'claude' ? 'The program is Claude\'s. These controls belong to the design below.' : s.who === 'hand' ? 'The program was changed by hand. These controls would write it anew.' : 'The program is not from this design.'), btn('Make this design', () => this.on.make(), 'p-btn sm')));
    kids.push(el('div', { class: 'dsg' }, el('button', { type: 'button', class: 'pic', 'aria-label': 'Choose another design', onclick: () => this.pick() }, el('img', { src: `/img/d-${d.id}.png`, alt: '', width: 96, height: 72 })), el('div', { class: 'dsg-t' }, el('b', { text: d.name }), el('p', { text: d.about })), btn('Change', () => this.pick(), 'p-btn o sm', { id: 'pickDesign' })));
    kids.push(el('div', { class: 'notes', id: 'genNotes' })); this.notesBox = kids.at(-1);
    kids.push(this.group('Printed with', this.printer(s, setup)));
    for (const g of groups) { const rows = list.filter((q) => q.group === g).map((q) => this.row(q)); kids.push(this.group(g, rows)); }
    kids.push(el('div', { class: 'end' }, btn('Back to the start values', () => this.on.reset(), 't')));
    this.root.replaceChildren(...kids); this.notes(s.notes || []); this.whens(); this.root.scrollTop = top;
  }
  notes(list) { this.notesBox?.replaceChildren(...list.map((t) => el('p', { text: t }))); }
  group(name, rows) {
    const open = !this.folds[name], b = el('div', { class: 'grp-b', hidden: !open }, ...rows), h = el('button', { type: 'button', class: 'grp-h', 'aria-expanded': String(open), onclick: () => { this.folds[name] = !this.folds[name]; b.hidden = this.folds[name]; h.setAttribute('aria-expanded', String(!b.hidden)); } }, lamp(open), el('span', { text: name }));
    return el('section', { class: 'grp', 'data-group': name }, h, b);
  }

  // ------------------------------------------------------------ what it is printed with
  printer(s, setup) {
    const sel = (label, value, opts, put) => el('label', { class: 'ctl one' }, el('span', { class: 'c-l', text: label }), el('span', { class: 'pull' }, el('select', { onchange: (e) => put(e.target.value) }, ...Object.entries(opts).map(([v, t]) => el('option', { value: v, selected: v === String(value) }, t)))));
    const own = (label, key, unit, def, lo, hi, step) => { const i = el('input', { type: 'text', inputmode: 'decimal', value: setup[key] !== def ? show(setup[key], step) : '', placeholder: show(def, step), 'aria-label': label, onchange: () => { const t = i.value.trim().replace(',', '.'), v = Number(t); if (!t || !Number.isFinite(v)) { i.value = ''; this.on.print({ [key]: null }); } else { const c = Math.min(hi, Math.max(lo, v)); i.value = show(c, step); this.on.print({ [key]: c === def ? null : c }); } } }); return el('label', { class: 'ctl one' }, el('span', { class: 'c-l', text: label }), el('span', { class: 'fld' }, i, el('span', { class: 'un', text: unit }))); };
    const m = MATERIALS[setup.material];
    return [
      sel('Material', setup.material, Object.fromEntries(Object.entries(MATERIALS).map(([k, v]) => [k, v.name])), (v) => this.on.print({ material: v, temp: null, bed: null, flow: null })),
      el('div', { class: 'ctl one' }, el('span', { class: 'c-l', text: 'Nozzle' }), this.seg(Object.fromEntries(NOZZLES.map((n) => [n, String(n)])), String(setup.nozzle), (v) => this.on.print({ nozzle: Number(v) }), 'Nozzle')),
      sel('Plate', setup.plate, PLATE_NAMES, (v) => this.on.print({ plate: v })),
      own('Nozzle heat', 'temp', '°C', m.temp, 170, 300, 1), own('Bed heat', 'bed', '°C', setup.plate === 'cool' ? m.cool || m.bed : m.bed, 0, 110, 1),
      s.pristine ? own('Flow', 'flow', '×', m.flow, 0.7, 1.3, 0.01) : null,
    ].filter(Boolean);
  }
  seg(choices, value, put, label) {
    const box = el('div', { class: 'seg', role: 'group', 'aria-label': label });
    box.append(...Object.entries(choices).map(([v, t]) => el('button', { type: 'button', 'data-v': v, 'aria-pressed': String(v === value), onclick: () => { for (const b of box.children) b.setAttribute('aria-pressed', String(b.dataset.v === v)); put(v); } }, t))); return box;
  }

  // ------------------------------------------------------------ one control
  row(q) {
    const value = this.p[q.id]; let node, set;
    if (q.kind === 'image' || q.kind === 'mesh') {
      const have = this.s[q.kind], name = have ? have.name || 'Picture' : q.kind === 'image' ? 'None yet: a sample is shown' : 'None yet: a sample is shown';
      const facts = q.kind === 'mesh' && have ? `${have.size.map((v) => +v.toFixed(1)).join(' × ')} mm · ${have.triangles.toLocaleString('en-GB')} triangles` : '';
      node = el('div', { class: 'ctl file' }, el('div', { class: 'file-t' }, el('span', { class: 'c-l', text: name }), facts ? el('span', { class: 'k', text: facts }) : null), btn(have ? 'Another' : q.kind === 'image' ? 'Open a picture' : 'Open a model', () => this.on.file(q.kind)));
    } else if (q.choices) {
      const few = Object.keys(q.choices).length <= 3 && Object.values(q.choices).join('').length < 26, put = (v) => { this.p[q.id] = v; this.on.params(q.id, v, false); this.whens(); this.mark(q, v); };
      if (few) { node = el('div', { class: 'ctl one' }, el('span', { class: 'c-l', text: q.label }), this.seg(q.choices, value, put, q.label)); set = (v) => { for (const b of node.querySelectorAll('.seg button')) b.setAttribute('aria-pressed', String(b.dataset.v === v)); }; } else { const c = el('select', { onchange: (e) => put(e.target.value) }, ...Object.entries(q.choices).map(([v, t]) => el('option', { value: v, selected: v === value }, t))); node = el('label', { class: 'ctl one' }, el('span', { class: 'c-l', text: q.label }), el('span', { class: 'pull' }, c)); set = (v) => { c.value = v; }; }
    } else {
      const word = (v) => q.words?.[v], text = (v) => word(v) ?? show(v, q.step);
      const r = el('input', { type: 'range', min: q.min, max: q.max, step: q.step, value, 'aria-label': q.label }), f = el('input', { type: 'text', inputmode: 'decimal', value: text(value), 'aria-label': `${q.label}, as a number` }), u = el('span', { class: 'un', text: q.unit });
      const back = el('button', { type: 'button', class: 'back', title: `Back to ${text(q.def)}`, 'aria-label': `${q.label} back to ${text(q.def)}`, onclick: (e) => { e.preventDefault(); set(q.def); this.p[q.id] = q.def; this.on.params(q.id, q.def, false); this.whens(); } }, lamp(true));
      set = (v) => { r.value = v; f.value = text(v); u.hidden = !!word(v); r.style.setProperty('--v', `${(v - q.min) / (q.max - q.min) * 100}%`); node.classList.toggle('own', Math.abs(v - q.def) > q.step / 2); };
      const put = (v, live) => { v = Math.min(q.max, Math.max(q.min, v)); this.p[q.id] = v; set(v); this.on.params(q.id, v, live); this.whens(); };
      r.addEventListener('input', () => put(Number(r.value), true)); r.addEventListener('change', () => put(Number(r.value), false));
      f.addEventListener('focus', () => { f.value = show(this.p[q.id], q.step); f.select(); }); f.addEventListener('change', () => { const v = Number(f.value.replace(',', '.')); if (Number.isFinite(v) && f.value.trim()) put(v, false); }); f.addEventListener('blur', () => set(this.p[q.id]));
      f.addEventListener('keydown', (e) => { if (e.key === 'Enter') f.blur(); if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); put(this.p[q.id] + (e.key === 'ArrowUp' ? 1 : -1) * q.step * (e.shiftKey ? 10 : 1), false); f.value = show(this.p[q.id], q.step); } });
      node = el('div', { class: 'ctl num' }, el('div', { class: 'c-t' }, el('span', { class: 'c-l', text: q.label }), back, el('span', { class: 'fld' }, f, u)), r, q.hint ? el('p', { class: 'hint', text: q.hint }) : null); set(value);
    }
    node.dataset.id = q.id; this.rows.set(q.id, { q, node, set }); return node;
  }
  mark(q, v) { this.rows.get(q.id)?.set?.(v); }
  whens() { for (const { q, node } of this.rows.values()) if (q.when) node.hidden = !q.when(this.p); }

  // ------------------------------------------------------------ the designs
  pick() {
    const d = dialog('Designs', { wide: true });
    for (const [f, name] of Object.entries(FAMILIES)) d.body.append(el('h3', { class: 'k', text: name }), el('div', { class: 'grid' }, ...DESIGNS.filter((x) => x.family === f).map((x) => el('button', { type: 'button', class: 'tile', 'aria-current': x.id === this.s.design ? 'true' : undefined, 'data-design': x.id, onclick: () => { d.close(); this.on.design(x.id); } }, el('img', { src: `/img/d-${x.id}.png`, alt: '', width: 320, height: 240, loading: 'lazy' }), el('b', { text: x.name }), el('span', { text: x.about })))));
    d.foot.remove();
  }
}
export { esc, PLATES };
