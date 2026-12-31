// The print log: how a print went. Claude reads it before the next one.
import { el, btn, lamp, twice, toast, ago, dialog } from './ui.js';
import { api } from './store.js';
import { shrink } from './files.js';

const WORDS = { good: 'Good', partly: 'Partly', failed: 'Failed' };
export class PrintLog {
  /** o: { now() → { name, setup, what, version() }, restore(id), changed() } */
  constructor(root, o) { this.root = root; this.o = o; this.list = null; this.verdict = 'good'; this.pic = null; this.note = ''; }
  async load() { try { this.list = (await api('log')).log; } catch (e) { this.err = e.message; } this.o.changed?.(); if (!this.root.hidden) this.render(); }
  forClaude() { return (this.list || []).slice(0, 15).map((e) => `- ${e.at.slice(0, 10)} "${e.name}": ${e.verdict.toUpperCase()}. ${e.setup}${e.what ? `; ${e.what}` : ''}${e.note ? `. The user's words: ${e.note.replace(/\s+/g, ' ')}` : ''}`).join('\n'); }
  render() {
    const n = this.o.now(), ta = el('textarea', { rows: 3, placeholder: 'What held, what sagged, what you changed on the printer', 'aria-label': 'How it went', oninput: (e) => { this.note = e.target.value; } }); ta.value = this.note;
    const seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'How it went' }, ...Object.entries(WORDS).map(([k, w]) => el('button', { type: 'button', 'data-v': k, 'aria-pressed': String(k === this.verdict), onclick: () => { this.verdict = k; for (const b of seg.children) b.setAttribute('aria-pressed', String(b.dataset.v === k)); } }, w)));
    const file = el('input', { type: 'file', accept: 'image/*', hidden: true, onchange: async (e) => { const f = e.target.files[0]; if (!f) return; try { this.pic = (await shrink(f, 1200)).url; this.render(); } catch (x) { toast(x.message, { level: 'fault' }); } } });
    const kids = [el('div', { class: 'log-new' }, el('p', { class: 'say', text: `How did "${n.name}" print? Claude reads this before the next one.` }), seg, el('div', { class: 'box' }, ta), el('div', { class: 'row' }, file, this.pic ? el('span', { class: 'withpic' }, el('img', { src: this.pic, alt: 'Your picture' }), btn('Remove', () => { this.pic = null; this.render(); }, 't')) : btn('Add a picture', () => file.click(), 't'), el('span', { class: 'sp' }), btn('Write it down', (e) => this.save(e.target), 'p-btn sm')))];
    if (this.err && !this.list) kids.push(el('p', { class: 'k pad', text: this.err })); else if (this.list && !this.list.length) kids.push(el('p', { class: 'k pad', text: 'No prints written down yet' }));
    for (const e of this.list || []) kids.push(el('article', { class: `entry ${e.verdict}`, 'data-id': e.id }, el('div', { class: 'f-h' }, lamp(e.verdict === 'good' ? true : e.verdict === 'partly' ? false : 'alarm'), el('b', { text: e.name }), el('span', { class: 'k', text: `${WORDS[e.verdict]} · ${ago(e.at)}` })), e.note ? el('p', { text: e.note }) : null, e.setup ? el('p', { class: 'k', text: e.setup }) : null, e.pic ? el('button', { type: 'button', class: 'shot', 'aria-label': 'Bigger', onclick: () => picture(`/api/pics/${e.id}`) }, el('img', { src: `/api/pics/${e.id}`, alt: 'How it came out', loading: 'lazy' })) : null, el('div', { class: 'row' }, e.version ? btn('Open that print', () => this.o.restore(e.version), 't') : null, twice('Delete', 'Delete it?', async () => { try { await api(`log/${e.id}`, { method: 'DELETE' }); this.list = this.list.filter((x) => x !== e); this.o.changed?.(); this.render(); } catch (x) { toast(x.message, { level: 'fault' }); } }))));
    this.root.replaceChildren(...kids);
  }
  async save(b) {
    b.disabled = true; try { const n = this.o.now(), e = await api('log', { method: 'POST', json: { name: n.name, setup: n.setup, what: n.what, version: await n.version(), verdict: this.verdict, note: this.note.trim(), pic: this.pic } }); this.list = [e, ...(this.list || [])]; this.note = ''; this.pic = null; this.o.changed?.(); this.render(); toast('Written down'); } catch (e) { b.disabled = false; toast(e.message, { level: 'fault' }); }
  }
}
export function picture(src) { const d = dialog('Picture', { wide: true }); d.body.append(el('img', { class: 'full', src, alt: '' })); d.foot.remove(); }
