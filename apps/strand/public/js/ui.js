// Small things every part of the page uses: elements, notices, dialogs.
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) { if (v === undefined || v === null || v === false) continue; if (k === 'class') n.className = v; else if (k === 'html') n.innerHTML = v; else if (k === 'text') n.textContent = v; else if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v === true ? '' : v); }
  n.append(...kids.flat().filter((x) => x !== null && x !== undefined && x !== false)); return n;
}
export const lamp = (s) => el('i', { class: `p-blk${s === 'alarm' ? ' alarm' : s ? '' : ' off'}` });
export const btn = (text, onclick, cls = 'p-btn o sm', props = {}) => el('button', { type: 'button', class: cls, onclick, ...props }, text);
export const num = (node, v, unit) => { if (window.Plint?.num) window.Plint.num(node, v, unit); else node.innerHTML = `${esc(v)}${unit ? `<sub>${esc(unit)}</sub>` : ''}`; return node; };

export function toast(text, { level = 'note', action, run, ms } = {}) {
  const box = $('#toasts'), t = el('div', { class: `toast ${level}` }, lamp(level === 'fault' ? 'alarm' : true), el('span', { text }));
  const gone = () => t.remove();
  if (action) t.append(btn(action, () => { gone(); run(); }, 't'));
  t.append(el('button', { type: 'button', class: 't x', 'aria-label': 'Close', onclick: gone }, '×'));
  while (box.children.length > 2) box.firstChild.remove();
  box.append(t); const id = setTimeout(gone, ms ?? (level === 'fault' ? 9000 : action ? 8000 : 3800)); t.addEventListener('pointerenter', () => clearTimeout(id)); return gone;
}

/** a dialog: returns { el, body, foot, close } */
export function dialog(title, { wide = false, onclose } = {}) {
  const d = el('dialog', { class: `dlg${wide ? ' wide' : ''}`, 'aria-label': title }), body = el('div', { class: 'dlg-b' }), foot = el('div', { class: 'dlg-f' });
  const close = () => { if (d.open) d.close(); };
  d.append(el('div', { class: 'dlg-h' }, el('h2', { text: title }), el('button', { type: 'button', class: 't', onclick: close }, 'Close')), body, foot);
  d.addEventListener('close', () => { d.remove(); onclose?.(); });
  // a press that starts and ends on the ground beside it closes it
  let down = false; d.addEventListener('pointerdown', (e) => { down = e.target === d; }); d.addEventListener('click', (e) => { if (e.target === d && down) close(); });
  document.body.append(d); d.showModal(); return { el: d, body, foot, close };
}
/** a button that asks once more before it does something that cannot be undone */
export function twice(text, sure, run, cls = 't') {
  let armed = 0; const b = btn(text, () => { if (armed) { clearTimeout(armed); armed = 0; b.textContent = text; b.classList.remove('sure'); run(); } else { b.textContent = sure; b.classList.add('sure'); armed = setTimeout(() => { armed = 0; b.textContent = text; b.classList.remove('sure'); }, 3500); } }, cls); return b;
}
export const ago = (iso) => { const d = new Date(iso), s = (Date.now() - d) / 1000; if (s < 60) return 'just now'; if (s < 3600) return `${Math.floor(s / 60)} min ago`; if (s < 86400 && d.getDate() === new Date().getDate()) return d.toLocaleTimeString('sv-SE', { hour: '2-digit', minute: '2-digit' }); const o = { day: 'numeric', month: 'short' }; if (d.getFullYear() !== new Date().getFullYear()) o.year = 'numeric'; return d.toLocaleDateString('en-GB', o); };
export const uid = (p = 'v') => `${p}${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;
export const mobile = () => matchMedia('(max-width: 999px)').matches;
