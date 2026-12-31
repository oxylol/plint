// The Check tab: what the simulator found, and the print in figures.
import { el, btn, lamp, num } from './ui.js';
import { clock } from './core/report.js';

const LEVEL = { fault: 'Fault', warn: 'Look at', note: 'Note' };
export const tally = (list) => { const f = list.filter((x) => x.level === 'fault').length, w = list.filter((x) => x.level === 'warn').length; return { f, w, text: f || w ? [f ? `${f} fault${f > 1 ? 's' : ''}` : '', w ? `${w} to look at` : ''].filter(Boolean).join(' · ') : 'No faults' }; };

/** o: { place(p, finding), layer(t) } */
export function renderCheck(root, out, o) {
  if (!out?.findings) { root.replaceChildren(el('p', { class: 'k pad', text: 'Nothing simulated yet' })); return; }
  const t = tally(out.findings), kids = [el('div', { class: `verdict${t.f ? ' bad' : ''}` }, lamp(t.f ? 'alarm' : true), el('b', { text: t.text }), el('span', { class: 'k', text: 'Shape and speed are checked. How the plastic sags or sticks only a print can tell.' }))];
  for (const q of out.findings) {
    const pl = q.places.filter((p) => p.line || p.x !== undefined); let i = -1; const at = el('span', { class: 'k' }); const go = (n) => { i = (i + n + pl.length) % pl.length; at.textContent = `${i + 1} of ${pl.length}${q.count > pl.length ? ` (${q.count.toLocaleString('en-GB')} in all)` : ''}${pl[i].line ? ` · line ${pl[i].line.toLocaleString('en-GB')}` : ''}`; o.place(pl[i], q); };
    kids.push(el('article', { class: `find ${q.level}`, 'data-id': q.id }, el('div', { class: 'f-h' }, lamp(q.level === 'fault' ? 'alarm' : q.level === 'warn'), el('b', { text: q.title }), el('span', { class: 'k', text: LEVEL[q.level] })), q.text ? el('p', { text: q.text }) : null, q.fix ? el('p', { class: 'fix', text: q.fix }) : null, pl.length ? el('div', { class: 'row' }, pl.length > 1 ? btn('−', () => go(i < 0 ? 0 : -1), 't sq', { 'aria-label': 'The one before' }) : null, btn(pl.length > 1 ? '+' : 'Show', () => go(1), pl.length > 1 ? 't sq' : 't', { 'aria-label': pl.length > 1 ? 'The next place' : 'Show the place' }), at) : null));
    if (pl.length > 1) at.textContent = `${pl.length}${q.count > pl.length ? ` of ${q.count.toLocaleString('en-GB')}` : ''} places`;
  }
  const f = out.facts; if (f) {
    const n = f.footing, all = n.bed + n.on + n.side + n.steep + n.free || 1, part = [['bed', 'On the bed', n.bed], ['on', 'On plastic', n.on], ['steep', 'Half over the edge', n.steep], ['side', 'Held from the side', n.side], ['free', 'In the air', n.free]].filter((x) => x[2] > 0.5), pc = (v) => { const q = v / all * 100; return q >= 10 ? `${Math.round(q)} %` : q < 0.1 ? '< 0.1 %' : `${q.toFixed(1)} %`; };
    kids.push(el('h3', { class: 'k', text: 'What the strand lies on' }), el('div', { class: 'lies', role: 'img', 'aria-label': part.map((x) => `${x[1]} ${pc(x[2])}`).join(', ') }, ...part.map((x) => el('i', { class: x[0], style: `flex-grow:${Math.max(0.6, x[2] / all * 100).toFixed(2)}` }))), el('ul', { class: 'key' }, ...part.map((x) => el('li', {}, el('i', { class: x[0] }), el('span', { text: x[1] }), el('b', { text: pc(x[2]) })))));
    kids.push(...layers(out, o));
    const fl = el('span', { class: 'fig' }), k = Math.min(100, f.maxFlow / f.flowLimit * 100); num(fl, f.maxFlow.toFixed(1), 'mm³/s'); kids.push(el('h3', { class: 'k', text: 'Most plastic at once' }), el('div', { class: 'flow' }, fl, el('div', { class: 'p-meter', style: `--v:${k.toFixed(1)}%` }), el('span', { class: 'k', text: `${out.setup.name} melts ${+f.flowLimit.toFixed(1)}` })));
    const row = (a, b) => [el('dt', { text: a }), el('dd', { text: b })];
    kids.push(el('h3', { class: 'k', text: 'The print' }), el('dl', { class: 'dl' }, ...row('Size', `${f.size.map((v) => +v.toFixed(1)).join(' × ')} mm`), ...row('Time', `${f.timeText}, and about 7 min to heat and prepare`), ...row('Filament', `${f.grams.toFixed(1)} g, ${f.metres.toFixed(2)} m`), ...row('Strand', `${f.path.toFixed(1)} m in ${f.moves.toLocaleString('en-GB')} moves`), ...row('On the bed', `${Math.round(f.bedArea)} mm²`), ...(f.freeMax > 1 ? row('Longest in the air', `${f.freeMax.toFixed(1)} mm`) : []), ...(f.slope > 1 ? row('Steepest move', `${Math.round(f.slope)}°`) : [])));
  }
  root.replaceChildren(...kids);
}

// a bar for every layer (or a few together): how long it takes, against the time the plastic wants to set
function layers(out, o) {
  const L = out.view.layers, total = out.view.total; if (L.length < 5) return [];
  const T = L.map((l, i) => (L[i + 1]?.t ?? total) - l.t), need = out.setup.set, W = 340, H = 64, n = Math.min(110, T.length), bars = [];
  for (let i = 0; i < n; i++) { const a = Math.floor(i * T.length / n), b = Math.max(a + 1, Math.floor((i + 1) * T.length / n)); let s = Infinity; for (let k = a; k < b; k++) s = Math.min(s, T[k]); bars.push({ s, a, z: L[a].z }); }
  const srt = bars.map((b) => b.s).sort((x, y) => x - y), hi = Math.max(need * 1.5, srt[Math.floor(srt.length * 0.9)] * 1.15), y = (s) => H - Math.max(1.5, Math.min(1, s / hi) * H), w = W / n;
  const svg = `<svg viewBox="0 0 ${W} ${H + 1}" preserveAspectRatio="none" role="img" aria-label="Seconds a layer, from ${srt[0].toFixed(0)} to ${srt.at(-1).toFixed(0)}">${bars.map((b, i) => `<rect data-i="${i}" x="${(i * w).toFixed(2)}" y="0" width="${w.toFixed(2)}" height="${H}" class="hit"/><rect x="${(i * w + w * 0.14).toFixed(2)}" y="${y(b.s).toFixed(1)}" width="${(w * 0.72).toFixed(2)}" height="${(H - y(b.s)).toFixed(1)}" class="${b.s < need * 0.4 ? 'low' : ''}"/>`).join('')}<path d="M0 ${y(need).toFixed(1)}H${W}" class="need"/></svg>`;
  const say = el('span', { class: 'k', text: `${out.setup.name} wants about ${need} s before the next layer (the dashed line)` }), box = el('div', { class: 'bars', html: svg });
  box.addEventListener('click', (e) => { const r = box.getBoundingClientRect(), i = Math.min(n - 1, Math.max(0, Math.floor((e.clientX - r.left) / r.width * n))), b = bars[i]; say.textContent = `Layer ${b.a + 1}, ${b.z.toFixed(1)} mm up: ${b.s < 100 ? `${b.s.toFixed(1)} s` : clock(b.s)}`; for (const x of box.querySelectorAll('.on')) x.classList.remove('on'); box.querySelectorAll('.hit')[i].classList.add('on'); o.layer((L[b.a + 1]?.t ?? total + 1) - 0.01); });
  return [el('h3', { class: 'k', text: 'Seconds a layer' }), box, say];
}
