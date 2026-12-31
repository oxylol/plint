// The clock under the 3D view: play, scrub, step a layer, and what the printer does at that moment.
import { $, num } from './ui.js';
const RATES = [1, 10, 60, 300, 1000];
const two = (n) => String(n).padStart(2, '0');
export const hms = (s) => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`; };

export class Player {
  constructor(viewer, { onLine } = {}) {
    this.v = viewer; this.onLine = onLine; this.t = Infinity; this.rate = 60; this.playing = false; this.layerOnly = false;
    $('#play').onclick = () => this.toggle(); $('#prev').onclick = () => this.step(-1); $('#next').onclick = () => this.step(1);
    $('#scrub').addEventListener('input', (e) => { const at = Number(e.target.value) / 1000, d = this.data; this.stop(); if (d) this.go(at * d.total); });
    $('#rate').onclick = () => { this.rate = RATES[(RATES.indexOf(this.rate) + 1) % RATES.length]; $('#rate').textContent = `×${this.rate}`; };
    this.paint();
  }
  get data() { return this.v.data?.n ? this.v.data : null; }
  /** a new print: stay at the end, or where the clock stood */
  fresh() { if (this.playing) this.stop(); this.t = Infinity; this.go(Infinity); }
  layerAt(t) { const L = this.data?.layers || []; let a = 0, b = L.length; while (a < b) { const m = (a + b) >> 1; if (L[m].t <= t + 1e-3) a = m + 1; else b = m; } return a; }
  go(t, quiet) {
    const d = this.data; if (!d) { this.paint(); return; } this.t = t >= d.total ? Infinity : Math.max(0, t);
    const now = Math.min(this.t, d.total), k = this.layerAt(now === d.total ? d.total - 1e-3 : now);
    this.v.setTime(this.t, this.layerOnly && k ? d.layers[k - 1].t - 1e-3 : -1); this.paint(); if (!quiet) this.onLine?.(this.t === Infinity ? null : this.v.at(now)?.line ?? null);
  }
  step(n) {
    const d = this.data; if (!d) return; this.stop(); const L = d.layers; if (!L.length) { this.go(Math.min(this.t, d.total) + n * d.total / 50); return; }
    const now = Math.min(this.t, d.total), k = this.layerAt(now - 0.02), end = (i) => (i >= L.length ? d.total : L[i].t);   // stands at the end of layer k
    const j = Math.max(1, Math.min(L.length, (this.t === Infinity ? L.length : k) + n)); this.go(j >= L.length ? Infinity : end(j) - 0.01);
  }
  toggle() { if (this.playing) this.stop(); else this.start(); }
  start() {
    const d = this.data; if (!d) return; if (this.t === Infinity) this.t = 0; this.playing = true; this.last = performance.now(); this.paint();
    const f = (now) => { if (!this.playing) return; const dt = Math.min(0.1, (now - this.last) / 1000); this.last = now; const t = this.t + dt * this.rate, D = this.data; if (!D || t >= D.total) { this.stop(); this.go(Infinity); return; } this.go(t); requestAnimationFrame(f); }; requestAnimationFrame(f);
  }
  stop() { this.playing = false; this.paint(); }
  setLayerOnly(on) { this.layerOnly = on; this.go(this.t); }
  paint() {
    const d = this.data, on = !!d; $('#time').classList.toggle('off', !on); $('#play').classList.toggle('on', this.playing); $('#play').setAttribute('aria-label', this.playing ? 'Stop' : 'Play');
    const now = on ? Math.min(this.t, d.total) : 0, s = $('#scrub'), f = on && d.total ? now / d.total : 1; s.value = f * 1000; s.style.setProperty('--v', `${f * 100}%`); s.setAttribute('aria-valuetext', hms(now));
    $('#clock').innerHTML = on ? `<b>${hms(now)}</b><i> / ${hms(d.total)}</i>` : '<b>0:00</b>';
    if (!on) { for (const i of ['rZ', 'rL', 'rV', 'rW', 'rF']) $(`#${i}`).textContent = '–'; return; }
    const p = this.v.at(now), i = Math.max(1, p.i), o = i * 3, L = Math.hypot(d.pos[o] - d.pos[o - 3], d.pos[o + 1] - d.pos[o - 2], d.pos[o + 2] - d.pos[o - 1]), dt = d.posT[i] - d.posT[i - 1], end = this.t === Infinity;
    let a = 0, b = d.n; while (a < b) { const m = (a + b) >> 1; if (d.t[m * 2 + 1] < now) a = m + 1; else b = m; } const k = Math.min(d.n - 1, a);
    const Z = end ? d.top ?? (d.top = this.top()) : p.z, set = (id, v, u) => { const n = $(id), key = `${v}|${u}`; if (n.dataset.v !== key) { n.dataset.v = key; n.innerHTML = `${v}${u ? `<sub>${u}</sub>` : ''}`; } };
    set('#rZ', Z.toFixed(2), 'mm'); set('#rL', d.layers.length ? `${end ? d.layers.length : this.layerAt(now)}` : '–', d.layers.length ? `of ${d.layers.length}` : '');
    set('#rV', end ? '–' : dt > 0 ? String(Math.round(L / dt)) : '0', end ? '' : 'mm/s'); set('#rW', end ? '–' : (d.t[k * 2] <= now && now <= d.t[k * 2 + 1] + 1e-3 ? d.flow[k] : 0).toFixed(1), end ? '' : 'mm³'); set('#rF', end ? '–' : String(Math.round(d.fan[k])), end ? '' : '%');
  }
  top() { const d = this.data; let z = 0; for (let i = 0; i < d.n; i++) { const q = Math.max(d.a[i * 8 + 2], d.a[i * 8 + 5]) + d.a[i * 8 + 7] / 2; if (q > z) z = q; } return z; }
}
export { num };
