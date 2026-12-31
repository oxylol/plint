// The page's side of the simulator. Two workers: a quick one draws while a slider moves, the other does the whole
// simulation, reads models and makes the file. Of the same kind of job only the newest waits: a slider asks far more
// often than it can be answered.
class Bench {
  constructor() { this.waiting = new Map(); this.next = new Map(); this.busy = new Set(); this.id = 0; this.start(); }
  start() {
    const w = this.w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    w.onmessage = ({ data }) => { const p = this.waiting.get(data.id); this.waiting.delete(data.id); if (!p) return; this.busy.delete(p.lane); if (data.error) p.no(new Error(data.error)); else p.ok(data.out); this.pump(p.lane); };
    w.onerror = (e) => { const all = [...this.waiting.values()]; this.waiting.clear(); this.busy.clear(); w.terminate(); this.start(); this.onrestart?.(); for (const p of all) p.no(new Error(e.message || 'The simulator stopped.')); };
  }
  send(lane, msg, ok, no, transfer) { const id = ++this.id; this.waiting.set(id, { ok, no, lane }); this.busy.add(lane); this.w.postMessage({ ...msg, job: id }, transfer || []); }
  pump(lane) { const q = this.next.get(lane); if (!q || this.busy.has(lane)) return; this.next.delete(lane); this.send(lane, ...q); }
  /** the answer, or null when a newer one took its place */
  latest(lane, msg) { return new Promise((ok, no) => { if (this.busy.has(lane)) { this.next.get(lane)?.[1](null); this.next.set(lane, [msg, ok, no]); } else this.send(lane, msg, ok, no); }); }
  ask(msg, transfer) { return new Promise((ok, no) => this.send(`one${this.id}`, msg, ok, no, transfer)); }
}
export const full = new Bench(), quick = new Bench();
