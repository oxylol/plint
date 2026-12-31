// The work lives on the server, so the PC and the phone open the same print. What goes there is gzipped.
async function pack(o) {
  const text = JSON.stringify(o); if (text.length < 4000 || !window.CompressionStream) return { body: text, headers: { 'Content-Type': 'application/json' } };
  const s = new Blob([text]).stream().pipeThrough(new CompressionStream('gzip')); return { body: await new Response(s).blob(), headers: { 'Content-Type': 'application/json', 'x-packed': 'gzip' } };
}
export async function api(path, { method = 'GET', json, body, raw = false } = {}) {
  const o = { method }; if (json !== undefined) Object.assign(o, await pack(json)); else if (body !== undefined) o.body = body;
  let r; try { r = await fetch(`/api/${path}`, o); } catch { throw new Error('Plint does not answer. Is the network there?'); }
  if (raw && r.ok) return r; let out = null; try { out = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) { const e = new Error(out?.error || `The server answered ${r.status}.`); e.status = r.status; throw e; } return out;
}
export const local = {
  get(k, d = null) { try { const v = localStorage.getItem(`strand.${k}`); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { if (v === null || v === undefined || v === '') localStorage.removeItem(`strand.${k}`); else localStorage.setItem(`strand.${k}`, JSON.stringify(v)); } catch { /* private window */ } },
};
// the chat is kept in this browser only: it can hold pictures, and each device has its own talk
const DB = () => new Promise((ok, no) => { const q = indexedDB.open('strand', 1); q.onupgradeneeded = () => q.result.createObjectStore('kv'); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); });
export const big = {
  async get(k) { try { const db = await DB(); return await new Promise((ok) => { const q = db.transaction('kv').objectStore('kv').get(k); q.onsuccess = () => ok(q.result ?? null); q.onerror = () => ok(null); }); } catch { return null; } },
  async set(k, v) { try { const db = await DB(); await new Promise((ok) => { const t = db.transaction('kv', 'readwrite'); if (v === null) t.objectStore('kv').delete(k); else t.objectStore('kv').put(v, k); t.oncomplete = ok; t.onerror = ok; t.onabort = ok; }); } catch { /* it is only the chat */ } },
};
