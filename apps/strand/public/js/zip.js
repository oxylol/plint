// Zip files, there and back: 3MF is one.
const table = new Uint32Array(256).map((_, i) => { for (let k = 0; k < 8; k++) i = i & 1 ? (i >>> 1) ^ 0xedb88320 : i >>> 1; return i >>> 0; });
export function crc32(u) { let c = 0xffffffff; for (let i = 0; i < u.length; i++) c = table[(c ^ u[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
const pipe = async (u, stream) => new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(stream)).arrayBuffer());

/** files: [{ name, data: string | Uint8Array }] */
export async function zip(files) {
  const enc = new TextEncoder(), parts = [], dir = []; let at = 0;
  const d = new Date(), time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1), date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  for (const f of files) {
    const raw = typeof f.data === 'string' ? enc.encode(f.data) : f.data, name = enc.encode(f.name), packed = raw.length ? await pipe(raw, new CompressionStream('deflate-raw')) : raw, crc = crc32(raw), store = !raw.length;
    const h = new DataView(new ArrayBuffer(30)); h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, store ? 0 : 8, true); h.setUint16(10, time, true); h.setUint16(12, date, true); h.setUint32(14, crc, true); h.setUint32(18, packed.length, true); h.setUint32(22, raw.length, true); h.setUint16(26, name.length, true);
    const c = new DataView(new ArrayBuffer(46)); c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true); c.setUint16(10, store ? 0 : 8, true); c.setUint16(12, time, true); c.setUint16(14, date, true); c.setUint32(16, crc, true); c.setUint32(20, packed.length, true); c.setUint32(24, raw.length, true); c.setUint16(28, name.length, true); c.setUint32(42, at, true);
    parts.push(new Uint8Array(h.buffer), name, packed); dir.push(new Uint8Array(c.buffer), name); at += 30 + name.length + packed.length;
  }
  const size = dir.reduce((s, u) => s + u.length, 0), e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, at, true);
  const all = [...parts, ...dir, new Uint8Array(e.buffer)], out = new Uint8Array(all.reduce((s, u) => s + u.length, 0)); let o = 0; for (const u of all) { out.set(u, o); o += u.length; }
  return out;
}

export async function unzip(u, want = () => true) {
  const v = new DataView(u.buffer, u.byteOffset, u.byteLength); let e = u.length - 22; while (e >= 0 && v.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) throw new Error('This is not a 3MF file I can read.');
  const n = v.getUint16(e + 10, true), out = {}; let p = v.getUint32(e + 16, true), total = 0;
  for (let i = 0; i < n; i++) {
    const how = v.getUint16(p + 10, true), size = v.getUint32(p + 20, true), full = v.getUint32(p + 24, true), nl = v.getUint16(p + 28, true), xl = v.getUint16(p + 30, true), cl = v.getUint16(p + 32, true), at = v.getUint32(p + 42, true), name = new TextDecoder().decode(u.subarray(p + 46, p + 46 + nl));
    p += 46 + nl + xl + cl; if (!want(name)) continue;
    total += full; if (total > 1.5e9) throw new Error('The file unpacks to more than this can hold.');
    const s = at + 30 + v.getUint16(at + 26, true) + v.getUint16(at + 28, true), body = u.subarray(s, s + size);
    out[name] = how === 0 ? body : await pipe(body, new DecompressionStream('deflate-raw'));
  }
  return out;
}
