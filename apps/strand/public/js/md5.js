// MD5 of a byte array, as hex. The printer compares the G-code in a .gcode.3mf with the sum beside it.
const K = new Uint32Array(64).map((_, i) => Math.floor(Math.abs(Math.sin(i + 1)) * 2 ** 32)), R = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
export function md5(u) {
  let a0 = 0x67452301, b0 = 0xefcdab89 | 0, c0 = 0x98badcfe | 0, d0 = 0x10325476;
  const n = u.length, full = n & ~63, tail = new Uint8Array(((n - full + 9 + 63) & ~63)), M = new Int32Array(16);
  tail.set(u.subarray(full)); tail[n - full] = 128; const v = new DataView(tail.buffer); v.setUint32(tail.length - 8, (n * 8) >>> 0, true); v.setUint32(tail.length - 4, Math.floor(n / 2 ** 29), true);
  const block = (s, o) => {
    for (let i = 0; i < 16; i++, o += 4) M[i] = s[o] | (s[o + 1] << 8) | (s[o + 2] << 16) | (s[o + 3] << 24);
    let a = a0, b = b0, c = c0, d = d0;
    for (let i = 0; i < 64; i++) {
      let f, g; if (i < 16) { f = (b & c) | (~b & d); g = i; } else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; } else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) & 15; } else { f = c ^ (b | ~d); g = (7 * i) & 15; }
      f = (f + a + K[i] + M[g]) | 0; a = d; d = c; c = b; const r = R[(i >> 4) * 4 + (i & 3)]; b = (b + ((f << r) | (f >>> (32 - r)))) | 0;
    }
    a0 = (a0 + a) | 0; b0 = (b0 + b) | 0; c0 = (c0 + c) | 0; d0 = (d0 + d) | 0;
  };
  for (let o = 0; o < full; o += 64) block(u, o); for (let o = 0; o < tail.length; o += 64) block(tail, o);
  return [a0, b0, c0, d0].map((x) => [0, 8, 16, 24].map((s) => ((x >>> s) & 255).toString(16).padStart(2, '0')).join('')).join('');
}
