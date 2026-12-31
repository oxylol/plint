// Pictures and documents on their way in.
const load = (file) => new Promise((ok, no) => { const u = URL.createObjectURL(file), i = new Image(); i.onload = () => { URL.revokeObjectURL(u); ok(i); }; i.onerror = () => { URL.revokeObjectURL(u); no(new Error(`${file.name || 'The picture'} cannot be read as a picture.`)); }; i.src = u; });
function draw(img, max) { const k = Math.min(1, max / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height)), c = document.createElement('canvas'); c.width = Math.max(1, Math.round((img.naturalWidth || img.width) * k)); c.height = Math.max(1, Math.round((img.naturalHeight || img.height) * k)); const g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, c.width, c.height); return c; }
/** a jpeg no larger than `max` across: { url, data, media } */
export async function shrink(file, max = 1568, q = 0.86) { const url = draw(await load(file), max).toDataURL('image/jpeg', q); return { url, data: url.slice(url.indexOf(',') + 1), media: 'image/jpeg' }; }
export const thumb = async (file, max = 220) => draw(await load(file), max).toDataURL('image/jpeg', 0.8);
/** how light each point is, 0 to 255: what the Picture design prints */
export async function grey(file, max = 320) { const c = draw(await load(file), max), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, out = new Uint8Array(c.width * c.height); for (let i = 0; i < out.length; i++) out[i] = Math.round(d[i * 4] * 0.299 + d[i * 4 + 1] * 0.587 + d[i * 4 + 2] * 0.114); return { w: c.width, h: c.height, data: out }; }
export const toB64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 32768) s += String.fromCharCode(...u8.subarray(i, i + 32768)); return btoa(s); };
export const fromB64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
export const bytesOf = (dataUrl) => fromB64(dataUrl.slice(dataUrl.indexOf(',') + 1));
export const b64File = async (file) => toB64(new Uint8Array(await file.arrayBuffer()));
export function save(bytes, name, mime) { const u = URL.createObjectURL(new Blob([bytes], { type: mime })), a = document.createElement('a'); a.href = u; a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 60_000); }
