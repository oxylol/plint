// Fusion designs (.f3d, .f3z) and DXF drawings: the server reads them (cad/read.py, /api/cad); what is in them besides
// the shape — parameters, timeline, sketches, CAM, contours, dimensions — is kept as text that Claude gets in short
// with the message and looks up with read_cad_file.
//   design = { kind: 'fusion'|'dxf', name, summary, sections: [{ id, title, items: [{ name, line, text? }] }] }
export const CAD_LIMIT = 280 * 1024 * 1024;
export const isFusionFile = (name) => /\.(f3d|f3z)$/i.test(name);
export const isDxfFile = (name) => /\.dxf$/i.test(name);

// data: the File itself, so that a large one is sent from disk
export async function readCad(name, data) {
  if ((data.size ?? data.length) > CAD_LIMIT) throw new Error('larger than 280 MB');
  const r = await fetch(`/api/cad?name=${encodeURIComponent(name)}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: data });
  const out = await r.json().catch(() => ({ error: `Server error ${r.status}` }));
  if (!r.ok || out.error) throw new Error(out.error || `Server error ${r.status}`);
  return out;
}

// the drawing as a PNG for Claude, black on white
export async function svgToPng(svg, longest = 2000) {
  const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
  try {
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error('the drawing could not be shown')); img.src = url; });
    const [w, h] = (/viewBox="([^"]+)"/.exec(svg)?.[1] || '0 0 4 3').split(/[\s,]+/).slice(2).map(Number);
    const k = longest / Math.max(w, h);
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
    const g = c.getContext('2d');
    g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height);
    g.drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL('image/png').split(',')[1];
  } finally {
    URL.revokeObjectURL(url);
  }
}

const KIND = { fusion: 'Fusion design', dxf: 'DXF drawing' };
const listing = (d) => d.sections.map((s) => `${s.id} (${s.items.length})`).join(', ');

// with every message: what the design holds, not all of it. lookup: Claude has read_cad_file (Iteration 2)
export function designBrief(d, lookup = true) {
  return [`${KIND[d.kind] || 'CAD file'} “${d.name}”: ${d.summary}`,
    d.sections.length ? `${lookup ? 'More of it with read_cad_file, sections' : 'It holds'}: ${listing(d)}.` : ''].filter(Boolean).join('\n');
}

// once, in the message a drawing is attached to: everything that fits, the rest by name
export function designInline(d, lookup = true, max = lookup ? 16000 : 60000) {
  const o = [designBrief(d, lookup)];
  let left = max - o[0].length;
  for (const s of d.sections) {
    const full = s.items.map((i) => i.text || i.line).join('\n');
    const short = s.items.map((i) => i.line).join('\n');
    const body = full.length <= left ? full : short.length <= left ? `${short}\n(in short${lookup ? ': read_cad_file gives the steps of one' : ''})` : `${short.slice(0, Math.max(0, left)).split('\n').slice(0, -1).join('\n')}\n… (${s.items.length} in all${lookup ? ': read_cad_file gives the rest' : ', the rest left out'})`;
    o.push(`## ${s.title}\n${body}`);
    left -= body.length;
    if (left < 400 && s !== d.sections.at(-1)) { o.push(`(The sections after this one${lookup ? ': read_cad_file' : ' are left out'}.)`); break; }
  }
  return o.join('\n');
}

// the read_cad_file tool → { text, title } or { error }
export function readDesign(designs, { file, section, item, from } = {}, max = 24000) {
  if (!designs.length) return { error: 'No Fusion design or DXF drawing is loaded or attached.' };
  const low = (v) => String(v ?? '').trim().toLowerCase();
  let pool = designs;
  if (low(file)) {
    pool = designs.filter((d) => low(d.name) === low(file));
    if (!pool.length) pool = designs.filter((d) => low(d.name).includes(low(file)));
    if (!pool.length) return { error: `There is no file called ${file}. Files: ${designs.map((d) => d.name).join(', ')}.` };
  }
  if (!low(section) && !low(item)) return { title: pool.map((d) => d.name).join(', '), text: pool.map(designBrief).join('\n\n') };
  const hits = pool.flatMap((d) => d.sections.filter((s) => !low(section) || s.id === low(section)).map((s) => ({ d, s })));
  if (!hits.length) return { error: `${pool.map((d) => d.name).join(', ')} has no ${section}. Sections: ${pool.map((d) => `${d.name}: ${listing(d) || 'none'}`).join('; ')}.` };
  if (low(item)) {
    const q = low(item);
    const find = (t) => hits.flatMap(({ d, s }) => s.items.filter(t).map((i) => ({ d, s, i })));
    let got = find((i) => low(i.name) === q);
    if (!got.length) got = find((i) => low(i.name).includes(q));
    if (!got.length) got = find((i) => low(i.text || i.line).includes(q));
    if (!got.length) return { error: `Nothing called “${item}”${low(section) ? ` in ${section}` : ''}. Read the section without item for its list.` };
    const long = got[0].i.text || got[0].i.line;
    if (got.length === 1 && long.length + 40 > max || Number(from) > 1) { // a page of its lines
      const lines = long.split('\n'), start = Math.min(lines.length, Math.max(1, Math.floor(Number(from) || 1))) - 1;
      let n = start, size = 0;
      while (n < lines.length && (n === start || size + lines[n].length < max - 200)) size += lines[n++].length + 1;
      return { title: `${item}${start || n < lines.length ? `, lines ${start + 1}–${n} of ${lines.length}` : ''}`, text: `[${got[0].s.id}] ${start ? `${got[0].i.name}, from line ${start + 1}:\n` : ''}${lines.slice(start, n).join('\n').slice(0, max)}${n < lines.length ? `\n… ${lines.length - n} more lines: call again with the same item and from ${n + 1}.` : ''}` };
    }
    const o = [];
    let left = max;
    for (const { s, i } of got) {
      const t = `[${s.id}] ${i.text || i.line}`;
      if (o.length && t.length > left) { o.push(`… ${got.length - o.length} more match: be more exact.`); break; }
      o.push(t.length > max ? `${t.slice(0, max)}\n… (cut)` : t);
      left -= t.length;
    }
    return { title: `${item}`, text: o.join('\n') };
  }
  const o = [];
  let left = max;
  for (const { d, s } of hits) {
    const start = Math.max(0, Math.floor(Number(from) || 1) - 1);
    o.push(`${d.name} — ${s.title}${start ? `, from ${start + 1}` : ''}:`);
    const more = s.items.some((i) => i.text);
    let n = start;
    for (; n < s.items.length; n++) {
      const t = s.items[n].line;
      if (t.length > left && n > start) break;
      o.push(t.slice(0, max));
      left -= t.length + 1;
    }
    if (n < s.items.length) o.push(`… ${s.items.length - n} more: call again with from ${n + 1}, or item for one.`);
    else if (more) o.push('(item gives one of them in full.)');
  }
  return { title: `${low(section)}${hits.length === 1 ? ` · ${hits[0].d.name}` : ''}`, text: o.join('\n') };
}
