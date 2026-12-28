// STEP / IGES / BREP reader (OpenCascade compiled to WebAssembly) off the main thread.
importScripts('/vendor/occt/occt-import-js.js');
let occt = null;
onmessage = async (e) => {
  const { id, format, check, buffer, params } = e.data;
  try {
    occt ||= await occtimportjs({ locateFile: (f) => `/vendor/occt/${f}` });
    const bytes = new Uint8Array(buffer);
    const fn = { step: 'ReadStepFile', iges: 'ReadIgesFile', brep: 'ReadBrepFile' }[format];
    const r = occt[fn](bytes, format === 'brep' ? null : params);
    // only what the main thread needs (typed arrays transfer cheaply)
    const meshes = (r.meshes || []).map((m) => ({ attributes: { position: { array: Float32Array.from(m.attributes.position.array) } }, index: { array: Uint32Array.from(m.index.array) }, name: m.name, ...(check ? { open: openEdges(m.attributes.position.array, m.index.array) } : {}) }));
    postMessage({ id, result: { success: r.success, meshes } });
  } catch (err) {
    postMessage({ id, error: String(err?.message || err) });
  }
};

// how many edges of a body's mesh lack their other side: 0 for a closed body. Corners closer than 1 µm are one; when
// that leaves gaps, closer than 0.02 mm (neighbouring faces may split an edge a hair apart).
function openEdges(P, I) {
  let open = 0;
  for (const cell of [1e-3, 2e-2]) {
    const ids = new Map(), id = new Uint32Array(P.length / 3);
    for (let i = 0; i < id.length; i++) {
      const k = `${Math.round(P[3 * i] / cell)},${Math.round(P[3 * i + 1] / cell)},${Math.round(P[3 * i + 2] / cell)}`;
      let n = ids.get(k);
      if (n === undefined) ids.set(k, n = ids.size);
      id[i] = n;
    }
    const n = ids.size, odd = new Set();
    for (let i = 0; i < I.length; i += 3) {
      const a = id[I[i]], b = id[I[i + 1]], c = id[I[i + 2]];
      if (a === b || b === c || a === c) continue;
      for (const [p, q] of [[a, b], [b, c], [c, a]]) { const k = p < q ? p * n + q : q * n + p; if (!odd.delete(k)) odd.add(k); }
    }
    open = odd.size;
    if (!open) break;
  }
  return open;
}
