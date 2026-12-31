// Fetches what Bambu Studio itself uses for the P2S (start, end and layer code, limits, filament settings) from its
// public repository into one JSON file. That project is AGPL and this repository is public, so the result lives with the
// data and is never committed.   node scripts/fetch-profiles.mjs [out.json] [commit]
import { writeFile, mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

const REPO = 'bambulab/BambuStudio';
export const NOZZLES = ['0.2', '0.4', '0.6', '0.8'];
export const FILAMENTS = ['Generic PLA', 'Bambu PLA Basic', 'Bambu PLA Matte', 'Bambu PLA Silk+', 'Generic PLA-CF', 'Generic PETG', 'Generic PETG HF', 'Generic TPU', 'Generic ABS', 'Generic ASA'];

export async function fetchProfiles({ ref, log = () => {} } = {}) {
  const get = async (url, json = true) => {
    const r = await fetch(url, { headers: { 'User-Agent': 'strand' }, signal: AbortSignal.timeout(30_000) });
    if (!r.ok) throw Object.assign(new Error(`${r.status} for ${url}`), { status: r.status });
    return json ? r.json() : r.text();
  };
  const sha = ref || (await get(`https://api.github.com/repos/${REPO}/commits/master`)).sha;
  const base = `https://raw.githubusercontent.com/${REPO}/${sha}/resources/profiles/BBL`;
  const seen = new Map();
  const file = async (kind, name) => {
    const key = `${kind}/${name}`;
    if (!seen.has(key)) seen.set(key, get(`${base}/${kind}/${encodeURIComponent(name)}.json`));
    return seen.get(key);
  };
  // a profile is its parent, then the templates it includes, then its own keys
  const flat = async (kind, name) => {
    const own = await file(kind, name);
    const parent = own.inherits ? await flat(kind, own.inherits) : {};
    let included = {};
    for (const inc of own.include || []) included = { ...included, ...(await file(kind, inc)) };
    const { inherits, include, ...rest } = own;
    for (const k of ['name', 'type', 'from', 'instantiation', 'setting_id']) delete included[k];
    return { ...parent, ...included, ...rest };
  };
  const machines = {}, processes = {}, filaments = {};
  for (const n of NOZZLES) {
    const printer = `Bambu Lab P2S ${n} nozzle`, m = machines[n] = await flat('machine', printer); log(`machine ${n}`);
    processes[n] = await flat('process', String(m.default_print_profile)); log(`process ${n}`);
    // a filament has one profile for most nozzles and its own for some; not every filament goes with every nozzle
    for (const f of FILAMENTS) {
      for (const name of [`${f} @BBL P2S ${n} nozzle`, `${f} @BBL P2S`]) {
        const p = await flat('filament', name).catch((e) => { if (e.status === 404) return null; throw e; });
        if (p && (p.compatible_printers || []).includes(printer)) { (filaments[n] ||= {})[f] = p; break; }
      }
      log(`filament ${f} ${n}: ${filaments[n]?.[f] ? filaments[n][f].name : 'none'}`);
    }
  }
  const model = await file('machine', 'Bambu Lab P2S');
  return { version: 2, source: `https://github.com/${REPO}`, commit: sha, fetched: new Date().toISOString(), model_id: model.model_id, machines, processes, filaments };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const out = process.argv[2] || 'profiles.json';
  const p = await fetchProfiles({ ref: process.argv[3], log: (s) => console.log(s) });
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, JSON.stringify(p));
  console.log(`${out}: commit ${p.commit.slice(0, 10)}, ${Object.keys(p.machines).length} nozzles, ${Object.values(p.filaments).reduce((s, f) => s + Object.keys(f).length, 0)} filament profiles`);
}
