// What the simulator saw, as findings in plain words: for the Check tab and, as text, for Claude.
import { ON, SIDE, STEEP, FREE, BED, BLOB_CLS } from './sim.js';
import { FIL_AREA } from './machine.js';

const r1 = (v) => Math.round(v * 10) / 10, r2 = (v) => Math.round(v * 100) / 100;
const at = (o) => `X${r1(o.x)} Y${r1(o.y)} Z${r2(o.z)}`;
export const clock = (s) => { s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h ? `${h} h ${String(m).padStart(2, '0')} min` : m ? `${m} min ${String(s % 60).padStart(2, '0')} s` : `${s} s`; };

const HIT = {
  tip: ['The nozzle runs through printed plastic', 'mm deep', 'Lift before the travel, or go around.'],
  cone: ['The side of the nozzle touches printed plastic', 'mm too low', 'Make the slope gentler or the wave lower, or print the high part later.'],
  head: ['The print head runs into printed plastic', 'mm too low', 'The nozzle sticks out only 4.2 mm: nothing within 72 mm may stand higher than that above it. Print everything at about the same height.'],
  rod: ['The rods run into printed plastic', 'mm too low', 'Nothing on the bed may stand more than 32 mm above the nozzle.'],
};

/** findings: [{ level: 'fault'|'warn'|'note', id, title, text, fix, places: [{line, move, x, y, z}], count }] */
export function findings(r, prog, { setup }) {
  const out = [];
  const add = (level, id, title, text, places = [], count = places.length, fix = '') => out.push({ level, id, title, text, fix, count, places: places.slice(0, 60).map((p) => ({ line: p.line, move: p.move, x: p.x, y: p.y, z: p.z, amount: p.amount })) });
  const s = r.stats, noz = setup.nozzle, m = setup;

  for (const e of prog.errors.slice(0, 12)) add('fault', 'code', e.msg, '', [{ line: e.line }]);
  if (prog.errors.length > 12) add('fault', 'code', `${prog.errors.length - 12} more lines with mistakes`, '', prog.errors.slice(12, 72).map((e) => ({ line: e.line })));
  if (s.empty) { if (!prog.errors.length) add('fault', 'empty', 'Nothing is printed', 'The program has no move that lays plastic.'); return out; }

  if (setup.unfit) add('fault', 'unfit', `${m.name} does not go through a 0.2 mm nozzle`, 'Bambu has no profile for it: it clogs.', [], 1, 'Take the 0.4 nozzle or another material.');
  if (setup.unfitPlate) add('fault', 'plate', `${m.name} does not print on the Cool Plate SuperTack`, 'Bambu has no bed temperature for it there.', [], 1, 'Take the textured or the smooth plate.');
  const worst = (a) => a.reduce((x, y) => (y.amount > x.amount ? y : x), a[0]);
  if (r.outside.length) { const w = worst(r.outside); add('fault', 'outside', 'It leaves the printer', `${r1(w.amount)} mm outside the ${'256 × 256 × 256'} mm at ${at(w)}.`, r.outside); }
  if (r.below.length) { const w = worst(r.below); add('fault', 'below', 'The nozzle goes into the bed', `${r2(w.amount)} mm below it at ${at(w)}.`, r.below); }
  for (const k of ['tip', 'cone', 'head', 'rod']) {
    const h = r.hits.filter((x) => x.kind === k);
    if (!h.length) continue;
    const w = worst(h), small = (k === 'tip' || k === 'cone') && w.amount < 0.25;
    add(small ? 'warn' : 'fault', k, small ? HIT[k][0].replace('runs through', 'scrapes').replace('touches', 'grazes') : HIT[k][0], `${r2(w.amount)} ${HIT[k][1]} at ${at(w)}${h.length > 1 ? `, the worst of ${h.length} places` : ''}.`, h, h.length, HIT[k][2]);
  }
  if (r.cold.length) add('fault', 'cold', 'It prints with a cold nozzle', `Below 170 °C the printer refuses to push plastic (line ${r.cold[0].line}).`, r.cold);
  if (r.hot.length) { const w = worst(r.hot), many = w.amount / setup.vmax; add(many > 1.25 ? 'fault' : 'warn', 'flow', 'More plastic than the nozzle can melt', `${r1(w.amount)} mm³/s, and ${m.name} through a ${noz} mm nozzle takes ${r1(setup.vmax)}. First at line ${r.hot[0].line}.`, r.hot, r.hot.length, 'Print slower there, or thinner.'); }

  // the first layer
  if (s.cls[BED] < 1) add('fault', 'nobed', 'Nothing touches the bed', `The lowest strand is at Z${r2(s.firstZ)}, too high to reach the bed.`);
  else {
    const h = s.box.z1, a = s.bedArea;
    if (h > 25 && a < 120) add('warn', 'foot', 'A small foot for its height', `${Math.round(a)} mm² on the bed for ${Math.round(h)} mm of height: it may come loose.`, [], 1, 'Add a brim.');
  }

  // strands in the air
  const strands = r.runs.filter((q) => q.kind === 'strand'), lost = strands.filter((q) => !q.startHeld && (q.len > 3 || (q.len > 1 && !q.endHeld))), loose = strands.filter((q) => q.startHeld && !q.endHeld), bridge = strands.filter((q) => q.startHeld && q.endHeld);
  const steepOf = (q) => Math.atan2(q.up, Math.max(1e-6, q.flat)) * 180 / Math.PI;
  const longest = (a) => a.reduce((x, y) => (y.len > x.len ? y : x), a[0]);
  if (lost.length) { const w = longest(lost); add('fault', 'lost', 'Strands start in the air', `${lost.length} ${lost.length > 1 ? 'strands have' : 'strand has'} nothing to hold on to where ${lost.length > 1 ? 'they start' : 'it starts'}; the longest is ${r1(w.len)} mm, at ${at(w)} (line ${w.line}).`, lost, lost.length, 'Start every free strand on printed plastic and wait there a moment.'); }
  const balls = r.runs.filter((q) => q.kind === 'blob');
  if (balls.length) add('fault', 'lostblob', 'Blobs in the air', `${balls.length} ${balls.length > 1 ? 'blobs have' : 'blob has'} nothing below, first at ${at(balls[0])}.`, balls);
  const hops = bridge.filter((q) => q.len < 5).length, long = bridge.filter((q) => q.len >= 5);
  if (hops > 20) add('note', 'woven', 'Woven', `The strand hops from crossing to crossing: ${hops} hops of up to ${r1(longest(bridge.filter((q) => q.len < 5)).len)} mm. That short, they hold.`);
  if (long.length) { const w = longest(long); add(w.len > 60 ? 'warn' : 'note', 'bridge', 'Bridges', `${long.length} free ${long.length > 1 ? 'strands' : 'strand'} held at both ends, the longest ${r1(w.len)} mm at ${at(w)}. They sag in the middle; how much is not calculated.`, long); }
  if (loose.length) { const w = longest(loose), flat = loose.filter((q) => steepOf(q) < 25 && q.len > 8); add(flat.length ? 'warn' : 'note', 'loose', 'Free ends', `${loose.length} ${loose.length > 1 ? 'strands are' : 'strand is'} held at one end only, the longest ${r1(w.len)} mm at ${at(w)}. ${flat.length ? 'Nearly level ones longer than 8 mm bend down before they set.' : 'How much they bend is not calculated.'}`, loose); }
  const fast = strands.filter((q) => q.len > 5 && q.speed > (q.endHeld && q.startHeld && steepOf(q) < 25 ? (q.len < 12 ? 60 : 40) : 12));
  if (fast.length) { const w = fast.reduce((x, y) => (y.speed > x.speed ? y : x)); add('warn', 'fastair', 'Free strands printed fast', `${Math.round(w.speed)} mm/s at line ${w.line}. A strand in the air must set as it leaves the nozzle: 2 to 10 mm/s is usual, a bridge takes up to about 30.`, fast); }
  const warm = strands.filter((q) => q.len > 5 && q.fan < 60);
  if (warm.length && m.fan >= 80) add('warn', 'fanair', 'Free strands with little fan', `The fan is at ${Math.round(Math.min(...warm.map((q) => q.fan)))} % at line ${warm[0].line}. Full fan sets the strand sooner.`, warm);
  const steep = s.cls[STEEP];
  if (steep > 20 && steep > s.path * 0.01) add('note', 'steep', 'Steep overhang', `${Math.round(steep)} mm of strand lies on less than half its width.`);
  if (s.cls[SIDE] > 20) add('note', 'side', 'Held from the side', `${Math.round(s.cls[SIDE])} mm of strand has nothing below and holds on to the strand beside it. That works slowly and with full fan.`);

  // layers that are over before they have set
  if (prog.layers.length > 4) {
    const T = r.plan.T, L = prog.layers, quick = [];
    for (let i = 1; i + 1 < L.length; i++) { const t = T[Math.max(0, L[i + 1].move - 1)] - T[Math.max(0, L[i].move - 1)]; if (t > 0.05 && t < setup.set * 0.4 && L[i].z > 1) quick.push({ line: L[i].line, move: L[i].move, x: 0, y: 0, z: L[i].z, amount: t }); }
    if (quick.length > 2) { const w = quick.reduce((x, y) => (y.amount < x.amount ? y : x)); add('warn', 'soft', 'Layers without time to set', `${quick.length} layers take less than ${r1(setup.set * 0.4)} s, the quickest ${r1(w.amount)} s at line ${w.line}. ${m.name} wants about ${setup.set} s before the next layer goes on.`, quick, quick.length, 'Print those slower, or two of the thing at once.'); }
  }

  // the strand itself
  const lh = setup.layer;
  if (r.wide.length) { const w = worst(r.wide); add('warn', 'wide', 'Very wide strands', `${r1(w.amount)} mm at line ${w.line}; a ${noz} mm nozzle spreads to about ${r1(noz * 2.5)}.`, r.wide); }
  const nar = r.thin.filter((q) => q.kind === 'narrow'), sq = r.thin.filter((q) => q.kind === 'squeezed');
  if (nar.length) add('warn', 'narrow', 'Very thin strands', `${r2(Math.min(...nar.map((q) => q.amount)))} mm wide at line ${nar[0].line}, less than the nozzle's hole: they break.`, nar);
  if (sq.length) add('warn', 'squeezed', 'The nozzle is almost against the plastic', `Less than 0.05 mm of room at line ${sq[0].line}.`, sq);
  if (r.twice.length && s.twice > Math.max(20, s.path * 0.002)) { const w = worst(r.twice); add('warn', 'twice', 'Printed twice at the same height', `${Math.round(s.twice)} mm of strand is laid where plastic already is, first at line ${r.twice[0].line}. It has nowhere to go and heaps up.`, r.twice); void w; }
  if (r.slowZ.length) add('note', 'slow', 'The printer cannot go that fast', `The program asks for more than an axis can do (Z goes 20 mm/s at most), first at line ${r.slowZ[0].line}. It prints slower there.`, r.slowZ);
  if (s.travelsOpen > 5 && s.travelsOpenLen > 100) add('note', 'ooze', 'Travels without retracting', `${s.travelsOpen} moves, ${Math.round(s.travelsOpenLen)} mm in all, drag a thread along.`, [], s.travelsOpen, `Pull the filament back ${setup.retract} mm before a travel (G1 E-${setup.retract} F1800) and push it forward after.`);
  if (s.firstZ > lh[1] + 0.02) add('warn', 'first', 'A high first layer', `It starts at Z${r2(s.firstZ)}; up to ${lh[1]} mm sticks well.`);
  for (const w of prog.warnings.slice(0, 12)) add('note', 'code', w.msg, '', [{ line: w.line }], w.count || 1);
  const order = { fault: 0, warn: 1, note: 2 };
  return out.sort((a, b) => order[a.level] - order[b.level]);
}

export function facts(r, prog, { setup }) {
  const s = r.stats;
  if (s.empty) return null;
  return {
    time: s.time, timeText: clock(s.time), grams: s.grams, metres: s.filament / 1000, size: [s.box.x1 - s.box.x0, s.box.y1 - s.box.y0, s.box.z1], box: s.box,
    layers: prog.layers.length, moves: s.moves, path: s.path / 1000, maxFlow: s.maxFlow, flowLimit: setup.vmax, slope: s.maxSlope, bedArea: s.bedArea,
    footing: { bed: s.cls[BED], on: s.cls[ON], side: s.cls[SIDE], steep: s.cls[STEEP], free: s.cls[FREE], blobs: s.blobs }, freeMax: s.maxFree, retracts: s.retracts,
  };
}

/** the same as text, for Claude */
export function reportText(r, prog, opts, list = findings(r, prog, opts)) {
  const f = facts(r, prog, opts), L = [];
  if (f) {
    L.push(`Time ${f.timeText}, ${r1(f.grams)} g, ${r2(f.metres)} m of filament. Size ${r1(f.size[0])} × ${r1(f.size[1])} × ${r2(f.size[2])} mm (X ${r1(f.box.x0)}..${r1(f.box.x1)}, Y ${r1(f.box.y0)}..${r1(f.box.y1)}). ${f.moves} moves${f.layers ? `, ${f.layers} layer marks` : ''}.`);
    const t = f.footing, all = t.bed + t.on + t.side + t.steep + t.free || 1, pc = (v) => `${r1(v / all * 100)} %`;
    L.push(`Strand lies: ${pc(t.bed)} on the bed (${Math.round(f.bedArea)} mm² of contact), ${pc(t.on)} on printed plastic, ${pc(t.steep)} steep, ${pc(t.side)} held from the side only, ${pc(t.free)} free in the air${t.blobs ? `; ${t.blobs} blobs` : ''}.`);
    L.push(`Highest flow ${r1(f.maxFlow)} of ${r1(f.flowLimit)} mm³/s. Steepest curved move ${r1(f.slope)}°. Longest free strand ${r1(f.freeMax)} mm.`);
  }
  if (!list.some((q) => q.level !== 'note')) L.push(`No faults, no warnings${list.length ? '; notes' : ''}.`);
  for (const q of list) {
    const lines = q.places.filter((p) => p.line).slice(0, 6).map((p) => p.line);
    L.push(`${q.level.toUpperCase()}: ${q.title}. ${q.text}${lines.length && !/line \d/.test(q.text) ? ` Lines ${lines.join(', ')}${q.count > lines.length ? ', …' : ''}.` : ''}${q.fix ? ` ${q.fix}` : ''}`);
  }
  return L.join('\n');
}
export { FIL_AREA };
