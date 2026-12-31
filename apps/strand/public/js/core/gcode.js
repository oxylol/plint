// Strand's G-code: ordinary Marlin/Bambu G-code for a 3D printer, plus the loops, variables and formulas of Fanuc's
// Macro B (the same as in CNC Studio), which the app unrolls into plain lines for the printer.
//
//   #1=0   #<radius>=30                       variables, by number or by name
//   WHILE [#1 LT 10] DO1 … END1               loops, nested as deep as needed
//   IF [#1 GT 5] THEN #2=1                    one-line condition;  IF […] THEN … ELSE … ENDIF over several lines
//   IF [#1 GT 5] GOTO 100   GOTO 100   N100   jumps
//   G1 X[128+#<r>*COS[#1]] E[BEAD]            formulas in any word, angles in degrees
//   BEAD W0.45 H0.2   |   BEAD D0.4           the strand's cross-section; E[BEAD] is then the filament this move needs
//   ;PRINT material=PLA temp=215 bed=55 …     what the start code needs (machine.js setupFor)
//   ;LAYER 3                                  a layer mark (for the report, the printer's display and time-lapse)
import { FIL_AREA, P2S, beadArea, roundArea } from './machine.js';

export class GcodeError extends Error { constructor(line, msg) { super(msg); this.line = line; } }

const LIMITS = { moves: 4_000_000, steps: 40_000_000, ms: 45_000 };

// ------------------------------------------------------------------ formulas
// a formula becomes one JavaScript function; only tokens this parser knows can end up in it
const FN1 = { SIN: 'sin(rad*', COS: 'cos(rad*', TAN: 'tan(rad*', ASIN: 'deg*asin(', ACOS: 'deg*acos(', SQRT: 'sqrt(', ABS: 'abs(', ROUND: 'round(', FIX: 'trunc(', FUP: 'fup(', FLOOR: 'floor(', CEIL: 'ceil(', LN: 'log(', EXP: 'exp(', SIGN: 'sign(' };
const CMP = { EQ: '===', NE: '!==', GT: '>', GE: '>=', LT: '<', LE: '<=' };

class Vars {
  constructor() { this.names = new Map(); }
  slot(name) { let i = this.names.get(name); if (i === undefined) { i = this.names.size; this.names.set(name, i); } return i; }
}

class Formula {
  constructor(src, line, vars) { this.s = src; this.i = 0; this.line = line; this.vars = vars; this.used = new Set(); this.bead = false; }
  fail(msg) { throw new GcodeError(this.line, `${msg} in "${this.s.trim().slice(0, 80)}"`); }
  ws() { while (this.s[this.i] === ' ' || this.s[this.i] === '\t') this.i++; }
  word(re) { this.ws(); re.lastIndex = this.i; const m = re.exec(this.s); if (m) this.i = re.lastIndex; return m; }
  or() { let a = this.and(); for (;;) { const m = this.word(/(OR|XOR)\b/iy); if (!m) return a; const b = this.and(); a = m[1].toUpperCase() === 'OR' ? `(+(${a}!==0||${b}!==0))` : `(+((${a}!==0)!==(${b}!==0)))`; } }
  and() { let a = this.cmp(); while (this.word(/AND\b/iy)) a = `(+(${a}!==0&&${this.cmp()}!==0))`; return a; }
  cmp() {
    const a = this.sum();
    const m = this.word(/(EQ|NE|GT|GE|LT|LE)\b|(==|!=|<>|>=|<=|>|<)/iy);
    if (!m) return a;
    const op = m[1] ? CMP[m[1].toUpperCase()] : { '==': '===', '!=': '!==', '<>': '!==' }[m[2]] || m[2];
    const b = this.sum();
    if (op === '===' || op === '!==') return `(+(${op === '!==' ? '!' : ''}same(${a},${b})))`;
    return `(+(${a}${op}${b}))`;
  }
  sum() { let a = this.term(); for (;;) { const m = this.word(/[+-]/y); if (!m) return a; a = `(${a}${m[0]}${this.term()})`; } }
  term() {
    let a = this.unary();
    for (;;) {
      const m = this.word(/([*/])|MOD\b/iy);
      if (!m) return a;
      const b = this.unary();
      a = m[1] ? `(${a}${m[1]}${b})` : `mod(${a},${b})`;
    }
  }
  unary() { const m = this.word(/[+-]/y); return m ? (m[0] === '-' ? `(-${this.unary()})` : this.unary()) : this.atom(); }
  group() {
    const open = this.word(/[[(]/y);
    if (!open) this.fail('Expected [');
    const a = this.or();
    if (!this.word(open[0] === '[' ? /\]/y : /\)/y)) this.fail(`Missing ${open[0] === '[' ? ']' : ')'}`);
    return a;
  }
  args() {
    const open = this.word(/[[(]/y);
    if (!open) this.fail('Expected [');
    const out = [this.or()];
    while (this.word(/,/y)) out.push(this.or());
    if (!this.word(open[0] === '[' ? /\]/y : /\)/y)) this.fail(`Missing ${open[0] === '[' ? ']' : ')'}`);
    return out;
  }
  variable() {
    const m = this.word(/#\s*(?:<\s*([A-Za-z_][\w ]*?)\s*>|(\d+))/y);
    if (!m) return null;
    return m[1] ? m[1].toLowerCase() : m[2];
  }
  atom() {
    let m = this.word(/(?:\d+\.?\d*|\.\d+)/y);
    if (m) return String(Number(m[0]));
    const v = this.variable();
    if (v !== null) { this.used.add(v); return `V[${this.vars.slot(v)}]`; }
    this.ws();
    if (this.s[this.i] === '[' || this.s[this.i] === '(') return this.group();
    m = this.word(/[A-Za-z_][A-Za-z_0-9]*/y);
    if (!m) this.fail(this.i >= this.s.length ? 'The formula stops too early' : `Unexpected "${this.s[this.i]}"`);
    const f = m[0].toUpperCase();
    if (FN1[f]) return `(${FN1[f]}${this.group()}))`;
    if (f === 'ATAN') { // Fanuc's ATAN[y]/[x], ATAN[y,x], or ATAN[ratio]
      const a = this.args();
      if (a.length === 2) return `(deg*atan2(${a[0]},${a[1]}))`;
      const at = this.i;
      if (this.word(/\//y) && (this.ws(), this.s[this.i] === '[')) return `(deg*atan2(${a[0]},${this.group()}))`;
      this.i = at;
      return `(deg*atan(${a[0]}))`;
    }
    if (f === 'MIN' || f === 'MAX') return `${f.toLowerCase()}(${this.args().join(',')})`;
    if (f === 'POW') { const a = this.args(); if (a.length !== 2) this.fail('POW needs [base, power]'); return `pow(${a[0]},${a[1]})`; }
    if (f === 'NOISE') { const a = this.args(); return `noise(${a[0]},${a[1] ?? 0},${a[2] ?? 0})`; }
    if (f === 'PI') return 'PI';
    if (f === 'RND') return 'rnd()';
    if (f === 'BEAD') { this.bead = true; return 'B()'; }
    return this.fail(`Unknown word ${m[0]}`);
  }
}

// smooth noise in -1…1 (value noise): the same place always gives the same value, so a texture can be printed again
function hash3(x, y, z) { let h = (x * 374761393 + y * 668265263 + z * 2147483647) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967295; }
const fade = (t) => t * t * (3 - 2 * t);
export function noise(x, y = 0, z = 0) {
  const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z);
  const u = fade(x - X), v = fade(y - Y), w = fade(z - Z);
  const L = (a, b, t) => a + (b - a) * t;
  const at = (k) => L(L(hash3(X, Y, Z + k), hash3(X + 1, Y, Z + k), u), L(hash3(X, Y + 1, Z + k), hash3(X + 1, Y + 1, Z + k), u), v);
  return L(at(0), at(1), w) * 2 - 1;
}
function makeRnd() { let a = 0x9e3779b9; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const HELPERS = 'const {sin,cos,tan,asin,acos,atan,atan2,sqrt,abs,round,trunc,floor,ceil,log,exp,sign,min,max,pow,PI}=Math;const rad=PI/180,deg=180/PI;const mod=(a,b)=>a-b*floor(a/b);const fup=(a)=>a<0?floor(a):ceil(a);const same=(a,b)=>abs(a-b)<1e-9;';

function formulaFn(code, rnd) { return new Function('V', 'B', 'rnd', 'noise', `${HELPERS}return ()=>${code};`)(...rnd); }

// ------------------------------------------------------------------ reading the text
const isMacro = (s) => /[[#]|^\s*(?:N\d+\s*)?(?:WHILE|IF|ELSE|ENDIF|END\s*\d|GOTO|BEAD)\b/i.test(s);
const stripComment = (s) => { const i = s.indexOf(';'); return i < 0 ? s : s.slice(0, i); };

export function parsePrintLine(text) {
  const out = {};
  const re = /([a-z_]+)\s*=\s*("[^"]*"|\S+)/gi;
  for (const m of text.matchAll(re)) {
    const v = m[2].replace(/^"|"$/g, '');
    out[m[1].toLowerCase()] = v !== '' && Number.isFinite(Number(v)) ? Number(v) : v;
  }
  return out;
}

// the words of a line as [letter, number | formula]: "G1 X[#1*2] Y3 E[BEAD]"
function words(src, line, vars) {
  const out = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (ch === ' ' || ch === '\t' || ch === '\r') { i++; continue; }
    if (ch === '(') { const j = src.indexOf(')', i); if (j < 0) throw new GcodeError(line, 'A comment in brackets is never closed (use ; for comments)'); i = j + 1; continue; }
    if (ch === '%') { i++; continue; }
    if (!/[A-Za-z]/.test(ch)) throw new GcodeError(line, `Unexpected "${ch}"`);
    const letter = ch.toUpperCase();
    i++;
    while (src[i] === ' ') i++;
    if (src[i] === '[' || src[i] === '#' || ((src[i] === '-' || src[i] === '+') && /^[-+]\s*[[#]/.test(src.slice(i)))) {
      const f = new Formula(src, line, vars);
      f.i = i;
      const neg = f.word(/[-+]/y);
      const code = f.atom();
      out.push({ letter, code: neg?.[0] === '-' ? `(-${code})` : code, used: f.used, bead: f.bead });
      i = f.i;
      continue;
    }
    const m = /[-+]?(?:\d+\.?\d*|\.\d+)/y;
    m.lastIndex = i;
    const n = m.exec(src);
    if (!n) { out.push({ letter, value: NaN }); continue; } // a bare letter: "G28 X", "M17 R"
    out.push({ letter, value: Number(n[0]) });
    i = m.lastIndex;
  }
  return out;
}

const RAW = 0, BLOCK = 1, SET = 2, WHILE = 3, END = 4, JUMP = 5, BEAD = 6, MARK = 7, PRINT = 8, SKIP = 9;

/** Reads a program. Never throws: what is wrong comes back in `errors`. */
export function compile(text) {
  const lines = String(text ?? '').split('\n');
  const vars = new Vars();
  const errors = [];
  const ops = new Array(lines.length);
  const labels = new Map();
  const stack = [];    // open WHILE and IF blocks
  let macro = false;
  let print = null;
  const fail = (e, i) => { errors.push({ line: e.line ?? i + 1, msg: e.message }); ops[i] = { t: SKIP }; };
  const formula = (src, i, from = 0) => { const f = new Formula(src, i + 1, vars); f.i = from; return f; };
  const assignments = (src, i) => {
    const f = formula(src, i), sets = [];
    for (;;) {
      f.ws();
      if (f.i >= src.length) break;
      const v = f.variable();
      if (v === null || !f.word(/=/y)) f.fail('Expected #variable = formula');
      sets.push({ slot: vars.slot(v), name: v, code: f.sum(), used: f.used });
      f.word(/,/y);
    }
    if (!sets.length) f.fail('Expected #variable = formula');
    return sets;
  };
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    if (raw === '') { ops[i] = null; continue; }
    const c0 = raw.charCodeAt(0);
    if (c0 === 59 /* ; */ || /^\s*;/.test(raw)) {
      const m = /^\s*;\s*(LAYER|CHANGE_LAYER|PRINT)\b[:\s]*(.*)$/.exec(raw);
      if (m && m[1] === 'PRINT') { print = { ...print, ...parsePrintLine(m[2]) }; ops[i] = { t: PRINT }; } else if (m) ops[i] = { t: MARK, text: m[2].trim() };
      else ops[i] = null;
      continue;
    }
    if (!isMacro(raw)) { ops[i] = { t: RAW }; continue; }
    macro = true;
    let src = stripComment(raw).trim();
    try {
      let m = /^N(\d+)\s*/i.exec(src);
      if (m) { labels.set(Number(m[1]), i); src = src.slice(m[0].length); }
      if (!src) { ops[i] = { t: SKIP }; continue; }
      if (src[0] === '#') { ops[i] = { t: SET, sets: assignments(src, i) }; continue; }
      if ((m = /^WHILE\b\s*/i.exec(src))) {
        const f = formula(src, i, m[0].length);
        const code = f.group();
        const d = f.word(/DO\s*(\d+)?\s*$/iy);
        if (!d) f.fail('WHILE […] must end with DO1');
        ops[i] = { t: WHILE, code, used: f.used, n: d[1] ?? null };
        stack.push({ kind: 'while', i, n: d[1] ?? null });
        continue;
      }
      if ((m = /^END\s*(\d+)?$/i.exec(src))) {
        const top = stack.pop();
        if (!top || top.kind !== 'while') { if (top) stack.push(top); throw new GcodeError(i + 1, top ? `END${m[1] ?? ''} while the IF of line ${top.i + 1} is still open (ENDIF is missing)` : `END${m[1] ?? ''} without a WHILE before it`); }
        if ((top.n ?? '') !== (m[1] ?? '')) throw new GcodeError(i + 1, `END${m[1] ?? ''} closes the DO${top.n ?? ''} of line ${top.i + 1}: the numbers must match`);
        ops[i] = { t: END, to: top.i }; ops[top.i].end = i;
        continue;
      }
      if ((m = /^IF\b\s*/i.exec(src))) {
        const f = formula(src, i, m[0].length);
        const code = f.group();
        const g = f.word(/GOTO\s*(\d+)\s*$/iy);
        if (g) { ops[i] = { t: JUMP, code, used: f.used, label: Number(g[1]) }; continue; }
        if (!f.word(/THEN\b/iy)) f.fail('IF […] needs THEN or GOTO');
        f.ws();
        const rest = src.slice(f.i);
        if (rest) { ops[i] = { t: SET, cond: code, condUsed: f.used, sets: assignments(rest, i) }; continue; }
        ops[i] = { t: JUMP, not: code, used: f.used, to: -1 };
        stack.push({ kind: 'if', i });
        continue;
      }
      if (/^ELSE$/i.test(src)) {
        const top = stack[stack.length - 1];
        if (top?.kind !== 'if' || top.elseAt !== undefined) throw new GcodeError(i + 1, 'ELSE without an IF […] THEN before it');
        ops[top.i].to = i + 1; top.elseAt = i; ops[i] = { t: JUMP, to: -1 };
        continue;
      }
      if (/^ENDIF$/i.test(src)) {
        const top = stack.pop();
        if (top?.kind !== 'if') { if (top) stack.push(top); throw new GcodeError(i + 1, 'ENDIF without an IF […] THEN before it'); }
        if (top.elseAt !== undefined) ops[top.elseAt].to = i + 1; else ops[top.i].to = i + 1;
        ops[i] = { t: SKIP };
        continue;
      }
      if ((m = /^GOTO\s*(\d+)$/i.exec(src))) { ops[i] = { t: JUMP, label: Number(m[1]) }; continue; }
      if ((m = /^BEAD\b/i.exec(src))) {
        const w = words(src.slice(m[0].length), i + 1, vars);
        const bad = w.find((x) => !'WHD'.includes(x.letter));
        if (bad || !w.length) throw new GcodeError(i + 1, 'BEAD needs W and H (a line) or D (a round strand)');
        ops[i] = { t: BEAD, words: w };
        continue;
      }
      ops[i] = { t: BLOCK, words: words(src, i + 1, vars) };
    } catch (e) { fail(e, i); }
  }
  for (const s of stack) errors.push({ line: s.i + 1, msg: s.kind === 'while' ? `WHILE … DO${s.n ?? ''} is never closed: END${s.n ?? ''} is missing` : 'IF […] THEN is never closed: ENDIF is missing' });
  for (let i = 0; i < ops.length; i++) {
    const o = ops[i];
    if (o?.t === JUMP && o.label !== undefined) { if (labels.has(o.label)) o.to = labels.get(o.label); else errors.push({ line: i + 1, msg: `GOTO ${o.label}: there is no line N${o.label}` }); }
  }
  errors.sort((a, b) => a.line - b.line);
  return { lines, ops, vars, errors, macro, print: print || {} };
}

// ------------------------------------------------------------------ running it
class Grow {
  constructor(T, n = 4096) { this.T = T; this.a = new T(n); this.n = 0; }
  push(v) { if (this.n === this.a.length) { const b = new this.T(this.n * 2); b.set(this.a); this.a = b; } this.a[this.n++] = v; }
  done() { return this.a.slice(0, this.n); }
}

// kinds of move
export const TRAVEL = 0, PRINT_MOVE = 1, RETRACT = 2, BLOB = 3, DWELL = 4;

const fmt = (v, d) => { const s = v.toFixed(d); return d ? (s.replace(/\.?0+$/, '') === '-0' ? '0' : s.replace(/\.?0+$/, '')) : s; };
const DEC = { X: 3, Y: 3, Z: 3, E: 5, I: 4, J: 4, F: 0, S: 2, P: 2 };

/**
 * Runs a compiled program. Returns the moves as typed arrays; with `plain`, also the unrolled text for the printer.
 * opts: { setup, machine, plain, limits }
 */
export function run(prog, opts = {}) {
  const machine = opts.machine || P2S;
  const lim = { ...LIMITS, ...opts.limits };
  const errors = [...(prog.errors || [])], warnings = [];   // what was wrong in the reading is wrong in the run too
  const seenWarn = new Set();
  const warn = (line, msg, key = msg) => { if (!seenWarn.has(key)) { seenWarn.add(key); warnings.push({ line, msg }); } };
  const V = new Float64Array(Math.max(1, prog.vars.names.size)).fill(NaN);
  const names = [...prog.vars.names.keys()];
  const rnd = makeRnd();
  const flow = opts.setup?.flow ?? 1;

  const mx = new Grow(Float32Array), my = new Grow(Float32Array), mz = new Grow(Float32Array), me = new Grow(Float32Array);
  const mf = new Grow(Float32Array), mline = new Grow(Uint32Array), mkind = new Grow(Uint8Array), mst = new Grow(Uint32Array);
  const states = [{ temp: opts.setup?.first ?? 220, fan: 0, accel: machine.accel, layer: 0 }];
  let st = { ...states[0] }, stI = 0;
  const setState = (k, v) => { if (st[k] === v) return; st = { ...st, [k]: v }; states.push(st); stI = states.length - 1; };
  const layers = [];

  let [x, y, z] = opts.start || machine.start;
  const start = [x, y, z];
  let e = 0, retracted = 0, F = 0, abs = true, eabs = false, motion = -1, unit = 1, speedPct = 100, flowPct = 100;
  let area = 0, len = 0; // what E[BEAD] needs: the bead's cross-section, the length of the move
  let ended = false, homed = false, heats = false;
  const beadE = () => { if (!(area > 0)) throw new GcodeError(cur, 'E[BEAD] before any BEAD line says how thick the strand is'); return area * len / FIL_AREA * flow; };
  const rt = [V, beadE, rnd, noise];
  const cache = new Map();
  const ev = (code, used) => {
    let f = cache.get(code);
    if (!f) cache.set(code, f = formulaFn(code, rt));
    const v = f();
    if (!Number.isFinite(v)) {
      if (used) for (const n of used) if (Number.isNaN(V[prog.vars.slot(n)])) throw new GcodeError(cur, `#${/^\d/.test(n) ? n : `<${n}>`} is used before it has a value`);
      throw new GcodeError(cur, 'A formula gives no number (a division by zero, or the root or arc sine of something impossible)');
    }
    return v;
  };

  const out = opts.plain ? [] : null, at = opts.plain ? [] : null; // at: how many moves were made when each plain line is done
  let cur = 0, loops = 0;
  const push = (nx, ny, nz, de, f, kind) => {
    if (mx.n >= lim.moves) throw new GcodeError(cur, `More than ${lim.moves.toLocaleString('en')} moves: too many for one print`);
    mx.push(nx); my.push(ny); mz.push(nz); me.push(de); mf.push(f); mline.push(cur); mkind.push(kind); mst.push(stI);
  };

  // one block of words; `vals` holds [letter, value] pairs with formulas already worked out, except E which may need the length
  const L = new Float64Array(26), has = new Uint8Array(26);
  const block = (src, wordsOf) => {
    has.fill(0);
    let g = -1, m = -1, t = -1, pendingE = null, gmode = null;
    if (wordsOf) {
      for (const w of wordsOf) {
        const k = w.letter.charCodeAt(0) - 65;
        if (w.bead) { if (w.letter !== 'E') throw new GcodeError(cur, 'BEAD can only be used in the E word'); pendingE = w; has[4] = 1; continue; }
        const v = w.code !== undefined ? ev(w.code, w.used) : w.value;
        if (w.letter === 'G') { const r = Math.round(v * 10) / 10; if (r === 90 || r === 91 || r === 20 || r === 21 || r === 17) (gmode ||= []).push(r); else g = r; } else if (w.letter === 'M') m = Math.round(v * 10) / 10; else if (w.letter === 'T') { t = v; } else if (w.letter !== 'N') { L[k] = v; has[k] = 1; }
      }
    } else {
      // the plain line, read by hand: this runs for every line of a long file
      const n = src.length;
      let i = 0;
      while (i < n) {
        let c = src.charCodeAt(i);
        if (c === 59) break;                      // ;
        if (c <= 32 || c === 37) { i++; continue; } // space, tab, CR, %
        if (c === 40) { const j = src.indexOf(')', i); if (j < 0) throw new GcodeError(cur, 'A comment in brackets is never closed (use ; for comments)'); i = j + 1; continue; }
        if (c >= 97 && c <= 122) c -= 32;
        if (c < 65 || c > 90) throw new GcodeError(cur, `Unexpected "${src[i]}"`);
        i++;
        while (src.charCodeAt(i) === 32) i++;
        const s0 = i;
        let ch = src.charCodeAt(i), neg = false, v = 0, digits = 0;
        if (ch === 45 || ch === 43) { neg = ch === 45; i++; ch = src.charCodeAt(i); }
        while (ch >= 48 && ch <= 57) { v = v * 10 + ch - 48; digits++; ch = src.charCodeAt(++i); }
        if (ch === 46) { let p = 0.1; ch = src.charCodeAt(++i); while (ch >= 48 && ch <= 57) { v += (ch - 48) * p; p /= 10; digits++; ch = src.charCodeAt(++i); } }
        if (!digits) { v = NaN; i = s0; } else if (neg) v = -v;
        if (c === 71) { const r = Math.round(v * 10) / 10; if (r === 90 || r === 91 || r === 20 || r === 21 || r === 17) (gmode ||= []).push(r); else g = r; } else if (c === 77) { m = Math.round(v * 10) / 10; if (m === 117 || m === 118 || m >= 900) return passThrough(src); } else if (c === 84) t = v; else if (c !== 78) { L[c - 65] = v; has[c - 65] = 1; }
      }
    }
    if (gmode) for (const r of gmode) { if (r === 90) abs = true; else if (r === 91) abs = false; else if (r === 20) unit = 25.4; else if (r === 21) unit = 1; }
    if (has[5]) { if (!(L[5] > 0)) throw new GcodeError(cur, 'F must be more than 0'); F = L[5] * unit / 60; }
    if (t >= 0) warn(cur, `T${t}: this app prints with one filament; the tool change is passed on as it is`, 'T');
    if (m >= 0) { mcode(m, src); return emit(src, wordsOf); }
    if (g === 4) {
      const ms = has[18] ? L[18] * 1000 : has[15] ? L[15] : 0; // S seconds, P milliseconds
      if (ms > 0) push(x, y, z, 0, ms / 1000, DWELL);
      return emit(src, wordsOf);
    }
    if (g === 92) {
      if (has[4]) e = L[4];
      if (has[23] || has[24] || has[25]) throw new GcodeError(cur, 'G92 with X, Y or Z would move the zero of the bed: use the real coordinates instead');
      return emit(src, wordsOf);
    }
    if (g === 28 || g === 29) { homed = true; if (g === 28) { x = has[23] || !(has[24] || has[25]) ? 128 : x; y = has[24] || !(has[23] || has[25]) ? 128 : y; z = Math.max(z, 5); } return emit(src, wordsOf); }
    if (g >= 0 && g <= 3) motion = g;
    else if (g >= 0) { warn(cur, `G${g} is not simulated; it is passed on to the printer as it is`, `G${g}`); return emit(src, wordsOf); }
    const xyz = has[23] || has[24] || has[25];
    if (!xyz && !has[4] && !(motion >= 2 && (has[8] || has[9]))) {
      emit(src, wordsOf);
      // some firmwares let G90/G91 switch the filament axis too: say again how E is meant
      if (out && gmode && (gmode.includes(90) || gmode.includes(91))) out.push(eabs ? 'M82' : 'M83');
      return undefined;
    }
    if (motion < 0) throw new GcodeError(cur, 'A position without G0 or G1 before it');
    for (const k of [23, 24, 25, 4, 8, 9]) if (has[k] && Number.isNaN(L[k])) throw new GcodeError(cur, `${String.fromCharCode(65 + k)} has no number`);
    const nx = has[23] ? (abs ? 0 : x) + L[23] * unit : x, ny = has[24] ? (abs ? 0 : y) + L[24] * unit : y, nz = has[25] ? (abs ? 0 : z) + L[25] * unit : z;
    // length first: E[BEAD] needs it
    let arc = null;
    if (motion >= 2) {
      let i0 = has[8] ? L[8] * unit : 0, j0 = has[9] ? L[9] * unit : 0;
      if (has[17]) { // R
        const r = L[17] * unit, dx = nx - x, dy = ny - y, d = Math.hypot(dx, dy);
        if (d < 1e-6 || d > 2 * Math.abs(r) + 0.01) throw new GcodeError(cur, d < 1e-6 ? 'A full circle needs I and J, not R' : `R${L[17]} is too small to reach from the start to the end (${d.toFixed(2)} mm apart)`);
        const h = Math.sqrt(Math.max(0, r * r - d * d / 4)) * ((motion === 2) === (r > 0) ? -1 : 1);
        i0 = dx / 2 - dy / d * h; j0 = dy / 2 + dx / d * h;
      } else if (!has[8] && !has[9]) throw new GcodeError(cur, 'An arc needs I and J (from the start to the centre) or R');
      const cx = x + i0, cy = y + j0, r0 = Math.hypot(i0, j0), r1 = Math.hypot(nx - cx, ny - cy);
      if (r0 < 1e-6) throw new GcodeError(cur, 'The centre of this arc is its own start');
      if (Math.abs(r0 - r1) > 0.05) throw new GcodeError(cur, `The end of this arc is not on the circle: radius ${r0.toFixed(3)} at the start, ${r1.toFixed(3)} at the end`);
      const a0 = Math.atan2(-j0, -i0);
      let da = Math.atan2(ny - cy, nx - cx) - a0;
      if (motion === 2) { while (da >= -1e-9) da -= 2 * Math.PI; if (da < -2 * Math.PI) da += 2 * Math.PI; } else { while (da <= 1e-9) da += 2 * Math.PI; if (da > 2 * Math.PI) da -= 2 * Math.PI; }
      arc = { cx, cy, r: r0, a0, da };
      len = Math.hypot(r0 * da, nz - z);
    } else len = Math.hypot(nx - x, ny - y, nz - z);
    let de = 0;
    if (has[4]) {
      const v = pendingE ? ev(pendingE.code, pendingE.used) : L[4];
      if (pendingE) { L[4] = eabs ? e + v : v; de = v; if (eabs) e += v; } else if (eabs) { de = v - e; e = v; } else de = v;
      de *= flowPct / 100;
    }
    const f = F * speedPct / 100;
    if (!(f > 0)) throw new GcodeError(cur, 'No speed yet: the first move needs an F word');
    if (len < 1e-6) {
      if (de < 0) { retracted -= de; push(x, y, z, de, f, RETRACT); } else if (de > 0) {
        const back = Math.min(de, retracted), rest = de - back;
        if (back > 0) { retracted -= back; if (retracted < 1e-9) retracted = 0; push(x, y, z, back, f, RETRACT); }
        if (rest > 1e-6) push(x, y, z, rest, f, BLOB);
      }
    } else {
      let kind = de > 0 ? PRINT_MOVE : TRAVEL;
      if (de < 0) retracted -= de; // wiping while it retracts
      if (de > 0 && retracted > 0.01) { warn(cur, 'Prints while the filament is still pulled back: a G1 E… that pushes it forward again is missing', 'retracted'); const b = Math.min(retracted, de); retracted -= b; }
      if (arc) {
        const n = Math.max(1, Math.ceil(Math.abs(arc.da) / Math.min(0.5, 2 * Math.acos(Math.max(0, 1 - 0.01 / arc.r)))));
        const z0 = z;
        for (let k = 1; k <= n; k++) {
          const a = arc.a0 + arc.da * k / n;
          push(k === n ? nx : arc.cx + arc.r * Math.cos(a), k === n ? ny : arc.cy + arc.r * Math.sin(a), z0 + (nz - z0) * k / n, de / n, f, kind);
        }
      } else push(nx, ny, nz, de, f, kind);
      x = nx; y = ny; z = nz;
    }
    emit(src, wordsOf);
  };

  const mcode = (m, src) => {
    const S = has[18] ? L[18] : NaN;
    switch (m) {
      case 82: eabs = true; break;
      case 83: eabs = false; break;
      case 104: case 109: if (S >= 0) { setState('temp', S); if (S > 0) heats = true; } break;
      case 106: if (!has[15] || L[15] === 1) setState('fan', Math.round((Number.isNaN(S) ? 255 : S) / 2.55)); break;
      case 107: setState('fan', 0); break;
      case 204: { const a = !Number.isNaN(S) ? S : has[15] ? L[15] : NaN; if (a > 0) setState('accel', a); break; }
      case 220: if (S > 0) speedPct = S; break;
      case 221: if (S > 0) flowPct = S; break;
      case 400: if (has[18] || has[15]) push(x, y, z, 0, has[18] ? L[18] : L[15] / 1000, DWELL); break;
      case 2: case 30: ended = true; break;
      case 600: case 25: case 0: case 1: warn(cur, `M${m}: the printer pauses here`, `M${m}`); break;
      default: break; // everything else is the printer's own business and is passed on
    }
  };
  const passThrough = (src) => emit(src, null);

  // the plain line for the printer: as it was written, or with its formulas worked out
  const emit = (src, ws) => {
    if (!out) return;
    if (!ws) { out.push(src.replace(/\r$/, '')); return; }
    let s = '';
    for (const w of ws) {
      if (w.letter === 'N') continue;
      const k = w.letter.charCodeAt(0) - 65;
      const v = w.letter === 'G' || w.letter === 'M' || w.letter === 'T' ? (w.code !== undefined ? ev(w.code) : w.value) : L[k];
      s += `${s ? ' ' : ''}${w.letter}${Number.isNaN(v) ? '' : fmt(v, w.code === undefined && w.letter !== 'E' ? 5 : DEC[w.letter] ?? 4)}`;
    }
    out.push(s);
  };

  const { ops, lines } = prog;
  const t0 = Date.now();
  let steps = 0;
  try {
    for (let i = 0; i < ops.length && !ended;) {
      cur = i + 1;
      if (++steps > lim.steps) throw new GcodeError(cur, 'The program does not come to an end (a loop whose condition never becomes false?)');
      if ((steps & 65535) === 0 && Date.now() - t0 > lim.ms) throw new GcodeError(cur, 'The program takes too long to work out (a loop whose condition never becomes false?)');
      const o = ops[i];
      if (o === null) { if (out && !loops) { out.push(lines[i].replace(/\r$/, '')); at.push(mx.n); } i++; continue; }
      switch (o.t) {
        case RAW: block(lines[i], null); i++; break;
        case BLOCK: block(lines[i], o.words); i++; break;
        case SET: if (o.cond === undefined || ev(o.cond, o.condUsed) !== 0) for (const s of o.sets) V[s.slot] = ev(s.code, s.used); i++; break;
        case WHILE: if (ev(o.code, o.used) !== 0) { if (!o.in) { o.in = true; loops++; } i++; } else { if (o.in) { o.in = false; loops--; } i = o.end + 1; } break;
        case END: i = o.to; break;
        case JUMP: if (o.code !== undefined ? ev(o.code, o.used) !== 0 : o.not !== undefined ? ev(o.not, o.used) === 0 : true) i = o.to; else i++; break;
        case BEAD: {
          let W = 0, H = 0, D = 0;
          for (const w of o.words) { const v = w.code !== undefined ? ev(w.code, w.used) : w.value; if (w.letter === 'W') W = v; else if (w.letter === 'H') H = v; else D = v; }
          if (D > 0) area = roundArea(D); else if (W > 0 && H > 0) area = beadArea(W, H); else throw new GcodeError(cur, 'BEAD needs W and H (a line) or D (a round strand), each more than 0');
          i++; break;
        }
        case MARK: setState('layer', st.layer + 1); layers.push({ move: mx.n, z, line: cur }); if (out) out.push(`;LAYER ${st.layer}`); i++; break;
        default: i++;
      }
      if (out) while (at.length < out.length) at.push(mx.n);
    }
  } catch (er) {
    if (!(er instanceof GcodeError)) throw er;
    errors.push({ line: er.line, msg: er.message });
  }
  for (const o of ops) if (o && o.in) o.in = false;
  const moves = { x: mx.done(), y: my.done(), z: mz.done(), e: me.done(), f: mf.done(), line: mline.done(), kind: mkind.done(), state: mst.done(), n: mx.n, start, states };
  const values = {};
  names.forEach((n, i) => { if (!Number.isNaN(V[i])) values[n] = V[i]; });
  return { moves, layers, errors, warnings, plain: out ? out.join('\n') : null, plainAt: at, homed, heats, ended, retracted, values, absoluteE: eabs, steps };
}
