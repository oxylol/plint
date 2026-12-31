// Bambu Studio's own start, end and layer code comes as templates. This fills them in the way Bambu Studio does:
//   [name]   {expression}   {if …} {elsif …} {else} {endif}   whole numbers divide as whole numbers
const D = (v) => ({ t: 'd', v }), I = (v) => ({ t: 'i', v }), B = (v) => ({ t: 'b', v }), S = (v) => ({ t: 's', v });

/** a value from a profile: '220' is a whole number, '0.98' is not, the rest is text */
export function value(x) {
  if (Array.isArray(x)) return { t: 'a', v: x.map(value) };
  if (typeof x === 'boolean') return B(x);
  if (typeof x === 'number') return Number.isInteger(x) ? I(x) : D(x);
  if (x && typeof x === 'object') return x;
  if (/^[-+]?\d+$/.test(x)) return I(Number(x));
  if (/^[-+]?(\d+\.\d*|\.\d+)$/.test(x)) return D(Number(x));
  return S(String(x));
}
export const float = (v) => (Array.isArray(v) ? { t: 'a', v: v.map((x) => D(Number(x))) } : D(Number(v)));

// as C++ prints a double: six significant digits
const show = (x) => { if (x.t === 's') return x.v; if (x.t === 'b') return x.v ? 'true' : 'false'; if (x.t === 'i') return String(x.v); if (x.t === 'a') return show(x.v[0]); return x.v === 0 ? '0' : String(Number(x.v.toPrecision(6))); };

const TOKEN = /\s+|(\d+\.\d*|\.\d+|\d+)|("(?:[^"\\]|\\.)*")|([A-Za-z_]\w*)|(==|!=|<>|<=|>=|&&|\|\||[-+*/%()<>!,[\]=])/y;
function tokens(s) {
  const out = []; TOKEN.lastIndex = 0;
  while (TOKEN.lastIndex < s.length) {
    const at = TOKEN.lastIndex, m = TOKEN.exec(s); if (!m) throw new Error(`Bambu's template: "${s.slice(at, at + 20)}" is not understood`);
    if (m[1]) out.push(m[1].includes('.') ? D(Number(m[1])) : I(Number(m[1]))); else if (m[2]) out.push(S(m[2].slice(1, -1).replace(/\\(.)/g, '$1'))); else if (m[3]) out.push({ t: 'name', v: m[3] }); else if (m[4]) out.push({ t: 'op', v: m[4] });
  }
  return out;
}
function evaluate(src, vars) {
  const T = tokens(src); let i = 0;
  const op = (...w) => (T[i]?.t === 'op' && w.includes(T[i].v) ? T[i++].v : null), need = (w) => { if (!op(w)) throw new Error(`Bambu's template: "${w}" missing in {${src}}`); };
  const num = (x) => { if (x.t !== 'i' && x.t !== 'd') throw new Error(`Bambu's template: a number was expected in {${src}}`); return x; };
  const math = (a, o, b) => { num(a); num(b); const whole = a.t === 'i' && b.t === 'i', v = o === '+' ? a.v + b.v : o === '-' ? a.v - b.v : o === '*' ? a.v * b.v : o === '%' ? a.v % b.v : whole ? Math.trunc(a.v / b.v) : a.v / b.v; if ((o === '/' || o === '%') && b.v === 0) throw new Error(`Bambu's template: divides by zero in {${src}}`); return whole ? I(v) : D(v); };
  const or = () => { let a = and(); while (op('||') || word('or')) { const b = and(); a = B(a.v || b.v); } return a; };
  const word = (w) => (T[i]?.t === 'name' && T[i].v === w ? (i++, true) : false);
  const and = () => { let a = eq(); while (op('&&') || word('and')) { const b = eq(); a = B(a.v && b.v); } return a; };
  const eq = () => { let a = rel(); for (let o; (o = op('==', '!=', '<>', '='));) { const b = rel(); const same = a.v === b.v; a = B(o === '==' || o === '=' ? same : !same); } return a; };
  const rel = () => { let a = add(); for (let o; (o = op('<=', '>=', '<', '>'));) { const b = add(); a = B(o === '<' ? a.v < b.v : o === '>' ? a.v > b.v : o === '<=' ? a.v <= b.v : a.v >= b.v); } return a; };
  const add = () => { let a = mul(); for (let o; (o = op('+', '-'));) a = math(a, o, mul()); return a; };
  const mul = () => { let a = un(); for (let o; (o = op('*', '/', '%'));) a = math(a, o, un()); return a; };
  const un = () => { if (op('-')) { const a = num(un()); return { t: a.t, v: -a.v }; } if (op('+')) return num(un()); if (op('!') || word('not')) return B(!un().v); return atom(); };
  const atom = () => {
    if (op('(')) { const a = or(); need(')'); return a; }
    const t = T[i++]; if (!t || t.t === 'op') throw new Error(`Bambu's template: {${src}} stops short`);
    if (t.t !== 'name') return t;
    if (t.v === 'true' || t.v === 'false') return B(t.v === 'true');
    if (op('(')) { const a = [or()]; while (op(',')) a.push(or()); need(')'); return call(t.v, a); }
    const v = vars[t.v]; if (v === undefined) throw new Error(`Bambu's template asks for "${t.v}", which Strand does not know`);
    if (op('[')) { const k = or(); need(']'); if (v.t !== 'a') return v; return v.v[k.v] ?? v.v[0]; }
    return v.t === 'a' ? v.v[0] : v;
  };
  const call = (f, a) => { a.forEach(num); const whole = a.every((x) => x.t === 'i'), k = a.map((x) => x.v); switch (f) { case 'max': return whole ? I(Math.max(...k)) : D(Math.max(...k)); case 'min': return whole ? I(Math.min(...k)) : D(Math.min(...k)); case 'int': return I(Math.trunc(k[0])); case 'round': return I(Math.round(k[0])); case 'abs': return { t: a[0].t, v: Math.abs(k[0]) }; default: throw new Error(`Bambu's template uses ${f}(), which Strand does not know`); } };
  const r = or(); if (i < T.length) throw new Error(`Bambu's template: {${src}} has something left over`);
  return r;
}

export function fillTemplate(text, vars) {
  let out = '', i = 0; const stack = []; const on = () => stack.every((s) => s.on);
  while (i < text.length) {
    const c = text[i];
    if (c === '{') {
      let j = i + 1, q = false; while (j < text.length && (q || text[j] !== '}')) { if (text[j] === '"') q = !q; j++; }
      if (j >= text.length) throw new Error("Bambu's template: a { is never closed");
      const s = text.slice(i + 1, j).trim(); i = j + 1; let m;
      if ((m = s.match(/^if\b([\s\S]*)$/))) { const run = on(), v = run && !!evaluate(m[1], vars).v; stack.push({ on: v, done: v || !run }); } else if ((m = s.match(/^elsif\b([\s\S]*)$/))) { const t = stack.at(-1); if (t.done) t.on = false; else { t.on = true; t.on = t.done = !!evaluate(m[1], vars).v; } } else if (s === 'else') { const t = stack.at(-1); t.on = !t.done; t.done = true; } else if (s === 'endif') { if (!stack.pop()) throw new Error("Bambu's template: an {endif} too many"); } else if (on()) out += show(evaluate(s, vars));
    } else if (c === '[' && on()) {
      const m = /^\[([A-Za-z_]\w*)\]/.exec(text.slice(i, i + 80)); if (!m) { out += c; i++; continue; }
      const v = vars[m[1]]; if (v === undefined) throw new Error(`Bambu's template asks for "${m[1]}", which Strand does not know`);
      out += show(v); i += m[0].length;
    } else { if (on()) out += c; i++; }
  }
  if (stack.length) throw new Error("Bambu's template: an {endif} is missing");
  return out;
}
