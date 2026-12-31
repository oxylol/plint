// what the checks share: a counter and a way to say what went wrong
let ok = 0; const bad = [];
export const check = (name, cond, got) => { if (cond) ok++; else { bad.push(name); console.log(`  ✗ ${name}${got !== undefined ? `  got ${typeof got === 'string' ? got : JSON.stringify(got)}` : ''}`); } };
export const near = (a, b, tol = 1e-3) => Math.abs(a - b) <= tol;
export const done = (what) => { console.log(`${bad.length ? '✗' : '✓'} ${what}: ${ok} ok${bad.length ? `, ${bad.length} failed` : ''}`); if (bad.length) process.exitCode = 1; };
