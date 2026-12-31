// The print in 3D: every strand a lit ribbon that turns to the camera and shades itself like the oval bead it is, so a
// whole print is one draw call. One light, no colour: brightness is the only thing that says something.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

THREE.ColorManagement.enabled = false;   // the light is given as it is shown, nothing is converted
const INK = [228 / 255, 248 / 255, 234 / 255], BG = 0x0f0e11;
const TAU = Math.PI * 2;

const STRAND_V = /* glsl */`
precision highp float;
in vec2 corner;            // x: -1..1 across, y: 0..1 along
in vec3 aA, aB; in vec2 aS; in vec2 aT; in float aV; in float aLine;
uniform mat4 viewMatrix, projectionMatrix; uniform vec3 uEye, uDir; uniform float uPersp, uNow, uFrom, uPx, uSelA, uSelB, uTop, uMinPx; uniform vec3 uLight;
out float vFine, vMean; out float vQ; out float vEnd; out vec3 vSide, vUp; out vec2 vPhi; out vec2 vAB; out float vLight; out vec3 vN0; flat out float vBall; out float vCap; out vec3 vView;
float lit(vec3 N, vec3 V) { return (0.10 + 0.18 * (0.5 + 0.5 * N.z) + 1.02 * max(0.0, dot(N, uLight))) * (1.0 - 0.35 * pow(1.0 - max(0.0, dot(N, V)), 2.0)); }
void main() {
  vec3 A = aA, B = aB; float ball = 0.0;
  if (aT.x > uNow) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (aT.y > uNow && aT.y > aT.x) B = mix(A, B, clamp((uNow - aT.x) / (aT.y - aT.x), 0.0, 1.0));
  vec3 d = B - A; float L = length(d); vec3 mid = mix(A, B, corner.y), V = normalize(uPersp > 0.5 ? uEye - mid : uDir);
  float a = aS.x * 0.5, b = aS.y * 0.5;
  vec3 dir, sH, upP, n; float R, cap, seen = 0.0;
  if (L < 1e-4) {                       // a blob: a ball, a little flat
    ball = 1.0; dir = normalize(abs(V.z) > 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0) - V * V.z); n = normalize(cross(dir, V)); sH = n; upP = V;
    float e = sqrt(max(0.0, 1.0 - V.z * V.z)); R = a; cap = mix(a, b, e);
  } else {
    dir = d / L; sH = cross(dir, vec3(0.0, 0.0, 1.0)); float s = length(sH); sH = s < 1e-3 ? vec3(1.0, 0.0, 0.0) : sH / s; upP = cross(sH, dir);
    n = cross(dir, V); float m = length(n); n = m < 1e-3 ? sH : n / m;
    vec2 k = vec2(a * dot(n, sH), b * dot(n, upP)); R = max(length(k), 1e-4); seen = max(abs(k.x), abs(k.y)); vPhi = k / R; cap = min(a, b) * 0.9;
  }
  // strands finer than the screen can show are shaded as the surface they make together, or they shimmer
  float pw = uPersp > 0.5 ? dot(uEye - mid, uDir) : 1.0; vFine = ball > 0.5 ? 1.0 : smoothstep(1.0, 2.4, seen / (uPx * pw)); vMean = 0.0;
  if (vFine < 1.0) { for (int i = -2; i <= 2; i++) { float q = float(i) * 0.36, c = sqrt(1.0 - q * q); vec2 p1 = vec2(vPhi.x * q - vPhi.y * c, vPhi.y * q + vPhi.x * c), p2 = vec2(vPhi.x * q + vPhi.y * c, vPhi.y * q - vPhi.x * c); vec3 n1 = normalize(p1.x / a * sH + p1.y / b * upP), n2 = normalize(p2.x / a * sH + p2.y / b * upP); vMean += 0.2 * lit(dot(n1, V) > dot(n2, V) ? n1 : n2, V); } }
  // from far away a strand never gets thinner than a hairline
  float dist = uPersp > 0.5 ? dot(uEye - mid, uDir) : 1.0, px = uPx * dist, thin = min(1.0, R / (uMinPx * px)); R = max(R * mix(1.25, 1.0, vFine), uMinPx * px);
  vec3 P = mid + n * corner.x * R + dir * (corner.y * 2.0 - 1.0) * cap;
  gl_Position = projectionMatrix * viewMatrix * vec4(P, 1.0);
  vQ = corner.x; vCap = L < 1e-4 ? corner.y * 2.0 - 1.0 : (corner.y < 0.5 ? -(cap) : L + cap) ; vEnd = L; vSide = sH; vUp = upP; vAB = vec2(a, b); vBall = ball; vView = V; vN0 = dir;
  float sel = uSelA < 0.0 ? 1.0 : (aLine >= uSelA && aLine <= uSelB ? 1.6 : 0.28);
  float old = aT.y < uFrom ? 0.16 : 1.0, late = aT.x > uTop ? 0.0 : 1.0;
  vLight = aV * sel * old * mix(0.55, 1.0, thin); if (late < 0.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;
const STRAND_F = /* glsl */`
precision highp float;
in float vFine, vMean; in float vQ; in float vEnd; in vec3 vSide, vUp; in vec2 vPhi; in vec2 vAB; in float vLight; in vec3 vN0; flat in float vBall; in float vCap; in vec3 vView;
uniform vec3 uInk, uLight; uniform float uFlat; out vec4 col;
void main() {
  float q = clamp(vQ, -1.0, 1.0), c = sqrt(max(0.0, 1.0 - q * q)); vec3 N;
  if (vBall > 0.5) { float r2 = vQ * vQ + vCap * vCap; if (r2 > 1.0) discard; N = normalize(vSide * vQ + vN0 * vCap + vView * sqrt(1.0 - r2)); }
  else {
    float r = min(vAB.x, vAB.y) * 0.9, e = vCap < 0.0 ? vCap / r : vCap > vEnd ? (vCap - vEnd) / r : 0.0; if (vFine > 0.05 && e != 0.0 && e * e + q * q > 1.0) discard;
    vec2 p1 = vec2(vPhi.x * q - vPhi.y * c, vPhi.y * q + vPhi.x * c), p2 = vec2(vPhi.x * q + vPhi.y * c, vPhi.y * q - vPhi.x * c);
    vec3 n1 = normalize(p1.x / vAB.x * vSide + p1.y / vAB.y * vUp), n2 = normalize(p2.x / vAB.x * vSide + p2.y / vAB.y * vUp);
    N = dot(n1, vView) > dot(n2, vView) ? n1 : n2;
  }
  float key = max(0.0, dot(N, uLight)), sky = 0.5 + 0.5 * N.z, rim = pow(1.0 - max(0.0, dot(N, vView)), 2.0);
  float s = mix(0.09 + 0.17 * sky + 0.92 * key, 1.0, uFlat) * (1.0 - 0.35 * rim);
  vec3 h = normalize(uLight + vView); s += 0.22 * pow(max(0.0, dot(N, h)), 24.0) * (1.0 - uFlat); s = mix(mix(vMean * 1.04, 1.0, uFlat), s, vFine);
  col = vec4(uInk * min(1.0, s * vLight), 1.0);
}`;
const LINE_V = /* glsl */`
precision highp float; in vec3 position; in float aD, aT; uniform mat4 modelViewMatrix, projectionMatrix; uniform float uNow, uFrom, uTop; out float vD; out float vA;
void main() { vD = aD; vA = aT > uNow + 1e-4 || aT > uTop ? 0.0 : aT < uFrom ? 0.25 : 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const LINE_F = /* glsl */`
precision highp float; in float vD; in float vA; uniform vec3 uInk; uniform float uA, uDash; out vec4 col;
void main() { if (vA < 0.99 && vA < 0.2) discard; if (uDash > 0.0 && fract(vD / uDash) > 0.4) discard; col = vec4(uInk * uA * vA, 1.0); }`;
const MARK_V = /* glsl */`
precision highp float; in vec3 position; in float aL; uniform mat4 modelViewMatrix, projectionMatrix; uniform float uSize; out float vL;
void main() { vL = aL; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position.z -= 0.0005 * gl_Position.w; gl_PointSize = uSize * (aL > 1.5 ? 1.35 : 1.0); }`;
const MARK_F = /* glsl */`
precision highp float; in float vL; uniform vec3 uInk; uniform float uOn; out vec4 col;
void main() { vec2 p = gl_PointCoord; float cut = 0.24; if (p.x + p.y < cut || (1.0 - p.x) + (1.0 - p.y) < cut) discard;
  bool edge = p.x < 0.14 || p.y < 0.14 || p.x > 0.86 || p.y > 0.86 || p.x + p.y < cut + 0.18 || 2.0 - p.x - p.y < cut + 0.18;
  if (vL > 0.5) { col = vec4(edge ? vec3(0.06) : uInk * (uOn > 0.5 ? 1.0 : 0.12), 1.0); if (edge && uOn < 0.5) col = vec4(uInk, 1.0); } else { if (!edge) discard; col = vec4(uInk, 1.0); } }`;

const raw = (vertexShader, fragmentShader, uniforms, o = {}) => new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader, fragmentShader, uniforms, ...o });

export class Viewer {
  constructor(el, { onPick, onView } = {}) {
    this.el = el; this.onPick = onPick; this.onView = onView; this.data = null; this.show = 'plain'; this.now = Infinity; this.faults = [];
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); r.setClearColor(BG, 1); r.outputColorSpace = THREE.LinearSRGBColorSpace; el.append(r.domElement);
    r.domElement.setAttribute('aria-label', 'The print in 3D'); r.domElement.setAttribute('role', 'img'); r.domElement.tabIndex = 0;
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(32, 1, 1, 4000); this.cam.up.set(0, 0, 1); this.cam.position.set(128 - 170, 128 - 330, 230);
    this.ctl = new OrbitControls(this.cam, r.domElement); this.ctl.target.set(128, 128, 20); this.ctl.enableDamping = false; this.ctl.maxDistance = 1500; this.ctl.minDistance = 4; this.ctl.zoomToCursor = true;
    this.ctl.addEventListener('change', () => { this.moved = true; this.draw(); }); this.ctl.update();
    const ink = new THREE.Vector3(...INK), light = new THREE.Vector3(0.70, -0.38, 0.60).normalize();
    this.time = { uNow: { value: 1e9 }, uFrom: { value: -1 }, uTop: { value: 1e9 } };
    this.u = { uInk: { value: ink }, uLight: { value: light }, uEye: { value: new THREE.Vector3() }, uDir: { value: new THREE.Vector3() }, uPersp: { value: 1 }, uPx: { value: 0.001 }, uMinPx: { value: 0.55 }, uSelA: { value: -1 }, uSelB: { value: -1 }, uFlat: { value: 0 }, ...this.time };
    this.mat = raw(STRAND_V, STRAND_F, this.u, { side: THREE.DoubleSide });
    this.goMat = raw(LINE_V, LINE_F, { uInk: { value: ink }, uA: { value: 0.42 }, uDash: { value: 1.6 }, ...this.time });
    this.markMat = raw(MARK_V, MARK_F, { uInk: { value: ink }, uSize: { value: 13 }, uOn: { value: 1 } }, { depthTest: true });
    this.bed(); this.nozzle();
    this.goOn = false; this.headOn = false;
    let down = null; const c = r.domElement;
    c.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY, performance.now()]; });
    c.addEventListener('pointerup', (e) => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5 && performance.now() - down[2] < 600) this.pick(e); down = null; });
    c.addEventListener('webglcontextlost', (e) => e.preventDefault()); c.addEventListener('webglcontextrestored', () => this.draw());
    new ResizeObserver(() => this.size()).observe(el); this.size();
    this.blink = setInterval(() => { if (this.faults.length && !document.hidden) { this.markMat.uniforms.uOn.value = 1 - this.markMat.uniforms.uOn.value; this.draw(); } }, 500);
  }

  // ------------------------------------------------------------ the printer
  bed() {
    const p = [], big = []; for (let x = 0; x <= 256; x += 8) for (let y = 0; y <= 256; y += 8) (x % 32 || y % 32 ? p : big).push(x, y, 0);
    const pts = (a, s, o) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(a, 3)); return new THREE.Points(g, new THREE.PointsMaterial({ color: new THREE.Color(...INK), size: s, sizeAttenuation: false, transparent: true, opacity: o, depthWrite: false })); };
    const line = (a, o) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(a, 3)); return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: new THREE.Color(...INK), transparent: true, opacity: o, depthWrite: false })); };
    const c = 10, f = [c, 0, 256, 0, 256, 0, 256, 256 - c, 256, 256 - c, 256 - c, 256, 256 - c, 256, 0, 256, 0, 256, 0, c, 0, c, c, 0], F = []; for (let i = 0; i < f.length; i += 2) F.push(f[i], f[i + 1], 0);
    const pr = this.renderer.getPixelRatio(); this.bedG = new THREE.Group(); this.bedG.add(pts(p, 1.2 * pr, 0.3), pts(big, 2.2 * pr, 0.6), line(F, 0.5));
    // the middle, and which side is the front
    this.bedG.add(line([124, 128, 0, 132, 128, 0, 128, 124, 0, 128, 132, 0], 0.55));
    const word = (t, x, y, s) => { const k = document.createElement('canvas'); k.width = 256; k.height = 64; const g = k.getContext('2d'); g.fillStyle = '#fff'; g.font = '600 34px "Geist Mono", ui-monospace, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle'; try { g.letterSpacing = '8px'; } catch { /* older browsers */ } g.fillText(t, 128, 34); const m = new THREE.Mesh(new THREE.PlaneGeometry(s, s / 4), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(k), color: new THREE.Color(...INK), transparent: true, opacity: 0.6, depthWrite: false })); m.position.set(x, y, 0); return m; };
    const words = () => { for (const w of this.words || []) this.bedG.remove(w); this.words = [word('FRONT', 128, -9, 46), word('X 0', 6, -9, 40), word('256', 250, -9, 40)]; this.bedG.add(...this.words); this.draw(); };
    this.scene.add(this.bedG); this.words = []; words(); document.fonts?.load('600 34px "Geist Mono"').then(words).catch(() => {});
  }
  nozzle() {
    const g = this.noz = new THREE.Group(), a = [], ring = (r, z, n = 28) => { for (let i = 0; i < n; i++) { const p = i / n * TAU, q = (i + 1) / n * TAU; a.push(r * Math.cos(p), r * Math.sin(p), z, r * Math.cos(q), r * Math.sin(q), z); } };
    ring(0.6, 0); ring(3.4, 3.2); ring(3.4, 4.2); for (let i = 0; i < 8; i++) { const p = i / 8 * TAU, c = Math.cos(p), s = Math.sin(p); a.push(0.6 * c, 0.6 * s, 0, 3.4 * c, 3.4 * s, 3.2, 3.4 * c, 3.4 * s, 3.2, 3.4 * c, 3.4 * s, 4.2); }
    const L = (arr, o) => { const b = new THREE.BufferGeometry(); b.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); return new THREE.LineSegments(b, new THREE.LineBasicMaterial({ color: new THREE.Color(...INK), transparent: true, opacity: o })); };
    g.add(L(a, 1)); const h = []; { const n = 72; for (let i = 0; i < n; i += 2) { const p = i / n * TAU, q = (i + 1) / n * TAU; for (const [r, z] of [[72, 4.2]]) h.push(r * Math.cos(p), r * Math.sin(p), z, r * Math.cos(q), r * Math.sin(q), z); } for (let i = 0; i < 4; i++) { const p = (i + 0.5) / 4 * TAU; h.push(3.4 * Math.cos(p), 3.4 * Math.sin(p), 4.2, 72 * Math.cos(p), 72 * Math.sin(p), 4.2); } }
    this.head = L(h, 0.4); g.add(this.head); this.head.visible = false; g.visible = false; this.scene.add(g);
  }

  // ------------------------------------------------------------ the print
  setData(v, setup) {
    for (const k of ['mesh', 'go']) if (this[k]) { this.scene.remove(this[k]); this[k].geometry.dispose(); this[k] = null; }
    this.data = v; this.setup = setup; if (!v || !v.n) { this.noz.visible = false; this.draw(); return; }
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('corner', new THREE.BufferAttribute(new Float32Array([-1, 0, 1, 0, -1, 1, 1, 1]), 2)); g.setIndex([0, 1, 2, 2, 1, 3]);
    const ib = new THREE.InstancedInterleavedBuffer(v.a, 8); g.setAttribute('aA', new THREE.InterleavedBufferAttribute(ib, 3, 0)); g.setAttribute('aB', new THREE.InterleavedBufferAttribute(ib, 3, 3)); g.setAttribute('aS', new THREE.InterleavedBufferAttribute(ib, 2, 6));
    g.setAttribute('aT', new THREE.InstancedBufferAttribute(v.t, 2)); g.setAttribute('aLine', new THREE.InstancedBufferAttribute(Float32Array.from(v.line), 1)); g.setAttribute('aV', new THREE.InstancedBufferAttribute(new Uint8Array(v.n), 1, true));
    this.mesh = new THREE.Mesh(g, this.mat); this.mesh.frustumCulled = false; this.scene.add(this.mesh); this.paint();
    const n = v.go.length / 3, d = new Float32Array(n), t = new Float32Array(n); for (let i = 0; i < n; i += 2) { const o = i * 3; d[i + 1] = Math.hypot(v.go[o + 3] - v.go[o], v.go[o + 4] - v.go[o + 1], v.go[o + 5] - v.go[o + 2]); t[i] = t[i + 1] = v.goT[i + 1]; }
    const l = new THREE.BufferGeometry(); l.setAttribute('position', new THREE.BufferAttribute(v.go, 3)); l.setAttribute('aD', new THREE.BufferAttribute(d, 1)); l.setAttribute('aT', new THREE.BufferAttribute(t, 1));
    this.go = new THREE.LineSegments(l, this.goMat); this.go.frustumCulled = false; this.go.visible = this.goOn; this.scene.add(this.go);
    let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9; const A = v.a; for (let i = 0; i < v.n * 8; i += 8) for (const o of [i, i + 3]) { const x = A[o], y = A[o + 1], z = A[o + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
    const was = this.box; this.box = [x0, y0, Math.min(0, z0), x1, y1, z1];
    // while a control is dragged the camera stands still, so that taller looks taller, until the print leaves the picture
    if (!was || this.refit) this.frame(); else if (!this.moved) { const f = this.fill(); if (f > 1.06 || f < 0.55) this.frame(); }
    this.refit = false;
    this.setTime(this.now);
  }
  /** brightness by what is asked for; returns the scale for the legend */
  paint() {
    const v = this.data; if (!v?.n || !this.mesh) return null; const at = this.mesh.geometry.getAttribute('aV'), o = at.array, n = v.n, put = (f) => { for (let i = 0; i < n; i++) o[i] = Math.max(0, Math.min(255, f(i) * 255)); };
    let scale = null; const ramp = (src, unit, digits, hi) => { let lo = Infinity, top = -Infinity; const s = src.length > 5000 ? Float32Array.from({ length: 5000 }, (_, i) => src[Math.floor(i * src.length / 5000)]).sort() : Float32Array.from(src).sort(); lo = s[Math.floor(s.length * 0.01)]; top = hi ?? s[Math.ceil(s.length * 0.995) - 1]; const d = top - lo || 1; put((i) => 0.14 + 0.86 * Math.pow(Math.max(0, Math.min(1, (src[i] - lo) / d)), 0.9)); scale = { lo, hi: top, unit, digits }; };
    this.u.uFlat.value = this.show === 'plain' || this.show === 'height' ? 0 : 0.45;
    if (this.show === 'speed') ramp(v.speed, 'mm/s', 0); else if (this.show === 'flow') ramp(v.flow, 'mm³/s', 1, this.setup.vmax); else if (this.show === 'fan') ramp(v.fan, '%', 0, 100);
    else if (this.show === 'height') { const h = Float32Array.from({ length: n }, (_, i) => v.a[i * 8 + 5]); ramp(h, 'mm', 1); } else if (this.show === 'support') { const k = [0.2, 0.2, 0.55, 0.5, 1, 0.2]; put((i) => k[v.cls[i]]); scale = { words: [[0.2, 'on plastic'], [0.55, 'half held'], [1, 'in the air']] }; } else put(() => 0.86);
    at.needsUpdate = true; this.scale = scale; this.draw(); return scale;
  }
  setShow(s) { this.show = s; return this.paint(); }
  setTravels(on) { this.goOn = on; if (this.go) this.go.visible = on; this.draw(); }
  setHead(on) { this.headOn = this.head.visible = on; this.draw(); }
  /** everything printed until second t; with `from`, what is older goes dim */
  setTime(t, from = -1) {
    this.now = t; const v = this.data; if (!v) return; const all = !(t < v.total); this.time.uNow.value = all ? 1e9 : t; this.time.uFrom.value = from;
    if (this.mesh) { let a = 0, b = v.n; if (!all) { while (a < b) { const m = (a + b) >> 1; if (v.t[m * 2] <= t) a = m + 1; else b = m; } } else a = v.n; this.mesh.geometry.instanceCount = a; }
    const p = this.at(all ? v.total : t); this.noz.visible = !!v.n && (!all || this.headOn); if (p) this.noz.position.set(p.x, p.y, p.z); this.draw();
  }
  /** where the nozzle is at second t, and on which line */
  at(t) {
    const v = this.data; if (!v?.posT?.length) return null; let a = 0, b = v.posT.length - 1; while (a < b) { const m = (a + b) >> 1; if (v.posT[m] < t) a = m + 1; else b = m; }
    if (!a) return { x: v.pos[0], y: v.pos[1], z: v.pos[2], line: v.posLine[0] || 1, i: 0 };
    const t0 = v.posT[a - 1], k = v.posT[a] > t0 ? Math.max(0, Math.min(1, (t - t0) / (v.posT[a] - t0))) : 1, o = a * 3, f = (j) => v.pos[o - 3 + j] + (v.pos[o + j] - v.pos[o - 3 + j]) * k;
    return { x: f(0), y: f(1), z: f(2), line: v.posLine[a], i: a };
  }
  select(a, b = a) { this.u.uSelA.value = a ?? -1; this.u.uSelB.value = a == null ? -1 : b; this.draw(); }
  setFaults(list) {
    if (this.marks) { this.scene.remove(this.marks); this.marks.geometry.dispose(); this.marks = null; } this.faults = list; if (!list.length) { this.draw(); return; }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(list.flatMap((f) => [f.x, f.y, f.z]), 3)); g.setAttribute('aL', new THREE.Float32BufferAttribute(list.map((f) => (f.level === 'fault' ? 1 : 0)), 1));
    this.markMat.uniforms.uSize.value = 13 * this.renderer.getPixelRatio(); this.marks = new THREE.Points(g, this.markMat); this.marks.frustumCulled = false; this.marks.renderOrder = 5; this.scene.add(this.marks); this.draw();
  }

  // ------------------------------------------------------------ looking
  /** how much of the picture the print fills, 1 being just right; m: the room it may take, in the camera's -1..1 */
  fill(m = this.room(), shift = false) {
    const c = this.cam; c.updateMatrixWorld(); const v = this.data, V = new THREE.Vector3(); let x0 = 9, x1 = -9, y0 = 9, y1 = -9; const see = (x, y, z) => { V.set(x, y, z).project(c); if (V.x < x0) x0 = V.x; if (V.x > x1) x1 = V.x; if (V.y < y0) y0 = V.y; if (V.y > y1) y1 = V.y; };
    if (v?.n) { const k = Math.max(1, Math.floor(v.n / 3000)) * 8; for (let i = 0; i < v.n * 8; i += k) see(v.a[i], v.a[i + 1], v.a[i + 2]); } else { const b = this.box || [60, 60, 0, 196, 196, 60]; for (let i = 0; i < 8; i++) see(b[i & 1 ? 3 : 0], b[i & 2 ? 4 : 1], b[i & 4 ? 5 : 2]); }
    if (shift) { this.off = [(x0 + x1) / 2, (y0 + y1 - m.y1 - m.y0) / 2]; return Math.max((x1 - x0) / 2 / m.x, (y1 - y0) / (m.y1 - m.y0)); }
    return Math.max(-x0 / m.x, x1 / m.x, y1 / m.y1, y0 / m.y0);
  }
  /** what the readouts at the top and the switches at the bottom leave free */
  room() { const h = this.el.clientHeight || 1; return h < 260 ? { x: 0.9, y0: -0.9, y1: 0.9 } : { x: 0.86, y0: -1 + 2 * (h < 420 ? 20 : 72) / h, y1: 1 - 2 * 74 / h }; }
  frame(dir, m) {
    const b = this.box || [60, 60, 0, 196, 196, 60], c = new THREE.Vector3((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2), r = Math.max(8, Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) / 2);
    const d = dir ? new THREE.Vector3(...dir).normalize() : new THREE.Vector3(-0.42, -0.78, 0.46).normalize(), D0 = r / Math.sin(this.cam.fov * Math.PI / 360) * 1.4; let D = D0;
    const put = () => { this.ctl.target.copy(c); this.cam.position.copy(c).addScaledVector(d, D); this.cam.near = Math.max(0.5, D / 200); this.cam.far = D + 1200; this.cam.updateProjectionMatrix(); this.ctl.update(); };
    for (let i = 0; i < 6; i++) {
      put(); const f = this.fill(m, !!m); if (m) { const h = Math.tan(this.cam.fov * Math.PI / 360) * D, x = new THREE.Vector3().setFromMatrixColumn(this.cam.matrixWorld, 0), y = new THREE.Vector3().setFromMatrixColumn(this.cam.matrixWorld, 1); c.addScaledVector(x, this.off[0] * h * this.cam.aspect).addScaledVector(y, this.off[1] * h); }
      D = Math.max(r * 1.15, D0 * 0.12, D * f);
    }
    put(); this.moved = false; this.draw();
  }
  view(name, m) { this.frame({ front: [0, -1, 0.02], side: [1, 0, 0.02], back: [0, 1, 0.02], left: [-1, 0, 0.02], top: [0, -0.001, 1], below: [-0.3, -0.5, -0.8], iso: null }[name] ?? undefined, m); this.moved = name !== 'iso'; }
  size() { const w = this.el.clientWidth, h = this.el.clientHeight; if (!w || !h) return; this.renderer.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); if (!this.moved) this.frame(); this.draw(); }
  draw() { if (this.asked) return; this.asked = requestAnimationFrame(() => { this.asked = 0; this.paintNow(); }); }
  paintNow(cam = this.cam, h = this.renderer.domElement.height / this.renderer.getPixelRatio(), pr = this.renderer.getPixelRatio()) {
    const u = this.u; cam.updateMatrixWorld(); u.uEye.value.copy(cam.position); cam.getWorldDirection(u.uDir.value).negate();
    u.uPx.value = 2 * Math.tan(cam.fov * Math.PI / 360) / (h * pr); this.renderer.render(this.scene, cam); this.onView?.();
  }
  project(x, y, z) { const v = new THREE.Vector3(x, y, z).project(this.cam), w = this.el.clientWidth, h = this.el.clientHeight; return { x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h, z: v.z }; }
  pick(e) {
    const v = this.data; if (!v?.n || !this.onPick) return; const box = this.renderer.domElement.getBoundingClientRect(), X = e.clientX - box.left, Y = e.clientY - box.top;
    let best = null; for (const f of this.faults) { const p = this.project(f.x, f.y, f.z), d = Math.hypot(p.x - X, p.y - Y); if (p.z < 1 && d < (e.pointerType === 'touch' ? 24 : 12) && (!best || d < best.d)) best = { d, f }; }
    if (best) { this.onPick({ fault: best.f, line: best.f.line }); return; }
    // the nearest strand under the finger, in front of the others
    const m = new THREE.Matrix4().multiplyMatrices(this.cam.projectionMatrix, this.cam.matrixWorldInverse).elements, w = box.width / 2, h = box.height / 2, A = v.a, n = this.mesh.geometry.instanceCount, reach = e.pointerType === 'touch' ? 9 : 4; let at = -1, near = Infinity;
    const P = (o) => { const x = A[o], y = A[o + 1], z = A[o + 2], k = m[3] * x + m[7] * y + m[11] * z + m[15]; return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / k * w + w, h - (m[1] * x + m[5] * y + m[9] * z + m[13]) / k * h, k]; }; const scale = h / Math.tan(this.cam.fov * Math.PI / 360);
    for (let i = 0; i < Math.min(n, v.n); i++) { const p = P(i * 8); if (p[2] <= 0) continue; const q = P(i * 8 + 3), dx = q[0] - p[0], dy = q[1] - p[1], L = dx * dx + dy * dy, k = L ? Math.max(0, Math.min(1, ((X - p[0]) * dx + (Y - p[1]) * dy) / L)) : 0, d = Math.hypot(p[0] + dx * k - X, p[1] + dy * k - Y), z = p[2] + (q[2] - p[2]) * k, R = A[i * 8 + 6] / 2 * scale / z; if (d > R + reach) continue; const s = z + Math.max(0, d - R) * z / scale * 6; if (s < near) { near = s; at = i; } }
    this.onPick(at < 0 ? null : { line: v.line[at], bead: at, t: v.t[at * 2 + 1], x: A[at * 8 + 3], y: A[at * 8 + 4], z: A[at * 8 + 5], w: A[at * 8 + 6], h: A[at * 8 + 7], speed: v.speed[at], flow: v.flow[at], fan: v.fan[at], temp: v.temp[at], cls: v.cls[at] });
  }

  /** a picture of the print, for Claude, the print log and the file for the printer */
  capture({ view = 'iso', show, w = 900, h = 700, bed = true, marks = false, t, layerZ, near, zoom = 1, type = 'image/png', quality } = {}) {
    const keep = { pos: this.cam.position.clone(), target: this.ctl.target.clone(), aspect: this.cam.aspect, near: this.cam.near, far: this.cam.far, moved: this.moved, show: this.show, now: this.now, from: this.time.uFrom.value, sel: [this.u.uSelA.value, this.u.uSelB.value], noz: this.noz.visible };
    const R = this.renderer, rt = new THREE.WebGLRenderTarget(w, h, { samples: 4, colorSpace: THREE.LinearSRGBColorSpace });
    if (show && show !== this.show) this.setShow(show); if (t !== undefined) this.setTime(t); this.select(null); this.bedG.visible = bed; if (this.marks) this.marks.visible = marks; const goV = this.go?.visible; if (this.go) this.go.visible = false; this.noz.visible = false;
    const top = this.time.uTop.value; if (layerZ !== undefined && this.data) { let last = 0; const A = this.data.a; for (let i = 0; i < this.data.n; i++) if (A[i * 8 + 5] <= layerZ + 0.01) last = this.data.t[i * 2 + 1]; this.time.uTop.value = last; }
    this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); this.view(view, { x: 0.9, y0: -0.88, y1: 0.88 }); if (zoom !== 1) { this.cam.position.sub(this.ctl.target).divideScalar(zoom).add(this.ctl.target); }
    if (near) { const d = this.cam.position.clone().sub(this.ctl.target).normalize(), c = new THREE.Vector3(...near); this.cam.position.copy(c).addScaledVector(d, 26); this.ctl.target.copy(c); this.cam.near = 0.5; this.cam.updateProjectionMatrix(); this.cam.lookAt(c); }
    R.setRenderTarget(rt); this.paintNow(this.cam, h, 1); const px = new Uint8Array(w * h * 4); R.readRenderTargetPixels(rt, 0, 0, w, h, px); R.setRenderTarget(null); rt.dispose();
    const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d'), im = g.createImageData(w, h); for (let y = 0; y < h; y++) im.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4); for (let i = 3; i < im.data.length; i += 4) im.data[i] = 255; g.putImageData(im, 0, 0);
    this.cam.position.copy(keep.pos); this.ctl.target.copy(keep.target); this.cam.aspect = keep.aspect; this.cam.near = keep.near; this.cam.far = keep.far; this.cam.updateProjectionMatrix(); this.ctl.update(); this.moved = keep.moved; this.bedG.visible = true; if (this.marks) this.marks.visible = true; if (this.go) this.go.visible = goV; this.time.uTop.value = top; this.u.uSelA.value = keep.sel[0]; this.u.uSelB.value = keep.sel[1];
    if (show && show !== keep.show) this.setShow(keep.show); if (t !== undefined) this.setTime(keep.now, keep.from); this.noz.visible = keep.noz; this.paintNow();
    return c.toDataURL(type, quality);
  }
}
