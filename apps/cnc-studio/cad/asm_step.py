"""Fusion bodies (Autodesk ShapeManager binary, .smb/.smbh) written out as STEP.

The record, token and field layouts follow the format notes of ezf3d (MIT, docs/format/asm.md). A body is a tree of
records (body, lump, shell, face, loop, coedge, edge, vertex) with a surface behind each face and a curve behind each
edge; every one of them has a STEP counterpart, so nothing is approximated here beyond what Fusion stored itself.
Anything without one raises Unsupported: a body is written whole or not at all.
"""
import math
import struct


class Unsupported(Exception):
    pass


CM = 10.0  # the kernel works in centimetres, STEP is written in millimetres
STR, NAME, SUB, INT, PTR, DBL, VEC, VEC2, BOOL, OPEN, CLOSE, ENUM = range(12)
_ID3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


# ---------------------------------------------------------------- records
def _tokens(data, p, word):
    """Yield one record after the other as a list of (kind, value)."""
    integer = struct.Struct('<q' if word == 8 else '<i')
    dbl, vec, vec2 = struct.Struct('<d'), struct.Struct('<3d'), struct.Struct('<2d')
    u16, u32 = struct.Struct('<H'), struct.Struct('<I')
    n, rec = len(data), []
    while p < n:
        t = data[p]
        p += 1
        if t == 0x11:
            yield rec
            rec = []
        elif t == 0x0C:
            rec.append((PTR, integer.unpack_from(data, p)[0])); p += word
        elif t == 0x06:
            rec.append((DBL, dbl.unpack_from(data, p)[0])); p += 8
        elif t in (0x13, 0x14):
            rec.append((VEC, vec.unpack_from(data, p))); p += 24
        elif t == 0x04:
            rec.append((INT, integer.unpack_from(data, p)[0])); p += word
        elif t in (0x0D, 0x0E):
            k = data[p]
            rec.append((NAME if t == 0x0D else SUB, data[p + 1:p + 1 + k].decode('latin1'))); p += 1 + k
        elif t in (0x0A, 0x0B):
            rec.append((BOOL, t == 0x0B))
        elif t == 0x15:
            rec.append((ENUM, integer.unpack_from(data, p)[0])); p += word
        elif t == 0x0F:
            rec.append((OPEN, None))
        elif t == 0x10:
            rec.append((CLOSE, None))
        elif t == 0x07:
            k = data[p]
            rec.append((STR, data[p + 1:p + 1 + k])); p += 1 + k
        elif t == 0x08:
            k = u16.unpack_from(data, p)[0]
            rec.append((STR, data[p + 2:p + 2 + k])); p += 2 + k
        elif t in (0x09, 0x12):
            k = u32.unpack_from(data, p)[0]
            rec.append((STR, data[p + 4:p + 4 + k])); p += 4 + k
        elif t == 0x16:
            rec.append((VEC2, vec2.unpack_from(data, p))); p += 16
        elif t == 0x05:
            rec.append((DBL, struct.unpack_from('<f', data, p)[0])); p += 4
        elif t in (0x01, 0x02):
            rec.append((INT, data[p])); p += 1
        elif t == 0x03:
            rec.append((INT, struct.unpack_from('<h', data, p)[0])); p += 2
        elif t != 0x00:
            raise Unsupported('unknown tag 0x%02x in the body data' % t)
    if rec:
        yield rec


class Blob:
    """The addressable records of one .smb/.smbh file. A pointer is an index into them."""

    def __init__(self, data):
        if b'BinaryFile' not in data[:16]:
            raise Unsupported('not a ShapeManager body')
        word = 8 if data[14:15] == b'8' else 4
        self.kind, self.base, self.f = [], [], []
        history = False
        for i, rec in enumerate(_tokens(data, 15 + 4 * word, word)):
            if i == 0:  # three strings and three numbers of the header stand in front of the first record
                rec = rec[next(j for j, x in enumerate(rec) if x[0] in (NAME, SUB)):]
            k = 0
            while k < len(rec) and rec[k][0] in (NAME, SUB):
                k += 1
            names = [x[1] for x in rec[:k]]
            # section markers are glued onto the front of a record
            if names[:5] == ['Begin', 'of', 'ASM', 'History', 'Data']:
                history, names = True, names[5:]
            elif names[:5] == ['End', 'of', 'ASM', 'History', 'Section']:
                history, names = False, names[5:]
            if names[:4] == ['End', 'of', 'ASM', 'data']:
                break
            if history:  # the rollback history has an index space of its own
                continue
            self.kind.append(names[0] if names else '')
            self.base.append(names[-1] if names else '')
            self.f.append(rec[k:])
        self._blocks = None

    def bodies(self):
        return [i for i, b in enumerate(self.base) if b == 'body']

    def pick(self, key):
        """The body record a design names by its number. Older saves of the same body follow the current one."""
        ids = self.bodies()
        hit = [i for i in ids if self.f[i][1] == (INT, key)]
        if hit:
            return hit[0]
        if len(ids) == 1:
            return ids[0]
        if key is not None and 0 <= key < len(ids):  # files without history count the bodies instead
            return ids[key]
        raise Unsupported('its geometry was not found in the file')

    def blocks(self):
        """Every { … } definition in file order; { ref n } points into this table."""
        if self._blocks is None:
            table = []
            for f in self.f:
                stack = []
                for j, tok in enumerate(f):
                    if tok[0] == OPEN:
                        ref = j + 1 < len(f) and f[j + 1][1] == 'ref'
                        stack.append((None if ref else len(table), j))
                        if not ref:
                            table.append(None)
                    elif tok[0] == CLOSE and stack:
                        num, start = stack.pop()
                        if num is not None:
                            table[num] = f[start + 1:j]
            self._blocks = table
        return self._blocks

    def block(self, f, i):
        """The definition that opens at f[i], a reference followed to what it names."""
        depth = 0
        for j in range(i, len(f)):
            if f[j][0] == OPEN:
                depth += 1
            elif f[j][0] == CLOSE:
                depth -= 1
                if not depth:
                    b = f[i + 1:j]
                    while b and b[0][1] == 'ref':
                        b = self.blocks()[b[1][1]]
                    return b
        raise Unsupported('unbalanced spline block')


# ---------------------------------------------------------------- splines
def _top(block):
    depth = 0
    for j, tok in enumerate(block):
        if tok[0] == OPEN:
            depth += 1
        elif tok[0] == CLOSE:
            depth -= 1
        elif not depth:
            yield j, tok


def _knots(block, j, count):
    vals, mults = [], []
    for _ in range(count):
        if block[j][0] != DBL or block[j + 1][0] != INT:
            raise Unsupported('spline knots in an unknown form')
        vals.append(block[j][1]); mults.append(block[j + 1][1]); j += 2
    mults[0] += 1; mults[-1] += 1  # stored one short at both ends
    return vals, mults, j


def _controls(block, j, n, rational):
    pts, wts = [], []
    per = 4 if rational else 3
    for _ in range(n):
        v = [x[1] for x in block[j:j + per]]
        if len(v) != per or any(x[0] != DBL for x in block[j:j + per]):
            raise Unsupported('spline control points in an unknown form')
        pts.append(tuple(v[:3])); wts.append(v[3] if rational else 1.0); j += per
    return pts, wts


def spline_surface(block):
    """The B-spline Fusion stored for a freeform face: (du, dv, points[u][v], weights, (ku, mu), (kv, mv), rational)."""
    if block and block[0][1] == 'helix_spl_line':  # the flank of a modelled thread: a straight line led along a helix
        h = _helix(block)
        line = [x[1] for x in block if x[0] == VEC][-1]
        if len(h[6]) < 4 or abs(line[1]) > 1e-9 or abs(h[4]) > 1e-12:
            raise Unsupported('a thread flank in an unknown form')
        widest = max((1 + u * line[0] for u in h[6][:2]), key=abs)
        rows = [_wind(h, h[6][2], h[6][3], 1 + u * line[0], u * line[2], widest) for u in h[6][:2]]
        return 1, 3, [r[0] for r in rows], [[1.0] * len(r[0]) for r in rows], (h[6][:2], [2, 2]), rows[0][1], False
    for j, tok in _top(block):
        if tok[0] == NAME and tok[1] in ('nubs', 'nurbs') and j + 9 < len(block) and block[j + 1][0] == block[j + 2][0] == INT:
            rational = tok[1] == 'nurbs'
            k = j + 3
            while block[k][0] in (ENUM, NAME, STR):
                k += 1
            du, dv, nku, nkv = block[j + 1][1], block[j + 2][1], block[k][1], block[k + 1][1]
            ku, mu, k = _knots(block, k + 2, nku)
            kv, mv, k = _knots(block, k, nkv)
            nu, nv = sum(mu) - du - 1, sum(mv) - dv - 1
            pts, wts = _controls(block, k, nu * nv, rational)  # u runs fastest
            return du, dv, [pts[u::nu] for u in range(nu)], [wts[u::nu] for u in range(nu)], (ku, mu), (kv, mv), rational
    raise Unsupported('a freeform face stored without its spline (%s)' % (block[0][1] if block else '?'))


def _helix(block):
    """root, radius vector, its perpendicular, pitch, taper, axis, and the numbers in front of them (ranges)."""
    i = next(j for j, x in enumerate(block) if x[0] == VEC)
    root, major, minor, pitch = (x[1] for x in block[i:i + 4])
    return root, major, minor, pitch, block[i + 4][1], block[i + 5][1], [x[1] for x in block[:i] if x[0] == DBL]


def _wind(h, lo, hi, radial=1.0, shift=0.0, widest=None):
    """A helix as a cubic spline through exact points and tangents; 1 µm off at most. → (points, (knots, mults))"""
    root, major, minor, pitch, taper, axis, _ = h
    turn = 2 * math.pi
    rad = norm(major) * max(abs(widest or radial), 1e-3)  # sets the step
    n = max(4, math.ceil((hi - lo) / min(0.7, (384e-4 / rad) ** 0.25)))
    if n > 20000:
        raise Unsupported('a thread with too many turns')
    d = (hi - lo) / n

    def at(t):
        k, dk, c, s = radial * (1 + taper * t / turn), radial * taper / turn, math.cos(t), math.sin(t)
        p = add(add(add(add(root, major, c * k), minor, s * k), pitch, t / turn), axis, shift)
        return p, add(add(mul(pitch, 1 / turn), major, dk * c - k * s), minor, dk * s + k * c)
    pts, (p0, v0) = [], at(lo)
    pts.append(p0)
    for i in range(n):
        p1, v1 = at(lo + d * (i + 1))
        pts += [add(p0, v0, d / 3), add(p1, v1, -d / 3)]
        p0, v0 = p1, v1
    return pts + [p0], ([lo + d * i for i in range(n)] + [hi], [4] + [2] * (n - 1) + [4])


def spline_curve(block):
    if block and block[0][1] == 'helix_int_cur':
        h = _helix(block)
        if len(h[6]) < 2:
            raise Unsupported('a helix without ends')
        pts, knots = _wind(h, *h[6][:2])
        return 3, pts, [1.0] * len(pts), knots, False
    for j, tok in _top(block):
        if tok[0] == NAME and tok[1] in ('nubs', 'nurbs') and j + 4 < len(block) and block[j + 1][0] == INT and block[j + 2][0] != INT:
            rational = tok[1] == 'nurbs'
            k = j + 2
            while block[k][0] in (ENUM, NAME, STR):
                k += 1
            deg = block[j + 1][1]
            kn, mu, k = _knots(block, k + 1, block[k][1])
            pts, wts = _controls(block, k, sum(mu) - deg - 1, rational)
            return deg, pts, wts, (kn, mu), rational
    raise Unsupported('an edge stored without its spline (%s)' % (block[0][1] if block else '?'))


# ---------------------------------------------------------------- vectors
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def add(a, b, s=1.0): return (a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2])
def mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def norm(a): return math.sqrt(dot(a, a))
def unit(a):
    n = norm(a)
    if n < 1e-300:
        raise Unsupported('a direction of zero length')
    return mul(a, 1 / n)


class Move:
    """Where a body stands: its own transform, then its component's (row-major 4×4, centimetres)."""

    def __init__(self, m=None):
        self.r = tuple(tuple(m[4 * i:4 * i + 3]) for i in range(3)) if m else _ID3
        self.t = tuple(m[4 * i + 3] for i in range(3)) if m else (0.0, 0.0, 0.0)
        r = self.r
        det = dot(r[0], cross(r[1], r[2]))
        self.scale = abs(det) ** (1 / 3)
        if det <= 0 or any(abs(dot(r[i], r[j]) - (self.scale ** 2 if i == j else 0)) > 1e-6 for i in range(3) for j in range(3)):
            raise Unsupported('a mirrored or skewed placement')

    def d(self, v): return (dot(self.r[0], v), dot(self.r[1], v), dot(self.r[2], v))
    def p(self, v): return add(self.d(v), self.t)

    def then(self, other):  # self first, other after
        m = []
        for i in range(3):
            m += [sum(other.r[i][k] * self.r[k][j] for k in range(3)) for j in range(3)] + [other.p(self.t)[i]]
        return Move(m)


# ---------------------------------------------------------------- STEP
def _r(x):
    s = '%.15G' % x
    if s in ('0', '-0'):
        return '0.'
    if '.' not in s:
        s = s.replace('E', '.E', 1) if 'E' in s else s + '.'
    return s


def _reals(xs): return '(%s)' % ','.join(map(_r, xs))
def _ints(xs): return '(%s)' % ','.join(map(str, xs))


class Step:
    def __init__(self):
        self.lines, self.solids = [], []
        self.lo, self.hi = [math.inf] * 3, [-math.inf] * 3

    def add(self, text):
        self.lines.append(text)
        return '#%d' % len(self.lines)

    def point(self, p): return self.add("CARTESIAN_POINT('',%s)" % _reals(mul(p, CM)))
    def dirn(self, v): return self.add("DIRECTION('',%s)" % _reals(unit(v)))

    def axis(self, o, z, x):
        z = unit(z)
        x = add(x, z, -dot(x, z))
        return self.add("AXIS2_PLACEMENT_3D('',%s,%s,%s)" % (self.point(o), self.dirn(z), self.dirn(x)))

    def text(self, name):
        a = self.add
        mm = a('( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )')
        rad = a('( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )')
        sr = a('( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )')
        unc = a("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.001),%s,'DISTANCE_ACCURACY_VALUE','')" % mm)
        ctx = a("( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((%s)) GLOBAL_UNIT_ASSIGNED_CONTEXT((%s,%s,%s)) REPRESENTATION_CONTEXT('','3D') )" % (unc, mm, rad, sr))
        origin = self.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))
        rep = a("ADVANCED_BREP_SHAPE_REPRESENTATION('',(%s),%s)" % (','.join([origin] + self.solids), ctx))
        app = a("APPLICATION_CONTEXT('automotive design')")
        a("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,%s)" % app)
        name = ''.join(c if ' ' <= c < '\x7f' and c not in "'\\" else '_' for c in name)
        prod = a("PRODUCT('%s','%s','',(%s))" % (name, name, a("PRODUCT_CONTEXT('',%s,'mechanical')" % app)))
        form = a("PRODUCT_DEFINITION_FORMATION('','',%s)" % prod)
        pdef = a("PRODUCT_DEFINITION('design','',%s,%s)" % (form, a("PRODUCT_DEFINITION_CONTEXT('part definition',%s,'design')" % app)))
        a('SHAPE_DEFINITION_REPRESENTATION(%s,%s)' % (a("PRODUCT_DEFINITION_SHAPE('','',%s)" % pdef), rep))
        head = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('%s','',(''),(''),'CNC Studio','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n" % name
        return head + '\n'.join('#%d=%s;' % (i + 1, t) for i, t in enumerate(self.lines)) + '\nENDSEC;\nEND-ISO-10303-21;\n'


def _bspline_surface(st, mv, data):
    du, dv, pts, wts, (ku, mu), (kv, mvv), rational = data
    cp = '(%s)' % ','.join('(%s)' % ','.join(st.point(mv.p(p)) for p in row) for row in pts)
    knots = '%s,%s,%s,%s,.UNSPECIFIED.' % (_ints(mu), _ints(mvv), _reals(ku), _reals(kv))
    if not rational:
        return st.add("B_SPLINE_SURFACE_WITH_KNOTS('',%d,%d,%s,.UNSPECIFIED.,.U.,.U.,.F.,%s)" % (du, dv, cp, knots))
    return st.add("( BOUNDED_SURFACE() B_SPLINE_SURFACE(%d,%d,%s,.UNSPECIFIED.,.U.,.U.,.F.) B_SPLINE_SURFACE_WITH_KNOTS(%s) GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE((%s)) REPRESENTATION_ITEM('') SURFACE() )"
                  % (du, dv, cp, knots, ','.join(map(_reals, wts))))


def _bspline_curve(st, mv, data):
    deg, pts, wts, (kn, mu), rational = data
    cp = '(%s)' % ','.join(st.point(mv.p(p)) for p in pts)
    if not rational:
        return st.add("B_SPLINE_CURVE_WITH_KNOTS('',%d,%s,.UNSPECIFIED.,.U.,.F.,%s,%s,.UNSPECIFIED.)" % (deg, cp, _ints(mu), _reals(kn)))
    return st.add("( BOUNDED_CURVE() B_SPLINE_CURVE(%d,%s,.UNSPECIFIED.,.U.,.F.) B_SPLINE_CURVE_WITH_KNOTS(%s,%s,.UNSPECIFIED.) CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE(%s) REPRESENTATION_ITEM('') )"
                  % (deg, cp, _ints(mu), _reals(kn), _reals(wts)))


class Writer:
    """One body into the STEP file."""

    def __init__(self, st, blob, move):
        self.st, self.b, self.mv, self.done = st, blob, move, {}

    def once(self, key, make):
        if key not in self.done:
            self.done[key] = make()
        return self.done[key]

    def ptr(self, i, k):
        tok = self.b.f[i][k]
        if tok[0] != PTR:
            raise Unsupported('a %s record in an unknown form' % self.b.kind[i])
        return tok[1]

    def at(self, v):
        return self.b.f[next(x[1] for x in reversed(self.b.f[v]) if x[0] == PTR)][3][1]

    def vertex(self, v):
        def make():
            p = self.mv.p(self.at(v))
            for k in range(3):
                self.st.lo[k] = min(self.st.lo[k], p[k] * CM); self.st.hi[k] = max(self.st.hi[k], p[k] * CM)
            return self.st.add("VERTEX_POINT('',%s)" % self.st.point(p))
        return self.once(('v', v), make)

    # → (reference, runs against the record's own direction)
    def curve(self, c):
        st, mv, f, kind = self.st, self.mv, self.b.f[c], self.b.kind[c]
        if kind == 'straight':
            return st.add("LINE('',%s,%s)" % (st.point(mv.p(f[3][1])), st.add("VECTOR('',%s,1.)" % st.dirn(mv.d(f[4][1]))))), False
        if kind == 'ellipse':
            centre, normal, major, ratio = f[3][1], f[4][1], f[5][1], f[6][1]
            a = norm(major) * mv.scale * CM
            if abs(ratio - 1) < 1e-9:
                return st.add("CIRCLE('',%s,%s)" % (st.axis(mv.p(centre), mv.d(normal), mv.d(major)), _r(a))), False
            if ratio > 1:  # STEP wants the longer axis first
                return st.add("ELLIPSE('',%s,%s,%s)" % (st.axis(mv.p(centre), mv.d(normal), mv.d(cross(normal, major))), _r(a * ratio), _r(a))), False
            return st.add("ELLIPSE('',%s,%s,%s)" % (st.axis(mv.p(centre), mv.d(normal), mv.d(major)), _r(a), _r(a * ratio))), False
        if kind == 'intcurve':
            i = next(j for j, x in enumerate(f) if x[0] == OPEN)
            return _bspline_curve(st, mv, spline_curve(self.b.block(f, i))), f[3] != (BOOL, True)
        raise Unsupported('a "%s" curve' % kind)

    def edge(self, e):
        f = self.b.f[e]
        if self.ptr(e, 8) < 0:
            return None  # a pole: a point where a face closes, no curve
        ref, back = self.once(('c', self.ptr(e, 8)), lambda: self.curve(self.ptr(e, 8)))
        return self.once(('e', e), lambda: self.st.add("EDGE_CURVE('',%s,%s,%s,%s)" % (
            self.vertex(self.ptr(e, 3)), self.vertex(self.ptr(e, 5)), ref, '.T.' if (f[9] == (BOOL, True)) != back else '.F.')))

    def heights(self, face, base, axis):
        """How far a face reaches along an axis, from its edges."""
        hs = []
        for co in self.coedges(face):
            e = self.ptr(co, 6)
            pts = [self.at(self.ptr(e, 3)), self.at(self.ptr(e, 5))]
            c = self.ptr(e, 8)
            if c >= 0 and self.b.kind[c] == 'ellipse':
                g = self.b.f[c]
                minor = mul(cross(g[4][1], g[5][1]), g[6][1])
                pts += [add(add(g[3][1], g[5][1], math.cos(t)), minor, math.sin(t)) for t in (k * math.pi / 12 for k in range(24))]
            elif c >= 0 and self.b.kind[c] == 'intcurve':
                g = self.b.f[c]
                pts += spline_curve(self.b.block(g, next(j for j, x in enumerate(g) if x[0] == OPEN)))[1]
            hs += [dot(add(p, base, -1), axis) for p in pts]
        return min(hs), max(hs)

    # → (reference, its normal points the other way)
    def surface(self, s, face):
        st, mv, f, kind = self.st, self.mv, self.b.f[s], self.b.kind[s]
        if kind == 'plane':
            return st.add("PLANE('',%s)" % st.axis(mv.p(f[3][1]), mv.d(f[4][1]), mv.d(f[5][1]))), False
        if kind == 'cone':
            base, axis, major, ratio = f[3][1], f[4][1], f[5][1], f[6][1]
            i = 7
            for _ in range(2):
                i += 1 if f[i] == (BOOL, True) else 2
            sin, cos = f[i][1], f[i + 1][1]
            rad, inside = norm(major), cos < 0
            if abs(ratio - 1) > 1e-9:
                return self.oval(face, base, axis, major, ratio, 0.0 if abs(sin) < 1e-12 else sin / cos), inside
            if abs(sin) < 1e-12:
                return st.add("CYLINDRICAL_SURFACE('',%s,%s)" % (st.axis(mv.p(base), mv.d(axis), mv.d(major)), _r(rad * mv.scale * CM))), inside
            wider = axis if (sin > 0) == (cos > 0) else mul(axis, -1)
            return st.add("CONICAL_SURFACE('',%s,%s,%s)" % (st.axis(mv.p(base), mv.d(wider), mv.d(major)), _r(rad * mv.scale * CM), _r(math.atan(abs(sin / cos))))), inside
        if kind == 'sphere':
            centre, rad, x, pole = f[3][1], f[4][1], f[5][1], f[6][1]
            return st.add("SPHERICAL_SURFACE('',%s,%s)" % (st.axis(mv.p(centre), mv.d(pole), mv.d(x)), _r(abs(rad) * mv.scale * CM))), rad < 0
        if kind == 'torus':
            centre, axis, big, small, x = f[3][1], f[4][1], f[5][1], f[6][1], f[7][1]
            ax = st.axis(mv.p(centre), mv.d(axis), mv.d(x))
            if big > abs(small):
                return st.add("TOROIDAL_SURFACE('',%s,%s,%s)" % (ax, _r(big * mv.scale * CM), _r(abs(small) * mv.scale * CM))), small < 0
            return st.add("DEGENERATE_TOROIDAL_SURFACE('',%s,%s,%s,%s)" % (ax, _r(abs(big) * mv.scale * CM), _r(abs(small) * mv.scale * CM), '.T.' if big > 0 else '.F.')), small < 0
        if kind == 'spline':
            i = next(j for j, x in enumerate(f) if x[0] == OPEN)
            block = self.b.block(f, i)
            return self.offset(block) or _bspline_surface(st, mv, spline_surface(block)), f[3] != (BOOL, True)
        raise Unsupported('a "%s" face' % kind)

    def offset(self, block):
        """The wall of a shelled freeform body: its base surface and a distance. None when it is not in that form."""
        if block[0][1] != 'off_spl_sur' or block[2] != (NAME, 'spline') or block[4][0] != OPEN:
            return None
        i, depth = 4, 0
        while True:
            depth += (block[i][0] == OPEN) - (block[i][0] == CLOSE)
            i += 1
            if not depth:
                break
        for _ in range(4):  # the part of the base in use
            if block[i][0] != BOOL:
                return None
            i += 1 if block[i][1] else 2
        if block[i][0] != DBL:
            return None
        base = _bspline_surface(self.st, self.mv, spline_surface(self.b.block(block, 4)))
        side = 1 if block[3] == (BOOL, True) else -1
        return self.st.add("OFFSET_SURFACE('',%s,%s,.F.)" % (base, _r(side * block[i][1] * self.mv.scale * CM)))

    def oval(self, face, base, axis, major, ratio, taper):
        """An elliptical cylinder or cone. STEP has neither: an extruded ellipse, and a ruled rational spline."""
        st, mv, minor = self.st, self.mv, mul(cross(axis, major), ratio)
        if not taper:
            a, x, small = norm(major), major, norm(minor)
            if small > a:
                a, x, small = small, minor, a
            ell = st.add("ELLIPSE('',%s,%s,%s)" % (st.axis(mv.p(base), mv.d(axis), mv.d(x)), _r(a * mv.scale * CM), _r(small * mv.scale * CM)))
            return st.add("SURFACE_OF_LINEAR_EXTRUSION('',%s,%s)" % (ell, st.add("VECTOR('',%s,1.)" % st.dirn(mv.d(axis)))))
        lo, hi = self.heights(face, base, axis)
        pad = 0.05 * (hi - lo) + 1e-3
        rad = norm(major)
        size = lambda h: 1 + h * taper / rad
        lo, hi = lo - pad, hi + pad
        lo, hi = [h if size(h) > 1e-6 else -rad / taper * (1 - 1e-6) for h in (lo, hi)]
        w = math.sqrt(0.5)
        ring = [((1, 0), 1), ((1, 1), w), ((0, 1), 1), ((-1, 1), w), ((-1, 0), 1), ((-1, -1), w), ((0, -1), 1), ((1, -1), w), ((1, 0), 1)]
        pts = [[add(add(add(base, axis, h), major, x * size(h)), minor, y * size(h)) for h in (lo, hi)] for (x, y), _ in ring]
        return _bspline_surface(st, mv, (2, 1, pts, [[k, k] for _, k in ring], ([0.0, 0.25, 0.5, 0.75, 1.0], [3, 2, 2, 2, 3]), ([lo, hi], [2, 2]), True))

    def loops(self, face):
        out, seen = [], set()
        i = self.ptr(face, 4)
        while i >= 0 and i not in seen:
            seen.add(i)
            out.append(i)
            i = self.ptr(i, 3)
        return out

    def ring(self, loop):
        out, start = [], self.ptr(loop, 4)
        i = start
        while i >= 0:
            out.append(i)
            i = self.ptr(i, 3)
            if i == start:
                break
            if len(out) > 100000:
                raise Unsupported('an endless edge loop')
        return out

    def coedges(self, face):
        return [c for lp in self.loops(face) for c in self.ring(lp)]

    def face(self, i):
        st, f = self.st, self.b.f[i]
        surf, flip = self.once(('s', self.ptr(i, 7)), lambda: self.surface(self.ptr(i, 7), i))
        bounds = []
        for lp in self.loops(i):
            ring = self.ring(lp)
            oes = []
            for c in ring:
                e = self.edge(self.ptr(c, 6))
                if e:
                    oes.append(st.add("ORIENTED_EDGE('',*,*,%s,%s)" % (e, '.T.' if self.b.f[c][7] == (BOOL, True) else '.F.')))
                    if self.ptr(c, 5) in (-1, c):  # no face on the other side (a pole never has one)
                        self.open = True
            if oes:
                bounds.append(st.add("EDGE_LOOP('',(%s))" % ','.join(oes)))
            elif ring:
                bounds.append(st.add("VERTEX_LOOP('',%s)" % self.vertex(self.ptr(self.ptr(ring[0], 6), 3))))
        if not bounds and self.b.kind[self.ptr(i, 7)] not in ('sphere', 'torus'):
            raise Unsupported('a face without a boundary')
        same = (f[8] == (BOOL, True)) != flip
        fb = [st.add("%s('',%s,.T.)" % ('FACE_OUTER_BOUND' if len(bounds) == 1 else 'FACE_BOUND', b)) for b in bounds]
        return st.add("ADVANCED_FACE('',(%s),%s,%s)" % (','.join(fb), surf, '.T.' if same else '.F.'))

    def body(self, i, name):
        """Write body record i; → number of solids (0: a surface without volume)."""
        solids = []
        lump, seen = self.ptr(i, 3), set()
        if self.ptr(i, 5) >= 0:
            t = self.b.f[self.ptr(i, 5)]
            rows, scale = [x[1] for x in t if x[0] == VEC], next((x[1] for x in t if x[0] == DBL), 1.0)
            if len(rows) == 4:  # row vectors: transpose
                m = [v for r in range(3) for v in (rows[0][r] * scale, rows[1][r] * scale, rows[2][r] * scale, rows[3][r])]
                self.mv = Move(m).then(self.mv)
        while lump >= 0 and lump not in seen:
            seen.add(lump)
            shells, sh = [], self.ptr(lump, 4)
            while sh >= 0:
                self.open = False
                faces, fc, had = [], self.ptr(sh, 5), set()
                if fc < 0 and self.ptr(sh, 4) >= 0:
                    raise Unsupported('a body in sub-shells')
                before = (self.st.lo, self.st.hi)
                self.st.lo, self.st.hi = [math.inf] * 3, [-math.inf] * 3
                while fc >= 0 and fc not in had:
                    had.add(fc)
                    faces.append(self.face(fc))
                    fc = self.ptr(fc, 3)
                size = sum(max(0.0, b - a) for a, b in zip(self.st.lo, self.st.hi))
                self.st.lo = [min(a, b) for a, b in zip(before[0], self.st.lo)]
                self.st.hi = [max(a, b) for a, b in zip(before[1], self.st.hi)]
                if faces and not self.open:
                    shells.append((size, self.st.add("CLOSED_SHELL('',(%s))" % ','.join(faces))))
                elif faces:
                    self.sheet = True
                sh = self.ptr(sh, 3)
            shells.sort(reverse=True)  # the outer one first, then the cavities
            if len(shells) == 1:
                solids.append(self.st.add("MANIFOLD_SOLID_BREP('%s',%s)" % (name, shells[0][1])))
            elif shells:
                voids = [self.st.add("ORIENTED_CLOSED_SHELL('',*,%s,.T.)" % s) for _, s in shells[1:]]
                solids.append(self.st.add("BREP_WITH_VOIDS('%s',%s,(%s))" % (name, shells[0][1], ','.join(voids))))
            lump = self.ptr(lump, 3)
        self.st.solids += solids
        return len(solids)
