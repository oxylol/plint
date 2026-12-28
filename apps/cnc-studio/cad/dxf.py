"""A DXF drawing for CNC Studio: its geometry as text a program can be written from, and a picture of it (SVG).

ezdxf (MIT) reads the file. Loose lines and arcs are joined into contours, each listed in the order it is travelled,
arcs with their direction; blocks are opened up; everything is in millimetres.
"""
import math
import os
import tempfile
from collections import Counter

os.environ.setdefault('XDG_CACHE_HOME', '/tmp/.cache')

import ezdxf
from ezdxf import recover, units
from ezdxf.upright import upright

TOUCH = 0.01  # mm: ends closer than this belong together
MOST = 200_000


def num(v, d=3):
    s = f'{0.0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}'
    return s.rstrip('0').rstrip('.') if '.' in s else s


def xy(p): return f'({num(p[0])}, {num(p[1])})'


def load(data):
    with tempfile.NamedTemporaryFile(suffix='.dxf') as f:
        f.write(data)
        f.flush()
        try:
            return ezdxf.readfile(f.name), False
        except (ezdxf.DXFError, UnicodeDecodeError, ValueError, KeyError):
            return recover.readfile(f.name)[0], True


def scale_of(doc):
    code = doc.header.get('$INSUNITS', 0)
    if code:
        try:
            return units.conversion_factor(code, units.MM), units.decode(code), ''
        except Exception:
            pass
    if doc.header.get('$MEASUREMENT', 1) == 0:
        return 1.0, None, 'The file names no unit and is marked as imperial: numbers are taken as millimetres, but they may be inches. Ask before relying on the size.'
    return 1.0, None, 'The file names no unit: numbers are taken as millimetres.'


class Drawing:
    def __init__(self, doc, k):
        self.doc, self.k = doc, k
        self.segs, self.chains, self.circles, self.dims, self.texts, self.points = [], [], [], [], [], []
        self.other, self.hidden, self.count, self.solid = Counter(), Counter(), 0, False
        self.off = {l.dxf.name.lower() for l in doc.layers if l.is_off() or l.is_frozen()}

    def p(self, v): return (v[0] * self.k, v[1] * self.k)

    def walk(self, entities, layer=None, depth=0):
        for e in entities:
            self.count += 1
            if self.count > MOST:
                raise ValueError(f'more than {MOST} entities')
            lay = e.dxf.get('layer', '0')
            lay = layer if layer and lay == '0' else lay  # a block's layer 0 takes the layer it is placed on
            if lay.lower() in self.off or e.dxf.get('invisible', 0):
                self.hidden[lay] += 1
                continue
            self.take(e, lay, depth)

    def segment(self, e):
        """LINE, ARC, SPLINE or ELLIPSE as one step: (end a, end b, kind, data)."""
        t = e.dxftype()
        if t == 'LINE':
            return self.p(e.dxf.start), self.p(e.dxf.end), 'L', None
        if t == 'ARC':
            return self.p(e.start_point), self.p(e.end_point), 'A', (self.p(e.dxf.center), e.dxf.radius * self.k, (e.dxf.end_angle - e.dxf.start_angle) % 360 or 360, True)
        pts = [self.p(v) for v in e.flattening(TOUCH / 2 / self.k)]
        return pts[0], pts[-1], 'S', pts

    def take(self, e, lay, depth):
        t = e.dxftype()
        if t in ('CIRCLE', 'ARC', 'LWPOLYLINE', 'POLYLINE', 'ELLIPSE', 'TEXT', 'ATTRIB', 'SOLID', 'TRACE') and e.dxf.hasattr('extrusion') and e.dxf.extrusion[2] < 0:
            e = e.copy()
            upright(e)
        if t == 'INSERT':
            if depth > 12:
                return
            for ins in (e.multi_insert() if e.mcount > 1 else [e]):
                self.walk(ins.virtual_entities(), lay, depth + 1)
            self.walk(e.attribs, lay, depth + 1)
        elif t in ('LINE', 'ARC', 'SPLINE', 'ELLIPSE'):
            a, b, kind, data = self.segment(e)
            if t == 'LINE' and abs(e.dxf.start[2] - e.dxf.end[2]) * self.k > TOUCH:
                self.solid = True
            if math.dist(a, b) < TOUCH and (kind == 'L' or kind == 'A' and data[2] < 180):
                return
            self.segs.append((lay, a, b, kind, data))
        elif t == 'CIRCLE':
            self.circles.append((lay, self.p(e.dxf.center), e.dxf.radius * 2 * self.k))
        elif t in ('LWPOLYLINE', 'POLYLINE'):
            if t == 'POLYLINE' and not (e.is_2d_polyline or e.is_3d_polyline):
                self.other['MESH'] += 1
                return
            steps = [self.segment(v) for v in e.virtual_entities()]
            chain = []
            for a, b, kind, data in steps:
                if math.dist(a, b) < TOUCH / 10 and kind == 'L':
                    continue
                if chain and math.dist(chain[-1][1], a) > math.dist(chain[-1][1], b) or not chain and len(steps) > 1 and min(math.dist(a, q) for q in steps[1][:2]) < min(math.dist(b, q) for q in steps[1][:2]):
                    a, b, kind, data = turn(a, b, kind, data)
                chain.append((a, b, kind, data))
            if chain:
                self.chains.append((lay, chain))
        elif t in ('TEXT', 'ATTRIB', 'ATTDEF', 'MTEXT'):
            text = (e.plain_text() if t != 'MTEXT' else e.plain_text().replace('\n', ' / ')).strip()
            if text and t != 'ATTDEF':
                self.texts.append((lay, self.p(e.dxf.insert), text))
        elif t == 'DIMENSION' or t == 'ARC_DIMENSION':
            self.dims.append((lay, self.dimension(e)))
        elif t == 'POINT':
            self.points.append((lay, self.p(e.dxf.location)))
        else:
            self.other[t] += 1

    def dimension(self, e):
        kind = {0: 'linear', 1: 'aligned', 2: 'angle', 3: 'diameter', 4: 'radius', 5: 'angle', 6: 'ordinate', 8: 'arc length'}.get(e.dimtype, 'dimension')
        style = e.override()
        try:
            m = e.get_measurement()
            m = m[0] if hasattr(m, '__len__') else float(m)
        except Exception:
            m = None
        value = ''
        if m is not None:
            value = f'{num(m)}°' if kind == 'angle' else num(m * self.k)
        text = (e.dxf.get('text', '') or '').strip()
        mark = {'diameter': 'Ø', 'radius': 'R'}.get(kind, '')
        shown = mark + value if text in ('', '<>') else text.replace('<>', mark + value)
        tol = ''
        if text in ('', '<>') or '<>' in text:
            f = self.k if kind != 'angle' else 1
            up, down = style.get('dimtp', 0) * f, style.get('dimtm', 0) * f
            if style.get('dimtol', 0):
                tol = f' ±{num(up, 4)}' if abs(up - down) < 1e-9 else f' +{num(up, 4)}/{num(-down, 4)}'
            elif style.get('dimlim', 0):
                tol = f' (limits {num(m * f - down, 4)} to {num(m * f + up, 4)})'
        where = []
        for a in ('defpoint2', 'defpoint3') if kind in ('linear', 'aligned', 'ordinate') else ('defpoint', 'defpoint4') if kind in ('diameter', 'radius') else ():
            if e.dxf.hasattr(a):
                where.append(xy(self.p(e.dxf.get(a))))
        note = f' (drawn at {value})' if value and value not in shown else ''
        shown = shown.replace('%%c', 'Ø').replace('%%d', '°').replace('%%p', '±').replace('%%C', 'Ø').replace('\\P', ' / ')
        return f'{kind} {shown}{tol}{note}' + (f' between {" and ".join(where)}' if len(where) == 2 else '')

    def join(self):
        """Loose steps that share an end, on one layer, become one contour. A crossing ends it."""
        by = {}
        for s in self.segs:
            by.setdefault(s[0], []).append(s[1:])
        for lay, segs in by.items():
            cells, node = {}, []

            def at(p):
                c = (round(p[0] / TOUCH), round(p[1] / TOUCH))
                for dx in (0, -1, 1):
                    for dy in (0, -1, 1):
                        n = cells.get((c[0] + dx, c[1] + dy))
                        if n is not None and math.dist(node[n], p) <= TOUCH:
                            return n
                node.append(p)
                cells[c] = len(node) - 1
                return cells[c]
            ends = [(at(s[0]), at(s[1])) for s in segs]
            touch = {}
            for i, (a, b) in enumerate(ends):
                touch.setdefault(a, []).append(i)
                touch.setdefault(b, []).append(i)
            used = [False] * len(segs)

            def follow(i, frm):
                chain = []
                while True:
                    used[i] = True
                    a, b = ends[i]
                    s = segs[i] if a == frm else turn(*segs[i])
                    chain.append(s)
                    frm = b if a == frm else a
                    nxt = [j for j in touch[frm] if not used[j]]
                    if len(touch[frm]) != 2 or not nxt:
                        return chain
                    i = nxt[0]
            for i, (a, b) in enumerate(ends):  # open ones from an end first
                if not used[i] and (len(touch[a]) != 2 or len(touch[b]) != 2) and a != b:
                    self.chains.append((lay, follow(i, a if len(touch[a]) != 2 else b)))
            for i, (a, b) in enumerate(ends):
                if not used[i]:
                    self.chains.append((lay, follow(i, a)))


def turn(a, b, kind, data):
    if kind == 'A':
        data = (*data[:3], not data[3])
    elif kind == 'S':
        data = data[::-1]
    return b, a, kind, data


def outline(chain):
    pts = []
    for a, b, kind, data in chain:
        if kind == 'L':
            pts.append(a)
        elif kind == 'S':
            pts += data[:-1]
        else:
            c, r, sweep, ccw = data
            s = math.atan2(a[1] - c[1], a[0] - c[0])
            n = max(2, int(sweep / 6))
            pts += [(c[0] + r * math.cos(s + (1 if ccw else -1) * math.radians(sweep) * i / n), c[1] + r * math.sin(s + (1 if ccw else -1) * math.radians(sweep) * i / n)) for i in range(n)]
    return pts + [chain[-1][1]]


def area(pts): return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])) / 2


def inside(p, poly):
    hit = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            hit = not hit
    return hit


def steps(chain):
    out = [f'start {xy(chain[0][0])}']
    for a, b, kind, data in chain:
        if kind == 'L':
            out.append(f'line to {xy(b)}')
        elif kind == 'A':
            c, r, sweep, ccw = data
            out.append(f'arc {"CCW" if ccw else "CW"} R{num(r)} centre {xy(c)} to {xy(b)}' + (f' ({num(sweep, 1)}°)' if sweep > 180 else ''))
        else:
            pts = data[1:]
            step = max(1, math.ceil(len(pts) / 400))
            out.append(f'curve through {" ".join(xy(p) for p in pts[step - 1:-1:step])} to {xy(b)}' + (f' (every {step}th of {len(pts)} points)' if step > 1 else ''))
    return out


def picture(doc, layout):
    from ezdxf.addons.drawing import Frontend, RenderContext, config, layout as page, svg
    out = svg.SVGBackend()
    cfg = config.Configuration(background_policy=config.BackgroundPolicy.WHITE, color_policy=config.ColorPolicy.BLACK, lineweight_policy=config.LineweightPolicy.RELATIVE_FIXED)
    Frontend(RenderContext(doc), out, config=cfg).draw_layout(layout)
    return out.get_string(page.Page(0, 0, page.Units.mm, page.Margins.all(4), max_width=400, max_height=400), settings=page.Settings(fit_page=True, max_stroke_width=0.002, fixed_stroke_width=0.8))


def read(data, name):
    if data[:6] in (b'AC1015', b'AC1018', b'AC1021', b'AC1024', b'AC1027', b'AC1032'):
        return {'error': 'this is a DWG, not a DXF: save it as DXF'}
    doc, mended = load(data)
    k, unit, warn = scale_of(doc)
    space = doc.modelspace()
    where = ''
    if not len(space):
        sheet = next((doc.layout(n) for n in doc.layout_names_in_taborder() if n != 'Model' and len(doc.layout(n))), None)
        if sheet is None:
            return {'error': 'there is nothing in this drawing'}
        space, where = sheet, f'Taken from the sheet “{sheet.name}”: the model space is empty.'
    d = Drawing(doc, k)
    d.walk(space)
    d.join()
    notes = [x for x in (warn, where, 'The file was damaged and has been repaired: check the result.' if mended else '',
                         'Some lines leave the drawing plane: only X and Y are listed.' if d.solid else '',
                         f'Left out because their layer is off or frozen: {", ".join(f"{n} on {l}" for l, n in d.hidden.items())}.' if d.hidden else '',
                         f'Not listed: {", ".join(f"{n} {t}" for t, n in d.other.items())}.' if d.other else '') if x]

    shapes = []
    for lay, ch in d.chains:
        pts = outline(ch)
        closed = math.dist(ch[0][0], ch[-1][1]) <= TOUCH
        # one full arc, or two halves, is a circle
        if closed and all(s[2] == 'A' and math.dist(s[3][0], ch[0][3][0]) < TOUCH and abs(s[3][1] - ch[0][3][1]) < TOUCH for s in ch):
            d.circles.append((lay, ch[0][3][0], ch[0][3][1] * 2))
            continue
        shapes.append({'layer': lay, 'chain': ch, 'pts': pts, 'closed': closed, 'area': abs(area(pts)) if closed else 0})
    shapes.sort(key=lambda s: (-s['area'], s['layer']))
    lo, hi = [math.inf] * 2, [-math.inf] * 2
    for p in [q for s in shapes for q in s['pts']] + [(c[0] + sx * dia / 2, c[1] + sx * dia / 2) for _, c, dia in d.circles for sx in (-1, 1)]:
        lo, hi = [min(a, b) for a, b in zip(lo, p)], [max(a, b) for a, b in zip(hi, p)]

    contours = []
    for i, s in enumerate(shapes, 1):
        xs, ys = [p[0] for p in s['pts']], [p[1] for p in s['pts']]
        length = sum(math.dist(a, b) for a, b in zip(s['pts'], s['pts'][1:]))
        around = [j for j, o in enumerate(shapes[:400], 1) if j < i and o['closed'] and o['area'] > s['area'] and len(o['pts']) < 5000 and inside(s['pts'][0], o['pts'])] if i <= 400 else []
        line = f'Contour {i}, layer {s["layer"]}: {"closed" if s["closed"] else "open"}, {len(s["chain"])} step(s), X{num(min(xs))}..{num(max(xs))} Y{num(min(ys))}..{num(max(ys))}, length {num(length, 1)}' + (f', area {num(s["area"], 1)}' if s['closed'] else '') + (f', inside contour {around[-1]}' if around else '')
        contours.append({'name': f'Contour {i}', 'line': line, 'text': '\n'.join([line] + ['  ' + x for x in steps(s['chain'])])})
    holes, groups = [], {}
    for lay, c, dia in d.circles:
        groups.setdefault((round(dia, 3), lay), []).append(c)
    for (dia, lay), cs in sorted(groups.items(), key=lambda g: g[0]):
        same = sorted(set((round(c[0], 3), round(c[1], 3)) for c in cs))
        holes.append({'name': f'Ø{num(dia)}', 'line': f'{len(same)}× Ø{num(dia)}, layer {lay}: ' + ' '.join(xy(c) for c in same)})
    layers = Counter([s['layer'] for s in shapes] + [c[0] for c in d.circles] + [t[0] for t in d.texts] + [q[0] for q in d.dims])
    sections = [
        {'id': 'contours', 'title': 'Contours, largest first; arcs CW (G02) or CCW (G03) as listed', 'items': contours},
        {'id': 'circles', 'title': 'Circles by diameter, with their centres', 'items': holes},
        {'id': 'dimensions', 'title': 'Dimensions written in the drawing', 'items': [{'name': f'{i}', 'line': f'{t}   [layer {l}]'} for i, (l, t) in enumerate(d.dims, 1)]},
        {'id': 'texts', 'title': 'Texts', 'items': [{'name': f'{i}', 'line': f'{xy(p)} {t}   [layer {l}]'} for i, (l, p, t) in enumerate(d.texts, 1)]},
        {'id': 'points', 'title': 'Points', 'items': [{'name': f'{i}', 'line': f'{xy(p)}   [layer {l}]'} for i, (l, p) in enumerate(d.points, 1)]},
    ]
    size = f'{num(hi[0] - lo[0])} × {num(hi[1] - lo[1])} mm (X{num(lo[0])}..{num(hi[0])} Y{num(lo[1])}..{num(hi[1])})' if hi[0] > lo[0] or hi[1] > lo[1] else 'no geometry'
    summary = f'{size}{f", drawn in {unit}" if unit and unit != "mm" else ""}. {len(contours)} contour(s) ({sum(s["closed"] for s in shapes)} closed), {sum(len(g) for g in groups.values())} circle(s), {len(d.dims)} dimension(s), {len(d.texts)} text(s). Layers: {", ".join(f"{l} ({n})" for l, n in layers.most_common(30)) or "none"}.' + (' ' + ' '.join(notes) if notes else '')
    try:
        image = picture(doc, space)
        if len(image) > 12_000_000:
            image = None
    except Exception:
        image = None
    return {'svg': image, 'notes': notes, 'design': {'kind': 'dxf', 'name': name, 'summary': summary, 'sections': [s for s in sections if s['items']]}}
