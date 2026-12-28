"""A Fusion design (.f3d, .f3z) for CNC Studio: its visible bodies as STEP, and everything else in it as text.

buildf3d (MIT) opens the archive and says which body stands where; ezf3d's readers (MIT, cad/ezf3d) give the timeline
and the sketches; asm_step.py turns the bodies into STEP. The parameters and the CAM side are read here.
"""
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter

import buildf3d

# a design may be 280 MB, and one body in it larger than that once unpacked
LIMITS = buildf3d.Limits(max_input_bytes=300 << 20, max_member_bytes=700 << 20, max_total_uncompressed_bytes=8 << 30)

from asm_step import Blob, Move, Step, Unsupported, Writer
from ezf3d.model.parameters import Parameter
from ezf3d.model.sketch import read_sketches
from ezf3d.model.timeline import read_timeline
from ezf3d.streams.segment import read_segment


def num(v, d=4):
    s = f'{0.0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}'
    return s.rstrip('0').rstrip('.') if '.' in s else s


def material(name):
    """Fusion stores its library materials by number. Only its default was in the files this was checked with."""
    if name == 'PrismMaterial-018':
        return "Steel (Fusion's default, may never have been chosen)"
    return f'library material no. {name.removeprefix("PrismMaterial-")} (name not in the file)' if name and name.startswith('Prism') else name


# ---------------------------------------------------------------- bodies
def shape(archive, assembly):
    """→ (STEP text or None, [bodies], [problems], [notes])"""
    named = {(d.id, b.id): b for d in assembly.documents for b in d.design.bodies}
    uses = [u for u in assembly.body_uses if u.visible]
    notes, hidden = [], len(assembly.body_uses) - len(uses)
    if not uses and assembly.body_uses:
        uses, hidden = list(assembly.body_uses), 0
        notes.append('Every body is hidden in the design: all of them are shown.')
    elif hidden:
        notes.append(f'{hidden} hidden {"body is" if hidden == 1 else "bodies are"} left out.')
    st, blobs, docs, bodies, problems, sheets = Step(), {}, {}, [], [], []
    for u in uses:
        b, inst = named[u.document_id, u.body_id], assembly.instances[u.instance]
        name = b.name or f'Body {len(bodies) + 1}'
        mark = (len(st.lines), len(st.solids), list(st.lo), list(st.hi))
        try:
            if not b.blob_member:
                raise Unsupported('no geometry in the file')
            key = (u.document_id, b.blob_member)
            if key not in blobs:
                if archive.kind == 'f3z' and u.document_id not in docs:
                    docs[u.document_id] = archive.open_document(u.document_id)
                blobs[key] = Blob(docs.get(u.document_id, archive).read_member(b.blob_member))
            blob = blobs[key]
            w = Writer(st, blob, Move(list(inst.transform)))
            w.sheet = False
            st.lo, st.hi = [math.inf] * 3, [-math.inf] * 3
            solids = w.body(blob.pick(b.blob_key), 'B%d' % len(bodies))
            box = [st.lo, st.hi]
            st.lo, st.hi = [min(a, c) for a, c in zip(st.lo, mark[2])], [max(a, c) for a, c in zip(st.hi, mark[3])]
            if solids:
                bodies.append({'name': name, 'component': inst.component_name, 'material': material(b.material_name), 'solids': solids, 'min': box[0], 'max': box[1]})
            else:
                sheets.append(name)
                raise Unsupported('')
        except (Unsupported, buildf3d.FusionError, MemoryError, IndexError, StopIteration, struct.error, TypeError, ValueError) as e:
            del st.lines[mark[0]:], st.solids[mark[1]:]
            st.lo, st.hi = mark[2], mark[3]
            if isinstance(e, MemoryError):
                blobs.clear()
            if str(e) or not isinstance(e, Unsupported):
                problems.append(f'{name}: {e if isinstance(e, Unsupported) else "too large to read here" if isinstance(e, (buildf3d.ResourceLimitError, MemoryError)) else "its data could not be read"}')
    if sheets:
        notes.append(f'{len(sheets)} surface {"body" if len(sheets) == 1 else "bodies"} without volume left out: {", ".join(sheets[:5])}{" …" if len(sheets) > 5 else ""}.')
    return (st if bodies else None), bodies, problems, notes


# ---------------------------------------------------------------- parameters
_TAIL = re.compile(rb'\x00\x01.{8}\x00\x00\x03\x00\x00\x00\d\d\d', re.S)
_FACTOR = {'': 1.0, 'mm': 10.0, 'cm': 1.0, 'm': 0.01, 'in': 1 / 2.54, 'ft': 1 / 30.48, 'deg': 180 / math.pi, 'rad': 1.0}


def _wstr(b, p, end, longest=512):
    if p + 4 > end:
        return None
    n = struct.unpack_from('<I', b, p)[0]
    if n > longest or p + 4 + 2 * n > end:
        return None
    try:
        s = b[p + 4:p + 4 + 2 * n].decode('utf-16-le')
    except UnicodeDecodeError:
        return None
    return (s, p + 4 + 2 * n) if all(c >= ' ' or c in '\t\n\r' for c in s) else None


def _parameter(b, lo, hi):
    """expression, role, (comment,) unit, name, value: the layout moved between Fusion versions, the order did not."""
    for p in range(lo + 8, min(hi, lo + 1400) - 30):
        e = _wstr(b, p, hi)
        if not e or not e[0].strip():
            continue
        for pad in range(4, 18):
            role = _wstr(b, e[1] + pad, hi)
            if not role or len(role[0]) < 2:
                continue
            for extra in (1, 0):  # a comment stands between the role and the unit in newer files
                q, comment = role[1], ''
                if extra:
                    c = _wstr(b, q, hi)
                    if not c:
                        continue
                    comment, q = c
                unit = _wstr(b, q, hi, 24)
                name = unit and _wstr(b, unit[1], hi, 200)
                if not name or not re.fullmatch(r'[^\W\d]\w*', name[0]) or name[1] + 10 > hi or b[name[1] + 8:name[1] + 10] != b'\x00\x01':
                    continue
                value = struct.unpack_from('<d', b, name[1])[0]
                if math.isfinite(value) and abs(value) < 1e9:
                    before = [w for w in (_wstr(b, x, p) for x in range(lo + 8, p - 5)) if w and len(w[0]) > 1]
                    return e[0], role[0], comment or (before[0][0] if before else ''), unit[0], name[0], value
    return None


def parameters(segment):
    b, out, seen = segment.bulk.body, [], set()
    items = segment.objects()
    starts = [o.offset for o in items]
    from bisect import bisect_right
    for m in _TAIL.finditer(b):
        i = bisect_right(starts, m.start()) - 1
        if i < 0 or items[i].oid in seen or items[i].size > 6000:
            continue
        got = _parameter(b, items[i].offset, items[i].end)
        if got:
            seen.add(items[i].oid)
            expression, role, comment, unit, name, value = got
            out.append(Parameter(oid=items[i].oid, name=name, number=0, role=role, unit=unit, expression=expression, value=value, comment=comment, revision=''))
    return out


def shown(p):
    f = _FACTOR.get(p.unit)
    return f'{num(p.value * f)}{" " + p.unit if p.unit else ""}' if f else f'{num(p.value)} (internal units), unit {p.unit}'


def param_line(p):
    v = shown(p)
    plain = lambda s: s.replace(' ', '').replace(',', '.')
    return f'{p.name} = {v}' + ('' if plain(p.expression) == plain(v) else f'   (from {p.expression})') + (f'   — {p.comment}' if p.comment else '')


# ---------------------------------------------------------------- timeline and sketches
_KIND = {  # Fusion writes a feature under its label in the language it runs in
    'Skizze': 'Sketch', 'Esquisse': 'Sketch', 'Schizzo': 'Sketch', 'Boceto': 'Sketch', 'スケッチ': 'Sketch', '草图': 'Sketch', 'Szkic': 'Sketch', 'Esboço': 'Sketch', 'Эскиз': 'Sketch', 'Çizim': 'Sketch',
    'Extrusion': 'Extrude', 'Abrundung': 'Fillet', 'Fase': 'Chamfer', 'Bohrung': 'Hole', 'Arbeitsebene': 'WorkPlane', 'Rotation': 'Revolve', 'Wandstärke': 'Shell', 'Gewinde': 'Thread', 'Spiegeln': 'Mirror',
}


def sketch_text(sk):
    at = {p.oid: (p.x * 10, p.y * 10) for p in sk.points}
    pt = lambda i: f'({num(at[i][0], 3)}, {num(at[i][1], 3)})'
    rows, used, odd = [], set(), 0
    for c in sk.curves:
        used.update(c.points)
        if c.kind == 'Line':
            rows.append(f'line {pt(c.points[0])} → {pt(c.points[1])}')
        elif c.kind == 'Circle':
            rows.append(f'circle centre {pt(c.points[0])} Ø{num(c.radius * 20, 3)}')
        elif c.kind == 'Arc':
            rows.append(f'arc centre {pt(c.points[0])} R{num(c.radius * 10, 3)} {pt(c.points[1])} → {pt(c.points[2])}, {num(abs(math.degrees(c.span)), 2)}°')
        else:
            odd += 1
    if odd:
        rows.append(f'{odd} curve(s) of another kind (splines, ellipses, text): not read')
    free = [i for i in at if i not in used]
    if free:
        rows.append('points: ' + ', '.join(pt(i) for i in free[:60]) + (' …' if len(free) > 60 else ''))
    return rows


# ---------------------------------------------------------------- CAM
_CAM_KEYS = [  # what a machinist asks first; read_cad_file with item gives every parameter
    ('tool_spindleSpeed', 'S'), ('tool_surfaceSpeed', 'surface speed'), ('tool_feedCutting', 'feed'), ('tool_feedPerTooth', 'fz'), ('tool_feedEntry', 'lead-in feed'), ('tool_feedRamp', 'ramp feed'), ('tool_feedPlunge', 'plunge feed'), ('tool_feedPerRevolution', 'feed/rev'), ('tool_coolant', 'coolant'),
    ('tolerance', 'tolerance'), ('direction', 'direction'), ('compensation', 'compensation'), ('compensationType', 'compensation in'), ('doMultipleDepths', 'multiple depths'), ('maximumStepdown', 'stepdown'), ('fineStepdown', 'fine stepdown'), ('finishingStepdown', 'finishing stepdown'), ('numberOfStepdowns', 'finishing passes in depth'),
    ('stepover', 'stepover'), ('maximumStepover', 'max stepover'), ('optimalLoad', 'optimal load'), ('minimumCuttingRadius', 'min cutting radius'), ('useStockToLeave', 'leaves stock'), ('stockToLeave', 'radial stock to leave'), ('verticalStockToLeave', 'axial stock to leave'),
    ('cycleType', 'cycle'), ('peckingDepth', 'peck'), ('dwell', 'dwell'), ('rampType', 'ramp'), ('rampAngle', 'ramp angle'), ('helicalRampDiameter', 'helix Ø'),
    ('clearanceHeight_value', 'clearance Z'), ('retractHeight_value', 'retract Z'), ('feedHeight_value', 'feed Z'), ('topHeight_value', 'top Z'), ('bottomHeight_value', 'bottom Z'),
]
_HOLDERS = ('setups', 'nc_programs', 'ncPrograms', 'manufacturingModels', 'manufacturing_models')  # headings of the browser tree
_SETUP_KEYS = [('job_type', 'type'), ('wcs_orientation_mode', 'orientation'), ('wcs_origin_mode', 'zero point'), ('wcs_origin_boxPoint', 'zero at'), ('job_stockMode', 'stock'), ('job_stockFixedX', 'stock X'), ('job_stockFixedY', 'stock Y'), ('job_stockFixedZ', 'stock Z'), ('job_stockOffsetSides', 'stock sides +'), ('job_stockOffsetTop', 'stock top +'), ('job_stockOffsetBottom', 'stock bottom +'), ('job_stockDiameter', 'stock Ø'), ('job_stockLength', 'stock length'), ('job_programName', 'program'), ('job_programComment', 'comment'), ('job_workOffset', 'work offset')]


def _short(v):
    try:
        return num(float(v), 4)
    except ValueError:
        return v


def cam(archive):
    """The setups, tools and operations of the Manufacture workspace (Fusion keeps them as XML), lengths in mm."""
    doc = next((m.name for m in archive.members if m.name.endswith('.irondoc')), None)
    if not doc:
        return None
    root = ET.fromstring(archive.read_member(doc))
    tag = lambda e: e.tag.rsplit('}', 1)[-1]
    kids = lambda e, t: [x for x in e if tag(x) == t]
    params = lambda o: {p.get('name'): p for ps in kids(o, 'Parameters') for p in kids(ps, 'Parameter')}
    objs = [o for d in kids(root, 'docObjects') for o in kids(d, 'object')]
    tools = {t.get('id'): t for tt in kids(root, 'tool-table') for t in kids(tt, 'tool')}
    items = []

    def full(o):
        rows = []
        for name, p in params(o).items():
            v, e = p.get('value'), p.get('expression')
            if v in (None, '') and e in (None, '', "''"):
                continue
            rows.append(f'{name} = {_short(v or "")}' + (f'   (from {e})' if e and e.strip("'") != v else ''))
        return rows

    def tool_name(o, p):
        get = lambda k: p[k].get('value') if k in p else None
        t = tools.get(o.get('toolId'))
        number = get('tool_number') or (kids(t, 'nc')[0].get('number') if t is not None and kids(t, 'nc') else None)
        if number is None:
            return ''
        d, kind, text = get('tool_diameter'), get('tool_type'), get('tool_description')
        return f'T{number}' + (f' Ø{num(float(d), 3)}' if d else '') + (f' {kind}' if kind else '') + (f' “{text}”' if text else '')

    setups = {o.get('id'): o for o in objs if o.get('strategy') == 'setup'}
    folders = {o.get('id'): o for o in objs}
    used = {}
    for o in objs:
        kind = o.get('strategy') or ''
        if kind in _HOLDERS or tag(o) != 'object':
            continue
        p, name = params(o), o.get('displayName') or kind
        keys = _SETUP_KEYS if kind == 'setup' else _CAM_KEYS
        facts = [f'{label} {_short(p[k].get("value"))}' for k, label in keys if k in p and p[k].get('value') not in (None, '', 'false', 'disabled') and not (k == 'tool_feedPerRevolution' and 'tool_feedPerTooth' in p)]
        if 'tool_surfaceSpeed' in p and any(f.startswith('surface speed') for f in facts):  # kept in mm/min
            facts = [f'surface speed {num(float(p["tool_surfaceSpeed"].get("value")) / 1000, 1)} m/min' if f.startswith('surface speed') else f for f in facts]
        up, where = o.get('parent'), ''
        while up in folders:
            if up in setups:
                where = setups[up].get('displayName')
                break
            up = folders[up].get('parent')
        if kind == 'setup':
            line = f'Setup “{name}”: ' + ', '.join(facts)
        else:
            tool = tool_name(o, p)
            if tool:
                used[tool] = used.get(tool, 0) + 1
            flags = [w for k, w in (('optional', 'optional'), ('suppressed', 'suppressed')) if o.get(k) == 'true'] + (['not generated'] if o.get('valid') == 'false' else [])
            line = f'“{name}” ({kind}{", in " + where if where else ""}{", " + ", ".join(flags) if flags else ""}){": " + tool if tool else ""}' + (' — ' + ', '.join(facts) if facts else '')
        if o.get('notes'):
            line += f' — note: {o.get("notes")}'
        items.append({'name': name, 'line': line, 'text': '\n'.join([line, 'All parameters (lengths in mm, speeds in rpm, feeds in mm/min):'] + full(o))})
    if not items:
        return None
    for t in tools.values():
        body, motion = (kids(t, 'body') or [{}])[0], (kids(t, 'motion') or [{}])[0]
        attrs = lambda e: ', '.join(f'{k} {_short(v)}' for k, v in e.attrib.items() if v not in ('', '0')) if e is not None and len(getattr(e, 'attrib', {})) else ''
        desc = ' '.join(x.text or '' for x in kids(t, 'description')).strip()
        nr = kids(t, 'nc')[0].get('number') if kids(t, 'nc') else '?'
        line = f'Tool table T{nr}: {t.get("type")}{" “" + desc + "”" if desc else ""}, sizes in {t.get("unit")}: {attrs(body)}'
        items.append({'name': f'T{nr}', 'line': line, 'text': '\n'.join([line, 'Cutting data in the table: ' + attrs(motion)] + ['Preset “%s”: %s' % (q.get('name'), ', '.join(f'{x.get("key", "").removeprefix("tool_")} {_short(x.get("value", ""))}' for x in q)) for ps in kids(t, 'presets') for q in kids(ps, 'preset')])})
    n_ops = sum(1 for o in objs if o.get('strategy') not in (*_HOLDERS, 'setup', 'nc_program', 'folder', 'pattern'))
    return {'items': items, 'setups': len(setups), 'operations': n_ops, 'tools': list(used)}


# ---------------------------------------------------------------- the whole file
def design_segment(archive):
    info = archive.read_document()
    for a in info.assets or []:
        if a.id != info.design_asset_id:
            continue
        for s in a.segments or []:
            if (s.role == 'design' or 'Design' in s.prefix) and s.instances and s.instances[0].meta_member and s.instances[0].bulk_member:
                i = s.instances[0]
                return read_segment(i.folder, archive.read_member(i.meta_member), archive.read_member(i.bulk_member), segment_type=s.segment_type)
    return None


def history(archive, label=''):
    """Parameters, timeline and sketches of one document. A part that does not read is said, not guessed."""
    out, lost = {}, []
    seg = design_segment(archive)
    if seg is None:
        return {'parameters': [], 'user': [], 'timeline': [], 'sketches': []}, ['the design history']
    try:
        ps = parameters(seg)
    except Exception:
        ps = []; lost.append('the parameters')
    user = [p for p in ps if p.role == 'User Parameter' or (p.role and not re.match(r'd\d+(_\d+)?$', p.name) and 'User' in p.role)]
    out['user'] = [{'name': p.name, 'line': param_line(p)} for p in user]
    try:
        tl = read_timeline(seg, ps)
        count, feats, owned = Counter(), [], set()
        for f in tl:
            if not f.name:
                continue
            kind = _KIND.get(f.name, f.name)
            count[f.name] += 1
            dims = [p for p in f.parameters if p not in user]
            owned.update(p.oid for p in dims)
            what = f' ({", ".join(x for x in (f.extrude.operation, f.extrude.direction) if x)})' if f.extrude and f.extrude.operation else ''
            name = f'{f.name} {count[f.name]}'
            feats.append({'name': name, 'line': f'{f.index + 1}. {name}{" = " + kind if kind != f.name else ""}{what}' + (': ' + '; '.join(f'{p.role} {param_line(p)}' for p in dims) if dims else '')})
        out['timeline'] = feats
        out['parameters'] = out['user'] + [{'name': p.name, 'line': f'{param_line(p)}   [{p.role}]'} for p in ps if p not in user]
    except Exception:
        out['timeline'] = []; lost.append('the timeline')
        out['parameters'] = out['user'] + [{'name': p.name, 'line': f'{param_line(p)}   [{p.role}]'} for p in ps if p not in user]
        tl = None
    out['sketches'] = []
    if tl is not None:
        try:
            tl.named = {oid: 'Sketch' if _KIND.get(n, n) == 'Sketch' else n for oid, n in tl.named.items()}
            order = {f.oid: i for i, f in enumerate([f for f in tl if _KIND.get(f.name, f.name) == 'Sketch'], 1)}
            for sk in read_sketches(seg, tl, ps).sketches:
                rows = sketch_text(sk)
                if not rows:
                    continue
                name = f'Sketch {order[sk.oid]}' if sk.oid in order else f'Sketch (outside the timeline) {sk.oid}'
                kinds = Counter(c.kind or 'other' for c in sk.curves)
                xs, ys = [p.x * 10 for p in sk.points], [p.y * 10 for p in sk.points]
                line = f'{name}: ' + ', '.join(f'{v} {k.lower()}{"s" if v > 1 else ""}' for k, v in kinds.items()) + (f'; X{num(min(xs), 2)}..{num(max(xs), 2)} Y{num(min(ys), 2)}..{num(max(ys), 2)}' if xs else '')
                out['sketches'].append({'name': name, 'line': line, 'text': '\n'.join([line] + rows)})
        except Exception:
            lost.append('the sketches')
    if label:
        for k in ('parameters', 'timeline', 'sketches', 'user'):
            for it in out[k]:
                it['line'] = f'[{label}] {it["line"]}'
                it['doc'] = label
                if 'text' in it:
                    it['text'] = f'[{label}] {it["text"]}'
    return out, lost


def tree(assembly, bodies):
    """The components as they hang together, each with its visible bodies."""
    by = {}
    for b in bodies:
        by.setdefault(b['component'], []).append(b)
    seen, rows = Counter(i.component_name for i in assembly.instances), []
    for i, name in enumerate(dict.fromkeys(i.component_name for i in assembly.instances)):
        bs = by.get(name, [])
        if not bs and seen[name] == 1 and i:
            line = f'{name or "(unnamed)"}: no visible body'
        else:
            line = f'{name or "(unnamed)"}{f" ×{seen[name]}" if seen[name] > 1 else ""}: ' + ('; '.join(
                f'{b["name"]} {" × ".join(num(h - l, 2) for l, h in zip(b["min"], b["max"]))} mm at X{num(b["min"][0], 2)} Y{num(b["min"][1], 2)} Z{num(b["min"][2], 2)}' + (f', {b["material"]}' if b['material'] else '') for b in bs) or 'no visible body')
        rows.append({'name': name or '(unnamed)', 'line': line})
    return rows


def read(path, name):
    archive = buildf3d.readfile(path, limits=LIMITS, strict=False)
    assembly = archive.read_assembly(strict=False)
    st, bodies, problems, notes = shape(archive, assembly)
    docs = [(archive, '')] if archive.kind == 'f3d' else []
    if archive.kind == 'f3z':
        used = {u.document_id for u in assembly.body_uses if u.visible} | {archive.root_document_id}
        for d in archive.read_package().documents:
            if d.id in used:
                m = d.metadata.manifest if d.metadata else None
                docs.append((archive.open_document(d.id), (m.name if m and m.name else d.id)[:40]))
    parts, lost, cams = {k: [] for k in ('user', 'parameters', 'timeline', 'sketches')}, [], None
    for doc, label in docs:
        got, bad = history(doc, label if len(docs) > 1 else '')
        for k in parts:
            parts[k] += got[k]
        lost += [f'{x}{" of " + label if label else ""}' for x in bad]
        try:
            cams = cams or cam(doc)
        except Exception:
            lost.append('the CAM side')
    if any(m.name.endswith('.irondoc') for d, _ in docs for m in d.members) and not cams and 'the CAM side' not in lost:
        notes.append('The Manufacture workspace is empty.')
    sections = [
        {'id': 'components', 'title': 'Components and bodies (sizes along the design\'s own axes)', 'items': tree(assembly, bodies)},
        {'id': 'parameters', 'title': 'Parameters: user parameters first, then the dimensions Fusion numbered itself', 'items': parts['parameters']},
        {'id': 'timeline', 'title': 'Timeline: the features in the order Fusion runs them, with their dimensions', 'items': parts['timeline']},
        {'id': 'sketches', 'title': 'Sketches (mm, in each sketch\'s own plane; where the plane sits is not in this list)', 'items': parts['sketches']},
        {'id': 'cam', 'title': 'Manufacture: setups, operations and tools from Fusion', 'items': cams['items'] if cams else []},
    ]
    facts = [f'{len(bodies)} visible {"body" if len(bodies) == 1 else "bodies"} in {len({b["component"] for b in bodies}) or 1} component(s)',
             f'{len(parts["parameters"])} parameters ({len(parts["user"])} named by the designer)', f'{len(parts["timeline"])} features', f'{len(parts["sketches"])} sketches']
    if cams:
        facts.append(f'CAM: {cams["setups"]} setup(s), {cams["operations"]} operation(s)' + (f', tools {"; ".join(cams["tools"][:12])}' if cams['tools'] else ''))
    materials = sorted({b['material'] for b in bodies if b['material']})
    if materials:
        facts.append(f'material in Fusion: {", ".join(materials[:6])}')
    if lost:
        notes.append(f'Could not be read: {", ".join(lost)}.')
    summary = '. '.join(facts) + '.' + (' ' + ' '.join(notes) if notes else '')
    if parts['user']:
        summary += '\nParameters the designer named:\n' + '\n'.join('  ' + p['line'] for p in parts['user'][:40]) + ('\n  …' if len(parts['user']) > 40 else '')
    return {
        'step': st.text(name) if st and not problems else None,
        'bodies': [{k: b[k] for k in ('name', 'component', 'solids', 'min', 'max')} for b in bodies],
        'problems': problems, 'notes': notes,
        'design': {'kind': 'fusion', 'name': name, 'summary': summary, 'sections': [s for s in sections if s['items']]},
    }
