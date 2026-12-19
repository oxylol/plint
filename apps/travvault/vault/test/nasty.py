"""Write awkward documents for the round-trip check, in both layouts the vault reads.

  python3 -I nasty.py <out> <real spool day folder> <real horses folder>

<out>/import/{cal,games,races,horses}/...   an import folder (PC layout), mtimes with odd nanoseconds
<out>/spool/2026-12-17/...                  a spool day with snapshots, same_as and error lines,
                                            a file the index does not name, a .tmp left over

Every case is something ATG or a broken download could hand over: empty {}, truncated JSON, bytes that
are not JSON, an empty file, odd whitespace, unicode escapes and raw UTF-8, long floats, integers past
64 bits, -0, exponents, duplicate keys, deep nesting, a document identical to its predecessor, one whose
shape changed between snapshots, and real documents copied as they are.
"""
import hashlib
import json
import os
import shutil
import sys

out, real_spool, real_horses = sys.argv[1], sys.argv[2], sys.argv[3]
imp = os.path.join(out, "import")

CASES = {
    "empty_obj": b"{}",
    "empty_arr": b"[]",
    "truncated": b'{"id":"2026-12-19_18_3","starts":[{"number":1,"horse":{"name":"Kal',
    "not_json": b"\x00\xff\xfe<html>502 Bad Gateway</html>",
    "empty_file": b"",
    "spaces": b'{ "id" : 1 , "a" :[ 1,2 ] }',
    "python_style": b'{"id": 1, "a": [1, 2], "b": {"c": null}}',
    "crlf": b'{"id":1}\r\n',
    "lead_ws": b'  \n{"id":1}',
    "unicode": '{"name":"Örebro \\u00e5\\u00e4\\u00f6 \\ud83d\\udc0e","raw":"Åby — Solvalla ✓ 🐎","esc":"a\\"b\\\\c\\/d\\n"}'.encode("utf-8"),
    "floats": b'{"trend":-0.014827655825026292,"t2":0.03497345023439376,"z":-0.0,"e":1e-05,"E":1.5E+10,"m0":-0,"d":12.50,"tiny":5e-324}',
    "bigint": b'{"a":123456789012345678901234567890,"b":-9223372036854775808,"c":9223372036854775807,"d":9223372036854775808}',
    "dupkeys": b'{"id":7,"a":1,"a":2,"id":8,"a":{"a":3}}',
    "deep": b'{"a":' * 150 + b"1" + b"}" * 150,
    "too_deep": b"[" * 300 + b"]" * 300,
    "invalid_utf8_in_string": b'{"name":"\xc3\x28 broken"}',
    "control_in_string": b'{"name":"tab\there"}',
    "numbers_as_text": b'{"place":"0","mediaId":"2744265285291","id":"0007"}',
    "nul_key": b'{"":1,"\\u0000":2}',
    "trailing_garbage": b'{"id":1} x',
}

NS = [0, 1, 999_999_999, 123_456_789, 500_000_000]


def write(path, body, i):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(body)
    ns = 1_700_000_000_000_000_000 + i * 86_400_000_000_123 + NS[i % len(NS)]
    os.utime(path, ns=(ns, ns))


i = 0
for name, body in CASES.items():
    i += 1
    write(os.path.join(imp, "races", "2026-12-1%d_%s.json" % (i % 10, name)), body, i)
    write(os.path.join(imp, "games", "V4_2026-12-1%d_5_%d.json" % (i % 10, i)), body, i + 100)
    write(os.path.join(imp, "horses", "%d.json" % (800000 + i)), body, i + 200)
write(os.path.join(imp, "cal", "2026-12-10.json"), CASES["unicode"], 300)
write(os.path.join(imp, "cal", "no-date-here.json"), b'{"x":1}', 301)
write(os.path.join(imp, "horses", "not_a_number.json"), b'{"x":2}', 302)
# real documents as they are
reals = sorted(os.listdir(real_horses))[:40]
for j, n in enumerate(reals):
    with open(os.path.join(real_horses, n), "rb") as f:
        write(os.path.join(imp, "horses", n), f.read(), 400 + j)

# a spool day
day = "2026-12-17"
sp = os.path.join(out, "spool")
lines = []
BASE = "https://www.atg.se/services/racinginfo/v1/api/"


def line(t, kind, id_, body=None, file=None, same_as=None, status=200, extra=None):
    d = {"t": "%sT%s" % (day, t), "kind": kind, "id": id_, "url": BASE + ("games/" if kind == "game" else "races/") + id_, "status": status, "bytes": len(body or b"")}
    if status == 200:
        d["sha256"] = hashlib.sha256(body).hexdigest()
    if file:
        d["file"] = file
    if same_as:
        d["same_as"] = same_as
    if extra:
        d.update(extra)
    lines.append(json.dumps(d, separators=(",", ":"), ensure_ascii=False))


def put(t, kind, id_, body):
    rel = "%s/%s/%s/%s%s.json" % (day, kind, id_, day.replace("-", ""), "T" + t.replace(":", "").rstrip("Z") + "Z")
    write(os.path.join(sp, rel), body, len(lines) + 500)
    line(t, kind, id_, body, file=rel)
    return rel


# real snapshots of one game, then the same body again, then a shape change
g = "komb_2026-12-19_18_3"
gdir = os.path.join(real_spool, "game", g)
snaps = sorted(os.listdir(gdir))[:6] if os.path.isdir(gdir) else []
last = None
for k, s in enumerate(snaps):
    with open(os.path.join(gdir, s), "rb") as f:
        body = f.read()
    last = put("12:%02d:00Z" % k, "game", g, body)
if last:
    line("12:10:00Z", "game", g, body, same_as=last, extra={"age": 12})
    o = json.loads(body)
    o["newField"] = {"id": "x", "v": [1, 2.5, None, True]}
    o.pop("races", None)
    put("12:11:00Z", "game", g, json.dumps(o, separators=(",", ":"), ensure_ascii=False).encode())
    put("12:12:00Z", "game", g, body)
    put("12:13:00Z", "game", g, body)  # identical to its predecessor, stored as a file anyway
for k, (name, body) in enumerate(list(CASES.items())[:10]):
    put("13:%02d:00Z" % k, "race", "2026-12-17_5_%d" % (k + 1), body)
line("14:00:00Z", "race", "2026-12-17_5_99", None, status=0, extra={"err": "timed out after 20 s"})
line("14:00:01Z", "race", "2026-12-17_5_98", b"", status=403)
lines.append('{"t":"broken line')
lines.append("")
lines.append('{"t":"2026-12-17T14:00:02Z","kind":"race","id":"x","url":"u","status":200,"bytes":1,"sha256":"00","file":"2026-12-17/race/x/missing.json"}')
write(os.path.join(sp, day, "race", "stray", "20261217T150000Z.json"), b'{"stray":true}', 900)
write(os.path.join(sp, day, "race", "stray", "20261217T150001Z.json.tmp"), b'{"half', 901)
with open(os.path.join(sp, day, "index.jsonl"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))  # no newline after the last line on purpose
print("nasty cases written:", len(CASES), "kinds x 3 folders, spool lines", len(lines))
