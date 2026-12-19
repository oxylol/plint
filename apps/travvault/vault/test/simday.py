"""Build a simulated spool day from real documents, for measuring the vault on minute snapshots.

  python3 -I simday.py <real spool day folder> <out spool root> [snapshots per game]

Takes the first snapshot of every game in a real spool day and makes N more a minute apart with the
numbers nudged the way ATG's change between minutes (measured 2026-12-19 on komb/V4 series: about 5% of
leaves change a minute: win and place odds of a third of the starts, most combination odds, streck,
turnovers and their timestamps, the trend floats). About one fetch in five returns the same body again
(a same_as line, no file), as in the real spool. Careers, comments and calendars are copied as they are.
Writes <out>/2026-12-18/... with an index.jsonl in the collector's format. Deterministic (fixed seed).
"""
import hashlib
import json
import os
import random
import sys

src, out = sys.argv[1], sys.argv[2]
n_snap = int(sys.argv[3]) if len(sys.argv) > 3 else 30
day = "2026-12-18"
rng = random.Random(20261219)
BASE = "https://www.atg.se/services/racinginfo/v1/api/"


def url(kind, id_):
    if kind == "cal":
        return BASE + "calendar/day/" + id_
    if kind == "game":
        return BASE + "games/" + id_
    if kind == "comments":
        return BASE + "races/" + id_ + "/comments"
    if kind == "start":
        r, n = id_.rsplit("_", 1)
        return BASE + "races/%s/start/%s" % (r, n)
    return BASE + "races/" + id_


def dump(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def bump_ts(s, secs):
    # "2026-12-19 13:40:30" -> plus secs (same day is enough here)
    try:
        d, t = s.split(" ")
        h, m, x = (int(v) for v in t.split(":"))
        tot = min(h * 3600 + m * 60 + x + secs, 86399)
        return "%s %02d:%02d:%02d" % (d, tot // 3600, tot // 60 % 60, tot % 60)
    except Exception:
        return s


def nudge_int(v, frac, p):
    if isinstance(v, int) and not isinstance(v, bool) and rng.random() < p:
        return max(100, v + int(v * rng.uniform(-frac, frac)))
    return v


def nudge(o):
    """one minute of change, in place"""
    gt = o.get("type")
    for k, pool in (o.get("pools") or {}).items():
        if isinstance(pool, dict):
            if "turnover" in pool:
                pool["turnover"] += rng.randint(0, max(1, pool["turnover"] // 200))
            if "timestamp" in pool:
                pool["timestamp"] = bump_ts(pool["timestamp"], 60)
            if "systemCount" in pool:
                pool["systemCount"] += rng.randint(0, 50)
            if isinstance(pool.get("comboOdds"), list):
                pool["comboOdds"] = [[nudge_int(x, 0.04, 0.6) for x in row] if isinstance(row, list) else row for row in pool["comboOdds"]]
    if isinstance(o.get("version"), int):
        o["version"] += rng.randint(1, 5000)
    for r in o.get("races") or []:
        for k in ("vinnare", "plats"):
            p = (r.get("pools") or {}).get(k)
            if isinstance(p, dict):
                if "turnover" in p:
                    p["turnover"] += rng.randint(0, max(1, p["turnover"] // 100))
                if "timestamp" in p:
                    p["timestamp"] = bump_ts(p["timestamp"], 60)
        for s in r.get("starts") or []:
            sp = s.get("pools") or {}
            v = sp.get("vinnare")
            if isinstance(v, dict) and "odds" in v:
                v["odds"] = nudge_int(v["odds"], 0.05, 0.35)
            pl = sp.get("plats")
            if isinstance(pl, dict) and rng.random() < 0.3:
                for kk in ("minOdds", "maxOdds"):
                    if kk in pl:
                        pl[kk] = nudge_int(pl[kk], 0.03, 1.0)
            g = sp.get(gt) if gt else None
            if isinstance(g, dict):
                if isinstance(g.get("betDistribution"), int) and rng.random() < 0.5:
                    g["betDistribution"] = max(0, g["betDistribution"] + rng.randint(-15, 15))
                if isinstance(g.get("trend"), float) and rng.random() < 0.5:
                    g["trend"] = rng.uniform(-0.2, 0.2)


lines = []
files = 0


def put(kind, id_, t, body, same_as=None):
    global files
    sha = hashlib.sha256(body).hexdigest()
    stamp = "%sT%02d%02d%02dZ" % (day.replace("-", ""), t // 3600, t // 60 % 60, t % 60)
    line = {"t": "%sT%02d:%02d:%02dZ" % (day, t // 3600, t // 60 % 60, t % 60), "kind": kind, "id": id_, "url": url(kind, id_), "status": 200, "bytes": len(body), "sha256": sha}
    if same_as:
        line["same_as"] = same_as
    else:
        rel = "%s/%s/%s/%s.json" % (day, kind, id_, stamp)
        os.makedirs(os.path.join(out, os.path.dirname(rel)), exist_ok=True)
        with open(os.path.join(out, rel), "wb") as f:
            f.write(body)
        line["file"] = rel
        files += 1
    lines.append((t, json.dumps(line, separators=(",", ":"), ensure_ascii=False)))
    return line.get("file")


t0 = 10 * 3600
for kind in sorted(os.listdir(src)):
    kdir = os.path.join(src, kind)
    if not os.path.isdir(kdir):
        continue
    for id_ in sorted(os.listdir(kdir)):
        snaps = sorted(os.listdir(os.path.join(kdir, id_)))
        with open(os.path.join(kdir, id_, snaps[0]), "rb") as f:
            body = f.read()
        t = t0 + rng.randint(0, 6 * 3600)
        if kind != "game":
            put(kind, id_, t, body)
            continue
        o = json.loads(body)
        last = put(kind, id_, t, body)
        for i in range(n_snap):
            t += 60
            if rng.random() < 0.2:
                put(kind, id_, t, body, same_as=last)
                continue
            nudge(o)
            body = dump(o)
            last = put(kind, id_, t, body)

lines.sort(key=lambda x: x[0])
os.makedirs(os.path.join(out, day), exist_ok=True)
with open(os.path.join(out, day, "index.jsonl"), "w", encoding="utf-8") as f:
    for _, l in lines:
        f.write(l + "\n")
print("simulated %s: %d requests, %d files" % (day, len(lines), files))
