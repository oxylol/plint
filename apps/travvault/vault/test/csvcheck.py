"""Check `travvault csv` output against the spool documents, with a reader of its own.

  python3 -I csvcheck.py <csv> <spool root> <race id>
Every row: the index line for (doc, t) names a body (file or same_as); in it, the race's start must have
the row's win odds, place odds, streck and pools (ATG's integers / 100). Also: every fetch of a game that
holds the race appears, once per start.
"""
import csv
import json
import os
import sys

path, spool, race = sys.argv[1], sys.argv[2], sys.argv[3]
day = os.listdir(spool)
lines = {}
want = 0
for d in sorted(os.listdir(spool)):
    idx = os.path.join(spool, d, "index.jsonl")
    if not os.path.exists(idx):
        continue
    for l in open(idx, encoding="utf-8"):
        o = json.loads(l)
        if o.get("kind") == "game" and (o.get("file") or o.get("same_as")):
            lines[(o["id"], o["t"])] = o.get("file") or o["same_as"]


def c(v):
    return "" if v is None else "%d.%02d" % (v // 100, v % 100)


cache = {}
rows = list(csv.DictReader(open(path, encoding="utf-8")))
seen = set()
for r in rows:
    f = lines[(r["doc"], r["t_utc"])]
    if f not in cache:
        cache[f] = json.load(open(os.path.join(spool, f), encoding="utf-8"))
    g = cache[f]
    rc = [x for x in g["races"] if x["id"] == race][0]
    st = [x for x in rc["starts"] if x["number"] == int(r["start"])][0]
    sp = st.get("pools", {})
    exp = {
        "win_odds": c(sp.get("vinnare", {}).get("odds")),
        "place_min_odds": c(sp.get("plats", {}).get("minOdds")),
        "place_max_odds": c(sp.get("plats", {}).get("maxOdds")),
        "streck_pct": c(sp.get(g.get("type"), {}).get("betDistribution")),
        "win_pool_kr": c(rc.get("pools", {}).get("vinnare", {}).get("turnover")),
        "place_pool_kr": c(rc.get("pools", {}).get("plats", {}).get("turnover")),
        "round_pool_kr": c(g.get("pools", {}).get(g.get("type"), {}).get("turnover")),
    }
    for k, v in exp.items():
        if r[k] != v:
            print("row", r["t_utc"], r["doc"], r["start"], k, "csv", r[k], "document", v)
            sys.exit(1)
    seen.add((r["doc"], r["t_utc"], r["start"]))
# every fetch of a game holding the race is there
for (doc, t), f in lines.items():
    if f not in cache:
        cache[f] = json.load(open(os.path.join(spool, f), encoding="utf-8"))
    g = cache[f]
    for rc in g.get("races", []):
        if rc["id"] == race:
            for st in rc["starts"]:
                if (doc, t, str(st["number"])) not in seen:
                    print("missing row", doc, t, st["number"])
                    sys.exit(1)
print("csv rows checked:", len(rows))
