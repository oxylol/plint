#!/usr/bin/env python3
# Checks for travmodellen-notify.py: one round's whole life, against a copy of real site data, never sending.
#   python3 -I scripts/travmodellen-notify.test.py [site_data dir]      (default: data/travmodellen/site_data)
# Each step rewrites the copy, runs the notifier dry and compares what it would have pushed.
import json, os, shutil, subprocess, sys, tempfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SRC = sys.argv[1] if len(sys.argv) > 1 else "/opt/plint/data/travmodellen/site_data"
HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp(prefix="tm-notify-")
site, state = os.path.join(tmp, "site"), os.path.join(tmp, "state.json")
shutil.copytree(SRC, site)
now = datetime.now(ZoneInfo("Europe/Stockholm")).replace(tzinfo=None, second=0, microsecond=0)
fails = 0


def rw(name, fn):
    p = os.path.join(site, name + ".json")
    j = json.load(open(p))
    fn(j["rows"])
    json.dump(j, open(p, "w"), ensure_ascii=False)


def run():
    env = dict(os.environ, TM_SITE_DATA=site, TM_STATE=state, TM_DRY="1", TM_WAIT="0", TM_DOMAIN="example.net", TM_NOW=now.isoformat())
    out = subprocess.run([sys.executable, "-I", os.path.join(HERE, "travmodellen-notify.py")], env=env, capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def check(what, got, want_titles):
    global fails
    titles = [m["title"].split(":")[0] for m in got]
    ok = titles == want_titles
    fails += not ok
    print(("ok  " if ok else "FAIL") + f" {what}: {titles or 'nothing'}" + ("" if ok else f" (wanted {want_titles or 'nothing'})"))
    return got


# pick one round to follow, start it in two hours, and make every other round a skip
game = json.load(open(os.path.join(site, "rounds.json")))["rows"][0]["game"]
start = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:00")
rw("rounds", lambda rs: [r.update(verdict="Skip", start=start if r["game"] == game else r["start"]) for r in rs])
setv = lambda v: rw("rounds", lambda rs: [r.update(verdict=v) for r in rs if r["game"] == game])

check("first run, nothing is a bet", run(), [])
setv("Too early"); check("too early: still quiet", run(), [])
setv("Play"); m = check("becomes a bet", run(), ["Bet"])
if m:
    body = m[0]["message"]
    picked = sorted({(int(h["leg"]), int(h["number"])) for h in json.load(open(os.path.join(site, "horses.json")))["rows"] if h["game"] == game and h.get("picked") == "Yes"})
    legs = sorted({l for l, _ in picked})
    want = [f"Avd {l}: " + " ".join(str(n) for x, n in picked if x == l) for l in legs]
    ok = all(w in body for w in want) and m[0]["click"] == f"https://travmodellen.example.net/#r/{game}" and m[0]["priority"] == 4
    fails += not ok
    print(("ok  " if ok else "FAIL") + " the push carries every avd's numbers and a link to the round")
check("published again, unchanged", run(), [])


def flip(rows):
    h = next(h for h in rows if h["game"] == game and h.get("picked") != "Yes")
    h["picked"] = "Yes"


rw("horses", flip); check("coupon changed", run(), ["New coupon"])
check("published again, unchanged", run(), [])
setv("Skip"); check("no longer a bet", run(), ["No longer a bet"])
check("published again, unchanged", run(), [])
# rounds the model could not score (a monte leg): no verdict, no coupon, cost 0 or empty; never pushed, never a crash
def unscored(cost):
    def add(rs):
        rs[:] = [r for r in rs if not r["game"].startswith("NS_")]
        for i, c in enumerate(cost):
            rs.append(dict(game=f"NS_{i}", type="V65", track="Jarlsberg", start=start, verdict="Not scored", reason="a monté leg (avd 1); the model only rates trotting",
                           not_scored="Yes", exp_return_pct=None, cost_kr=c, rows=0 if c is not None else None, row_price_kr=1.0, pool_pct_of_normal=None))
    rw("rounds", add)
setv("Play"); unscored([0, None])
check("a bet with not-scored rounds beside it (cost 0 and empty)", run(), ["Bet"])
check("published again, unchanged", run(), [])
setv("Not scored"); rw("rounds", lambda rs: [r.update(cost_kr=None, exp_return_pct=None) for r in rs if r["game"] == game])
check("the bet cannot be scored at a re-score: quiet, the last push stands", run(), [])
st = json.load(open(state))["rounds"]
ok = st.get(game, {}).get("verdict") == "Play" and not any(g.startswith("NS_") for g in st)
fails += not ok
print(("ok  " if ok else "FAIL") + " not-scored rounds leave the notifier's memory as it was")
rw("rounds", lambda rs: [r.update(verdict="Play", cost_kr=480.0, exp_return_pct=130) for r in rs if r["game"] == game])
check("scored again with the same coupon: still quiet", run(), [])
setv("Play"); rw("rounds", lambda rs: [r.update(start=(now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:00")) for r in rs if r["game"] == game])
check("a bet that has already started", run(), [])
shutil.rmtree(tmp)
print("all ok" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
