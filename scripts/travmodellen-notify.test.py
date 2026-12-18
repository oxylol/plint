#!/usr/bin/env python3
# Checks for travmodellen-notify.py: one round's whole life, against a copy of real site data, never sending.
#   python3 -I scripts/travmodellen-notify.test.py [site_data dir]      (default: data/travmodellen/site_data)
# Each step rewrites the copy, runs the notifier dry at a set clock and compares what it would have pushed.
import json, os, shutil, subprocess, sys, tempfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SRC = sys.argv[1] if len(sys.argv) > 1 else "/opt/plint/data/travmodellen/site_data"
HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp(prefix="tm-notify-")
site, state = os.path.join(tmp, "site"), os.path.join(tmp, "state.json")
shutil.copytree(SRC, site)
now = datetime.now(ZoneInfo("Europe/Stockholm")).replace(tzinfo=None, second=0, microsecond=0)
clock = now                                    # the notifier's clock; later() moves it on
fails = 0


def rw(name, fn):
    p = os.path.join(site, name + ".json")
    j = json.load(open(p))
    fn(j["rows"])
    json.dump(j, open(p, "w"), ensure_ascii=False)


def later(minutes):
    global clock
    clock += timedelta(minutes=minutes)


def run(**more):
    env = dict(os.environ, TM_SITE_DATA=site, TM_STATE=state, TM_DRY="1", TM_WAIT="0", TM_DOMAIN="example.net", TM_NOW=clock.isoformat(),
               TM_PUSH_TOPIC="a-topic-nobody-may-see", TM_PUSH_HOME="")
    env.update(more)
    out = subprocess.run([sys.executable, "-I", os.path.join(HERE, "travmodellen-notify.py")], env=env, capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def check(what, got, want_titles):
    global fails
    titles = [m["title"].split(":")[0] for m in got]
    ok = titles == want_titles
    fails += not ok
    print(("ok  " if ok else "FAIL") + f" {what}: {titles or 'nothing'}" + ("" if ok else f" (wanted {want_titles or 'nothing'})"))
    return got


def also(what, ok):
    global fails
    fails += not ok
    print(("ok  " if ok else "FAIL") + " " + what)


def numbers():
    picked = sorted({(int(h["leg"]), int(h["number"])) for h in json.load(open(os.path.join(site, "horses.json")))["rows"] if h["game"] == game and h.get("picked") == "Yes"})
    return [f"Avd {l}: " + " ".join(str(n) for x, n in picked if x == l) for l in sorted({l for l, _ in picked})]


# pick one round to follow, start it in two hours, and make every other round a skip
game = json.load(open(os.path.join(site, "rounds.json")))["rows"][0]["game"]
start = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:00")
rw("rounds", lambda rs: [r.update(verdict="Skip", start=start if r["game"] == game else r["start"]) for r in rs])
setv = lambda v: rw("rounds", lambda rs: [r.update(verdict=v) for r in rs if r["game"] == game])

check("first run, nothing is a bet", run(), [])
setv("Too early"); check("too early: still quiet", run(), [])
later(30); check("too early, half an hour on: still quiet", run(), [])
setv("Play"); m = check("becomes a bet", run(), ["Bet"])
if m:
    also("the push carries every avd's numbers and a link to the round",
         all(w in m[0]["message"] for w in numbers()) and m[0]["click"] == f"https://travmodellen.example.net/#r/{game}" and m[0]["priority"] == 4)
    also("it goes through ntfy.sh, and the topic stays out of what is printed", m[0]["via"] == "ntfy.sh" and "nobody" not in json.dumps(m[0]))
check("published again, unchanged", run(), [])

# said again every ten minutes until the start, whole each time
later(9); check("nine minutes on", run(), [])
later(1); m = check("ten minutes on: said again", run(), ["Bet"])
if m:
    also("the repeat says how long is left and carries the whole coupon", "Still a bet, 80 min to the start" in m[0]["message"] and all(w in m[0]["message"] for w in numbers()))
later(1); check("a minute after the repeat", run(), [])
later(9); check("ten minutes after the repeat: said again", run(), ["Bet"])


def flip(rows):
    h = next(h for h in rows if h["game"] == game and h.get("picked") != "Yes")
    h["picked"] = "Yes"


later(3); rw("horses", flip); check("coupon changed", run(), ["New coupon"])
check("published again, unchanged", run(), [])
later(10); m = check("ten minutes after the new coupon: said again", run(), ["Bet"])
if m:
    also("the repeat carries the new coupon", all(w in m[0]["message"] for w in numbers()))
later(2); setv("Skip"); check("no longer a bet", run(), ["No longer a bet"])
check("published again, unchanged", run(), [])
later(10); check("ten minutes on: no longer a bet, said a second time", run(), ["No longer a bet"])
later(10); check("ten minutes on again: said twice, now quiet", run(), [])
# rounds the model could not score (a monte leg): no verdict, no coupon, cost 0 or empty; never pushed, never a crash
def unscored(cost):
    def add(rs):
        rs[:] = [r for r in rs if not r["game"].startswith("NS_")]
        for i, c in enumerate(cost):
            rs.append(dict(game=f"NS_{i}", type="V65", track="Jarlsberg", start=start, verdict="Not scored", reason="a monté leg (avd 1); the model only rates trotting",
                           not_scored="Yes", exp_return_pct=None, cost_kr=c, rows=0 if c is not None else None, row_price_kr=1.0, pool_pct_of_normal=None))
    rw("rounds", add)
setv("Play"); unscored([0, None])
check("a bet again, with not-scored rounds beside it (cost 0 and empty)", run(), ["Bet"])
check("published again, unchanged", run(), [])
setv("Not scored"); rw("rounds", lambda rs: [r.update(cost_kr=None, exp_return_pct=None) for r in rs if r["game"] == game])
check("the bet cannot be scored at a re-score: quiet, the last push stands", run(), [])
later(10); check("still not scored ten minutes on: no repeat of a coupon the page no longer shows", run(), [])
st = json.load(open(state))["rounds"]
also("not-scored rounds leave the notifier's memory as it was", st.get(game, {}).get("verdict") == "Play" and not any(g.startswith("NS_") for g in st))
rw("rounds", lambda rs: [r.update(verdict="Play", cost_kr=480.0, exp_return_pct=130) for r in rs if r["game"] == game])
check("scored again with the same coupon, a repeat being due", run(), ["Bet"])
check("published again, unchanged", run(), [])
# where it goes
later(10); m = check("no topic set: through Plint's own ntfy", run(TM_PUSH_TOPIC=""), ["Bet"])
if m:
    also("topic plint, as before", m[0]["topic"] == "plint" and m[0]["via"] == "home")
later(10); m = check("both asked for", run(TM_PUSH_HOME="1"), ["Bet"])
if m:
    also("through ntfy.sh and home", m[0]["via"] == "ntfy.sh and home")
# a memory written before the repeats (no time of the last push): the bet is said again at once
s = json.load(open(state)); s["rounds"][game].pop("pushed", None); json.dump(s, open(state, "w"))
check("a bet remembered without a time: said again at once", run(), ["Bet"])
later(10); rw("rounds", lambda rs: [r.update(start=(clock - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:00")) for r in rs if r["game"] == game])
check("a bet that has already started, a repeat being due", run(), [])

# the sending itself, against two stand-in servers here: ntfy.sh first, Plint's own when ntfy.sh fails, and a push
# that reached neither is not remembered as said
import http.server, threading
got, up = [], {"sh": True, "home": True}


class Stand(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        which = self.path.strip("/")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if up[which]:
            got.append((which, body["topic"], body["title"].split(":")[0]))
        self.send_response(200 if up[which] else 500); self.end_headers(); self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


srv = http.server.HTTPServer(("127.0.0.1", 0), Stand)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}/"


def real(what, want, **more):
    del got[:]
    env = dict(os.environ, TM_SITE_DATA=site, TM_STATE=state, TM_WAIT="0", TM_DOMAIN="example.net", TM_NOW=clock.isoformat(),
               TM_PUSH_TOPIC="stand-in", TM_PUSH_HOME="", TM_SH_URL=base + "sh", TM_HOME_URL=base + "home")
    env.update(more); env.pop("TM_DRY", None)
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "travmodellen-notify.py")], env=env, capture_output=True, text=True, check=True)
    also(f"{what}: {got or 'nothing arrived'}", got == want)


os.remove(state); rw("rounds", lambda rs: [r.update(start=start) for r in rs if r["game"] == game]); clock = now
up.update(sh=False, home=False); real("both servers down", [])
also("a push that reached nobody is not remembered as said", json.load(open(state))["rounds"].get(game, {}).get("verdict") != "Play")
up.update(sh=False, home=True); real("ntfy.sh down: the bet goes through Plint's own", [("home", "plint", "Bet")])
up.update(sh=True); later(10); real("ntfy.sh up: only there", [("sh", "stand-in", "Bet")])
later(10); real("both asked for", [("sh", "stand-in", "Bet"), ("home", "plint", "Bet")], TM_PUSH_HOME="1")
later(1); real("a minute on: nothing", [])
srv.shutdown()
shutil.rmtree(tmp)
print("all ok" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
