#!/usr/bin/env python3
# Plint · Travmodellen: a push to Filip's phone when a round becomes a bet, when a bet's coupon changes, and when it
# stops being one. Only real bets ("Play"); paper bets and skips stay quiet, and rounds the model could not score
# ("Not scored": no verdict, no coupon) are passed over as if they were not there.
#
# A push can fail to ring (measured 2026-12-18: about one in five never reached the phone when it was sent, the first
# two bet pushes among them), so a bet is said again every ten minutes until the start, each time with the whole
# coupon, and "no longer a bet" is said twice.
#
# Where it goes: straight through ntfy.sh on the private topic TM_PUSH_TOPIC (.env), which reaches the phone away from
# home too and needs no fetch from Plint; the coupon text passes through that public server (Filip's choice). With no
# topic set, or when ntfy.sh does not take it, it goes through Plint's own ntfy (topic plint) as before.
# TM_PUSH_HOME=1 sends through both.
#
# Run by plint-travmodellen-notify.path each time the live job publishes rounds.json to site_data, and every minute
# by day by plint-travmodellen-notify.timer (the repeats). What it has already said, and when, is kept in
# data/travmodellen/notify-state.json, so a republish never repeats a push before its time.
#
#   python3 -I scripts/travmodellen-notify.py --test     one test push the same way, nothing else
#
# For a test of the rules, point it elsewhere and keep it from sending:
#   TM_SITE_DATA=<dir> TM_STATE=<file> TM_NOW=2026-12-14T19:00 TM_DRY=1 TM_WAIT=0 TM_DOMAIN=example.net \
#     python3 -I scripts/travmodellen-notify.py
# scripts/travmodellen-notify.test.py runs it through a bet's whole life that way.
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

PLINT = "/opt/plint"
SITE = os.environ.get("TM_SITE_DATA", PLINT + "/data/travmodellen/site_data")
STATE = os.environ.get("TM_STATE", PLINT + "/data/travmodellen/notify-state.json")
DRY = os.environ.get("TM_DRY") == "1"
WAIT = float(os.environ.get("TM_WAIT", "8"))   # publish.sh writes rounds.json first, horses.json right after
REPEAT = timedelta(minutes=float(os.environ.get("TM_REPEAT_MIN", "10")))   # a bet is said again this often
SLACK = timedelta(seconds=30)                  # the timer's runs are a minute apart, give or take a second
OFF_SENDS = 2                                  # "no longer a bet" is said this many times
SH = os.environ.get("TM_SH_URL", "https://ntfy.sh/")               # the two ntfy servers; the checks point them at their own
HOME = os.environ.get("TM_HOME_URL", "http://127.0.0.1:8070/")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def env(*names):
    """Only the named values from .env; nothing else is read or kept."""
    out = {}
    try:
        for line in open(PLINT + "/.env"):
            k, _, v = line.strip().partition("=")
            if k in names:
                out[k] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def log(line):
    print(line, file=sys.stderr, flush=True)   # the journal; stdout is the dry run's


def load(name):
    with open(os.path.join(SITE, name + ".json")) as f:
        return json.load(f).get("rows") or []


def settle():
    """Wait until rounds.json and horses.json have both been still for WAIT seconds, half a minute at most."""
    end = time.time() + 30
    while WAIT and time.time() < end:
        try:
            age = time.time() - max(os.path.getmtime(os.path.join(SITE, n + ".json")) for n in ("rounds", "horses"))
        except OSError:
            return
        if age >= WAIT:
            return
        time.sleep(min(WAIT - age, 2) + 0.05)


def parse(s):
    try:
        return datetime.fromisoformat(str(s)[:19])
    except (TypeError, ValueError):
        return None


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def when(t, now):
    day = "today" if t.date() == now.date() else "tomorrow" if t.date() == (now + timedelta(days=1)).date() else DAYS[t.weekday()]
    return f"{day} {t:%H:%M}"


def coupon(hs):
    """One line per avd, as it goes onto ATG's coupon: the numbers, SPIK for one horse, then reserve 1 and 2."""
    lines = []
    for leg in sorted({int(h["leg"]) for h in hs}):
        lh = [h for h in hs if int(h["leg"]) == leg]
        pk = sorted(int(h["number"]) for h in lh if h.get("picked") == "Yes")
        rs = [int(h["number"]) for h in sorted((h for h in lh if str(h.get("reserve") or "").strip() not in ("", "0")), key=lambda h: int(h["reserve"]))]
        line = f"Avd {leg}: {' '.join(map(str, pk)) or '-'}" + (" spik" if len(pk) == 1 else "")
        if rs:
            line += f"  (R {', '.join(map(str, rs))})"
        lines.append(line)
    return lines


def post(url, msg, name, token=""):
    """One message to one ntfy server. The topic is never written to the journal."""
    req = urllib.request.Request(url, data=json.dumps(msg).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    try:
        urllib.request.urlopen(req, timeout=10).read()
        return True
    except Exception as e:
        log(f"{name} did not take it: {type(e).__name__} {getattr(e, 'code', '') or getattr(e, 'reason', '')}")
        return False


def send(title, body, priority, click):
    msg = {"title": title, "message": body, "priority": priority, "tags": ["horse_racing"]}
    if click:
        msg["click"] = click
    cfg = env("NTFY_TOKEN", "TM_PUSH_TOPIC", "TM_PUSH_HOME")
    topic = os.environ["TM_PUSH_TOPIC"] if "TM_PUSH_TOPIC" in os.environ else cfg.get("TM_PUSH_TOPIC", "")
    home_too = (os.environ["TM_PUSH_HOME"] if "TM_PUSH_HOME" in os.environ else cfg.get("TM_PUSH_HOME")) == "1"
    if DRY:
        via = "ntfy.sh" + (" and home" if home_too else "") if topic else "home"
        print(json.dumps({"topic": "(private)" if topic else "plint", "via": via, **msg}, ensure_ascii=False))
        return True
    went = []
    if topic and post(SH, {"topic": topic, **msg}, "ntfy.sh"):
        went.append("ntfy.sh")
    if not went or home_too:                           # no topic, ntfy.sh down, or both asked for
        if post(HOME, {"topic": "plint", **msg}, "Plint's ntfy", cfg.get("NTFY_TOKEN", "")):
            went.append("Plint's ntfy")
    log(f"pushed through {' and '.join(went)}: {title}" if went else f"NOT pushed: {title}")
    return bool(went)


def main():
    domain = os.environ.get("TM_DOMAIN") or env("DOMAIN").get("DOMAIN")
    page = f"https://travmodellen.{domain}/" if domain else None
    if "--test" in sys.argv[1:]:
        return 0 if send("Test: Travmodellen push", "A test from Plint, not a bet. Bets arrive this way.", 4, page) else 1
    settle()
    now = datetime.fromisoformat(os.environ["TM_NOW"]) if os.environ.get("TM_NOW") else datetime.now(ZoneInfo("Europe/Stockholm")).replace(tzinfo=None)
    try:
        rounds, horses = load("rounds"), load("horses")
    except (OSError, ValueError) as e:
        log(f"no data to read: {e}")
        return 0
    try:
        with open(STATE) as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    seen = state.setdefault("rounds", {})

    for r in rounds:
        t = parse(r.get("start"))
        if not t or t <= now:
            continue                                   # started: nothing left to act on
        if r.get("verdict") == "Not scored" or r.get("not_scored") == "Yes":
            continue                                   # no verdict and no coupon: nothing to say, and what was said stands
        game, verdict = r["game"], r.get("verdict")
        lines = coupon([h for h in horses if h.get("game") == game])
        prev = seen.get(game) or {}
        was_bet = prev.get("verdict") == "Play"
        last = parse(prev.get("pushed"))               # when this round was last pushed about
        due = last is None or now - last >= REPEAT - SLACK
        name = f"{r['type']} {r['track']} {when(t, now)}"
        click = page + "#r/" + game if page else None
        cost = f"{num(r.get('cost_kr')):,.0f} kr ({num(r.get('rows')):,.0f} rows x {num(r.get('row_price_kr')):g} kr)"
        entry = {"verdict": verdict, "coupon": lines, "start": r.get("start"), **{k: prev[k] for k in ("pushed", "off") if k in prev}}
        sent = None                                    # None: nothing to say this time
        if verdict == "Play":
            entry.pop("off", None)
            if not was_bet:
                sent = send(f"Bet: {name}", f"Expects {r['exp_return_pct']}% back on a {cost} coupon.\n" + "\n".join(lines)
                            + "\nThe coupon can change until the start: the page shows the latest.", 4, click)
            elif prev.get("coupon") != lines:
                sent = send(f"New coupon: {name}", f"Still a bet, now {r['exp_return_pct']}% expected on {cost}.\n" + "\n".join(lines), 4, click)
            elif due:                                  # said again, whole, in case the last one never rang
                left = max(1, math.ceil((t - now).total_seconds() / 60))
                sent = send(f"Bet: {name}", f"Still a bet, {left} min to the start. Expects {r['exp_return_pct']}% back on a {cost} coupon.\n" + "\n".join(lines), 4, click)
        elif was_bet or (0 < int(prev.get("off") or 0) < OFF_SENDS and due):
            now_is = {"Too early": "too early again (pool under half its usual size)", "Paper play": "a paper bet only", "Skip": "a skip"}.get(verdict, verdict)
            sent = send(f"No longer a bet: {name}", f"It is now {now_is}: {r['exp_return_pct']}% expected, pool {r.get('pool_pct_of_normal')}% of usual.\nIf you have not played it, don't.", 4, click)
            entry["off"] = 1 if was_bet else int(prev["off"]) + 1
        if sent is False:
            continue                                   # a failed push leaves the memory as it was: tried again at the next run
        if sent:
            entry["pushed"] = now.isoformat(timespec="seconds")
        seen[game] = entry

    for game in [g for g, v in seen.items() if (parse(v.get("start")) or now) < now - timedelta(days=2)]:
        del seen[game]
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
