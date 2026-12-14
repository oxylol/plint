#!/usr/bin/env python3
# Plint · Travmodellen: a push to Filip's phone (ntfy, topic plint) when a round becomes a bet, when a bet's coupon
# changes, and when it stops being one. Only real bets ("Play"); paper bets and skips stay quiet, and rounds the model
# could not score ("Not scored": no verdict, no coupon) are passed over as if they were not there.
# Run by plint-travmodellen-notify.path each time the live job publishes rounds.json to site_data; what it has
# already said is kept in data/travmodellen/notify-state.json, so a republish never repeats a push.
#
# For a test, point it elsewhere and keep it from sending:
#   TM_SITE_DATA=<dir> TM_STATE=<file> TM_NOW=2026-12-14T19:00 TM_DRY=1 TM_WAIT=0 TM_DOMAIN=example.net \
#     python3 -I scripts/travmodellen-notify.py
# scripts/travmodellen-notify.test.py runs it through a bet's whole life that way.
import json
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


def load(name):
    with open(os.path.join(SITE, name + ".json")) as f:
        return json.load(f).get("rows") or []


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


def send(title, body, priority, click):
    msg = {"topic": "plint", "title": title, "message": body, "priority": priority, "tags": ["horse_racing"]}
    if click:
        msg["click"] = click
    if DRY:
        print(json.dumps(msg, ensure_ascii=False))
        return True
    token = env("NTFY_TOKEN").get("NTFY_TOKEN", "")
    req = urllib.request.Request("http://127.0.0.1:8070/", data=json.dumps(msg).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    try:
        urllib.request.urlopen(req, timeout=10).read()
        return True
    except Exception as e:
        print(f"ntfy failed: {e}", file=sys.stderr)
        return False


def main():
    if WAIT:
        time.sleep(WAIT)
    now = datetime.fromisoformat(os.environ["TM_NOW"]) if os.environ.get("TM_NOW") else datetime.now(ZoneInfo("Europe/Stockholm")).replace(tzinfo=None)
    try:
        rounds, horses = load("rounds"), load("horses")
    except (OSError, ValueError) as e:
        print(f"no data to read: {e}", file=sys.stderr)
        return 0
    try:
        with open(STATE) as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    seen = state.setdefault("rounds", {})
    domain = os.environ.get("TM_DOMAIN") or env("DOMAIN").get("DOMAIN")
    page = f"https://travmodellen.{domain}/" if domain else None

    for r in rounds:
        t = parse(r.get("start"))
        if not t or t <= now:
            continue                                   # started: nothing left to act on
        if r.get("verdict") == "Not scored" or r.get("not_scored") == "Yes":
            continue                                   # no verdict and no coupon: nothing to say, and what was said stands
        game, verdict = r["game"], r.get("verdict")
        lines = coupon([h for h in horses if h.get("game") == game])
        prev = seen.get(game) or {}
        name = f"{r['type']} {r['track']} {when(t, now)}"
        click = page + "#r/" + game if page else None
        cost = f"{num(r.get('cost_kr')):,.0f} kr ({num(r.get('rows')):,.0f} rows x {num(r.get('row_price_kr')):g} kr)"
        sent = True
        if verdict == "Play" and prev.get("verdict") != "Play":
            sent = send(f"Bet: {name}", f"Expects {r['exp_return_pct']}% back on a {cost} coupon.\n" + "\n".join(lines)
                        + "\nThe coupon can change until the start: the page shows the latest.", 4, click)
        elif verdict == "Play" and prev.get("coupon") != lines:
            sent = send(f"New coupon: {name}", f"Still a bet, now {r['exp_return_pct']}% expected on {cost}.\n" + "\n".join(lines), 4, click)
        elif verdict != "Play" and prev.get("verdict") == "Play":
            now_is = {"Too early": "too early again (pool under half its usual size)", "Paper play": "a paper bet only", "Skip": "a skip"}.get(verdict, verdict)
            sent = send(f"No longer a bet: {name}", f"It is now {now_is}: {r['exp_return_pct']}% expected, pool {r.get('pool_pct_of_normal')}% of usual.\nIf you have not played it, don't.", 4, click)
        if sent:                                       # a failed push is tried again at the next publish
            seen[game] = {"verdict": verdict, "coupon": lines, "start": r.get("start")}

    for game in [g for g, v in seen.items() if (parse(v.get("start")) or now) < now - timedelta(days=2)]:
        del seen[game]
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
