#!/bin/bash
# Travmodellen pool-maturity logger (Filip, 2026-12-12): re-scores the upcoming rounds every 15 minutes in a separate
# folder (shadow/, never published) and appends one line per round to shadow/pool_log.jsonl: pool % of normal,
# expected-return ratio, verdict flags and the picked horses. Weeks of this show how low the pool can be before the
# early verdict stops matching the final one (MIN_MATURITY in the live job). Shares the live jobs' lock.
set -e
B=/mnt/storage/plint/travmodellen
export HORSE_DATA=$B/shadow STATE=$B/app/state DASH=$B/shadow/dash PY=$B/venv/bin/python
# The log needs only pool and streck: keep horse histories younger than 12 hours instead of asking ATG for every runner
# each run (about 400 requests every 15 minutes before). Only this shadow run sets it; the live job fetches as before.
export HORSE_MAX_AGE_H=12
unset SITE_DATA
mkdir -p "$HORSE_DATA"
cd "$B"
bash app/bin/refresh_lean.sh >"$HORSE_DATA/last_refresh.log" 2>&1 || { echo "refresh_lean failed" >&2; tail -5 "$HORSE_DATA/last_refresh.log" >&2; }
bash app/bin/refresh45_lean.sh >"$HORSE_DATA/last_refresh45.log" 2>&1 || { echo "refresh45_lean failed" >&2; tail -5 "$HORSE_DATA/last_refresh45.log" >&2; }
"$PY" -I - <<'PY'
import json, os, datetime as dt
H=os.environ["HORSE_DATA"]; now=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); n=0
with open(f"{H}/pool_log.jsonl","a") as out:
    for f in ("dashboard_live.json","dashboard_live45.json"):
        try: d=json.load(open(f"{H}/{f}"))
        except Exception: continue
        for r in d.get("rounds",[]):
            out.write(json.dumps(dict(taken_utc=now,generated_utc=d.get("generated_utc"),**{k:r.get(k) for k in
                ("game","type","start","pool_now","pool_pct_of_normal","est_turnover","early","play","paper","excluded_type","exp_return_ratio","cost","rows","p_all_pct")},
                sel=[[h["number"] for h in l.get("horses",[]) if h.get("picked")] for l in r.get("legs",[])]))+"\n"); n+=1
print("logged",n,"rounds")
PY
# a run that got this far closes a crash streak the unit's OnFailure hook opened (one line to the phone, if it pushed)
HORSE_DATA=$B/data "$PY" -I app/bin/alert.py ok crash:poollog "the pool logger runs again" || true
