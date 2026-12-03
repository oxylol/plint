"""What trading costs through the day, measured: the quoted spread (SIP national best bid and offer) of the day's
top 100 at twelve moments of the session, on about one trading day a month since 2016. From it, costs.json: the
half-spread by dollars traded a day (the lab's buckets, filled with what was measured at midday), its factor by
time of day (the open is dearer) and by year (spreads were wider in 2025-26). panel.py and live.py read it.

Run inside the stocks container (it holds the Alpaca keys), after panel.py has written the days and members:

    docker exec -i -e PART=0 -e PARTS=4 -w /app stocks python - < stocks/intraday/costs.py   (and PART=1..3 beside it)
    python -m stocks.intraday.costs fit                                       (writes /search/intraday/costs.json)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BARS = [0, 1, 3, 6, 12, 24, 36, 48, 60, 70, 76, 77]
FLOORS = [1e9, 2e8, 5e7, 2e7, 5e6, 0.0]          # the lab's buckets of dollars traded a day (book.Costs)
PART, PARTS = int(os.environ.get("PART", 0)), int(os.environ.get("PARTS", 1))    # several at once: each call is slow
SAMPLES = Path(f"/cache/intraday/quotes{PART}.parquet")


def sample() -> None:
    from zoneinfo import ZoneInfo
    from datetime import datetime, timedelta, timezone
    from stocks.alpaca import DATA, Alpaca
    a = Alpaca(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_API_SECRET"])
    uni = json.loads(Path("/cache/intraday/universe100.json").read_text())
    spy = pd.read_parquet("/cache/intraday/bars5/SPY.parquet", columns=["d", "bar"])
    full = spy.groupby("d")["bar"].max()
    days = [int(d) for d in full.index if full[d] == 77 and int(d) // 100 >= 201604][::21][PART::PARTS]
    ny = ZoneInfo("America/New_York")
    rows, tic = [], time.time()
    done = set()
    if SAMPLES.exists():
        old = pd.read_parquet(SAMPLES)
        rows = old.to_dict("records")
        done = set(zip(old["d"], old["bar"]))
    for i, d in enumerate(days):
        syms = uni.get(str(d // 100), [])
        for b in BARS:
            if (d, b) in done:
                continue
            t0 = datetime(d // 10000, d // 100 % 100, d % 100, 9, 30, tzinfo=ny) + timedelta(minutes=5 * b, seconds=150)
            t1 = t0 + timedelta(milliseconds=800)
            params = {"symbols": ",".join(syms), "start": t0.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                      "end": t1.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"), "limit": 10000, "feed": "sip"}
            got: dict[str, list] = {}
            for _ in range(8):
                page = a._get(DATA, "/v2/stocks/quotes", params)
                for s, qs in (page.get("quotes") or {}).items():
                    got.setdefault(s, []).extend(qs)
                if not page.get("next_page_token"):
                    break
                params["page_token"] = page["next_page_token"]
            for s, qs in got.items():
                h = [(q["ap"] - q["bp"]) / (q["ap"] + q["bp"]) * 1e4 for q in qs
                     if q.get("bp", 0) > 0 and q.get("ap", 0) > q.get("bp", 0)]
                if h:
                    rows.append({"d": d, "bar": b, "sym": s, "half_bps": float(np.median(h)), "n": len(h)})
        pd.DataFrame(rows).to_parquet(SAMPLES, index=False)
        print(f"{i + 1}/{len(days)} {d}: {len(rows)} measurements, {a.calls} calls, {time.time() - tic:.0f}s", flush=True)


def fit() -> None:
    panel = Path("/search/intraday/panel")
    q = pd.concat([pd.read_parquet(p) for p in sorted(SAMPLES.parent.glob("quotes*.parquet"))], ignore_index=True)
    q = q.drop_duplicates(["d", "bar", "sym"])
    days = np.load(panel / "days.npy")
    syms = json.loads((panel / "meta.json").read_text())["syms"]
    adv = np.load(panel / "adv.npy")
    row = {int(d): i for i, d in enumerate(days)}
    col = {s: j for j, s in enumerate(syms)}
    q = q[q["d"].isin(row.keys()) & q["sym"].isin(col.keys())].copy()
    q["adv"] = adv[q["d"].map(row).to_numpy(), q["sym"].map(col).to_numpy()]
    q = q[np.isfinite(q["adv"]) & (q["half_bps"] < 200)]
    mid = q[q["bar"].between(24, 60)]
    buckets = []
    for k, floor in enumerate(FLOORS):
        top = FLOORS[k - 1] if k else np.inf
        x = mid[(mid["adv"] >= floor) & (mid["adv"] < top)]["half_bps"]
        if len(x) >= 20:
            buckets.append([floor, round(float(x.median()), 3)])
    # time of day: each stock-day's half-spread against its own midday
    base = mid.groupby(["d", "sym"])["half_bps"].median().rename("base")
    q = q.join(base, on=["d", "sym"])
    f = (q["half_bps"] / q["base"]).replace([np.inf, -np.inf], np.nan).dropna()
    by_bar = f.groupby(q.loc[f.index, "bar"]).median()
    tod = np.interp(np.arange(78), by_bar.index.to_numpy(float), by_bar.to_numpy(float))
    out = {"buckets": buckets, "tod": [round(float(x), 4) for x in tod], "by_bar": {int(k): round(float(v), 4) for k, v in by_bar.items()},
           "measurements": int(len(q)), "days": int(q["d"].nunique()), "mid_median": round(float(mid["half_bps"].median()), 4),
           "by_year": {int(y): round(float(g["half_bps"].median()), 3) for y, g in mid.groupby(mid["d"] // 10000)}}
    Path("/search/intraday/costs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "tod"}, indent=1))


if __name__ == "__main__" or sys.argv[0] in ("-", ""):
    fit() if sys.argv[1:] == ["fit"] else sample()
