"""5-minute bars (the full SIP feed, raw prices, the regular session only) for every stock that was among the 100
most traded in some month since 2016, and the index; one parquet per symbol under /cache/intraday/bars5. Resumable:
a symbol already written is skipped. Run inside the stocks container, which holds the Alpaca keys:

    docker exec -i -w /app stocks python - < stocks/intraday/fetch.py"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stocks.alpaca import DATA, Alpaca

TOP = 100
OUT = Path("/cache/intraday")
BARS = OUT / "bars5"


def universe() -> dict[int, list[str]]:
    u = pd.read_parquet("/cache/universe.parquet")
    u = u[u["rank"] <= TOP].sort_values(["month", "rank"])
    return {int(m): list(g["sym"]) for m, g in u.groupby("month")}


def month_start(m: int) -> str:
    return f"{m // 100:04d}-{m % 100:02d}-01"


def fetch(a: Alpaca, sym: str, start: str, end: str) -> pd.DataFrame:
    params = {"symbols": sym, "timeframe": "5Min", "start": start, "end": end, "limit": 10000,
              "adjustment": "raw", "feed": "sip", "sort": "asc"}
    rows = []
    while True:
        page = a._get(DATA, "/v2/stocks/bars", params)
        rows += (page.get("bars") or {}).get(sym, [])
        token = page.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    mins = t.dt.hour * 60 + t.dt.minute
    keep = (mins >= 570) & (mins < 960)                       # 9:30 to 16:00 New York
    df, t, mins = df[keep], t[keep], mins[keep]
    return pd.DataFrame({"d": (t.dt.year * 10000 + t.dt.month * 100 + t.dt.day).astype(np.int32),
                         "bar": ((mins - 570) // 5).astype(np.int8),
                         "o": df["o"].astype(np.float32), "h": df["h"].astype(np.float32),
                         "l": df["l"].astype(np.float32), "c": df["c"].astype(np.float32),
                         "v": df["v"].astype(np.float64), "vw": df["vw"].astype(np.float32),
                         "n": df["n"].astype(np.int32)}).reset_index(drop=True)


def main() -> None:
    a = Alpaca(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_API_SECRET"])
    BARS.mkdir(parents=True, exist_ok=True)
    by_month = universe()
    months = sorted(by_month)
    (OUT / "universe100.json").write_text(json.dumps({str(m): s for m, s in by_month.items()}))
    spans: dict[str, list[int]] = {}
    for m, syms in by_month.items():
        for s in syms:
            spans.setdefault(s, []).append(m)
    spans["SPY"] = months
    todo = sorted(spans, key=lambda s: (s != "SPY", s))
    if os.environ.get("REVERSE"):                   # a second fetcher from the other end (each is slower than the limit)
        todo.reverse()
    print(f"{len(todo)} symbols, months {months[0]}..{months[-1]}", flush=True)
    end = a._end(time.strftime("%Y-%m-%d"))          # the last 15 minutes are not on this plan
    tic = time.time()
    for i, sym in enumerate(todo):
        path = BARS / f"{sym}.parquet"
        if path.exists():
            continue
        first = min(spans[sym])
        first = first - 1 if first % 100 > 1 else first - 89          # a month before, for the first signals
        last = max(spans[sym])
        last_end = end if last == months[-1] else month_start(last + 1 if last % 100 < 12 else last + 89)
        df = fetch(a, sym, month_start(first), last_end)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(f"{i + 1}/{len(todo)} {sym}: {len(df)} bars, {df['d'].nunique() if len(df) else 0} days, "
              f"{a.calls} calls, {time.time() - tic:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__" or sys.argv[0] in ("-", ""):
    main()
