"""The 5-minute market for the day trader's scorer: one .npy per field under /search/intraday/panel.

    days [D] int32 · o c h l vw [D, 78, N] float32 · v [D, 78, N] float32 (shares) · member [D, N] uint8 (in that
    month's top 100) · adv sig half [D, N] float32 (known the evening before) · tod [78] float32 ·
    spy_o spy_c [D, 78] float32 · meta.json (syms, slip_bps, impact, start_cash)

Bar b is 9:30 + 5b to 9:35 + 5b, New York. A half day has bars only to 13:00 (the rest are NaN).
The half-spread by stock, its time-of-day factor and its year's level come from costs.py's calibration
(costs.json) when it is there; until then from the lab's table by dollar volume (book.Costs) and a flat day.

    python -m stocks.intraday.panel"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..book import Costs

SRC = Path("/cache/intraday")
OUT = Path("/search/intraday/panel")
B = 78
FIRST_MONTH = 201604


def lab_half(adv: np.ndarray) -> np.ndarray:
    out = np.full(adv.shape, 20.0, dtype=np.float32)
    for floor, bps in sorted(Costs.HALF_SPREAD_BPS):            # ascending: each higher floor overwrites
        out[np.nan_to_num(adv, nan=-1) >= floor] = bps
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in (SRC / "bars5").glob("*.parquet"))
    syms = [p.stem for p in files if p.stem != "SPY"]
    spy = pd.read_parquet(SRC / "bars5" / "SPY.parquet")
    days = np.array(sorted(d for d in spy["d"].unique() if d // 100 >= FIRST_MONTH), dtype=np.int32)
    D, N = len(days), len(syms)
    row = {int(d): i for i, d in enumerate(days)}
    print(f"{D} days {days[0]}..{days[-1]}, {N} stocks", flush=True)
    np.save(OUT / "days.npy", days)

    def put(df: pd.DataFrame, field: str, arr: np.ndarray, j: int | None) -> None:
        df = df[df["d"].isin(row.keys())]
        r = df["d"].map(row).to_numpy()
        b = df["bar"].to_numpy().astype(int)
        if j is None:
            arr[r, b] = df[field].to_numpy(np.float32)
        else:
            arr[r, b, j] = df[field].to_numpy(np.float32)

    def frame(s: str, cols: list[str]) -> pd.DataFrame:      # read again for each field: Plint has 7 GB
        return pd.read_parquet(SRC / "bars5" / f"{s}.parquet", columns=["d", "bar"] + cols)

    for field in ("o", "c", "h", "l", "vw", "v"):
        arr = np.full((D, B, N), np.nan, dtype=np.float32)
        for j, s in enumerate(syms):
            put(frame(s, [field]), field, arr, j)
        np.save(OUT / f"{field}.npy", arr)
        print(f"{field}: {np.isfinite(arr).mean():.1%} filled", flush=True)
        del arr
    for field in ("o", "c"):
        arr = np.full((D, B), np.nan, dtype=np.float32)
        put(spy, field, arr, None)
        np.save(OUT / f"spy_{field}.npy", arr)

    # the month's top 100
    uni = json.loads((SRC / "universe100.json").read_text())
    col = {s: j for j, s in enumerate(syms)}
    member = np.zeros((D, N), dtype=np.uint8)
    for i, d in enumerate(days):
        for s in uni.get(str(int(d) // 100), []):
            if s in col:
                member[i, col[s]] = 1
    np.save(OUT / "member.npy", member)

    # what was known the evening before: dollars traded a day (20-day mean), daily volatility (20 days)
    dv = np.full((D, N), np.nan, dtype=np.float64)
    close = np.full((D, N), np.nan, dtype=np.float64)
    for j, s in enumerate(syms):
        f = frame(s, ["c", "v", "vw"])
        f = f[f["d"].isin(row.keys())]
        g = f.assign(dol=f["v"] * f["vw"]).groupby("d")
        r = np.array([row[int(d)] for d in g.size().index])
        dv[r, j] = g["dol"].sum().to_numpy()
        close[r, j] = g["c"].last().to_numpy()
    adv = pd.DataFrame(dv).rolling(20, min_periods=5).mean().shift(1).to_numpy(np.float32)
    ret = pd.DataFrame(close).pct_change(fill_method=None)
    sig = ret.rolling(20, min_periods=5).std().shift(1).to_numpy(np.float32)
    np.save(OUT / "adv.npy", np.ascontiguousarray(adv))         # pandas hands back Fortran order
    np.save(OUT / "sig.npy", np.ascontiguousarray(sig))
    np.save(OUT / "prev_close.npy", np.ascontiguousarray(pd.DataFrame(close).shift(1).to_numpy(np.float32)))

    cal_path = OUT.parent / "costs.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        half = np.full((D, N), np.nan, dtype=np.float32)
        a = np.nan_to_num(adv, nan=0.0)
        for floor, bps in sorted(cal["buckets"]):
            half[a >= floor] = bps
        half[np.isnan(half)] = cal["buckets"][-1][1] if cal["buckets"] else 20.0
        years = days // 10000
        by_year = {int(k): v for k, v in cal.get("by_year", {}).items()}
        f = np.array([by_year.get(int(y), cal["mid_median"]) / cal["mid_median"] for y in years], dtype=np.float32)
        half *= f[:, None]                                                  # the year's spreads against all years'
        tod = np.array(cal["tod"], dtype=np.float32)
        how = "measured (costs.json)"
    else:
        half = lab_half(adv)
        tod = np.ones(B, dtype=np.float32)
        how = "the lab's table, flat through the day"
    np.save(OUT / "half.npy", np.ascontiguousarray(half, dtype=np.float32))
    np.save(OUT / "tod.npy", tod)
    (OUT / "meta.json").write_text(json.dumps({"syms": syms, "days": D, "bars": B, "slip_bps": 1.0, "impact": 1.0,
                                               "start_cash": 10000.0, "costs": how}))
    print(f"costs: {how}; done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
