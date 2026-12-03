"""The day trader's signals: for every 5-minute bar's close, a number per stock from what was known then (that
bar and the ones before it, earlier days, the evening-before figures), ranked across the bar's universe (the
month's top 100) into u8: 0 worst .. 250 best, 255 none. Higher always means "buy"; a blend may weigh a signal
negatively to turn it round. One file per signal under /search/intraday/signals.

    python -m stocks.intraday.signals [name ...]

What each reads, and the idea behind it:
  rev1 rev3 rev6 rev12   minus the last 5/15/30/60 minutes' return over the market's: short-term reversal
  mom_open               the return since the open over the market's: intraday momentum
  first30                the first half hour's return over the market's, from 10:00 (Gao et al. 2018)
  gap                    the open against yesterday's close, over the market's gap
  mom_1d mom_5d          yesterday's and the last week's return over the market's
  surge                  this bar's volume against the same bar's on the 20 days before
  surge_dir              surge, signed by the last 15 minutes' move: heavy buying or selling
  vwap                   minus the distance above the session's volume-weighted price: back to VWAP
  range_pos              where the price sits in the day's range so far
  calm                   minus the last hour's 5-minute volatility
  strength               the day's move so far in units of the stock's daily volatility
  attention              the day's dollar volume so far against its usual pace
  cheap                  minus the half-spread: the cheapest to trade"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PANEL = Path("/search/intraday/panel")
OUT = Path("/search/intraday/signals")
NAMES = ["rev1", "rev3", "rev6", "rev12", "mom_open", "first30", "gap", "mom_1d", "mom_5d", "surge", "surge_dir",
         "vwap", "range_pos", "calm", "strength", "attention", "cheap"]


class Panel:
    """The arrays a signal reads, from the panel's files (the history) or handed in (the live day)."""

    def __init__(self, arrays: dict | None = None, folder: Path = PANEL):
        self.arrays, self.folder = arrays, folder

    def __call__(self, name: str) -> np.ndarray:
        if self.arrays is not None:
            return self.arrays[name]
        return np.load(self.folder / f"{name}.npy", mmap_mode="r")


load = Panel()


def lagged(x: np.ndarray, k: int) -> np.ndarray:
    """x k bars earlier in the same day (NaN before the day's k-th bar)."""
    out = np.full_like(x, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def market_rel(c: np.ndarray, spy: np.ndarray, k: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = c / lagged(c, k) - 1.0
        m = spy / lagged(spy, k) - 1.0
    return r - m[:, :, None]


def compute(name: str, load: Panel = load) -> np.ndarray:
    """The signal over the panel's days [D, B, N] (or the arrays handed in: the live day and the days before)."""
    c = np.asarray(load("c"), dtype=np.float32)
    D, B, N = c.shape
    spy_c, spy_o = np.asarray(load("spy_c")), np.asarray(load("spy_o"))
    with np.errstate(invalid="ignore", divide="ignore"):
        if name.startswith("rev"):
            return -market_rel(c, spy_c, int(name[3:]))
        if name in ("mom_open", "strength"):
            o0 = np.asarray(load("o"))[:, :1, :]
            x = c / o0 - 1.0 - (spy_c / spy_o[:, :1] - 1.0)[:, :, None]
            return x / np.asarray(load("sig"))[:, None, :] if name == "strength" else x
        if name == "first30":
            o0 = np.asarray(load("o"))[:, :1, :]
            x = np.full_like(c, np.nan)
            f = c[:, 5:6, :] / o0 - 1.0 - (spy_c[:, 5:6] / spy_o[:, :1] - 1.0)[:, :, None]
            x[:, 5:, :] = f
            return x
        if name == "gap":
            o0 = np.asarray(load("o"))[:, 0, :]
            prev = np.asarray(load("prev_close"))
            spy_prev = np.concatenate([[np.nan], np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any() else np.nan
                                                          for row in spy_c])[:-1]])
            g = o0 / prev - 1.0 - (spy_o[:, 0] / spy_prev - 1.0)[:, None]
            return np.broadcast_to(g[:, None, :], c.shape).copy()
        if name in ("mom_1d", "mom_5d"):
            k = 1 if name == "mom_1d" else 5
            prev = np.asarray(load("prev_close"), dtype=np.float64)          # yesterday's close, by day
            back = np.full_like(prev, np.nan)
            back[k:] = prev[:-k]
            spy_close = np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any() else np.nan for row in spy_c])
            sp = np.full(D, np.nan)
            sp[1:] = spy_close[:-1]
            sb = np.full(D, np.nan)
            sb[k:] = sp[:-k]
            x = prev / back - 1.0 - (sp / sb - 1.0)[:, None]
            return np.broadcast_to(x[:, None, :].astype(np.float32), c.shape).copy()
        if name in ("surge", "surge_dir"):
            v = np.asarray(load("v"), dtype=np.float32)
            base = np.full_like(v, np.nan)
            cs = np.nancumsum(np.nan_to_num(v), axis=0)
            cnt = np.cumsum(np.isfinite(v), axis=0)
            base[21:] = (cs[20:-1] - cs[:-21]) / np.maximum(cnt[20:-1] - cnt[:-21], 1)  # days d-20..d-1, same bar
            s = np.log((v + 1.0) / (base + 1.0))
            if name == "surge":
                return s
            return np.sign(market_rel(c, spy_c, 3)) * np.maximum(s, 0.0)
        if name == "vwap":
            v = np.nan_to_num(np.asarray(load("v"), dtype=np.float32))
            vw = np.nan_to_num(np.asarray(load("vw"), dtype=np.float32))
            sess = np.cumsum(v * vw, axis=1) / np.cumsum(v, axis=1)
            return -(c / sess - 1.0)
        if name == "range_pos":
            h = np.fmax.accumulate(np.nan_to_num(np.asarray(load("h")), nan=-np.inf), axis=1)
            lo = np.fmin.accumulate(np.nan_to_num(np.asarray(load("l")), nan=np.inf), axis=1)
            return (c - lo) / (h - lo)
        if name == "calm":
            r = np.log(c / lagged(c, 1))
            out = np.full_like(c, np.nan)
            for b in range(3, B):
                w = r[:, max(1, b - 11):b + 1]
                n = np.isfinite(w).sum(axis=1)
                sd = np.nanstd(w, axis=1)
                out[:, b] = np.where(n >= 3, -sd, np.nan)
            return out
        if name == "attention":
            v = np.nan_to_num(np.asarray(load("v"), dtype=np.float32))
            vw = np.nan_to_num(np.asarray(load("vw"), dtype=np.float32))
            sofar = np.cumsum(v * vw, axis=1)
            pace = (np.arange(1, B + 1, dtype=np.float32) / B)[None, :, None]
            return np.log((sofar + 1.0) / (np.asarray(load("adv"))[:, None, :] * pace + 1.0))
        if name == "cheap":
            h = np.asarray(load("half"))
            return np.broadcast_to(-h[:, None, :], c.shape).copy()
    raise KeyError(name)


def rank_u8(x: np.ndarray, member: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Per (day, bar), the rank among the day's members with a value: 0..250, 255 none."""
    D, B, N = x.shape
    out = np.full((D, B, N), 255, dtype=np.uint8)
    for a in range(0, D, chunk):
        v = np.array(x[a:a + chunk], dtype=np.float64)
        ok = np.isfinite(v) & member[a:a + chunk, None, :].astype(bool)
        v[~ok] = -np.inf
        order = np.argsort(v, axis=2, kind="stable")                  # ascending; ties by column
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.arange(N)[None, None, :], axis=2)
        n = ok.sum(axis=2, keepdims=True)
        r = pos - (N - n)                                               # the invalid ones sort first
        q = np.where(n > 1, np.rint(r * 250.0 / np.maximum(n - 1, 1)), 125.0)
        out[a:a + chunk] = np.where(ok, q, 255).astype(np.uint8)
    return out


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    member = np.load(PANEL / "member.npy")
    for name in names or NAMES:
        x = compute(name)
        r = rank_u8(x, member)
        np.save(OUT / f"{name}.npy", r)
        print(f"{name}: {(r != 255).mean():.1%} ranked", flush=True)
        del x, r


if __name__ == "__main__":
    main(sys.argv[1:])
