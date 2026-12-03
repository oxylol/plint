"""The day trader network's training data, for the PC: per day, per 5-minute bar, per stock of the day's top 100,
F figures known at that bar's close, and what followed. Under /search/intraday/net (copied to D:/plint-train/iday).

    X [D, 78, M, F] float16   the figures (M = 104 slots; the day's members first, the rest padding)
    idx [D, M] int16          each slot's column in the panel (-1 padding)
    R [D, 78, M] float32      a position decided at bar b's close: from the next open to the one after (the last
                              bar's: to the close), as the book holds it
    rate [D, 78, M] float32   what a dollar traded at bar b+1's open costs (half-spread x time of day + slip)
    spy [D, 78] float32       the index's return over the same span
    meta.json                 F's names, the fit rows (half-yearly, as net2), the stretches

    python -m stocks.intraday.export"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..search import CLIMB, EXAM_START, JUDGE
from .signals import NAMES, OUT as SIGNALS

PANEL = Path("/search/intraday/panel")
OUT = Path("/search/intraday/net")
B, M, SEQ, VOLS = 78, 104, 12, 6
FEATS = ([f"sig_{s}" for s in NAMES] + [f"rel_{k}" for k in range(SEQ)] + [f"surge_{k}" for k in range(VOLS)]
         + ["bar", "tod_sin", "tod_cos", "mkt_open", "mkt_15m", "half", "size", "vol_day"])
F = len(FEATS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = np.load(PANEL / "days.npy")
    D = len(days)
    member = np.load(PANEL / "member.npy").astype(bool)
    o, c, v = (np.load(PANEL / f"{k}.npy", mmap_mode="r") for k in ("o", "c", "v"))
    spy_o, spy_c = np.load(PANEL / "spy_o.npy"), np.load(PANEL / "spy_c.npy")
    half, tod = np.load(PANEL / "half.npy"), np.load(PANEL / "tod.npy")
    adv, sig = np.load(PANEL / "adv.npy"), np.load(PANEL / "sig.npy")
    meta = json.loads((PANEL / "meta.json").read_text())
    slip = meta["slip_bps"]
    sigs = [np.load(SIGNALS / f"{s}.npy", mmap_mode="r") for s in NAMES]
    X = np.lib.format.open_memmap(OUT / "X.npy", mode="w+", dtype=np.float16, shape=(D, B, M, F))
    idx = np.full((D, M), -1, dtype=np.int16)
    R = np.zeros((D, B, M), dtype=np.float32)
    rate = np.zeros((D, B, M), dtype=np.float32)
    spy = np.zeros((D, B), dtype=np.float32)
    bars = np.arange(B, dtype=np.float32)
    # the volume each bar usually has (the same bar's mean over the 20 days before), for the surge figures
    vbase = None
    for d in range(D):
        cols = np.flatnonzero(member[d])[:M]
        m = len(cols)
        idx[d, :m] = cols
        cd, od = np.asarray(c[d][:, cols], dtype=np.float64), np.asarray(o[d][:, cols], dtype=np.float64)
        vd = np.asarray(v[d][:, cols], dtype=np.float64)
        x = np.zeros((B, M, F), dtype=np.float32)
        for k, s in enumerate(sigs):
            r = np.asarray(s[d][:, cols], dtype=np.float32)
            x[:, :m, k] = np.where(r == 255, 0.5, r / 250.0)
        o_ = len(sigs)
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = np.log(cd[1:] / cd[:-1])
            mk = np.log(spy_c[d, 1:] / spy_c[d, :-1]).astype(np.float64)
            rel = np.vstack([np.zeros((1, m)), lr - mk[:, None]])                 # [B, m], bar 0: 0
            vol5 = np.where(np.isfinite(sig[d, cols]) & (sig[d, cols] > 0), sig[d, cols] / np.sqrt(B), 0.002)
            z = np.clip(np.nan_to_num(rel / vol5), -5, 5) / 2.0
            for k in range(SEQ):
                x[k:, :m, o_ + k] = z[:B - k] if k else z
            o_ += SEQ
            if d >= 20:
                vb = np.nanmean(np.stack([np.asarray(v[e][:, cols], dtype=np.float64) for e in range(d - 20, d)]), axis=0)
            else:
                vb = np.full((B, m), np.nan)
            sg = np.clip(np.nan_to_num(np.log((vd + 1) / (vb + 1))), -3, 3) / 2.0
            for k in range(VOLS):
                x[k:, :m, o_ + k] = sg[:B - k] if k else sg
            o_ += VOLS
            x[:, :m, o_] = (bars / (B - 1))[:, None]
            x[:, :m, o_ + 1] = np.sin(np.pi * bars / (B - 1))[:, None]
            x[:, :m, o_ + 2] = np.cos(np.pi * bars / (B - 1))[:, None]
            so = spy_o[d][np.isfinite(spy_o[d])]
            mo = np.nan_to_num(np.log(spy_c[d] / (so[0] if len(so) else np.nan))) * 50
            x[:, :m, o_ + 3] = mo[:, None]
            m15 = np.zeros(B)
            m15[3:] = np.nan_to_num(np.log(spy_c[d, 3:] / spy_c[d, :-3])) * 100
            x[:, :m, o_ + 4] = m15[:, None]
            hb = np.nan_to_num(half[d, cols], nan=20.0)
            x[:, :m, o_ + 5] = (hb[None, :] * tod[:, None]) / 10.0
            x[:, :m, o_ + 6] = (np.log(np.nan_to_num(adv[d, cols], nan=1e7) + 1) - 20) / 3
            x[:, :m, o_ + 7] = np.nan_to_num(sig[d, cols], nan=0.02) * 30
            # what followed: the book's own span for a decision at bar b
            nxt = np.full((B, m), np.nan)
            nxt[:B - 2] = od[2:] / od[1:B - 1] - 1.0
            nxt[B - 2] = cd[B - 1] / od[B - 1] - 1.0
            R[d, :, :m] = np.nan_to_num(nxt).astype(np.float32)
            sn = np.zeros(B)
            sn[:B - 2] = spy_o[d, 2:] / spy_o[d, 1:B - 1] - 1.0
            sn[B - 2] = spy_c[d, B - 1] / spy_o[d, B - 1] - 1.0
            spy[d] = np.nan_to_num(sn)
            nb = np.minimum(bars.astype(int) + 1, B - 1)
            rate[d, :, :m] = ((hb[None, :] * tod[nb][:, None] + slip) / 1e4).astype(np.float32)
            no_trade = ~np.isfinite(np.vstack([od[1:], od[-1:]]))           # no trade at the next open
            R[d, :, :m][no_trade] = 0.0
        X[d] = x.astype(np.float16)
        if d % 200 == 0:
            print(f"{d}/{D} {days[d]}", flush=True)
    X.flush()
    for k, a in (("idx", idx), ("R", R), ("rate", rate), ("spy", spy), ("days", days)):
        np.save(OUT / f"{k}.npy", a)
    row = lambda day: int(np.searchsorted(days, day))
    halfyears = [row(y * 10000 + mo * 100 + 1) for y in range(2017, 2027) for mo in (1, 7)]
    c0, c1 = row(CLIMB[0]), row(CLIMB[1] + 1) - 1
    j0, j1 = row(JUDGE[0]), row(JUDGE[1] + 1) - 1
    (OUT / "meta.json").write_text(json.dumps({
        "features": FEATS, "F": F, "D": D, "B": B, "M": M,
        "climb": [c0, c1], "judge": [j0, j1], "exam_start": row(EXAM_START),
        "fits_climb": [t for t in halfyears if c0 <= t <= c1],
        "fits_judge": [t for t in halfyears if j0 <= t <= j1],
        "fits_all": [t for t in halfyears if t < D]}))
    print("done", flush=True)


if __name__ == "__main__":
    main()
