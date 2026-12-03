"""What net2 reads about a stock on an evening, as one [T, N, F] table (float16), and what it is trained on.

    50 signal ranks       the search's published signals (search/signals.py), -1..+1, 0 where unknown
    1 has-accounts flag   1 where the company's accounts are known (its earnings yield is)
    20 recent days        the stock's move against the universe on each of the last 20 days, over its usual swing
    5 volume days         how unusual its volume was on each of the last 5 days (log against its quarter)
    6 market figures      the index over 1, 5 and 21 days, the universe's day, how spread out the day was

Every value on row t is computed from rows up to t (the signals pass search/check_leak.py; the rest are lags).
The same code builds a training table for history and the last row for a live evening."""
from __future__ import annotations

import numpy as np

from ..features import lag, rmean, rstd, rsum
from ..search.signals import REGISTRY, compute, xrank
from ..util import quiet

SIGNALS = [s for s in REGISTRY]                          # 50, in registry order
SEQ, VOL, CTX = 20, 5, 6
F = len(SIGNALS) + 1 + SEQ + VOL + CTX


def names() -> list[str]:
    return (SIGNALS + ["has_accounts"] + [f"rel_{k}" for k in range(SEQ)] + [f"vol_{k}" for k in range(VOL)]
            + ["idx_1", "idx_5", "idx_21", "mkt_1", "disp_1", "disp_21"])


def table(d, ranks: dict | None = None, rows: slice | None = None) -> np.ndarray:
    """[T, N, F] float16 for the Data `d` (search.data.Data, history or a live evening). `ranks`: the signal ranks
    if already made (the search's tables); `rows`: only these rows are filled (the rest stay 0)."""
    p, b = d.panel, d.base
    T, N = p.T, p.N
    rows = rows or slice(0, T)
    X = np.zeros((T, N, F), dtype=np.float16)
    member = p.member
    with quiet():
        for i, name in enumerate(SIGNALS):
            R = ranks[name] if ranks is not None and name in ranks else xrank(compute(d, name), member)
            X[rows, :, i] = np.nan_to_num(np.asarray(R[rows], dtype=np.float32)).astype(np.float16)
        ep = ranks["value_ep"] if ranks is not None and "value_ep" in ranks else xrank(compute(d, "value_ep"), member)
        X[rows, :, len(SIGNALS)] = np.isfinite(np.asarray(ep[rows], dtype=np.float32))
        mkt = np.log1p(np.clip(np.nan_to_num(b.mkt), -0.6, 1.5)).astype(np.float32)
        rel = b.lr - mkt[:, None]
        sd = rstd(b.r, 63)
        z = np.clip(np.nan_to_num(rel / np.where(sd > 1e-4, sd, np.nan)), -5, 5).astype(np.float32)
        o = len(SIGNALS) + 1
        for k in range(SEQ):
            X[rows, :, o + k] = (z if k == 0 else lag(z, k))[rows] / 2.0
        o += SEQ
        lv = np.log(np.where(p.v > 0, p.v, np.nan) / rmean(p.v, 63))
        lv = np.clip(np.nan_to_num(lv), -3, 3).astype(np.float32)
        for k in range(VOL):
            X[rows, :, o + k] = (lv if k == 0 else lag(lv, k))[rows] / 2.0
        o += VOL
        idx = np.nan_to_num(np.log1p(np.clip(b.idx, -0.6, 1.5))).astype(np.float32)
        disp = np.nan_to_num(np.nanstd(np.where(member, b.r, np.nan), axis=1)).astype(np.float32)
        ctx = np.stack([idx * 50, rsum(idx[:, None], 5)[:, 0] * 20, rsum(idx[:, None], 21)[:, 0] * 10, mkt * 50,
                        disp * 30, rmean(disp[:, None], 21)[:, 0] * 30], axis=1)
        X[rows, :, o:o + CTX] = np.nan_to_num(ctx[rows])[:, None, :]
    X[rows][~member[rows]] = 0
    return X


def cost_rate(adv: np.ndarray, slip_bps: float = 1.0) -> np.ndarray:
    """What a dollar traded costs at a small size (book.Costs without the push): half the spread by how much
    money trades in the stock, plus the slip. adv: [T, N], known the evening before."""
    half = np.full(adv.shape, 20.0, dtype=np.float32)
    for floor, bps in ((5e6, 8.0), (2e7, 4.0), (5e7, 2.5), (2e8, 1.5), (1e9, 1.0)):
        half = np.where(adv >= floor, bps, half)
    return ((half + slip_bps) / 1e4).astype(np.float32)
