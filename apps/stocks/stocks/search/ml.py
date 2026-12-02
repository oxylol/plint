"""A learned ranker over every signal: LightGBM reads all the signal ranks of a stock on an evening and is asked
how it will do against the universe over the next `h` sessions (from the next open, ranked by day).

Walk-forward, as the lab fits: refitted every half year (January and July), each fit seeing only rows whose
outcome was complete before the day it is made (h + 2 sessions of gap), with the last half year before it held
out to choose how many trees. Its scores then enter the climb as one more signal ("ml_h21", "ml_h5").
Settings are the lab's own trees' (learn/trees.py), not tuned here."""
from __future__ import annotations

import json
import time

import numpy as np

from ..learn.dataset import forward, relative
from ..learn.trees import PARAMS
from . import tables
from .data import Data
from .signals import xrank

ROUNDS, PATIENCE = 800, 50
VAL_DAYS = 126
EVERY_NTH_DAY = 3           # training rows from every third evening: outcomes overlap anyway, memory is short


def refit_rows(d: Data, first: int) -> list[int]:
    days = d.panel.days
    out = []
    for t in range(first, d.T):
        m, pm = days[t] // 100 % 100, days[t - 1] // 100 % 100
        if m != pm and m in (1, 7):
            out.append(t)
    return [first] + [t for t in out if t > first]


def build(d: Data, h: int, features: list[str], name: str | None = None, say=print) -> np.ndarray:
    import lightgbm as lgb
    name = name or f"ml_h{h}"
    tic = time.time()
    X = np.stack([np.asarray(tables.load(f)) for f in features], axis=-1)                       # [T, N, F] float16
    y = xrank(relative(forward(d.panel, h), d.panel.member), d.panel.member)
    member = d.panel.member
    first = d.climb[0]
    fits = refit_rows(d, first)
    S = np.full((d.T, d.N), np.nan, dtype=np.float32)
    log = []
    start = 252 + 21                                     # signals need a year of history
    for i, tf in enumerate(fits):
        upto = tf - h - 2                                # the last row whose outcome was known at the fit
        train_days = np.arange(start, upto - VAL_DAYS - h - 2)[::EVERY_NTH_DAY]
        val_days = np.arange(upto - VAL_DAYS, upto + 1)[::EVERY_NTH_DAY]

        def mat(ds):
            m = member[ds] & np.isfinite(y[ds]) & (np.isfinite(X[ds]).sum(-1) >= len(features) // 2)
            return X[ds][m].astype(np.float32), y[ds][m]
        Xt, yt = mat(train_days)
        Xv, yv = mat(val_days)
        params = {**PARAMS, "seed": i}
        probe = lgb.train(params, lgb.Dataset(Xt, yt), ROUNDS, valid_sets=[lgb.Dataset(Xv, yv)],
                          callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        rounds = max(20, int((probe.best_iteration or ROUNDS) * 1.1))
        all_days = np.concatenate([train_days, val_days])
        Xa, ya = mat(all_days)
        model = lgb.train(params, lgb.Dataset(Xa, ya), rounds)
        t_end = fits[i + 1] if i + 1 < len(fits) else d.T
        rows = np.arange(tf, t_end)
        flat = X[rows].reshape(-1, len(features)).astype(np.float32)
        pred = model.predict(flat).reshape(len(rows), d.N).astype(np.float32)
        pred[~member[rows]] = np.nan
        S[rows] = pred
        log.append({"fit_day": int(d.panel.days[tf]), "rows": int(len(ya)), "rounds": rounds})
        say(f"{name}: fit {i + 1} of {len(fits)} ({int(d.panel.days[tf])}): {len(ya)} rows, {rounds} trees, "
            f"{time.time() - tic:.0f}s")
        del Xt, yt, Xv, yv, Xa, ya, probe, model
    R = xrank(S, member).astype(np.float16)
    np.save(tables.path(name), R)
    (tables.TABLES / f"{name}.json").write_text(json.dumps({"name": name, "h": h, "features": features, "fits": log}))
    return R
