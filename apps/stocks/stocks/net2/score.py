"""Score trained net2 tables with the Rust scorer: the seeds' scores averaged by rank, the book replayed under a
grid of daily holding rules, each scored as Filip chose: the yearly edge over the index after costs plus the
declared bonus per trade.

    python -m stocks.net2.score <climb|judge> <rule json or "grid"> <table.npy> [table.npy ...]   -> JSON on stdout"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np

from ..search.data import Data
from ..search.signals import xrank
from . import BONUS_PER_TRADE_YEAR

GRID = {"k": [5, 10, 15, 20, 30, 40], "max_hold": [None, 1, 2, 3, 5], "hold_frac": [0.02, 0.05, 0.1, 0.2],
        "max_new": [8, 40]}


def rules() -> list[dict]:
    return [{"every": "day", "k": k, "max_hold": mh, "hold_frac": hf, "max_new": mn, "core": 0.0}
            for k, mh, hf, mn in itertools.product(*GRID.values())]


def ensemble(paths: list[str], member: np.ndarray) -> np.ndarray:
    parts = [xrank(np.load(p).astype(np.float32), member) for p in paths]
    with np.errstate(invalid="ignore"):
        S = np.nanmean(np.stack(parts), axis=0) if len(parts) > 1 else parts[0]
    return np.ascontiguousarray(S, dtype=np.float32)


def score(r: dict) -> float:
    years = r["days"] / 252.0
    return r["vs_index_ann"] + BONUS_PER_TRADE_YEAR * r["fills"] / years


def main(stretch: str, rule: str, paths: list[str]) -> None:
    import stocks_scorer
    d = Data()
    m = stocks_scorer.Market(str(d.dir))
    t0, t1 = d.climb if stretch == "climb" else d.judge
    S = ensemble(paths, d.panel.member)
    grid = rules() if rule == "grid" else [json.loads(rule)]
    res = m.many([S], [{"s": 0, "t0": t0, "t1": t1, **g} for g in grid])
    rows = []
    for g, r in zip(grid, res):
        rows.append({"rule": g, "score": score(r), "vs_index_ann": r["vs_index_ann"], "trades_year": r["fills"] / (r["days"] / 252),
                     "ret_ann": r["ret_ann"], "index_ann": r["index_ann"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
                     "turnover": r["turnover"], "cost_drag": r["cost_drag"]})
    rows.sort(key=lambda x: -x["score"])
    print(json.dumps({"stretch": stretch, "best": rows[0], "top": rows[:5], "n_rules": len(rows)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
