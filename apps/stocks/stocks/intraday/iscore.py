"""Score day-trader network tables with the Rust book: each seed's scores ranked per bar, the ranks averaged, the
average ranked again into the scorer's u8 table, the book replayed under a grid of holding rules; each scored as
Filip chose (the yearly edge over the index held through the session, after costs).

    python -m stocks.intraday.iscore <climb|judge> <rule json or "grid"> <table.npy> [table.npy ...]  -> JSON"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from ..search import CLIMB, JUDGE
from .signals import rank_u8

PANEL = Path("/search/intraday/panel")
NET = Path("/search/intraday/net")
GRID = {"k": [2, 3, 5, 10], "hold_frac": [0.05, 0.10, 0.30], "max_new": [2, 5, 10], "max_hold": [None, 3, 12],
        "first": [0], "last_new": [70, 76]}


def rules() -> list[dict]:
    return [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def table(paths: list[str], window: tuple[int, int]) -> np.ndarray:
    """The seeds' scores [D, B, M] averaged by rank, as the scorer's u8 table [D, B, N] (rows outside the window
    left empty)."""
    idx = np.load(NET / "idx.npy")
    member = np.load(PANEL / "member.npy")
    D, N = member.shape
    d0, d1 = window
    acc = None
    for p in paths:
        s = np.load(p, mmap_mode="r")
        full = np.full((d1 - d0 + 1, 78, N), np.nan, dtype=np.float32)
        for d in range(d0, d1 + 1):
            cols = idx[d]
            ok = cols >= 0
            full[d - d0][:, cols[ok]] = s[d][:, ok]
        r = rank_u8(full, member[d0:d1 + 1]).astype(np.float32)
        r[r == 255] = np.nan
        acc = r if acc is None else acc + r
    out = np.full((D, 78, N), 255, dtype=np.uint8)
    out[d0:d1 + 1] = rank_u8(acc / len(paths), member[d0:d1 + 1])
    return out


def main(stretch: str, rule: str, paths: list[str]) -> None:
    import stocks_scorer
    m = stocks_scorer.Intraday(str(PANEL))
    d0, d1 = m.window(*(CLIMB if stretch == "climb" else JUDGE))
    T = table(paths, (d0, d1))
    grid = rules() if rule == "grid" else [json.loads(rule)]
    res = m.many([T], [{"s": 0, "d0": d0, "d1": d1, **g} for g in grid])
    rows = [{"rule": g, "score": r["vs_index_ann"], "vs_index_ann": r["vs_index_ann"], "ret_ann": r["ret_ann"],
             "index_ann": r["index_ann"], "trades_day": r["trades_day"], "bars_held": r["bars_held"],
             "sharpe": r["sharpe"], "max_dd": r["max_dd"], "turnover": r["turnover"], "cost_drag": r["cost_drag"]}
            for g, r in zip(grid, res)]
    rows.sort(key=lambda x: -x["score"])
    print(json.dumps({"stretch": stretch, "best": rows[0], "top": rows[:5], "n_rules": len(rows)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
