"""The yardstick for the Rust scorer: a few models replayed by the lab's own Python backtest, their score tables
and equity curves written next to the panel export, so the scorer can be checked against them to the cent."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .. import backtest
from ..config import Config
from ..models import Env
from ..models.learned import Trees
from ..models.rules import Index, Momentum, Reversal
from ..pipeline import Lab
from ..research import full_panel
from . import CLIMB


def aligned_scores(cache: Path, name: str, panel) -> np.ndarray | None:
    """A cached walk-forward score table, put onto this panel's days and symbols."""
    meta = json.loads((cache / "table" / "meta.json").read_text())
    days = np.load(cache / "table" / "days.npy")
    hits = sorted((cache / "scores").glob(f"{name}_*.npy"))
    if not hits:
        return None
    S0 = np.load(hits[0])
    out = np.full((panel.T, panel.N), np.nan, dtype=np.float32)
    rows = {int(d): i for i, d in enumerate(days)}
    ti = [(t, rows[int(d)]) for t, d in enumerate(panel.days) if int(d) in rows]
    cols = [(j, panel.ix[s]) for j, s in enumerate(meta["syms"]) if s in panel.ix]
    a, b = np.array([x for x, _ in ti]), np.array([y for _, y in ti])
    jn, jo = np.array([y for _, y in cols]), np.array([x for x, _ in cols])
    out[np.ix_(a, jn)] = S0[np.ix_(b, jo)]
    return out


def main(out: Path, f64: bool = False) -> None:
    if f64:     # the book in double precision: NumPy 2 lets a float32 cost rate turn the cash into float32
        from ..book import Costs
        rate = Costs.rate
        Costs.rate = lambda self, t, j, usd: float(rate(self, t, j, usd))
    lab = Lab(Config.from_env())
    cfg = lab.cfg
    panel = full_panel(lab)
    env = Env(index=cfg.index_symbol, cash=cfg.cash_symbol, names=lab.assets.names(),
              events=None if lab.events.empty() else lab.events)
    trees = None        # the cached walk-forward tables were made on an older symbol list: not used here
    if trees is not None:
        env.scores["trees"] = trees
    t0 = int(np.searchsorted(panel.days, CLIMB[0]))
    t1 = int(np.searchsorted(panel.days, CLIMB[1], side="right")) - 1
    models = [Index(), Momentum(), Reversal()] + ([Trees()] if trees is not None else [])
    gone = frozenset(lab.assets.gone())
    out.mkdir(parents=True, exist_ok=True)
    stats = {"t0": t0, "t1": t1, "models": {}}
    for m in models:
        tic = time.time()
        res = backtest.run(panel, [m], env, t0, t1, cfg.start_cash, cfg.slip_bps, cfg.impact_coef, bought_out=gone)
        took = time.time() - tic
        o = res[m.id]
        rec = o.record
        np.save(out / f"{m.id}_equity.npy", np.array(rec.equity, dtype=np.float64))
        np.save(out / f"{m.id}_npos.npy", np.array(rec.n_pos, dtype=np.int32))
        np.save(out / f"{m.id}_traded.npy", np.array(rec.traded, dtype=np.float64))
        if hasattr(m, "S"):
            np.save(out / f"{m.id}_S.npy", np.ascontiguousarray(m.S, dtype=np.float32))
        stats["models"][m.id] = {"seconds": took, "final": float(rec.equity[-1]), "fills": len(rec.book.fills),
                                 "cash_type": type(rec.book.cash).__name__, "costs": float(rec.book.costs)}
        print(m.id, f"{took:.1f}s", rec.equity[-1], len(rec.book.fills), type(rec.book.cash).__name__, flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/search/ref"), "--f64" in sys.argv)
