"""A found model, live code against the search: its score table from the lab's own model class (the code that
runs each evening) must equal the table the search scored, and the lab's Python backtest of it must equal
the Rust scorer's, over the judge stretch.

    python -m stocks.search.check_found <spec.json>"""
from __future__ import annotations

import json
import sys

import numpy as np

from .. import backtest
from ..models import Env
from ..models.found import Found
from ..portfolio import TopK
from . import tables
from .data import Data


def main(path: str) -> None:
    spec = json.loads(open(path).read())
    d = Data()
    t0, t1 = d.judge
    cls = type("Probe", (Found,), {"id": spec["id"], "title": "", "what": "", "spec": spec, "top": TopK(**spec["rule"])})
    model = cls()
    env = Env(index=d.index, cash=d.meta["cash"])
    env.events = type("E", (), {"dir": d.cache / "events"})()
    env.cache["accounts_dir"] = d.fund_dir
    model.prepare(d.panel, env)
    want = tables.composite(spec["w"], {s: np.asarray(tables.load(s), dtype=np.float32) for s in spec["w"]})
    a, b = model.S[t0:t1 + 1], want[t0:t1 + 1]
    same = np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], atol=1e-6)
    print("score table equals the search's:", same, "max diff", float(np.nanmax(np.abs(a - b))))
    import stocks_scorer
    m = stocks_scorer.Market(str(d.dir))
    rust = m.topk(np.ascontiguousarray(model.S), t0, t1, equity=True, **spec["rule"])
    gone = frozenset(s for s, g in zip(d.panel.syms, np.load(d.dir / "gone.npy")) if g)
    env.scores[spec["id"]] = model.S
    from ..book import Costs
    rate = Costs.rate
    Costs.rate = lambda self, t, j, usd: float(rate(self, t, j, usd))      # the book in double precision
    out = backtest.run(d.panel, [model], env, t0, t1, d.meta["start_cash"], d.meta["slip_bps"], d.meta["impact"],
                       prepare=False, bought_out=gone)
    py = np.array(out[spec["id"]].record.equity)
    worst = float(np.max(np.abs(py / rust["equity"] - 1)))
    print(f"python {py[-1]:.4f} rust {rust['equity'][-1]:.4f} worst day {worst:.2e}")
    sys.exit(0 if same and worst < 1e-8 else 1)


if __name__ == "__main__":
    main(sys.argv[1])
