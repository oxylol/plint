"""Each signal's ranking skill on the climb stretch: the daily rank correlation with what followed over 5 and 21
sessions (from the next open, against the universe's average), its Newey-West t, and its single-signal book.
For the report; the climb itself does not read it."""
from __future__ import annotations

import json

import numpy as np

from ..learn.dataset import forward, relative
from ..ledger import nw_t
from . import tables
from .climb import RUNS


def run(m, d, say=print) -> list[dict]:
    t0, t1 = d.climb
    fwd = {h: np.ascontiguousarray(relative(forward(d.panel, h), d.panel.member), dtype=np.float32) for h in (5, 21)}
    out = []
    for name in tables.available():
        S = np.ascontiguousarray(np.asarray(tables.load(name), dtype=np.float32))
        row = {"signal": name}
        for h, R in fwd.items():
            ic = m.ic(S, R, t0, t1)
            mean, _se, t, n = nw_t(ic, h - 1)
            row[f"ic{h}"], row[f"t{h}"] = mean, t
        meta = tables.TABLES / f"{name}.json"
        row["cover"] = json.loads(meta.read_text()).get("cover") if meta.exists() else None
        out.append(row)
        say(f"{name:16} IC5 {row['ic5']:+.4f} (t {row['t5']:+.1f})  IC21 {row['ic21']:+.4f} (t {row['t21']:+.1f})")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "ic_climb.json").write_text(json.dumps(out, indent=1))
    return out
