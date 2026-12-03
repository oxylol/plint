"""The training data for the PC: net2's inputs and what followed, as plain .npy files in one folder.

    X.npy       [T, N, F] float16   features.table
    R1.npy      [T, N] float32      open after day t to the open a day later (learn.dataset.forward)
    R5.npy      [T, N] float32      the same over five days
    idx1/5.npy  [T] float32         the index over the same spans
    cost.npy    [T, N] float32      what a dollar traded costs (features.cost_rate)
    member.npy  [T, N] uint8        the universe
    days.npy    [T] int32

    python -m stocks.net2.export /search/net2/data"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ..learn.dataset import forward
from ..search import tables
from ..search.data import Data
from . import features


def main(out: Path) -> None:
    tic = time.time()
    d = Data()
    out.mkdir(parents=True, exist_ok=True)
    ranks = {s: tables.load(s) for s in features.SIGNALS}
    X = features.table(d, ranks)
    np.save(out / "X.npy", X)
    del X
    p = d.panel
    j = p.ix[d.index]
    for h in (1, 5):
        R = forward(p, h)
        np.save(out / f"R{h}.npy", np.nan_to_num(R).astype(np.float32))
        np.save(out / f"idx{h}.npy", np.nan_to_num(R[:, j]).astype(np.float32))
    adv = np.load(d.dir / "adv.npy")
    np.save(out / "cost.npy", features.cost_rate(np.nan_to_num(adv), d.meta["slip_bps"]))
    np.save(out / "member.npy", p.member.astype(np.uint8))
    np.save(out / "days.npy", p.days.astype(np.int32))
    (out / "meta.json").write_text(json.dumps({"features": features.names(), "T": p.T, "N": p.N,
                                               "syms": p.syms, "climb": list(d.climb), "judge": list(d.judge)}))
    print(f"net2 data: {p.T} days x {p.N} stocks x {features.F} figures in {time.time() - tic:.0f}s -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/search/net2/data"))
