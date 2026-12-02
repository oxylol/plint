"""The leak check for every signal: computed on the market cut off at the close of a day, its row for that day
must equal the same row computed with the whole future present. A signal that fails has looked ahead.

    python -m stocks.search.check_leak [signal ...]"""
from __future__ import annotations

import sys

import numpy as np

from .data import Data
from .signals import REGISTRY, compute


def check(d: Data, names: list[str], rows: list[int]) -> list[str]:
    bad = []
    for name in names:
        full = compute(d, name)
        worst = 0.0
        for t in rows:
            cut = compute(d.upto(t), name)[-1]
            a, b = full[t], cut
            same_nan = np.array_equal(np.isfinite(a), np.isfinite(b))
            ok = np.isfinite(a) & np.isfinite(b)
            diff = float(np.max(np.abs(a[ok] - b[ok]) / (1e-6 + np.abs(a[ok])))) if ok.any() else 0.0
            worst = max(worst, diff)
            if not same_nan or diff > 1e-4:
                bad.append(f"{name} row {t}: {'different gaps' if not same_nan else f'differs by {diff:.2e}'}")
                break
        print(f"{name:16} {'LEAK' if bad and bad[-1].startswith(name) else 'ok':4} worst {worst:.1e}", flush=True)
    return bad


if __name__ == "__main__":
    d = Data()
    t0, t1 = d.climb
    rows = [t0 + 40, (t0 + t1) // 2, t1, d.judge[1]]
    names = sys.argv[1:] or list(REGISTRY)
    bad = check(d, names, rows)
    print("leaks:", bad or "none")
    sys.exit(1 if bad else 0)
