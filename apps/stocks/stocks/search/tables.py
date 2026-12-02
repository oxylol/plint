"""Signal tables on disk: each signal computed once, kept as its daily rank among the universe (float16,
-1..+1), so a composite is a weighted sum of a few arrays and costs milliseconds."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data import Data
from .signals import REGISTRY, compute, xrank

TABLES = Path("/search/tables")


def path(name: str) -> Path:
    return TABLES / f"{name}.npy"


def build(d: Data, names: list[str] | None = None, force: bool = False, say=print) -> list[str]:
    TABLES.mkdir(parents=True, exist_ok=True)
    done = []
    for name in names or list(REGISTRY):
        if path(name).exists() and not force:
            continue
        tic = time.time()
        S = compute(d, name)
        R = xrank(S, d.panel.member).astype(np.float16)
        np.save(path(name), R)
        cover = float(np.isfinite(R[d.climb[0]:d.climb[1] + 1]).sum() / d.panel.member[d.climb[0]:d.climb[1] + 1].sum())
        info = {"name": name, "seconds": round(time.time() - tic, 1), "cover": cover}
        (TABLES / f"{name}.json").write_text(json.dumps(info))
        say(f"table {name}: {info['seconds']}s, covers {cover:.0%} of the climb's universe")
        done.append(name)
    return done


def load(name: str) -> np.ndarray:
    return np.load(path(name), mmap_mode="r")


def available() -> list[str]:
    return sorted(p.stem for p in TABLES.glob("*.npy"))


def composite(weights: dict[str, float], cache: dict | None = None) -> np.ndarray:
    """sum(w * rank) over the signals that have an opinion, divided by the sum of |w| of those that do: a stock
    one signal cannot see is scored by the others. NaN only where none can see it."""
    num = None
    den = None
    for name, w in weights.items():
        if w == 0:
            continue
        R = cache[name] if cache is not None and name in cache else load(name)
        R = np.asarray(R, dtype=np.float32)
        ok = np.isfinite(R)
        part = np.where(ok, R * np.float32(w), 0.0).astype(np.float32)
        cover = ok.astype(np.float32) * np.float32(abs(w))
        num = part if num is None else num + part
        den = cover if den is None else den + cover
    if num is None:
        raise ValueError("no weights")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan).astype(np.float32)
    return out
