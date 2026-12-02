"""The climb: a model is a weighted blend of signal ranks plus a holding rule. The search keeps a beam of the
BEAM best models found so far; each iteration tries every small change to each of them (add a signal,
reweigh one, drop one, change one part of the rule), scores them all on the climb stretch with the Rust
scorer, and keeps the BEAM best of old and new. An iteration's gain is how much it lifted the beam's average
score; the climb stops when that is under STOP (0.05 points a year against the index, Filip's rule).

The first version moved only the single best model and stopped after two iterations (every addition to
the best single signal made it worse): too short-sighted to find a blend. Kept as run "main" for the report.

Only the climb stretch is read here. The judge stretch is not computed until the climb has ended
(`judge.py`), so nothing seen there can steer what is tried."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import tables

STOP = 0.0005                   # 0.05 points a year
RUNS = Path("/search/runs")

RULES = {
    "month": {"every": "month", "k": 40, "hold_frac": 0.30, "max_new": 40, "max_hold": None, "core": 0.0},
    "week": {"every": "week", "k": 40, "hold_frac": 0.30, "max_new": 20, "max_hold": None, "core": 0.0},
    "day": {"every": "day", "k": 40, "hold_frac": 0.20, "max_new": 8, "max_hold": None, "core": 0.0},
}
GRID = {
    "every": ["day", "week", "month"],
    "k": [10, 15, 20, 30, 40, 60, 80, 120],
    "hold_frac": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70],
    "max_new": [2, 4, 8, 12, 20, 40, 120],
    "max_hold": [None, 5, 10, 21, 63, 126],
    "core": [0.0, 0.25, 0.5],
}
STEPS = (0.5, 2.0 / 3.0, 1.5, 2.0)
ADDS = (0.25, 0.5, 1.0)
BEAM = 10
# published blends the beam also starts from (each signal at the same weight, re-picked monthly)
PRIORS = {
    "value+momentum+profitability (Novy-Marx & Velikov 2016)": ["value_bm", "mom_12_1", "prof_gpa"],
    "quality (Asness, Frazzini & Pedersen 2019)": ["prof_cfoa", "prof_op_rd", "safety", "fscore", "accruals"],
    "value+momentum+quality": ["value_ep", "value_cfp", "mom_12_1_vol", "resid_mom", "prof_cfoa", "prof_op_rd", "issuance"],
}


def key(cfg: dict) -> str:
    return json.dumps({"w": {k: round(v, 4) for k, v in sorted(cfg["w"].items()) if v}, "rule": cfg["rule"]},
                      sort_keys=True)


def neighbours(cfg: dict, signals: list[str]) -> list[tuple[str, dict]]:
    w, rule = cfg["w"], cfg["rule"]
    mean_w = float(np.mean([abs(v) for v in w.values()])) if w else 1.0
    out = []
    for s in signals:
        if s not in w:
            for f in ADDS:
                out.append((f"add {s} x{f}", {"w": {**w, s: round(mean_w * f, 4)}, "rule": rule}))
    for s, v in w.items():
        for f in STEPS:
            out.append((f"{s} x{f:.2f}", {"w": {**w, s: round(v * f, 4)}, "rule": rule}))
        if len(w) > 1:
            out.append((f"drop {s}", {"w": {k: x for k, x in w.items() if k != s}, "rule": rule}))
    for p, values in GRID.items():
        cur = rule[p]
        if cur in values:
            i = values.index(cur)
            near = values[max(0, i - 1):i] + values[i + 1:i + 2] if p != "every" else [v for v in values if v != cur]
        else:
            near = values
        for v in near:
            r = {**rule, p: v}
            if r["every"] == "month" and r["max_hold"] is not None and r["max_hold"] < 21:
                continue
            out.append((f"{p}={v}", {"w": w, "rule": r}))
    return out


class Climb:
    def __init__(self, market, d, name: str, signals: list[str], say=print):
        self.m, self.d, self.say = market, d, say
        self.t0, self.t1 = d.climb
        self.signals = signals
        self.cache = {s: np.asarray(tables.load(s)[self.t0:self.t1 + 1], dtype=np.float32) for s in signals}
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen: dict[str, dict] = {}
        log = self.dir / "tried.jsonl"
        if log.exists():                                # a stopped run picks up where it was
            for line in log.read_text().splitlines():
                r = json.loads(line)
                self.seen[r["key"]] = r
        self.log = open(log, "a")
        self.tried = len(self.seen)

    def table(self, w: dict) -> np.ndarray:
        """The blend's [T, N] table, filled on the climb's rows only (the scorer reads no others)."""
        S = np.full((self.d.T, self.d.N), np.nan, dtype=np.float32)
        S[self.t0:self.t1 + 1] = tables.composite(w, self.cache)
        return S

    def score(self, cands: list[tuple[str, dict]]) -> list[dict]:
        todo = [(why, c) for why, c in cands if key(c) not in self.seen]
        uniq: dict[str, tuple[str, dict]] = {}
        for why, c in todo:
            uniq.setdefault(key(c), (why, c))
        # one table per distinct blend, many rules on it
        by_w: dict[str, list] = {}
        for k, (why, c) in uniq.items():
            by_w.setdefault(json.dumps(sorted(c["w"].items())), []).append((k, why, c))
        groups = list(by_w.values())
        for at in range(0, len(groups), 8):             # eight blends in memory at a time
            chunk = groups[at:at + 8]
            tabs = [self.table(g[0][2]["w"]) for g in chunk]
            jobs, meta = [], []
            for i, g in enumerate(chunk):
                for k, why, c in g:
                    jobs.append({"s": i, "t0": self.t0, "t1": self.t1, **c["rule"]})
                    meta.append((k, why, c))
            res = self.m.many(tabs, jobs)
            for (k, why, c), r in zip(meta, res):
                rec = {"key": k, "why": why, "cfg": c, "score": r["vs_index_ann"],
                       **{f: r[f] for f in ("ret_ann", "index_ann", "sharpe", "ir", "max_dd", "turnover",
                                            "cost_drag", "mean_positions")}}
                self.seen[k] = rec
                self.log.write(json.dumps(rec) + "\n")
                self.tried += 1
        self.log.flush()
        return [self.seen[key(c)] for _, c in cands]

    def singles(self) -> dict:
        cands = [(f"{s} / {rn}", {"w": {s: 1.0}, "rule": dict(r)}) for s in self.signals for rn, r in RULES.items()]
        res = self.score(cands)
        return max(res, key=lambda r: r["score"])

    def run(self, start: dict | None = None, max_iter: int = 200) -> list[dict]:
        """The single-model climb (the first version, run "main")."""
        path = self.dir / "iterations.json"
        steps = json.loads(path.read_text()) if path.exists() else []
        if steps:
            best = steps[-1]
        else:
            best = start or self.singles()
            best = {**best, "iteration": 1, "gain": None, "tried": self.tried}
            steps = [best]
            self.say(f"iteration 1: {best['why']}: {best['score']:+.2%} a year against the index ({self.tried} tried)")
        while len(steps) < max_iter:
            tic = time.time()
            res = self.score(neighbours(best["cfg"], self.signals))
            top = max(res, key=lambda r: r["score"])
            gain = top["score"] - best["score"]
            if gain <= 0:
                self.say(f"iteration {len(steps) + 1}: no change helps; best stays {best['score']:+.2%}")
                break
            best = {**top, "iteration": len(steps) + 1, "gain": gain, "tried": self.tried}
            steps.append(best)
            path.write_text(json.dumps(steps, indent=1))
            self.say(f"iteration {best['iteration']}: {top['why']}: {top['score']:+.2%} (+{gain * 100:.3f} pt, "
                     f"{len(res)} tried in {time.time() - tic:.0f}s, {self.tried} so far)")
            if gain < STOP:
                self.say(f"gain under {STOP * 100:.2f} points: the climb stops")
                break
        path.write_text(json.dumps(steps, indent=1))
        return steps

    def beam(self, width: int = BEAM, max_iter: int = 300) -> list[dict]:
        path = self.dir / "iterations.json"
        steps = json.loads(path.read_text()) if path.exists() else []
        if steps:
            beam = [self.seen[k] for k in steps[-1]["beam"]]
        else:
            self.singles()
            priors = [(f"start: {name} / {rn}", {"w": {s: 1.0 for s in sigs}, "rule": dict(r)})
                      for name, sigs in PRIORS.items() for rn, r in RULES.items()]
            self.score(priors)
            beam = sorted(self.seen.values(), key=lambda r: -r["score"])[:width]
            steps = [self._step(1, beam, None)]
            path.write_text(json.dumps(steps, indent=1))
        while len(steps) < max_iter:
            tic = time.time()
            cands = [c for r in beam for c in neighbours(r["cfg"], self.signals)]
            before = self.tried
            self.score(cands)
            pool = {r["key"]: r for r in beam}
            for _, c in cands:
                r = self.seen[key(c)]
                pool[r["key"]] = r
            beam = sorted(pool.values(), key=lambda r: -r["score"])[:width]
            mean_before = steps[-1]["beam_mean"]
            step = self._step(len(steps) + 1, beam, mean_before)
            steps.append(step)
            path.write_text(json.dumps(steps, indent=1))
            self.say(f"iteration {step['iteration']}: best {step['score']:+.2%} ({step['why']}), beam average "
                     f"{step['beam_mean']:+.2%} (+{step['gain'] * 100:.3f} pt); {self.tried - before} new in "
                     f"{time.time() - tic:.0f}s, {self.tried} so far")
            if step["gain"] < STOP:
                self.say(f"the beam rose less than {STOP * 100:.2f} points: the climb stops")
                break
        return steps

    def _step(self, n: int, beam: list[dict], mean_before: float | None) -> dict:
        mean = float(np.mean([r["score"] for r in beam]))
        top = beam[0]
        return {**top, "iteration": n, "beam": [r["key"] for r in beam], "beam_mean": mean,
                "gain": None if mean_before is None else mean - mean_before, "tried": self.tried}
