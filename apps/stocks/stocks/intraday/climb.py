"""The day trader's rule search: a version is a weighted blend of the signal ranks (signals.py) plus a holding rule;
the beam climb of the model search (search/climb.py), on the same climb stretch, scored by the Rust day-trader
book (scorer/src/intraday.rs): the yearly edge over the index held through each session, after costs (Filip's
score, 2026-12-03). It stops when an iteration lifts the beam's average by under 0.05 points.

Only the climb stretch is scored here; judge.py looks at the judge stretch afterwards.

    python -m stocks.intraday.climb <run>"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ..search import CLIMB
from .signals import NAMES, OUT as SIGNALS

PANEL = Path("/search/intraday/panel")
RUNS = Path("/search/intraday/runs")
STOP = 0.0005
BEAM = 10
STEPS = (0.5, 2.0 / 3.0, 1.5, 2.0)
ADDS = (-1.0, -0.5, 0.5, 1.0)
RULE = {"k": 5, "hold_frac": 0.10, "max_new": 5, "max_hold": None, "first": 0, "last_new": 70}
GRID = {"k": [1, 2, 3, 5, 8, 10, 15, 20], "hold_frac": [0.02, 0.05, 0.10, 0.20, 0.30, 0.50],
        "max_new": [1, 2, 3, 5, 10, 20], "max_hold": [None, 1, 2, 3, 6, 12, 24],
        "first": [0, 1, 3, 6, 12], "last_new": [36, 60, 70, 74, 76]}
# published intraday ideas the beam also starts from, written before any figure
PRIORS = {
    "short-term reversal (Heston, Korajczyk & Sadka 2010)": {"rev1": 1.0, "rev3": 1.0},
    "intraday momentum (Gao, Han, Li & Zhou 2018)": {"first30": 1.0, "mom_open": 1.0},
    "back to VWAP": {"vwap": 1.0},
    "gap fade": {"gap": -1.0},
    "volume-confirmed moves": {"surge_dir": 1.0, "mom_open": 1.0},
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
        i = values.index(cur) if cur in values else None
        near = values if i is None else values[max(0, i - 1):i] + values[i + 1:i + 2]
        for v in near:
            r = {**rule, p: v}
            if r["first"] > r["last_new"]:
                continue
            out.append((f"{p}={v}", {"w": w, "rule": r}))
    return out


class Climb:
    def __init__(self, name: str, signals: list[str] | None = None, say=print):
        import stocks_scorer
        self.say = say
        self.signals = signals or NAMES
        tabs = [np.load(SIGNALS / f"{s}.npy") for s in self.signals]
        self.m = stocks_scorer.Intraday(str(PANEL), tabs)
        del tabs
        self.d0, self.d1 = self.m.window(*CLIMB)
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen: dict[str, dict] = {}
        log = self.dir / "tried.jsonl"
        if log.exists():
            for line in log.read_text().splitlines():
                r = json.loads(line)
                self.seen[r["key"]] = r
        self.log = open(log, "a")
        self.tried = len(self.seen)

    def weights(self, w: dict) -> list[float]:
        return [float(w.get(s, 0.0)) for s in self.signals]

    def score(self, cands: list[tuple[str, dict]]) -> list[dict]:
        uniq: dict[str, tuple[str, dict]] = {}
        for why, c in cands:
            k = key(c)
            if k not in self.seen:
                uniq.setdefault(k, (why, c))
        items = list(uniq.items())
        for at in range(0, len(items), 400):
            chunk = items[at:at + 400]
            jobs = [{"w": self.weights(c["w"]), "d0": self.d0, "d1": self.d1, **c["rule"]} for _, (_, c) in chunk]
            for (k, (why, c)), r in zip(chunk, self.m.many([], jobs)):
                rec = {"key": k, "why": why, "cfg": c, "score": r["vs_index_ann"],
                       **{f: r[f] for f in ("ret_ann", "index_ann", "sharpe", "max_dd", "turnover", "cost_drag",
                                            "trades_day", "bars_held", "days_traded", "mean_positions")}}
                self.seen[k] = rec
                self.log.write(json.dumps(rec) + "\n")
                self.tried += 1
        self.log.flush()
        return [self.seen[key(c)] for _, c in cands]

    def starts(self) -> list[tuple[str, dict]]:
        out = [(f"{s} x{sign:+.0f}", {"w": {s: sign}, "rule": dict(RULE)}) for s in self.signals for sign in (1.0, -1.0)]
        out += [(f"start: {n}", {"w": w, "rule": dict(RULE)}) for n, w in PRIORS.items()]
        return out

    def beam(self, width: int = BEAM, max_iter: int = 300) -> list[dict]:
        path = self.dir / "iterations.json"
        steps = json.loads(path.read_text()) if path.exists() else []
        if steps:
            beam = [self.seen[k] for k in steps[-1]["beam"]]
        else:
            self.score(self.starts())
            beam = sorted(self.seen.values(), key=lambda r: -r["score"])[:width]
            steps = [self._step(1, beam, None)]
            path.write_text(json.dumps(steps, indent=1))
            self.say(f"iteration 1: best {beam[0]['score']:+.2%} ({beam[0]['why']}), beam average {steps[0]['beam_mean']:+.2%}")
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
            step = self._step(len(steps) + 1, beam, steps[-1]["beam_mean"])
            steps.append(step)
            path.write_text(json.dumps(steps, indent=1))
            self.say(f"iteration {step['iteration']}: best {step['score']:+.2%} ({step['why']}; {step['trades_day']:.1f} "
                     f"trades a day), beam average {step['beam_mean']:+.2%} (+{step['gain'] * 100:.3f} pt); "
                     f"{self.tried - before} new in {time.time() - tic:.0f}s, {self.tried} so far")
            if step["gain"] < STOP:
                self.say(f"the beam rose less than {STOP * 100:.2f} points: the climb stops")
                break
        return steps

    def _step(self, n: int, beam: list[dict], mean_before: float | None) -> dict:
        mean = float(np.mean([r["score"] for r in beam]))
        return {**beam[0], "iteration": n, "beam": [r["key"] for r in beam], "beam_mean": mean,
                "gain": None if mean_before is None else mean - mean_before, "tried": self.tried}


def main(run: str) -> None:
    say = lambda t: print(f"{time.strftime('%H:%M:%S')}  {t}", flush=True)
    Climb(run, say=say).beam()


if __name__ == "__main__":
    main(sys.argv[1])
