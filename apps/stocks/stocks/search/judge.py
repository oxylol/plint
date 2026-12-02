"""After the climb: every iteration's best scored on the judge stretch (2023-07 .. 2025-05), which the climb never
read; the two books picked by the rule written down before (`.scratch/spec-stocks-search.md`); and, once, the
exam (2025-05-14 on) for those books."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import tables
from .climb import RUNS

EXAM_COUNT = Path("/search/exam_runs.json")
TIE = 0.005


def _table(d, w: dict, t0: int, t1: int) -> np.ndarray:
    cache = {s: np.asarray(tables.load(s)[t0:t1 + 1]) for s in w}
    S = np.full((d.T, d.N), np.nan, dtype=np.float32)
    S[t0:t1 + 1] = tables.composite(w, cache)
    return S


def score_cfgs(m, d, cfgs: list[dict], t0: int, t1: int, fx_bps: float) -> list[dict]:
    tabs = [_table(d, c["w"], t0, t1) for c in cfgs]
    jobs = []
    for i, c in enumerate(cfgs):
        for extra in ({}, {"cost_scale": 2.0}, {"extra_bps": fx_bps}):
            jobs.append({"s": i, "t0": t0, "t1": t1, **c["rule"], **extra, "equity": not extra})
    res = m.many(tabs, jobs)
    out = []
    for i in range(len(cfgs)):
        base, x2, fx = res[3 * i:3 * i + 3]
        out.append({"score": base["vs_index_ann"], "x2": x2["vs_index_ann"], "fx": fx["vs_index_ann"],
                    "ret_ann": base["ret_ann"], "index_ann": base["index_ann"], "sharpe": base["sharpe"],
                    "max_dd": base["max_dd"], "turnover": base["turnover"], "cost_drag": base["cost_drag"],
                    "equity": base["equity"]})
    return out


def bootstrap(equity: np.ndarray, index_eq: np.ndarray, n: int = 2000, block: int = 21) -> tuple[float, float]:
    """The lab's 90 % range for the yearly edge (metrics.bootstrap_ci), in the same terms."""
    from ..metrics import bootstrap_ci
    r, ri = equity[1:] / equity[:-1] - 1, index_eq[1:] / index_eq[:-1] - 1
    lo, hi = bootstrap_ci(np.log1p(r) - np.log1p(ri), n, block)
    ia = (index_eq[-1] / index_eq[0]) ** (252 / (len(index_eq) - 1)) - 1
    return float((1 + ia) * np.expm1(lo)), float((1 + ia) * np.expm1(hi))


def judge(m, d, run: str, say=print) -> dict:
    steps = json.loads((RUNS / run / "iterations.json").read_text())
    t0, t1 = d.judge
    fx = d.meta["fx_fee_bps"]
    res = score_cfgs(m, d, [s["cfg"] for s in steps], t0, t1, fx)
    ix = m.index(t0, t1)["equity"]
    rows = []
    for s, r in zip(steps, res):
        lo, hi = bootstrap(r["equity"], ix)
        rows.append({"iteration": s["iteration"], "why": s["why"], "cfg": s["cfg"], "climb": s["score"],
                     "gain": s["gain"], "tried": s["tried"], "judge": r["score"], "judge_ci": [lo, hi],
                     **{f"judge_{k}": r[k] for k in ("x2", "fx", "ret_ann", "index_ann", "sharpe", "max_dd", "turnover", "cost_drag")}})
        say(f"iteration {s['iteration']:3}: climb {s['score']:+.2%}  judge {r['score']:+.2%} ({lo:+.1%}..{hi:+.1%})  {s['why']}")
    best = max(r["judge"] for r in rows)
    book1 = next(r for r in rows if r["judge"] >= best - TIE)
    book2 = rows[-1] if rows[-1]["iteration"] != book1["iteration"] else None
    out = {"run": run, "judge_rows": [int(t0), int(t1)], "rows": rows, "book1": book1["iteration"],
           "book2": book2["iteration"] if book2 else None}
    (RUNS / run / "judge.json").write_text(json.dumps(out, indent=1))
    return out


def exam(m, d, run: str, say=print) -> dict:
    """Once. Counted: a second run is printed as such in every figure that comes from it."""
    j = json.loads((RUNS / run / "judge.json").read_text())
    t0, t1 = d.exam
    picks = [r for r in j["rows"] if r["iteration"] in (j["book1"], j["book2"])]
    res = score_cfgs(m, d, [r["cfg"] for r in picks], t0, t1, d.meta["fx_fee_bps"])
    ix = m.index(t0, t1)
    # counted once the figures exist and before any is shown
    count = (json.loads(EXAM_COUNT.read_text())["runs"] if EXAM_COUNT.exists() else 0) + 1
    EXAM_COUNT.write_text(json.dumps({"runs": count}))
    out = {"run_number": count, "from": int(d.panel.days[t0]), "to": int(d.panel.days[t1]),
           "index_ann": ix["ret_ann"], "books": []}
    for r, e in zip(picks, res):
        lo, hi = bootstrap(e["equity"], ix["equity"])
        book = {"iteration": r["iteration"], "cfg": r["cfg"], "exam": e["score"], "exam_ci": [lo, hi],
                **{f"exam_{k}": e[k] for k in ("x2", "fx", "ret_ann", "sharpe", "max_dd", "turnover", "cost_drag")}}
        out["books"].append(book)
        say(f"exam (run {count}): iteration {r['iteration']}: {e['score']:+.2%} a year against the index "
            f"({lo:+.1%}..{hi:+.1%}); index {ix['ret_ann']:+.1%} a year")
    (RUNS / run / f"exam_{count}.json").write_text(json.dumps(out, indent=1))
    return out
