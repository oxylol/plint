"""The judge stretch for the day trader: every iteration's best version of the rule climb scored on 2023-07-01 to
2025-05-13 (which the climb never saw), then, with the network's judge (inet.py judge) when it is there, the one
that did best becomes the pick: "both, best one wins" (Filip, 2026-12-03).

    python -m stocks.intraday.judge <rule run> [<network run>]     -> /search/intraday/pick.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..search import JUDGE
from .climb import PANEL, RUNS, Climb

NETRUNS = Path("/search/intraday/netruns/runs")


def rules(run: str) -> list[dict]:
    c = Climb(run)
    d0, d1 = c.m.window(*JUDGE)
    steps = json.loads((RUNS / run / "iterations.json").read_text())
    uniq = {}
    for s in steps:
        uniq.setdefault(s["key"], s)
    jobs = [{"w": c.weights(s["cfg"]["w"]), "d0": d0, "d1": d1, **s["cfg"]["rule"]} for s in uniq.values()]
    res = dict(zip(uniq, c.m.many([], jobs)))
    out = []
    for s in steps:
        r = res[s["key"]]
        out.append({"source": "rules", "iteration": s["iteration"], "why": s["why"], "cfg": s["cfg"], "climb": s["score"],
                    "judge": r["vs_index_ann"], "judge_detail": {k: r[k] for k in ("ret_ann", "index_ann", "sharpe", "max_dd",
                                                                                   "turnover", "cost_drag", "trades_day", "bars_held")}})
        print(f"rules iteration {s['iteration']}: climb {s['score']:+.2%}  judge {r['vs_index_ann']:+.2%} "
              f"({r['trades_day']:.1f} trades a day)  {s['why']}", flush=True)
    return out


def main(rule_run: str, net_run: str | None = None) -> None:
    rows = rules(rule_run)
    if net_run:
        j = json.loads((NETRUNS / net_run / "judge.json").read_text())
        for r in j["rows"]:
            rows.append({"source": "network", "iteration": r["iteration"], "why": r["why"], "cfg": r["cfg"],
                         "rule": r["rule"], "climb": r["climb"], "judge": r["judge"], "judge_detail": r["judge_detail"]})
            print(f"network iteration {r['iteration']}: climb {r['climb']:+.2%}  judge {r['judge']:+.2%}  {r['why']}")
    best = max(r["judge"] for r in rows)
    pick = next(r for r in rows if r["judge"] >= best - 0.005)     # within half a point, the earlier: less searched
    Path("/search/intraday/pick.json").write_text(json.dumps({"rows": rows, "pick": pick, "rule_run": rule_run,
                                                              "net_run": net_run}, indent=1))
    print(f"pick: {pick['source']} iteration {pick['iteration']}, judge {pick['judge']:+.2%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
