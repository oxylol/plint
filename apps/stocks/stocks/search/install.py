"""The two books the search picked, made into lab models: their definitions (models/found/<id>.json, in the repo)
and their reports (reports/<id>.json and .md, which the page shows and which let a model start trading).

The report's "Backtest" column is the judge stretch (2023-07 .. 2025-05): the climb stretch was searched on
and says nothing. The "Exam" column is the one exam run, as it was written then; it is not run again here.

    python -m stocks.search.install <run> <reports dir>"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import CLIMB, JUDGE, EXAM_START
from .climb import RUNS
from .judge import _table, bootstrap
from .signals import REGISTRY

SPECS = Path(__file__).resolve().parent.parent / "models" / "found"
BOOKS = {
    "book1": ("found", "Search pick",
              "Found by the model search: the stocks whose last quarter's profit beat the same quarter a year before "
              "by most for their market value, with momentum and insider buying; holds {k}, a week at most each."),
    "book2": ("found_last", "Search, last step",
              "The model search's own last step, the blend it scored best on 2019-2023: the same idea pushed further. "
              "Kept beside the pick to show what over-fitting costs."),
}


def _d(day: int) -> str:
    s = str(int(day))
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f} %"


def by_year(days: np.ndarray, eq: np.ndarray, ix: np.ndarray) -> list[dict]:
    out = []
    for y in sorted(set(days // 10000)):
        k = np.flatnonzero(days // 10000 == y)
        a, b = max(k[0] - 1, 0), k[-1]
        out.append({"year": int(y), "ret": float(eq[b] / eq[a] - 1), "index": float(ix[b] / ix[a] - 1)})
    return out


def main(run: str, reports: Path) -> None:
    import stocks_scorer
    from .data import Data
    d = Data()
    m = stocks_scorer.Market(str(d.dir))
    j = json.loads((RUNS / run / "judge.json").read_text())
    exams = sorted((RUNS / run).glob("exam_*.json"))
    exam = json.loads(exams[0].read_text()) if exams else None      # the first run is the exam; later ones would be second looks
    tried = j["rows"][-1]["tried"]
    t0, t1 = d.judge
    SPECS.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    for book in ("book1", "book2"):
        it = j[book]
        if it is None:
            continue
        row = next(r for r in j["rows"] if r["iteration"] == it)
        mid, title, what = BOOKS[book]
        cfg = row["cfg"]
        what = what.format(k=cfg["rule"]["k"])
        spec = {"id": mid, "title": title, "what": what, "w": cfg["w"], "rule": cfg["rule"],
                "found": {"run": run, "iteration": it, "book": book, "climb": row["climb"], "judge": row["judge"],
                          "tried": tried}}
        (SPECS / f"{mid}.json").write_text(json.dumps(spec, indent=1) + "\n")
        S = _table(d, cfg["w"], t0, t1)
        r = m.topk(S, t0, t1, equity=True, **cfg["rule"])
        ix = m.index(t0, t1)
        days = d.panel.days[t0:t1 + 1]
        e = next((b for b in exam["books"] if b["iteration"] == it), None) if exam else None
        bt = {"from": _d(days[0]), "to": _d(days[-1]), "ret_ann": r["ret_ann"], "index_ann": r["index_ann"],
              "vs_index_ann": r["vs_index_ann"], "ci": row["judge_ci"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
              "turnover": r["turnover"], "cost_drag": r["cost_drag"], "ic": None, "ic_t": None,
              "exam": None if e is None else {"from": _d(exam["from"]), "to": _d(exam["to"]),
                                             "ret_ann": e["exam_ret_ann"], "index_ann": exam["index_ann"],
                                             "vs_index_ann": e["exam"], "ci": e["exam_ci"]}}
        rep = {"backtest": bt, "by_year": by_year(days, r["equity"], ix["equity"]),
               "made_at": datetime.now(timezone.utc).isoformat(), "found": spec["found"]}
        (reports / f"{mid}.json").write_text(json.dumps(rep))
        (reports / f"{mid}.md").write_text(text(spec, row, bt, e, exam, tried, j))
        print(f"{mid}: iteration {it}, judge {_pct(row['judge'])}, exam {_pct(e['exam']) if e else 'not run'}")


def text(spec: dict, row: dict, bt: dict, e: dict | None, exam: dict | None, tried: int, j: dict) -> str:
    w = spec["w"]
    total = sum(abs(v) for v in w.values())
    rule = spec["rule"]
    lines = [f"# {spec['title']}: how it was found", "", spec["what"], "",
             "## What it reads", "",
             "Each evening every stock in the universe is ranked on each signal (-1 lowest, +1 highest) and the ranks "
             "are added up with these weights:", "",
             "| signal | weight | from |", "|---|---|---|"]
    for name, v in sorted(w.items(), key=lambda x: -x[1]):
        lines.append(f"| {name} | {v / total:.0%} | {REGISTRY[name].source} |")
    hold = f"at most {rule['max_hold']} sessions unless still a top pick" if rule["max_hold"] else "as long as it ranks well"
    lines += ["", f"It holds the best {rule['k']}, an equal share each, re-ranked every {rule['every']}; a holding stays "
              f"while it ranks in the top {rule['hold_frac']:.0%} and {hold}; at most {rule['max_new']} names change a day."
              + (f" {rule['core']:.0%} of the book sits in the index fund." if rule["core"] else ""), "",
              "## How it was found", "",
              f"A search ({tried:,} models scored by the lab's book and costs, rebuilt in Rust) climbed on "
              f"{_d(CLIMB[0])} to {_d(CLIMB[1])} only, adding, reweighing and dropping signals and changing the holding "
              f"rule, keeping the ten best models at each step, until a step lifted them by less than 0.05 points a "
              f"year. The best model of each of its {len(j['rows'])} steps was then scored once on {_d(JUDGE[0])} to "
              f"{_d(JUDGE[1])}, which the climb never saw; this book is the step "
              + ("that did best there." if spec["found"]["book"] == "book1" else "the climb itself ended on.")
              + " The rule for choosing was written down before any of those figures existed.", "",
              "| stretch | what it is | against the index, a year | likely range |", "|---|---|---|---|",
              f"| climb {_d(CLIMB[0])[:4]}-{_d(CLIMB[1])[:4]} | searched on: means little | {_pct(row['climb'])} | |",
              f"| judge {bt['from']} to {bt['to']} | chose between the steps | {_pct(bt['vs_index_ann'])} | "
              f"{_pct(bt['ci'][0])} to {_pct(bt['ci'][1])} |"]
    if e:
        lines.append(f"| exam {_d(exam['from'])} to {_d(exam['to'])} | held back, run once | {_pct(e['exam'])} | "
                     f"{_pct(e['exam_ci'][0])} to {_pct(e['exam_ci'][1])} |")
    lines += ["", f"With costs doubled the judge stretch gives {_pct(row['judge_x2'])} a year against the index; with a "
              f"Swedish broker's currency fee on every trade {_pct(row['judge_fx'])}"
              + (f" (exam: {_pct(e['exam_x2'])} and {_pct(e['exam_fx'])})." if e else "."), "",
              "## What this does not show", "",
              "- Every likely range spans zero: two years of a concentrated book cannot tell skill from luck. "
              "Only the live record can, and slowly.",
              f"- It holds {rule['k']} stocks, so it swings far more than the index (worst drop on the judge stretch "
              f"{_pct(bt['max_dd'])}).",
              "- The judge stretch picked one of many steps, and the exam then looked at that pick once: a mild "
              "selection, but a selection.",
              "- Two prices inside the exam stretch look wrong or extraordinary (AZN +103 % on 2026-02-02, when its US "
              "listing changed form; MRNA +177 % on 2026-08-19). If the book held either, its exam figure is "
              "flattered by up to about 4 and 7 points a year; it was not looked at again to find out.",
              "- Company accounts come from the SEC's XBRL facts, each used from the trading day after it was filed. "
              "Foreign companies filing other forms and companies whose share counts are only given per class "
              "(Berkshire) have no figures, and are ranked on the other signals.",
              f"- The exam stretch for these books has been run {exam['run_number'] if exam else 0} time(s)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
