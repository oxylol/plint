"""net2's picked version made into the lab's model: its weights and settings into data/models/net2 (read by
models/net2.py each evening) and its report into reports/net2.json/.md (shown on the page; lets it trade).

The report's "Backtest" column is the judge stretch, where the version was picked; the climb stretch was searched
on. No exam: Filip has not asked for one for net2.

    python -m stocks.net2.install <run> <models dir> <reports dir>"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..search.data import Data
from ..search.install import _d, _pct, by_year
from . import BONUS_PER_TRADE_YEAR
from .orchestrate import ROOT, name
from .score import ensemble

RUNS = Path("/search/net2/runs")
OUT = Path("/search/net2/out")


def main(run: str, models: Path, reports: Path) -> None:
    import stocks_scorer
    j = json.loads((RUNS / run / "judge.json").read_text())
    steps = json.loads((RUNS / run / "iterations.json").read_text())
    pick = next(r for r in j["rows"] if r["iteration"] == j["pick"])
    cfg, rule = pick["cfg"], pick["rule"]
    nm = name(cfg)
    seeds = sorted(OUT.glob(f"{nm}_final_s*.pt"))
    if not seeds:
        raise SystemExit(f"no final weights for {nm}: run orchestrate.py final {run} {pick['iteration']} first")
    models.mkdir(parents=True, exist_ok=True)
    for old in models.glob("seed_*.pt"):
        old.unlink()
    for i, p in enumerate(seeds):
        shutil.copy(p, models / f"seed_{i}.pt")
    d = Data()
    final_log = json.loads((OUT / f"{nm}_final_s0.json").read_text())
    fit_day = int(d.panel.days[final_log["fits"][-1]["fit"]])
    tried = steps[-1]["tried"]
    spec = {"cfg": cfg, "rule": rule, "fit_day": fit_day, "run": run, "iteration": pick["iteration"], "tried": tried,
            "climb": pick["climb"], "judge": pick["judge"]}
    (models / "spec.json").write_text(json.dumps(spec, indent=1))
    # the judge stretch, as the report shows it
    m = stocks_scorer.Market(str(d.dir))
    t0, t1 = d.judge
    S = ensemble([str(p) for p in sorted(OUT.glob(f"{nm}_judge_s*.npy"))], d.panel.member)
    r = m.topk(S, t0, t1, equity=True, **rule)
    ix = m.index(t0, t1)
    from ..search.judge import bootstrap
    lo, hi = bootstrap(r["equity"], ix["equity"])
    days = d.panel.days[t0:t1 + 1]
    trades = r["fills"] / (r["days"] / 252)
    bt = {"from": _d(days[0]), "to": _d(days[-1]), "ret_ann": r["ret_ann"], "index_ann": r["index_ann"],
          "vs_index_ann": r["vs_index_ann"], "ci": [lo, hi], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
          "turnover": r["turnover"], "cost_drag": r["cost_drag"], "ic": None, "ic_t": None, "exam": None}
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "net2.json").write_text(json.dumps({"backtest": bt, "by_year": by_year(days, r["equity"], ix["equity"]),
                                                   "made_at": datetime.now(timezone.utc).isoformat(), "net2": spec}))
    lines = ["# Neural network 2: how it was made", "",
             "A second network, trained on Filip's PC (RX 9070 XT) to make money rather than to rank stocks. Each "
             "evening it scores the universe; in training the scores became a portfolio and it was rewarded on that "
             "portfolio's next-day return over the index after the lab's costs, plus a bonus for every trade "
             "(0.5 points a year per 1,000 trades a year, Filip's choice). The same bonus is in the score that "
             "picked it.", "",
             "Network: " + ("no attention layer, each stock read on its own" if cfg["depth"] == 0 else
                            f"{cfg['depth']} attention layer(s) across the day's stocks") + f", width {cfg['width']}, reading "
             f"{'all 82 figures' if cfg['features'] == 'all' else cfg['features'].replace('_', ' ')} (the 50 published "
             f"signals, each stock's last 20 days against the market, its volume, the market's day). {len(seeds)} seeds "
             "(training runs from different random starts) averaged. "
             + (f"In training each stock's move was capped at +-{cfg['clip']:.0%} a day, so it could not learn to chase "
              "a few huge days; the score that picked it is the real book's. " if cfg.get("clip") else "")
             + f"Holds the best {rule['k']}, re-ranked daily, each kept while it stays in the top {rule['hold_frac']:.0%}"
             + (f", each at most {rule['max_hold']} sessions unless still a top pick" if rule["max_hold"] else "") + ".", "",
             "## How it was picked", "",
             f"{tried} versions, each trained walk-forward (refitted every half year on what was known then) and scored "
             "by the lab's book and costs (the Rust scorer) on 2019-01-02 to 2023-06-30, improving one setting at a "
             "time until a step gained less than 0.05 points. Every step's best was then trained on and scored on "
             f"{bt['from']} to {bt['to']}, which the climb never saw; this is the one that did best there.", "",
             "| stretch | what it is | score (edge + trade bonus) | against the index, a year |", "|---|---|---|---|",
             f"| climb 2019-2023 | searched on: means little | {_pct(pick['climb'])} | |",
             f"| judge {bt['from']} to {bt['to']} | picked the version | {_pct(pick['judge'])} | {_pct(bt['vs_index_ann'])} "
             f"({_pct(lo)} to {_pct(hi)}) |", "",
             f"It made {trades:,.0f} trades a year on the judge stretch (bonus {_pct(BONUS_PER_TRADE_YEAR * trades, 2)} a year); "
             f"costs took {_pct(bt['cost_drag'], 2)} a year; its worst drop was {_pct(bt['max_dd'])}.", "",
             "## What this does not show", "",
             "- The first search (2026-12-03, no cap) learned to chase 2021's meme-stock days (GameStop, Tilray) and "
             "every step of it lost to the index on the judge stretch; this second one, with the cap, was Filip's call.",
             "- The judge stretch has now picked three times (the model search, net2's first and second search), so "
             "its figure flatters a little.",
             f"- It holds {rule['k']} stocks: one stock's month moves the book.",
             "- The likely range is wide: a concentrated daily book cannot be told from luck in two years.",
             "- The exam stretch (2025-05-14 on) has not been run for this network.",
             f"- Its weights were last fitted on {_d(fit_day)}. The backtest refitted every half year; live, a refit is a "
             "run on the PC (orchestrate.py final), not automatic."]
    (reports / "net2.md").write_text("\n".join(lines) + "\n")
    print(f"net2: iteration {pick['iteration']}, judge {_pct(pick['judge'])}, weights fitted {fit_day}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
