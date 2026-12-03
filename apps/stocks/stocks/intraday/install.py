"""The day trader's pick made live: its settings into data/models/daytrader/spec.json (read by live.py each
session), the measured costs beside the price cache (/cache/intraday/costs.json), and its report into
reports/daytrader.json/.md (shown on the page; lets it trade).

The report's "Backtest" column is the judge stretch, where it was picked, against the index held through each
session (Filip's yardstick for a day trader); the full index, overnight included, is on the page.

    python -m stocks.intraday.install <models dir> <reports dir> <cache dir>"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..search import JUDGE
from ..search.install import _d, _pct, by_year
from ..search.judge import bootstrap
from .signals import NAMES, OUT as SIGNALS

PANEL = Path("/search/intraday/panel")
ROOT = Path("/search/intraday")


def hm(bar: int) -> str:
    """The time a bar closes, New York."""
    t = 9 * 60 + 35 + 5 * bar
    return f"{t // 60}:{t % 60:02d}"


def main(models: Path, reports: Path, cache: Path) -> None:
    import stocks_scorer
    pick = json.loads((ROOT / "pick.json").read_text())["pick"]
    if pick["source"] != "rules":
        raise SystemExit("the network's pick has no live code yet: live.py runs rules only")
    w, rule = pick["cfg"]["w"], pick["cfg"]["rule"]
    m = stocks_scorer.Intraday(str(PANEL), [np.load(SIGNALS / f"{s}.npy") for s in NAMES])
    d0, d1 = m.window(*JUDGE)
    r = m.many([], [{"w": [float(w.get(s, 0.0)) for s in NAMES], "d0": d0, "d1": d1, "equity": True, **rule}])[0]
    ix = m.index(d0, d1)
    lo, hi = bootstrap(np.asarray(r["equity"]), np.asarray(ix["equity"]))
    days = np.asarray(m.days)
    span = days[d0 - 1:d1 + 1]
    costs = json.loads((ROOT / "costs.json").read_text())
    spec = {"kind": "rules", "w": w, "rule": rule, "signals": NAMES, "iteration": pick["iteration"], "why": pick["why"],
            "climb": pick["climb"], "judge": pick["judge"], "made_at": datetime.now(timezone.utc).isoformat()}
    models.mkdir(parents=True, exist_ok=True)
    (models / "spec.json").write_text(json.dumps(spec, indent=1))
    (cache / "intraday").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "costs.json", cache / "intraday" / "costs.json")
    bt = {"from": _d(span[1]), "to": _d(span[-1]), "ret_ann": r["ret_ann"], "index_ann": r["index_ann"],
          "vs_index_ann": r["vs_index_ann"], "ci": [lo, hi], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
          "turnover": r["turnover"], "cost_drag": r["cost_drag"], "ic": None, "ic_t": None, "exam": None}
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "daytrader.json").write_text(json.dumps({"backtest": bt, "by_year": by_year(span, np.asarray(r["equity"]),
                                                                                         np.asarray(ix["equity"])),
                                                        "made_at": spec["made_at"], "daytrader": spec}))
    blend = ", ".join(f"{k} {v:+.2f}" for k, v in sorted(w.items(), key=lambda x: -abs(x[1])))
    rows = json.loads((ROOT / "pick.json").read_text())["rows"]
    lines = ["# Day trader: how it was made", "",
             "Filip asked for a model that trades many times a day. It trades the month's 100 most traded US stocks, "
             "deciding at every 5-minute bar's close and filling at the next bar's open; all cash at the close. "
             "Scored as he chose: the yearly edge over the index held through each session (open to close), after "
             "every cost: half the quoted spread (measured from the full feed's quotes, by stock size and time of "
             "day), the lab's slip and push.", "",
             f"It ranks the stocks by a blend of intraday signals ({blend}) and holds the best {rule['k']}, each "
             f"kept while it stays in the top {rule['hold_frac']:.0%}"
             + (f" and at most {rule['max_hold']} bars unless still a top pick" if rule.get("max_hold") else "")
             + f"; at most {rule['max_new']} buys a bar, buying from {hm(rule['first'])} to {hm(rule['last_new'])} "
             "New York.", "",
             "## How it was picked", "",
             f"{len(rows)} steps' best versions (a beam climb over signal blends and holding rules, scored by a Rust "
             "rebuild of this book on 2019-01-02 to 2023-06-30, and a network trained on Filip's PC) were scored on "
             f"{bt['from']} to {bt['to']}, which neither climb saw; this one did best there.", "",
             "| stretch | what it is | against the index through the session, a year |", "|---|---|---|",
             f"| climb 2019-2023 | searched on: means little | {_pct(pick['climb'])} |",
             f"| judge {bt['from']} to {bt['to']} | picked it | {_pct(bt['vs_index_ann'])} ({_pct(lo)} to {_pct(hi)}) |", "",
             f"It made {r['trades_day']:.1f} trades a day on the judge stretch, each held {r['bars_held'] * 5:.0f} minutes "
             f"on average; costs took {_pct(bt['cost_drag'], 1)} a year; its worst drop was {_pct(bt['max_dd'])}.", "",
             "## What this does not show", "",
             "- Overnight the index gains most (since 2016 about +8 % a year overnight, +4 % in the session); a day "
             "trader in cash misses that, so against the full index (the page's line) it starts behind.",
             "- Live it decides from IEX's prices (the free real-time feed, one exchange); the search used the full "
             "feed. Its fills are settled at the full feed's prices 15 minutes later, as the backtest priced them.",
             f"- Spreads were measured on {costs['days']} sample days; a busy day costs more.",
             "- The exam stretch (2025-05-14 on) has not been run for it.",
             "- Paper only: nothing here can place an order."]
    (reports / "daytrader.md").write_text("\n".join(lines) + "\n")
    print(f"day trader: {pick['source']} iteration {pick['iteration']}, judge {_pct(pick['judge'])}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
