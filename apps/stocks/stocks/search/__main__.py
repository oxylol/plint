"""python -m stocks.search <step> [args]

    tables              every signal's daily ranks (needs /search/fund for the accounts signals)
    fund                the SEC accounts onto the panel
    ml <h> [name]       the walk-forward learned ranker over every other signal
    ic                  every signal's ranking skill on the climb stretch (for the report)
    climb <run>         the climb, on the climb stretch only
    judge <run>         every iteration's best on the judge stretch; the two books
    exam <run>          ONCE: the two books on the held-back stretch (counted)"""
from __future__ import annotations

import sys
import time

TIC = time.time()


def say(text: str) -> None:
    print(f"{time.time() - TIC:7.0f}s  {text}", flush=True)


def main(argv: list[str]) -> None:
    from .data import Data
    step = argv[0]
    d = Data()
    if step == "fund":
        from . import fundamentals
        fundamentals.build(d, say=say)
        return
    if step == "tables":
        from . import tables
        tables.build(d, argv[1:] or None, say=say)
        return
    if step == "ml":
        from . import ml, tables
        h = int(argv[1])
        feats = [s for s in tables.available() if not s.startswith("ml_")]
        ml.build(d, h, feats, argv[2] if len(argv) > 2 else None, say=say)
        return
    import stocks_scorer
    m = stocks_scorer.Market(str(d.dir))
    if step == "ic":
        from .ic import run
        run(m, d, say=say)
        return
    if step == "climb":
        from . import tables
        from .climb import Climb
        run = argv[1]
        c = Climb(m, d, run, tables.available(), say=say)
        c.run() if run == "main" else c.beam()
        return
    if step == "judge":
        from .judge import judge
        judge(m, d, argv[1], say=say)
        return
    if step == "exam":
        from .judge import exam
        exam(m, d, argv[1], say=say)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
