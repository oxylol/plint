"""Live inputs against the search's: the day trader decides live from IEX bars (the free real-time feed), but was
searched on the full feed (SIP). For sample days since mid-2025, every signal is worked out the live way (live.py's
Market, IEX bars of the day and the days before) and compared, bar by bar, with the search's (signals.py on SIP):
the rank correlation per signal, and how many of each bar's top 5 are the same.

    docker exec -i -w /app stocks python - < stocks/intraday/check_iex.py      (IEX side: /cache/intraday/iexcheck)
    python -m stocks.intraday.check_iex compare                                  (against /search/intraday/signals)"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("/cache/intraday/iexcheck")
SAMPLE = 30


def iex_side() -> None:
    from datetime import date
    from stocks import cal
    from stocks.config import Config
    from stocks.pipeline import Lab
    from stocks.intraday.live import Market, fetch_bars, members, ny_dt
    from stocks.intraday.signals import NAMES, Panel, compute, rank_u8
    lab = Lab(Config.from_env())
    OUT.mkdir(parents=True, exist_ok=True)
    days = cal.trading_days(date(2025, 6, 2), date(2026, 11, 27))[::12][:SAMPLE]
    for d in days:
        path = OUT / f"{d.isoformat()}.npz"
        if path.exists():
            continue
        syms = members(lab, d)
        mk = Market(lab, d, syms)
        mk.today_bars(fetch_bars(lab.api, syms + ["SPY"], ny_dt(d, 0), ny_dt(d, 390), "iex"))
        i = len(mk.days) - 1
        member = np.ones((len(mk.days), len(syms)), dtype=np.uint8)
        ranks = {n: rank_u8(compute(n, Panel(mk.a))[i:i + 1], member[i:i + 1])[0] for n in NAMES}
        np.savez_compressed(path, syms=np.array(syms), **ranks)
        print(d, len(syms), flush=True)


def compare() -> None:
    from stocks.intraday.signals import NAMES, OUT as SIGNALS, PANEL
    days = np.load(PANEL / "days.npy")
    cols = {s: j for j, s in enumerate(json.loads((PANEL / "meta.json").read_text())["syms"])}
    sip = {n: np.load(SIGNALS / f"{n}.npy", mmap_mode="r") for n in NAMES}
    corr = {n: [] for n in NAMES}
    top = {n: [] for n in NAMES}
    for f in sorted(OUT.glob("*.npz")):
        z = np.load(f)
        d = int(f.stem.replace("-", ""))
        if d not in days:
            continue
        t = int(np.searchsorted(days, d))
        j = np.array([cols.get(s, -1) for s in z["syms"]])
        ok = j >= 0
        for n in NAMES:
            a = z[n][:, ok].astype(float)
            b = np.asarray(sip[n][t])[:, j[ok]].astype(float)
            for bar in range(1, 77):
                m = (a[bar] != 255) & (b[bar] != 255)
                if m.sum() < 20:
                    continue
                x, y = a[bar][m], b[bar][m]
                if x.std() > 0 and y.std() > 0:
                    corr[n].append(np.corrcoef(x, y)[0, 1])
                ta, tb = set(np.argsort(-x)[:5]), set(np.argsort(-y)[:5])
                top[n].append(len(ta & tb) / 5)
    out = {n: {"rank_corr": round(float(np.mean(corr[n])), 3) if corr[n] else None,
               "top5_same": round(float(np.mean(top[n])), 3) if top[n] else None, "bars": len(corr[n])} for n in NAMES}
    Path("/search/intraday/iex_check.json").write_text(json.dumps(out, indent=1))
    for n, r in out.items():
        print(f"{n:12s} rank correlation {r['rank_corr']}  top-5 the same {r['top5_same']}  ({r['bars']} bars)")


if __name__ == "__main__" or sys.argv[0] in ("-", ""):
    compare() if sys.argv[1:] == ["compare"] else iex_side()
