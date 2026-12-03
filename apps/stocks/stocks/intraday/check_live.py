"""The live code path end to end on past days: live.py's Market and book.py's Day run a whole session from IEX
bars as the session would have seen them bar by bar, then settle at SIP prices, as live.run does; the result is
set beside the Rust backtest of the same day (SIP signals and prices). Where both picked the same stocks at the
same bars the day's return must agree; the rest is the IEX feed choosing differently.

    printf 'import sys\\nsys.path.insert(0, "/cache/intraday/code")\\nfrom stocks.intraday.check_live import main\\nmain()\\n' \\
        | docker exec -i -w /tmp stocks python -        (needs /cache/intraday/code = this tree, the pick in pick.json)"""
import json
import sys
from datetime import date
from pathlib import Path


def main(n_days: int = 8) -> None:
    from stocks import cal
    from stocks.config import Config
    from stocks.pipeline import Lab
    from stocks.intraday.book import Day, Rule
    from stocks.intraday.live import Market, fetch_bars, members, ny_dt
    lab = Lab(Config.from_env())
    spec = json.loads(Path("/cache/intraday/code/pick_spec.json").read_text())
    rule, w = Rule.of(spec["rule"]), spec["w"]
    names = [k for k in w if w[k]]
    out = []
    for d in cal.trading_days(date(2026, 10, 5), date(2026, 11, 27))[::5][:n_days]:
        syms = members(lab, d)
        mk = Market(lab, d, syms)
        iex = fetch_bars(lab.api, syms + ["SPY"], ny_dt(d, 0), ny_dt(d, 390), "iex")
        day, decisions = Day(10000.0), {}
        for bar in range(78):
            mk.today_bars(iex[iex["bar"] <= bar])
            day.fill(mk.prices("o", bar), lambda s, usd, b=bar: mk.rate(s, b, usd), rule.k)
            day.mark(mk.prices("c", bar))
            if bar == 77:
                break
            sells, buys = day.decide(mk.scores(bar, names, w), bar, rule)
            if sells or buys:
                decisions[bar] = (sells, buys)
        day.close(lambda s, usd: mk.rate(s, 77, usd))
        live_iex = day.cash / 10000 - 1
        sip = fetch_bars(lab.api, syms + ["SPY"], ny_dt(d, 0), ny_dt(d, 390), "sip")
        mk.today_bars(sip)
        day = Day(10000.0)
        for bar in range(78):
            day.fill(mk.prices("o", bar), lambda s, usd, b=bar: mk.rate(s, b, usd), rule.k)
            day.mark(mk.prices("c", bar))
            if bar == 77:
                break
            if bar in decisions:
                day.order(*decisions[bar])
        day.close(lambda s, usd: mk.rate(s, 77, usd))
        row = {"date": d.isoformat(), "live_iex": live_iex, "settled": day.cash / 10000 - 1,
               "buys": [(b, x[1]) for b, x in decisions.items() if x[1]], "fills": len(day.fills)}
        out.append(row)
        print(json.dumps(row), flush=True)
    Path("/cache/intraday/code/check_live.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
