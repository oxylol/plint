"""The day trader, live (`python -m stocks daytrade`, started by the clock before each session's open).

Through the session, at every 5-minute bar's close (plus a few seconds), it reads that day's 5-minute bars of the
month's top 100 from IEX (the free plan's real-time feed: one exchange, ~2 % of the volume), works out the signals
exactly as the search did (signals.py, on IEX bars of today and the days before), ranks them, blends them with the
picked weights and lets the book (book.py, the Rust scorer's rules) decide. A buy or sell is made at the next bar's
open. All cash at the close.

The record is settled after the close: once the full feed (SIP) is free to read, 15 minutes later, the day is
replayed with the decisions made live but at the full feed's prices, as the backtest priced its fills. The page
shows the settled days; during the session, the live book at IEX prices.

Files: /data/models/daytrader/spec.json (the pick: weights and rule) · /data/daytrader/<day>.json (decisions, the
live book) · /data/daytrader/ledger.json (settled days) · /cache/intraday/iex/<day>.parquet (IEX bars kept for the
signals' history)."""
from __future__ import annotations

import json
import logging
import math
import time as _time
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import cal
from ..alpaca import DATA
from ..bars import d2s
from .book import Day, Rule
from .signals import Panel, compute, rank_u8

log = logging.getLogger("stocks.daytrade")
B = 78
HISTORY = 23                    # trading days before today the signals read (the volume baseline wants 21)
NEUTRAL = np.float32(125.0)
TOP = 100


def spec_path(data_dir: Path) -> Path:
    return data_dir / "models" / "daytrader" / "spec.json"


def read_spec(data_dir: Path) -> dict | None:
    try:
        return json.loads(spec_path(data_dir).read_text())
    except (FileNotFoundError, ValueError):
        return None


def members(lab, d: date) -> list[str]:
    syms = lab.universe.members(d.year * 10000 + d.month * 100 + d.day)[:TOP]
    return sorted(syms)


def ny_dt(d: date, minutes: int) -> datetime:
    return datetime.combine(d, time(9, 30), cal.NY) + timedelta(minutes=minutes)


def utc(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_bars(api, syms: list[str], start: datetime, end: datetime, feed: str) -> pd.DataFrame:
    """5-minute bars of the regular session between two times: sym, d, bar, o h l c v vw."""
    params = {"symbols": ",".join(syms), "timeframe": "5Min", "start": utc(start), "end": utc(end), "limit": 10000,
              "adjustment": "raw", "feed": feed, "sort": "asc"}
    rows = []
    while True:
        page = api._get(DATA, "/v2/stocks/bars", params)
        for s, bs in (page.get("bars") or {}).items():
            for b in bs:
                rows.append((s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"], b["vw"]))
        token = page.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    df = pd.DataFrame(rows, columns=["sym", "t", "o", "h", "l", "c", "v", "vw"])
    if df.empty:
        return df.assign(d=pd.Series(dtype=int), bar=pd.Series(dtype=int))
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert(cal.NY)
    mins = t.dt.hour * 60 + t.dt.minute
    df = df[(mins >= 570) & (mins < 960)].copy()
    t = t[df.index]
    df["d"] = (t.dt.year * 10000 + t.dt.month * 100 + t.dt.day).astype(int)
    df["bar"] = ((mins[df.index] - 570) // 5).astype(int)
    return df.drop(columns="t")


class Market:
    """Today and the days before, as the signals read them, for the day's top 100 and the index."""

    def __init__(self, lab, today: date, syms: list[str]):
        self.lab, self.today, self.syms = lab, today, syms
        self.col = {s: j for j, s in enumerate(syms)}
        self.days = [today]
        d = today
        while len(self.days) <= HISTORY:
            d = cal.prev_trading_day(d)
            self.days.insert(0, d)
        self.iex_dir = lab.cfg.cache_dir / "intraday" / "iex"
        self.iex_dir.mkdir(parents=True, exist_ok=True)
        n, D = len(syms), len(self.days)
        self.a = {k: np.full((D, B, n), np.nan, dtype=np.float32) for k in ("o", "c", "h", "l", "v", "vw")}
        self.a["spy_o"] = np.full((D, B), np.nan, dtype=np.float32)
        self.a["spy_c"] = np.full((D, B), np.nan, dtype=np.float32)
        for i, d in enumerate(self.days[:-1]):
            self._put(i, self._history_day(d))
        self._daily()

    def _history_day(self, d: date) -> pd.DataFrame:
        path = self.iex_dir / f"{d.isoformat()}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        want = set(self.syms) | {"SPY"}
        missing = sorted(want - set(have["sym"].unique() if len(have) else []))
        if missing:
            new = fetch_bars(self.lab.api, missing, ny_dt(d, 0), ny_dt(d, 390), "iex")
            have = pd.concat([have, new], ignore_index=True) if len(have) else new
            have.to_parquet(path, index=False)
        return have

    def _put(self, i: int, df: pd.DataFrame) -> None:
        if df.empty:
            return
        spy = df[df["sym"] == "SPY"]
        self.a["spy_o"][i, spy["bar"].to_numpy()] = spy["o"].to_numpy(np.float32)
        self.a["spy_c"][i, spy["bar"].to_numpy()] = spy["c"].to_numpy(np.float32)
        df = df[df["sym"].isin(self.col.keys())]
        j = df["sym"].map(self.col).to_numpy()
        b = df["bar"].to_numpy()
        for k in ("o", "c", "h", "l", "v", "vw"):
            self.a[k][i, b, j] = df[k].to_numpy(np.float32)

    def _daily(self) -> None:
        """The evening-before figures: yesterday's close and volatility from the full feed's daily bars, the
        half-spread from the measured costs by dollars traded, the IEX dollars traded a day for `attention`."""
        lab, D, n = self.lab, len(self.days), len(self.syms)
        first = cal.prev_trading_day(self.days[0])
        for _ in range(25):
            first = cal.prev_trading_day(first)
        start = first.year * 10000 + first.month * 100 + first.day
        bars = lab.bars.read(start=start, symbols=self.syms, columns=["d", "sym", "c", "v", "vw"])
        rows = [d.year * 10000 + d.month * 100 + d.day for d in self.days]
        close = bars.pivot_table(index="d", columns="sym", values="c").reindex(columns=self.syms)
        dol = (bars.assign(x=bars["v"] * bars["vw"]).pivot_table(index="d", columns="sym", values="x").reindex(columns=self.syms))
        every = sorted(set(close.index) | set(rows))                # today has no daily bar until the evening run
        close, dol = close.reindex(every), dol.reindex(every)
        ret = close.pct_change(fill_method=None)
        prev = close.shift(1).reindex(rows)
        sig = ret.rolling(20, min_periods=5).std().shift(1).reindex(rows)
        adv_sip = dol.rolling(20, min_periods=5).mean().shift(1).reindex(rows)
        self.a["prev_close"] = np.ascontiguousarray(prev.to_numpy(np.float32))
        self.a["sig"] = np.ascontiguousarray(sig.to_numpy(np.float32))
        self.adv_sip = np.ascontiguousarray(adv_sip.to_numpy(np.float32))
        costs = json.loads((lab.cfg.cache_dir / "intraday" / "costs.json").read_text())
        half = np.full((D, n), costs["buckets"][-1][1], dtype=np.float32)
        a = np.nan_to_num(self.adv_sip, nan=0.0)
        for floor, bps in sorted(costs["buckets"]):
            half[a >= floor] = bps
        by_year = {int(k): v for k, v in costs.get("by_year", {}).items()}
        year = by_year.get(self.today.year, by_year[max(by_year)] if by_year else costs["mid_median"])
        self.a["half"] = half * np.float32(year / costs["mid_median"])          # this year's spreads, as the search priced
        self.tod = np.array(costs["tod"], dtype=np.float32)
        # IEX's own dollars traded a day (what `attention` compares today's IEX volume with)
        dv = np.nansum(self.a["v"] * self.a["vw"], axis=1)                      # [D, n]
        dv[dv == 0] = np.nan
        adv_iex = pd.DataFrame(dv).rolling(20, min_periods=5).mean().shift(1).to_numpy(np.float32)
        self.a["adv"] = np.ascontiguousarray(adv_iex)

    def today_bars(self, df: pd.DataFrame) -> None:
        i = len(self.days) - 1
        for k in ("o", "c", "h", "l", "v", "vw"):
            self.a[k][i] = np.nan
        self.a["spy_o"][i] = np.nan
        self.a["spy_c"][i] = np.nan
        self._put(i, df)

    def scores(self, bar: int, names: list[str], w: dict[str, float]) -> dict[str, float]:
        """The blend's score at this bar's close for every member with a price there."""
        i = len(self.days) - 1
        view = {k: (v.copy() if k in ("o", "c", "h", "l", "v", "vw", "spy_o", "spy_c") else v) for k, v in self.a.items()}
        for k in ("o", "c", "h", "l", "v", "vw"):
            view[k][i, bar + 1:] = np.nan                                       # nothing after this bar is known
        view["spy_o"][i, bar + 1:] = np.nan
        view["spy_c"][i, bar + 1:] = np.nan
        member = np.ones((len(self.days), len(self.syms)), dtype=np.uint8)
        tot = np.zeros(len(self.syms), dtype=np.float32)
        anyv = np.zeros(len(self.syms), dtype=bool)
        load = Panel(view)
        for name in names:
            wk = np.float32(w.get(name, 0.0))
            if wk == 0:
                continue
            x = compute(name, load)[i:i + 1, bar:bar + 1]
            r = rank_u8(x, member[i:i + 1])[0, 0]
            tot += np.where(r == 255, wk * NEUTRAL, wk * r.astype(np.float32))
            anyv |= r != 255
        c = self.a["c"][i, bar]
        return {s: float(tot[j]) for s, j in self.col.items() if anyv[j] and np.isfinite(c[j])}

    def rate(self, sym: str, bar: int, usd: float) -> float:
        i, j = len(self.days) - 1, self.col[sym]
        h = float(self.a["half"][i, j])
        half = h * float(self.tod[bar]) if math.isfinite(h) and h > 0 else 20.0
        a, s = float(self.adv_sip[i, j]), float(self.a["sig"][i, j])
        push = (s if math.isfinite(s) else 0.02) * math.sqrt(max(usd, 0.0) / a) if math.isfinite(a) and a > 0 else 0.0
        return (half + self.lab.cfg.slip_bps) / 1e4 + self.lab.cfg.impact_coef * push

    def prices(self, field: str, bar: int) -> dict[str, float]:
        i = len(self.days) - 1
        row = self.a[field][i, bar]
        return {s: float(row[j]) for s, j in self.col.items()}


def ledger_path(data_dir: Path) -> Path:
    return data_dir / "daytrader" / "ledger.json"


def read_ledger(data_dir: Path) -> list[dict]:
    try:
        return json.loads(ledger_path(data_dir).read_text())
    except (FileNotFoundError, ValueError):
        return []


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def session_close(api, d: date) -> int:
    """Minutes after 9:30 the session ends (390, or 210 on a half day), from Alpaca's calendar."""
    try:
        days = api.calendar(d.isoformat(), d.isoformat())
        hh, mm = (int(x) for x in days[0]["close"].split(":"))
        return (hh * 60 + mm) - 570
    except Exception:
        return 390


def run(lab, now: datetime | None = None) -> str:
    cfg = lab.cfg
    spec = read_spec(cfg.data_dir)
    if spec is None:
        return "day trader: no pick yet (the search writes data/models/daytrader/spec.json)"
    if spec.get("kind", "rules") != "rules":
        return "day trader: the picked network has no live code yet"
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(cal.NY).date()
    if not cal.is_trading_day(today):
        return f"day trader: {today} is not a trading day"
    led = read_ledger(cfg.data_dir)
    if any(r["date"] == today.isoformat() for r in led):
        return "day trader: today is already settled"
    syms = members(lab, today)
    rule = Rule.of(spec["rule"])
    w = spec["w"]
    names = [n for n in w if w[n]]
    close_min = session_close(lab.api, today)
    last_bar = close_min // 5 - 1
    start_cash = led[-1]["end"] if led else cfg.start_cash
    path = cfg.data_dir / "daytrader" / f"{today.isoformat()}.json"
    rec = json.loads(path.read_text()) if path.exists() else {"date": today.isoformat(), "start": start_cash,
                                                                "decisions": [], "live": None}
    mk = Market(lab, today, syms)
    lab.store.log(f"day trader: the session starts; {len(syms)} stocks, {len(names)} signals, holds {rule.k} at most")
    day = Day(start_cash)
    done = {x["bar"]: x for x in rec["decisions"]}
    for bar in range(last_bar + 1):
        due = ny_dt(today, 5 * (bar + 1)) + timedelta(seconds=20)               # the bar has closed and been published
        while datetime.now(timezone.utc) < due:
            _time.sleep(min(10.0, max(0.5, (due - datetime.now(timezone.utc)).total_seconds())))
        df = fetch_bars(lab.api, syms + ["SPY"], ny_dt(today, 0), min(ny_dt(today, 5 * (bar + 1)), ny_dt(today, close_min)), "iex")
        mk.today_bars(df)
        day.fill(mk.prices("o", bar), lambda s, usd, b=bar: mk.rate(s, b, usd), rule.k)   # last bar's orders, at this bar's open
        day.mark(mk.prices("c", bar))
        if bar == last_bar:
            break
        if bar in done:                                                         # a restart: the decision stands
            day.order(done[bar]["sells"], done[bar]["buys"])
            continue
        sc = mk.scores(bar, names, w)
        sells, buys = day.decide(sc, bar, rule)
        if sells or buys:
            dec = {"bar": bar, "at": ny_dt(today, 5 * (bar + 1)).strftime("%H:%M"), "sells": sells, "buys": buys,
                   "top": sorted(sc, key=lambda s: -sc[s])[:rule.k]}
            rec["decisions"].append(dec)
            done[bar] = dec
        rec["live"] = {"bar": bar, "at": ny_dt(today, 5 * (bar + 1)).strftime("%H:%M"), "equity": day.equity(),
                       "positions": [{"symbol": p.sym, "value": p.value, "bars": p.bars} for p in day.held],
                       "fills": len(day.fills)}
        write_json(path, rec)
        publish_live(lab, rec)
    day.close(lambda s, usd: mk.rate(s, last_bar, usd))
    rec["live"] = {"bar": last_bar, "at": "close", "equity": day.cash, "positions": [], "fills": len(day.fills)}
    write_json(path, rec)
    publish_live(lab, rec)
    # the settlement: the same decisions at the full feed's prices, once they may be read
    free = ny_dt(today, close_min) + timedelta(minutes=16)
    while datetime.now(timezone.utc) < free:
        _time.sleep(10)
    out = settle(lab, mk, rec, rule, last_bar, close_min)
    # keep today's IEX bars for tomorrow's history
    df.to_parquet(mk.iex_dir / f"{today.isoformat()}.parquet", index=False)
    return out


def publish_live(lab, rec: dict) -> None:
    """The page between evening runs: the day trader's line says how the session is going (at IEX prices)."""
    live = rec.get("live")
    if not live:
        return
    st = lab.store.read_json("state.json")
    if not st:
        return
    for m in st.get("models", []):
        if m.get("id") == "daytrader":
            ret = live["equity"] / rec["start"] - 1.0
            m["state"] = "running"
            m["day_ret"] = ret                          # the board's "today": the session so far, at IEX prices
            m["day_vs_index"] = None
            m["state_text"] = (f"in the session: {ret:+.2%} today so far, {len(live['positions'])} held, "
                               f"{live['fills']} trades ({live['at']} New York)" if live["at"] != "close" else
                               f"session over: {ret:+.2%} at IEX prices, settling at the full feed's")
    lab.store.write_json("state.json", st)
    det = lab.store.read_json("model_daytrader.json")
    if det is not None:
        det["live"] = live
        lab.store.write_json("model_daytrader.json", det)


def settle(lab, mk: Market, rec: dict, rule: Rule, last_bar: int, close_min: int) -> str:
    today = mk.today
    sip = fetch_bars(lab.api, mk.syms + ["SPY"], ny_dt(today, 0), ny_dt(today, close_min), "sip")
    mk.today_bars(sip)
    day = Day(rec["start"])
    dec = {x["bar"]: x for x in rec["decisions"]}
    for bar in range(last_bar + 1):
        day.fill(mk.prices("o", bar), lambda s, usd, b=bar: mk.rate(s, b, usd), rule.k)
        day.mark(mk.prices("c", bar))
        if bar == last_bar:
            break
        if bar in dec:
            day.order(dec[bar]["sells"], dec[bar]["buys"])
    day.close(lambda s, usd: mk.rate(s, last_bar, usd))
    i = len(mk.days) - 1
    so = mk.a["spy_o"][i][np.isfinite(mk.a["spy_o"][i])]
    sc = mk.a["spy_c"][i][np.isfinite(mk.a["spy_c"][i])]
    session_ix = float(sc[-1] / so[0] - 1.0) if len(so) and len(sc) else 0.0
    led = read_ledger(lab.cfg.data_dir)
    led = [r for r in led if r["date"] != today.isoformat()]
    row = {"date": today.isoformat(), "start": rec["start"], "end": day.cash, "session_index": session_ix,
           "live_end": rec["live"]["equity"] if rec.get("live") else None, "decisions": len(rec["decisions"]),
           "fills": [{**f, "bar": None} for f in day.fills], "costs": sum(f["cost"] for f in day.fills),
           "traded": sum(f["usd"] for f in day.fills)}
    led.append(row)
    led.sort(key=lambda r: r["date"])
    write_json(ledger_path(lab.cfg.data_dir), led)
    ret = day.cash / rec["start"] - 1.0
    line = (f"day trader settled {today}: {ret:+.2%} after costs ({len(day.fills)} trades, costs ${row['costs']:.2f}); "
            f"the index through the session {session_ix:+.2%}")
    lab.store.log(line)
    return line


def record(lab, panel) -> tuple[object | None, dict | None]:
    """The settled days as the lab's book.Record (for the page), and today's live book if a session runs."""
    from ..book import Book, Fill, Record
    led = read_ledger(lab.cfg.data_dir)
    live = None
    today = datetime.now(timezone.utc).astimezone(cal.NY).date()
    p = lab.cfg.data_dir / "daytrader" / f"{today.isoformat()}.json"
    if p.exists():
        try:
            live = json.loads(p.read_text()).get("live")
        except ValueError:
            live = None
    if not led or panel is None:
        return None, live
    first = date.fromisoformat(led[0]["date"])
    before = cal.prev_trading_day(first)
    rec = Record()
    book = Book(cash=led[-1]["end"])
    rec.days.append(before.year * 10000 + before.month * 100 + before.day)
    rec.equity.append(led[0]["start"])
    rec.cash.append(led[0]["start"])
    rec.n_pos.append(0)
    rec.traded.append(0.0)
    rec.cost.append(0.0)
    have = set(int(x) for x in panel.days)
    for r in led:
        d = int(r["date"].replace("-", ""))
        if d not in have:
            continue
        for f in r["fills"]:
            book.fills.append(Fill(d, f["sym"], f["side"], f["usd"], f["price"], f["cost"],
                                   f"day trade, held {f['bars']} bars" if f["side"] == "sell" else "day trade"))
        book.traded += r["traded"]
        book.costs += r["costs"]
        rec.days.append(d)
        rec.equity.append(r["end"])
        rec.cash.append(r["end"])
        rec.n_pos.append(0)
        rec.traded.append(r["traded"])
        rec.cost.append(r["costs"])
    rec.book = book
    return rec, live
