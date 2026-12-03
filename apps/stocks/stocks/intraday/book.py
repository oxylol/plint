"""The day trader's book in Python: the same rules as the Rust scorer (scorer/src/intraday.rs), one bar at a time,
so the live book and the backtest decide alike. tests/test_intraday.py holds the two to the same equity.

A day: `Day(cash)`; at each bar's close `mark(prices)` then `decide(scores, ...)` gives the orders for the next
open; `fill(open_prices, rates)` makes them; `close(prices, rates)` sells everything at the session's end."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

DUST = 0.05                     # a buy smaller than this share of a full position is not made


@dataclass
class Rule:
    k: int = 5
    hold_frac: float = 0.10
    max_new: int = 5
    max_hold: int | None = None
    first: int = 0
    last_new: int = 70

    @classmethod
    def of(cls, d: dict) -> "Rule":
        return cls(**{k: d[k] for k in ("k", "hold_frac", "max_new", "max_hold", "first", "last_new") if k in d})


@dataclass
class Pos:
    sym: str
    value: float
    px: float
    bars: int = 0


@dataclass
class Day:
    cash: float
    held: list[Pos] = field(default_factory=list)
    pending: tuple[list[int], list[str], float] | None = None    # (sells as indexes into held, buys, equity at decision)
    fills: list[dict] = field(default_factory=list)

    def equity(self) -> float:
        return self.cash + sum(p.value for p in self.held)

    def mark(self, price: dict[str, float]) -> None:
        """A bar's close: every holding moves to its price there (one with no trade keeps its last)."""
        for p in self.held:
            x = price.get(p.sym)
            if x is not None and math.isfinite(x) and x > 0 and p.px > 0:
                p.value *= x / p.px
                p.px = x
            p.bars += 1

    def decide(self, scores: dict[str, float], bar: int, rule: Rule) -> tuple[list[str], list[str]]:
        """The orders at this bar's close, from the scores of the stocks that may be bought now (members with a
        price at this bar). Returns (sell, buy) symbols; they fill at the next bar's open."""
        order = sorted(scores, key=lambda s: (-scores[s], s))
        rank = {s: r for r, s in enumerate(order)}
        keep_to = max(rule.k, math.ceil(rule.hold_frac * len(order)))
        sells = [i for i, p in enumerate(self.held) if p.sym in rank and
                 (rank[p.sym] >= keep_to or (rule.max_hold is not None and p.bars >= rule.max_hold and rank[p.sym] >= rule.k))]
        buys: list[str] = []
        if rule.first <= bar <= rule.last_new:
            room = rule.k - (len(self.held) - len(sells))
            have = {p.sym for p in self.held}
            for s in order[:rule.k]:
                if len(buys) >= min(room, rule.max_new):
                    break
                if s not in have:
                    buys.append(s)
        self.pending = (sells, buys, 0.0) if sells or buys else None
        return [self.held[i].sym for i in sells], buys

    def order(self, sells: list[str], buys: list[str]) -> None:
        """Orders decided before (a restart, or the settlement replaying the live day's decisions)."""
        idx = [i for i, p in enumerate(self.held) if p.sym in set(sells)]
        self.pending = (idx, list(buys), 0.0) if idx or buys else None

    def fill(self, open_px: dict[str, float], rate, k: int) -> None:
        """The next bar's open: holdings move to it, the sells and then the buys (each 1/k of the book, scaled to the
        cash there is) are made. `rate(sym, usd)` is what a dollar traded there costs."""
        if self.pending is None:
            return
        sells, buys, _ = self.pending
        self.pending = None
        ok = lambda s: (x := open_px.get(s)) is not None and math.isfinite(x) and x > 0
        for p in self.held:
            if ok(p.sym):
                p.value *= open_px[p.sym] / p.px
                p.px = open_px[p.sym]
        equity = self.equity()
        gone = []
        for i in sells:
            p = self.held[i]
            if not ok(p.sym):
                continue                                    # no trade at that open: it waits
            r = rate(p.sym, p.value)
            self.cash += p.value * (1 - r)
            self.fills.append({"sym": p.sym, "side": "sell", "usd": p.value, "price": p.px, "cost": p.value * r, "bars": p.bars})
            gone.append(i)
        self.held = [p for i, p in enumerate(self.held) if i not in gone]
        target = equity / k
        can = [s for s in buys if ok(s)]
        if can and self.cash > 1e-6:
            need = sum(target * (1 + rate(s, target)) for s in can)
            scale = min(self.cash / need, 1.0)
            for s in can:
                spend = target * scale
                if spend < DUST * target:
                    continue
                r = rate(s, spend)
                self.cash -= spend
                usd = spend / (1 + r)
                self.held.append(Pos(s, usd, open_px[s]))
                self.fills.append({"sym": s, "side": "buy", "usd": usd, "price": open_px[s], "cost": spend - usd, "bars": 0})
            if -1e-6 < self.cash < 0:
                self.cash = 0.0

    def close(self, rate) -> float:
        """The session's end: everything sold at the last price it traded at. Returns the cash."""
        for p in self.held:
            r = rate(p.sym, p.value)
            self.cash += p.value * (1 - r)
            self.fills.append({"sym": p.sym, "side": "sell", "usd": p.value, "price": p.px, "cost": p.value * r, "bars": p.bars})
        self.held = []
        return self.cash
