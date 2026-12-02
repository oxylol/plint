"""The signals the search builds models from: each a [T, N] score table, higher = buy, NaN = no opinion.

Each is a published effect in its plain form (the paper is named), computed only from rows up to its own
(checked by `tests/test_search.py`, which cuts the future off and requires the same last row). They are
combined by rank (`xrank`), so their scales do not matter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ..features import lag, rmax, rmean, rstd, rsum
from ..util import quiet
from .data import Data


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    source: str
    fn: Callable[[Data], np.ndarray]


REGISTRY: dict[str, Signal] = {}


def signal(name: str, family: str, source: str):
    def deco(fn):
        REGISTRY[name] = Signal(name, family, source, fn)
        return fn
    return deco


def compute(d: Data, name: str) -> np.ndarray:
    with quiet():
        s = REGISTRY[name].fn(d).astype(np.float32)
    s[~d.base.valid] = np.nan
    s[~np.isfinite(s)] = np.nan
    return s


def xrank(S: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Each day's place among that day's members, from -1 (lowest) to +1 (highest); NaN outside."""
    x = np.where(member, S, np.nan)
    r = pd.DataFrame(x).rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float32)
    n = np.isfinite(x).sum(axis=1, keepdims=True).astype(np.float32)
    with quiet():
        # pct ranks run 1/n..1: centre them so the middle stock is 0 whatever n is
        out = 2.0 * (r - 0.5 - 0.5 / np.maximum(n, 1)) * n / np.maximum(n - 1, 1)
    return out.astype(np.float32)


# ── momentum ──────────────────────────────────────────────────────────────────────────────────────
@signal("mom_12_1", "momentum", "Jegadeesh & Titman 1993: the past year's winners, last month skipped")
def _mom_12_1(d):
    return lag(rsum(d.base.lr, 231), 21)


@signal("mom_6_1", "momentum", "Jegadeesh & Titman 1993, six months")
def _mom_6_1(d):
    return lag(rsum(d.base.lr, 105), 21)


@signal("mom_12_1_vol", "momentum", "Barroso & Santa-Clara 2015 / Moskowitz et al. 2012: momentum per unit of risk")
def _mom_12_1_vol(d):
    return lag(rsum(d.base.lr, 231), 21) / rstd(d.base.r, 252)


@signal("resid_mom", "momentum", "Blitz, Huij & Martens 2011: momentum of what is left after the market's part")
def _resid_mom(d):
    b = d.base
    beta = lag(b.beta(252)[0], 21)
    e = b.r - beta * b.idx[:, None]
    return lag(rsum(e, 231), 21) / lag(rstd(e, 231), 21)


@signal("high52", "momentum", "George & Hwang 2004: nearness to the 52-week high")
def _high52(d):
    return d.base.P / rmax(d.base.P, 252)


@signal("frog", "momentum", "Da, Gurun & Warachka 2014: momentum built from many small moves (frog in the pan)")
def _frog(d):
    b = d.base
    pret = lag(rsum(b.lr, 231), 21)
    pos = lag(rmean((b.r > 0).astype(np.float32), 231), 21)
    neg = lag(rmean((b.r < 0).astype(np.float32), 231), 21)
    info = np.sign(pret) * (neg - pos)                   # information discreteness: low = continuous
    return pret * (1.0 - info)


@signal("trend_200", "momentum", "Brock, Lakonishok & LeBaron 1992: price over its 200-day average")
def _trend_200(d):
    return d.base.P / rmean(d.base.P, 200) - 1.0


@signal("ovn_mom", "momentum", "Lou, Polk & Skouras 2019: overnight returns persist")
def _ovn_mom(d):
    return rsum(d.base.lov, 252)


@signal("seasonal", "momentum", "Heston & Sadka 2008: the same calendar month in past years")
def _seasonal(d):
    m = rsum(d.base.lr, 21)
    parts = [lag(m, k) for k in (231, 483, 735)]
    return np.nanmean(np.stack(parts), axis=0)


# ── reversal ──────────────────────────────────────────────────────────────────────────────────────
@signal("rev_5", "reversal", "Lehmann 1990: last week's losers")
def _rev_5(d):
    return -rsum(d.base.lr, 5)


@signal("rev_5_vol", "reversal", "Lehmann 1990, per unit of the stock's own swings (the lab's reversal)")
def _rev_5_vol(d):
    return -rsum(d.base.lr, 5) / (rstd(d.base.r, 63) * np.sqrt(5.0))


@signal("rev_21", "reversal", "Jegadeesh 1990: last month's losers")
def _rev_21(d):
    return -rsum(d.base.lr, 21)


@signal("intr_rev", "reversal", "Lou, Polk & Skouras 2019: in-session returns reverse")
def _intr_rev(d):
    return -rsum(d.base.lit, 21)


@signal("resid_rev", "reversal", "Da, Liu & Schaumburg 2014: last week's move net of the market, reversed")
def _resid_rev(d):
    b = d.base
    e = b.r - lag(b.beta(252)[0], 1) * b.idx[:, None]
    return -rsum(e, 5) / rstd(e, 63)


# ── risk ──────────────────────────────────────────────────────────────────────────────────────────
@signal("lowvol", "risk", "Ang et al. 2006, Blitz & van Vliet 2007: the calm ones")
def _lowvol(d):
    return -rstd(d.base.r, 252)


@signal("lowvol_63", "risk", "the same over three months")
def _lowvol_63(d):
    return -rstd(d.base.r, 63)


@signal("lowbeta", "risk", "Frazzini & Pedersen 2014: betting against beta")
def _lowbeta(d):
    return -d.base.beta(252)[0]


@signal("ivol", "risk", "Ang, Hodrick, Xing & Zhang 2006: low idiosyncratic volatility")
def _ivol(d):
    return -d.base.beta(63)[1]


@signal("max", "risk", "Bali, Cakici & Whitelaw 2011: no lottery tickets (low max day in a month)")
def _max(d):
    r = np.nan_to_num(d.base.r, nan=-np.inf)
    top = -np.sort(-np.lib.stride_tricks.sliding_window_view(np.pad(r, ((20, 0), (0, 0)), constant_values=-np.inf), 21, axis=0), axis=-1)[..., :5]
    with quiet():
        top = np.where(np.isfinite(top), top, np.nan)
        return -np.nanmean(top, axis=-1)


@signal("lowskew", "risk", "Boyer, Mitton & Vorkink 2010: low skewness")
def _lowskew(d):
    return -pd.DataFrame(d.base.r).rolling(63, min_periods=44).skew().to_numpy(dtype=np.float32)


@signal("lowdown", "risk", "Ang, Chen & Xing 2006 (downside risk), long side: small falls")
def _lowdown(d):
    return -np.sqrt(rmean(np.minimum(d.base.r, 0) ** 2, 126))


# ── size and trading ──────────────────────────────────────────────────────────────────────────────
@signal("big", "size", "the large-company tilt: the index is weighted by size, these books are not")
def _big(d):
    return np.log(pd.DataFrame(d.panel.dv).rolling(63, min_periods=20).median().to_numpy(dtype=np.float32))


@signal("illiq", "size", "Amihud 2002: price impact per dollar (the less liquid)")
def _illiq(d):
    return np.log(rmean(np.abs(d.base.r) / np.where(d.panel.dv > 0, d.panel.dv, np.nan), 63) + 1e-15)


@signal("volume_shock", "size", "Gervais, Kaniel & Mingelgrin 2001: the high-volume return premium")
def _volume_shock(d):
    v = d.panel.v
    return rmean(v, 5) / rmean(v, 252)


@signal("lowturn", "size", "Datar, Naik & Radcliffe 1998: low turnover (dollar volume against its year)")
def _lowturn(d):
    return -np.log(rmean(d.panel.dv, 21) / rmean(d.panel.dv, 252))


# ── events ────────────────────────────────────────────────────────────────────────────────────────
@signal("pead", "event", "Bernard & Thomas 1989: the reaction to results, held 60 days")
def _pead(d):
    b, e = d.base, d.earnings
    rel = b.lr - np.log1p(np.clip(b.mkt, -0.6, 1.5))[:, None]
    two = rel + lag(rel, 1)                              # the results day and the day after
    vol = lag(rstd(b.r, 63), 2) * np.sqrt(2.0)
    stamp = np.full_like(two, np.nan)
    after = lag(e.astype(np.float32), 1) > 0             # row t is the day after a results day
    stamp[after] = (two / vol)[after]
    return pd.DataFrame(stamp).ffill(limit=60).to_numpy(dtype=np.float32)


@signal("ann_soon", "event", "Frazzini & Lamont 2007: results due within two weeks (a year or a quarter on)")
def _ann_soon(d):
    e = d.earnings.astype(np.float32)
    ahead = np.zeros_like(e)
    for k in (252, 63):
        for h in range(1, 11):                               # results were out k-h days ago: due in about h days
            ahead = np.maximum(ahead, lag(e, k - h))
    return np.nan_to_num(ahead)


@signal("insider_cluster", "event", "Lakonishok & Lee 2001, Cohen et al. 2012: officers and directors buying")
def _insider_cluster(d):
    n, usd = d.insider_buys
    count = rsum(n, 42, 1)
    size = rsum(usd, 42, 1) / rmean(d.panel.dv, 63)
    return np.log1p(np.nan_to_num(count)) + 0.1 * np.log1p(np.nan_to_num(size) * 1e4)


# ── company accounts (SEC filings, as known on the day: fundamentals.py) ───────────────────────────
def _pos(x):
    return np.where(x > 0, x, np.nan)


def mcap(d):
    return d.fund("shares") * d.panel.c


@signal("value_bm", "value", "Fama & French 1992: book value against market value")
def _value_bm(d):
    return _pos(d.fund("equity")) / mcap(d)


@signal("value_ep", "value", "Basu 1977: earnings yield")
def _value_ep(d):
    return d.fund("ni") / mcap(d)


@signal("value_cfp", "value", "Lakonishok, Shleifer & Vishny 1994: operating cash flow yield")
def _value_cfp(d):
    return d.fund("cfo") / mcap(d)


@signal("value_sp", "value", "Barbee, Mukherji & Raines 1996: sales against market value")
def _value_sp(d):
    return d.fund("rev") / mcap(d)


@signal("value_ebit_ev", "value", "Loughran & Wellman 2011 / Greenblatt: operating profit against enterprise value")
def _value_ebit_ev(d):
    debt = np.nan_to_num(d.fund("ltdebt"))
    cash = np.nan_to_num(d.fund("cash"))
    return d.fund("opinc") / _pos(mcap(d) + debt - cash)


def _gp(d):
    gp = d.fund("gp")
    alt = d.fund("rev") - d.fund("cogs")
    return np.where(np.isfinite(gp), gp, alt)


@signal("prof_gpa", "quality", "Novy-Marx 2013: gross profit over assets")
def _prof_gpa(d):
    return _gp(d) / _pos(d.fund("assets"))


@signal("prof_op", "quality", "Fama & French 2015 (RMW): operating profit less interest, over book equity")
def _prof_op(d):
    return (d.fund("opinc") - np.nan_to_num(d.fund("interest"))) / _pos(d.fund("equity"))


@signal("prof_roe", "quality", "Haugen & Baker 1996, Hou, Xue & Zhang 2015: return on equity")
def _prof_roe(d):
    return d.fund("ni") / _pos(d.fund("equity"))


@signal("prof_cfoa", "quality", "Ball et al. 2016: cash-based operating profitability over assets")
def _prof_cfoa(d):
    return d.fund("cfo") / _pos(d.fund("assets"))


@signal("inv_ag", "investment", "Cooper, Gulen & Schill 2008: slow asset growth")
def _inv_ag(d):
    return -(d.fund("assets") / _pos(d.fund("assets_1y")) - 1.0)


@signal("accruals", "quality", "Sloan 1996: earnings backed by cash (low accruals)")
def _accruals(d):
    return -(d.fund("ni") - d.fund("cfo")) / _pos(d.fund("assets"))


@signal("issuance", "investment", "Pontiff & Woodgate 2008, Daniel & Titman 2006: shares bought back, not issued")
def _issuance(d):
    sh = d.fund("shares")
    f = d.fund("split_factor")
    with np.errstate(invalid="ignore", divide="ignore"):
        before = lag(sh, 252) * f / lag(f, 252)               # a year ago, in today's shares
        return -np.log(sh / before)


@signal("growth_gp", "quality", "Asness, Frazzini & Pedersen 2019 (quality, growth): gross profit up on a year")
def _growth_gp(d):
    return (_gp(d) - d.fund("gp_1y")) / _pos(d.fund("assets"))


@signal("growth_rev", "quality", "sales growth on a year (Lakonishok et al. 1994 find the opposite: kept as a test)")
def _growth_rev(d):
    return d.fund("rev") / _pos(d.fund("rev_1y")) - 1.0


@signal("sue", "event", "Foster, Olsen & Shevlin 1984: the quarter's profit against the same quarter a year before")
def _sue(d):
    return (d.fund("ni_q") - d.fund("ni_q4")) / mcap(d)


@signal("fscore", "quality", "Piotroski 2000: eight of the nine accounting checks (the current ratio is not kept)")
def _fscore(d):
    ni, cfo, a, a1 = d.fund("ni"), d.fund("cfo"), d.fund("assets"), d.fund("assets_1y")
    rev, rev1, gp1, e, e1 = d.fund("rev"), d.fund("rev_1y"), d.fund("gp_1y"), d.fund("equity"), d.fund("equity_1y")
    ni1 = d.fund("ni_1y")
    gp = _gp(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        parts = [ni > 0, cfo > 0, ni / a > ni1 / a1, cfo > ni, e / a > e1 / a1, _issuance(d) >= -0.005,
                 gp / rev > gp1 / rev1, rev / a > rev1 / a1]
    score = np.sum([p.astype(np.float32) for p in parts], axis=0)
    return np.where(np.isfinite(ni) & np.isfinite(a), score, np.nan)


@signal("safety", "quality", "Asness, Frazzini & Pedersen 2019 (quality, safety): little long-term debt")
def _safety(d):
    return -np.nan_to_num(d.fund("ltdebt")) / _pos(d.fund("assets"))


@signal("rd_mcap", "value", "Chan, Lakonishok & Sougiannis 2001: research spending against market value")
def _rd_mcap(d):
    rd = np.where(np.isfinite(d.fund("rev")), np.nan_to_num(d.fund("rd")), np.nan)
    return rd / mcap(d)


@signal("payout", "value", "Boudoukh et al. 2007: dividends and buybacks against market value")
def _payout(d):
    has = np.isfinite(d.fund("rev"))
    paid = np.nan_to_num(d.fund("buyback")) + np.nan_to_num(d.fund("divs"))
    return np.where(has, paid, np.nan) / mcap(d)


@signal("big_mcap", "size", "the large-company tilt, by market value")
def _big_mcap(d):
    return np.log(mcap(d))


@signal("prof_op_rd", "quality", "Ball et al. 2016 / Novy-Marx: operating profit with research spending added back, over assets")
def _prof_op_rd(d):
    return (d.fund("opinc") + np.nan_to_num(d.fund("rd"))) / _pos(d.fund("assets"))


@signal("net_payout", "value", "Boudoukh et al. 2007: dividends and buybacks less new shares, against market value")
def _net_payout(d):
    return np.nan_to_num(_payout(d), nan=0.0) + np.nan_to_num(_issuance(d), nan=0.0) + np.where(np.isfinite(_payout(d)), 0.0, np.nan)
