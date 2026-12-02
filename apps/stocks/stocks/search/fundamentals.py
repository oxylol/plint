"""Company accounts from the SEC's XBRL facts, as they were known on each day.

Every fact carries the day it was filed; a value is usable from the first trading day after that, never
from the end of the period it describes (that would be months of looking ahead). A period reported twice
(a restatement, or the same quarter repeated in the next year's filing) keeps the value first filed.

Flows (revenue, profit, cash from operations…) are summed over the last four quarters; a fourth quarter
that is only in the annual report is the year less the nine months before it. Shares outstanding follow
the panel's splits between filings, so a market value is not halved by a split the accounts have not
caught up with yet."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEC = Path("/search/sec")
FACTS = SEC / "facts.parquet"
FUND = Path("/search/fund")

# each variable: the tags that can carry it, in order of preference (a company may switch tags over the years)
FLOWS = {
    "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"],
    "gp": ["GrossProfit"],
    "opinc": ["OperatingIncomeLoss"],
    "ni": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "rd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "interest": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock"],
    "divs": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
}
STOCKS = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liab": ["Liabilities"],
    "cur_assets": ["AssetsCurrent"],
    "cur_liab": ["LiabilitiesCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "ltdebt": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
    "shares": ["dei:EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding",
               "WeightedAverageNumberOfSharesOutstandingBasic"],
}


def _day(s: str | None) -> int:
    return int(s.replace("-", "")) if s else 0


def tags_for(variables: list[str]) -> set[str]:
    """The XBRL tags behind these variables (`ni_q`, `shares_1y`, … as Accounts names them)."""
    out = set()
    for v in variables:
        base = v[:-3] if v.endswith("_1y") else v
        base = "ni" if base in ("ni_q", "ni_q4") else base
        out.update(FLOWS.get(base, []) + STOCKS.get(base, []))
    return out


_NS = re.compile(r'"(?!units")([a-z][\w-]*)":\{"[A-Z]')     # a namespace key; a tag's "units" is not one
_DECODE = json.JSONDecoder()


def _tags_in(text: str, tags: list[str]):
    """(tag, its JSON object) for each wanted tag in one company's facts file, decoding only those objects: a whole
    file can be hundreds of megabytes once parsed. A tag is "ns:Name" for namespaces other than us-gaap."""
    starts = [(m.start(), m.group(1)) for m in _NS.finditer(text)]
    for full in tags:
        ns, tag = full.split(":", 1) if ":" in full else ("us-gaap", full)
        needle = f'"{tag}":{{'
        at = text.find(needle)
        while at >= 0:
            owner = max((s for s in starts if s[0] < at), default=(0, ""))[1]
            if owner == ns:
                yield full, _DECODE.raw_decode(text, at + len(needle) - 1)[0]
                break
            at = text.find(needle, at + 1)


def read_facts(zip_path: Path = SEC / "companyfacts.zip", links_path: Path = SEC / "links.json", say=print,
               tags: set[str] | None = None) -> pd.DataFrame:
    """The facts of the companies the panel can trade, for the tags above (or only `tags`): one row per fact."""
    links = json.loads(links_path.read_text())
    want_cik = {int(c) for c in links}
    tags = tags or {t for d in (FLOWS, STOCKS) for v in d.values() for t in v}
    # one company at a time into compact columns (a list of Python tuples for every fact would not fit the live
    # container's memory)
    tag_list = sorted(tags)
    tag_code = {t: i for i, t in enumerate(tag_list)}
    cols = {k: [] for k in ("cik", "tag", "start", "end", "val", "filed", "form", "fp")}
    codes = {"form": {}, "fp": {}}                 # a few distinct labels, kept as numbers until the end
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        names = {int(n[3:13]): n for n in z.namelist() if n.startswith("CIK") and n[3:13].isdigit()}
        found = sorted(want_cik & set(names))
        say(f"companyfacts: {len(found)} of {len(want_cik)} linked companies have facts")
        for i, cik in enumerate(found, 1):
            text = z.read(names[cik]).decode("utf-8", "replace")
            part = {k: [] for k in cols}
            for full, body in _tags_in(text, tag_list):
                if True:
                    for unit, items in body.get("units", {}).items():
                        if unit not in ("USD", "shares"):
                            continue
                        for it in items:
                            v = it.get("val")
                            if v is None:
                                continue
                            part["tag"].append(tag_code[full])
                            part["start"].append(_day(it.get("start")))
                            part["end"].append(_day(it.get("end")))
                            part["val"].append(float(v))
                            part["filed"].append(_day(it.get("filed")))
                            part["form"].append(it.get("form", ""))
                            part["fp"].append(it.get("fp") or "")
            del text
            k = len(part["tag"])
            if k:
                cols["cik"].append(np.full(k, cik, dtype=np.int64))
                cols["tag"].append(np.array(part["tag"], dtype=np.int16))
                for c in ("start", "end", "filed"):
                    cols[c].append(np.array(part[c], dtype=np.int32))
                cols["val"].append(np.array(part["val"], dtype=np.float64))
                cols["form"].append(np.array([codes["form"].setdefault(x, len(codes["form"])) for x in part["form"]], dtype=np.int16))
                cols["fp"].append(np.array([codes["fp"].setdefault(x, len(codes["fp"])) for x in part["fp"]], dtype=np.int16))
                n += k
            if i % 250 == 0:
                say(f"companyfacts: {i} of {len(found)} read, {n} facts")
    if not n:
        return pd.DataFrame(columns=["cik", "tag", "start", "end", "val", "filed", "form", "fp"])
    out = {"cik": np.concatenate(cols.pop("cik")),
           "tag": pd.Categorical.from_codes(np.concatenate(cols.pop("tag")), categories=tag_list)}
    for c in ("start", "end", "val", "filed"):
        out[c] = np.concatenate(cols.pop(c))
    for c in ("form", "fp"):
        out[c] = pd.Categorical.from_codes(np.concatenate(cols.pop(c)), categories=list(codes[c]))
    return pd.DataFrame(out, copy=False)        # labels stay categorical: millions of strings would not fit


def _ord(d: np.ndarray) -> np.ndarray:
    """yyyymmdd → days since 1970 (for durations)."""
    s = pd.to_datetime(pd.Series(d).astype(str), format="%Y%m%d", errors="coerce")
    return ((s - pd.Timestamp("1970-01-01")).dt.days).to_numpy()


def _pick(df: pd.DataFrame, tags: list[str]) -> pd.DataFrame:
    """Facts of the first tag that reports each period; per period, the value first filed."""
    f = df[df["tag"].isin(tags)].copy()
    if f.empty:
        return f
    f["tag"] = f["tag"].astype(str)                 # one variable's facts: few enough for plain strings
    f["prio"] = f["tag"].map({t: i for i, t in enumerate(tags)})
    # the first filing of a period wins whatever tag it used (a later filing may relabel it); the tag order
    # only breaks a tie within one filing day
    f = f.sort_values(["cik", "start", "end", "filed", "prio"])
    return f.drop_duplicates(["cik", "start", "end"], keep="first")


def flow_ttm(df: pd.DataFrame, tags: list[str]) -> pd.DataFrame:
    """[cik, known, end, val]: the trailing four quarters' sum, known from the day its last part was filed.
    Falls back to the annual figure where quarters cannot be put together."""
    f = _pick(df, tags)
    if f.empty:
        return pd.DataFrame(columns=["cik", "known", "end", "val"])
    f = f[f["start"] > 0].copy()
    f["dur"] = _ord(f["end"].to_numpy()) - _ord(f["start"].to_numpy())
    f["e"] = _ord(f["end"].to_numpy())
    out = []
    for cik, g in f.groupby("cik", sort=False):
        q = g[(g["dur"] >= 80) & (g["dur"] <= 100)][["e", "val", "filed", "start"]]
        yr = g[(g["dur"] >= 350) & (g["dur"] <= 380)]
        nine = g[(g["dur"] >= 255) & (g["dur"] <= 285)]
        quarters = {int(r.e): (float(r.val), int(r.filed)) for r in q.itertuples()}
        # a fourth quarter only in the annual report: the year less the nine months that started with it
        for r in yr.itertuples():
            if any(abs(int(r.e) - e) <= 10 for e in quarters):
                continue
            m = nine[nine["start"] == r.start]
            if len(m):
                n9 = m.iloc[0]
                quarters[int(r.e)] = (float(r.val) - float(n9.val), max(int(r.filed), int(n9.filed)))
                continue
            # no nine-month figure: the year less its three quarters, where all three are there
            three = [min((e for e in quarters if abs(e - (int(r.e) - 91 * k)) <= 20), default=None,
                         key=lambda e: abs(e - (int(r.e) - 91 * k))) for k in (1, 2, 3)]
            if all(x is not None for x in three) and len(set(three)) == 3:
                quarters[int(r.e)] = (float(r.val) - sum(quarters[x][0] for x in three),
                                      max([int(r.filed)] + [quarters[x][1] for x in three]))
        ends = sorted(quarters)
        for i, e in enumerate(ends):
            parts, known = [quarters[e]], quarters[e][1]
            want = e
            for _ in range(3):
                want -= 91
                near = [x for x in ends[:i] if abs(x - want) <= 20]
                if not near:
                    break
                x = min(near, key=lambda x: abs(x - want))
                parts.append(quarters[x])
                known = max(known, quarters[x][1])
                want = x
            if len(parts) == 4:
                out.append((cik, known, e, sum(p[0] for p in parts)))
        for r in yr.itertuples():                       # the annual figure stands where the quarters do not
            out.append((cik, int(r.filed), int(r.e), float(r.val)))
    res = pd.DataFrame(out, columns=["cik", "known", "end", "val"])
    # per day known, the newest period; a period known twice keeps its first
    res = res.sort_values(["cik", "end", "known"]).drop_duplicates(["cik", "end"], keep="first")
    return res


def quarter_flow(df: pd.DataFrame, tags: list[str]) -> pd.DataFrame:
    """[cik, known, end, val] of single quarters (for the earnings surprise)."""
    f = _pick(df, tags)
    if f.empty:
        return pd.DataFrame(columns=["cik", "known", "end", "val"])
    f = f[f["start"] > 0].copy()
    dur = _ord(f["end"].to_numpy()) - _ord(f["start"].to_numpy())
    f = f[(dur >= 80) & (dur <= 100)]
    return pd.DataFrame({"cik": f["cik"], "known": f["filed"], "end": _ord(f["end"].to_numpy()), "val": f["val"]})


def stock_values(df: pd.DataFrame, tags: list[str]) -> pd.DataFrame:
    if tags == STOCKS["shares"]:
        # a company with several share classes reports each on the cover page: one filing's are added up
        f = df[df["tag"].isin(tags)].assign(tag=lambda x: x["tag"].astype(str)).drop_duplicates(["cik", "tag", "end", "filed", "val"])
        avg = f["tag"] == "WeightedAverageNumberOfSharesOutstandingBasic"
        if avg.any():
            # the quarter's average share count, where a company reports no count at a date (several classes
            # are left out of the bulk file): taken as the count at the quarter's end
            d0 = _ord(f.loc[avg, "end"].to_numpy()) - _ord(f.loc[avg, "start"].to_numpy())
            q = f[avg][(d0 >= 80) & (d0 <= 100)]
            has_count = set(f.loc[~avg, "cik"])
            q = q[~q["cik"].isin(has_count)].assign(start=0)
            f = pd.concat([f[~avg], q], ignore_index=True)
        f = f.groupby(["cik", "tag", "start", "end", "filed"], as_index=False).agg(val=("val", "sum"), form=("form", "first"), fp=("fp", "first"))
        df = f
    f = _pick(df, tags)
    if f.empty:
        return pd.DataFrame(columns=["cik", "known", "end", "val"])
    return pd.DataFrame({"cik": f["cik"], "known": f["filed"], "end": _ord(f["end"].to_numpy()), "val": f["val"]})


class Mapper:
    """Puts per-company series onto the panel: row t of a symbol holds what its company had filed before
    that trading day (the newest period among them)."""

    def __init__(self, days: np.ndarray, syms: list[str], links: dict):
        self.days, self.syms = days, syms
        self.ix = {s: j for j, s in enumerate(syms)}
        self.spans: dict[int, list[tuple[int, int, int]]] = {}
        for cik, rows in links.items():
            for sym, lo, hi in rows:
                if sym in self.ix:
                    a = 0 if lo.startswith("0000") else _day(lo)
                    b = 99991231 if hi.startswith("9999") else _day(hi)
                    self.spans.setdefault(int(cik), []).append((self.ix[sym], a, b))

    def put(self, series: pd.DataFrame, lag_end: int | None = None) -> np.ndarray:
        """series [cik, known, end, val] → [T, N]. With `lag_end` (days), the value of the period ending about
        that long before the newest one known (for a year-on-year change)."""
        T, N = len(self.days), len(self.syms)
        out = np.full((T, N), np.nan, dtype=np.float32)
        if series.empty:
            return out
        if self._ords is None:
            self._ords = _ord(self.days)
        seen_end = np.full((T, N), -np.inf)
        for cik, g in series.groupby("cik", sort=False):
            spans = self.spans.get(int(cik))
            if not spans:
                continue
            rows = np.searchsorted(self.days, g["known"].to_numpy(), side="right")   # usable the next trading day
            ends = g["end"].to_numpy()
            vals = g["val"].to_numpy(dtype=np.float64)
            order = np.lexsort((ends, rows))
            rows, ends, vals = rows[order], ends[order], vals[order]
            ev_val = np.full(T + 1, np.nan)
            ev_end = np.full(T + 1, np.nan)
            hit = np.zeros(T + 1, dtype=bool)
            best_end, cur, hist = -1, np.nan, {}
            for r, e, v in zip(rows, ends, vals):
                e = int(e)
                hist.setdefault(e, v)                       # a period keeps the value first filed
                if e >= best_end:
                    best_end = e
                    if lag_end is None:
                        cur = hist[e]
                    else:
                        want = e - lag_end
                        near = [x for x in hist if abs(x - want) <= 45]
                        cur = hist[min(near, key=lambda x: abs(x - want))] if near else np.nan
                ev_val[r], ev_end[r], hit[r] = cur, best_end, True
            idx = np.where(hit[:T], np.arange(T), -1)
            idx = np.maximum.accumulate(idx)
            have = idx >= 0
            col = np.where(have, ev_val[np.clip(idx, 0, None)], np.nan)
            end = np.where(have, ev_end[np.clip(idx, 0, None)], np.nan)
            col[(self._ords - end) > 460] = np.nan          # a period that ended over 15 months ago is stale
            for j, a, b in spans:
                m = (self.days >= a) & (self.days <= b) & np.isfinite(col)
                if seen_end is not None:
                    m &= ~(end <= seen_end[:, j])           # two companies on one symbol and day: the newer accounts
                    seen_end[m, j] = end[m]
                out[m, j] = col[m]
        return out

    _ords: np.ndarray | None = None


def split_factor(c: np.ndarray, ret: np.ndarray) -> np.ndarray:
    """[T, N] running product of share splits seen in the panel (a 2-for-1 doubles it from that day on):
    the raw close against the total return, where the two disagree by more than a quarter."""
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = c / np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
        k = (1.0 + ret) / raw
    jump = np.where(np.isfinite(k) & ((k > 1.25) | (k < 0.8)), k, 1.0)
    return np.cumprod(jump.astype(np.float64), axis=0)


class Accounts:
    """Every variable onto a panel, made when first asked for: `acc["ni_q"]` is a [T, N] table. The search
    builds all of them once (`build`); a live evening builds only those its models' signals read."""

    FLOW_LAGS = ("rev", "ni", "gp", "cfo")          # these also get the value a year before (`<name>_1y`)
    STOCK_LAGS = ("assets", "equity")

    def __init__(self, days: np.ndarray, syms: list[str], c: np.ndarray, ret: np.ndarray, facts: pd.DataFrame,
                 links: dict):
        self.days, self.c, self.ret, self.facts = days, c, ret, facts
        self.mp = Mapper(days, syms, links)
        self.made: dict[str, np.ndarray] = {}
        self.read = set(facts["tag"].unique())

    def names(self) -> list[str]:
        out = []
        for n in FLOWS:
            out += [n] + ([f"{n}_1y"] if n in self.FLOW_LAGS else [])
        for n in STOCKS:
            out += [n] + ([f"{n}_1y"] if n in self.STOCK_LAGS else [])
        return out + ["ni_q", "ni_q4", "split_factor"]

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.made:
            self.made[name] = self._make(name).astype(np.float32)
        return self.made[name]

    def _make(self, name: str) -> np.ndarray:
        base, lag = (name[:-3], 365) if name.endswith("_1y") else (name, None)
        if name != "split_factor" and not (tags_for([name]) & self.read):
            raise RuntimeError(f"{name} was not read")       # the model waits rather than read a blank
        if name == "split_factor":
            return split_factor(self.c, self.ret)
        if name in ("ni_q", "ni_q4"):
            return self.mp.put(quarter_flow(self.facts, FLOWS["ni"]), lag_end=364 if name == "ni_q4" else None)
        if base in FLOWS:
            return self.mp.put(flow_ttm(self.facts, FLOWS[base]), lag_end=lag)
        if base == "shares":
            # shares follow the panel's splits since the filing they came from
            s = stock_values(self.facts, STOCKS["shares"])
            f = self["split_factor"].astype(np.float64)
            known_row = _known_rows(self.mp, s, self.days)
            cols = np.arange(f.shape[1])[None, :]
            with np.errstate(invalid="ignore"):
                adj = f / np.where(known_row >= 0, f[np.clip(known_row, 0, None), cols], np.nan)
            return self.mp.put(s) * adj
        if base in STOCKS:
            return self.mp.put(stock_values(self.facts, STOCKS[base]), lag_end=lag)
        raise KeyError(name)


def build(d, say=print) -> dict[str, np.ndarray]:
    """Every variable onto the search's panel, saved under /search/fund."""
    FUND.mkdir(parents=True, exist_ok=True)
    if FACTS.exists():
        facts = pd.read_parquet(FACTS)
    else:
        facts = read_facts(say=say)
        facts.to_parquet(FACTS, index=False)
    say(f"facts: {len(facts)} rows, {facts['cik'].nunique()} companies")
    links = json.loads((SEC / "links.json").read_text())
    acc = Accounts(d.panel.days, d.panel.syms, d.panel.c, d.panel.ret, facts, links)
    t0, t1 = d.climb
    for name in acc.names():
        arr = acc[name]
        np.save(FUND / f"{name}.npy", arr)
        if name != "split_factor":
            cover = float(np.isfinite(arr[t0:t1 + 1][d.panel.member[t0:t1 + 1]]).mean())
            say(f"fund {name}: covers {cover:.0%} of the climb's universe")
    return acc.made


def _known_rows(mp: Mapper, series: pd.DataFrame, days: np.ndarray) -> np.ndarray:
    """[T, N] the row on which the value in use was first usable (−1 where none)."""
    s = series.assign(val=np.searchsorted(days, series["known"].to_numpy(), side="right").astype(np.float64))
    arr = mp.put(s[["cik", "known", "end", "val"]])
    return np.where(np.isfinite(arr), arr, -1).astype(np.int64)
