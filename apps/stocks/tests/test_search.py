"""The model search's own parts that can be checked without the real market: accounts dated by filing day,
trailing-year sums, two companies on one ticker, splits between filings, and the blend of signal ranks."""
import unittest

import numpy as np
import pandas as pd

from stocks.search.fundamentals import Mapper, flow_ttm, split_factor, stock_values
from stocks.search.signals import xrank
from stocks.search.tables import composite


def _e(day: int) -> int:
    return int((pd.Timestamp(str(day)) - pd.Timestamp("1970-01-01")).days)


DAYS = np.array([20200102, 20200103, 20200106, 20200107, 20200108, 20200109, 20200110], dtype=np.int32)


class Accounts(unittest.TestCase):
    def test_usable_the_trading_day_after_filing(self):
        mp = Mapper(DAYS, ["AAA", "BBB"], {"1": [["AAA", "0000-00-00", "9999-99-99"]]})
        s = pd.DataFrame({"cik": [1], "known": [20200103], "end": [_e(20191231)], "val": [10.0]})
        col = mp.put(s)[:, 0]
        self.assertTrue(np.isnan(col[:2]).all())          # filed on the 3rd: not on the 3rd itself
        self.assertEqual(col[2], 10.0)
        self.assertTrue(np.isnan(mp.put(s)[:, 1]).all())   # another symbol learns nothing

    def test_an_older_period_filed_later_does_not_replace_the_newest(self):
        mp = Mapper(DAYS, ["AAA"], {"1": [["AAA", "0000-00-00", "9999-99-99"]]})
        s = pd.DataFrame({"cik": [1, 1], "known": [20200103, 20200108], "end": [_e(20191231), _e(20190930)],
                          "val": [10.0, 99.0]})
        self.assertEqual(mp.put(s)[-1, 0], 10.0)

    def test_two_companies_on_one_ticker_do_not_blank_each_other(self):
        links = {"1": [["AAA", "0000-00-00", "9999-99-99"]], "2": [["AAA", "2019-01-01", "2020-12-31"]]}
        mp = Mapper(DAYS, ["AAA"], links)
        s = pd.DataFrame({"cik": [2], "known": [20200102], "end": [_e(20191231)], "val": [7.0]})
        self.assertEqual(mp.put(s)[-1, 0], 7.0)

    def test_trailing_year_from_quarters_with_and_without_nine_months(self):
        for nine in (True, False):
            q = [(1, "Revenues", st, en, float(v), fl, "10-Q", "Q") for st, en, fl, v in
                 [(20190101, 20190331, 20190501, 1), (20190401, 20190630, 20190801, 2),
                  (20190701, 20190930, 20191101, 3), (20200101, 20200331, 20200501, 5)]]
            q.append((1, "Revenues", 20190101, 20191231, 10.0, 20200220, "10-K", "FY"))
            if nine:
                q.append((1, "Revenues", 20190101, 20190930, 6.0, 20191101, "10-Q", "Q3"))
            f = pd.DataFrame(q, columns=["cik", "tag", "start", "end", "val", "filed", "form", "fp"])
            t = flow_ttm(f, ["Revenues"]).sort_values("end")
            self.assertEqual(t.iloc[-1]["val"], 2 + 3 + 4 + 5)
            self.assertEqual(t.iloc[-1]["known"], 20200501)   # known when its last part was filed

    def test_first_filing_wins_over_a_later_relabelled_copy(self):
        f = pd.DataFrame([(1, "RevenueFromContractWithCustomerExcludingAssessedTax", 20200101, 20200331, 4.0, 20200429, "10-Q", "Q1"),
                          (1, "Revenues", 20200101, 20200331, 4.0, 20210428, "10-Q", "Q1")],
                         columns=["cik", "tag", "start", "end", "val", "filed", "form", "fp"])
        from stocks.search.fundamentals import _pick
        got = _pick(f, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])
        self.assertEqual(int(got.iloc[0]["filed"]), 20200429)

    def test_share_classes_are_added_up(self):
        f = pd.DataFrame([(1, "dei:EntityCommonStockSharesOutstanding", 0, 20200131, 300.0, 20200205, "10-K", "FY"),
                          (1, "dei:EntityCommonStockSharesOutstanding", 0, 20200131, 50.0, 20200205, "10-K", "FY")],
                         columns=["cik", "tag", "start", "end", "val", "filed", "form", "fp"])
        from stocks.search.fundamentals import STOCKS
        self.assertEqual(stock_values(f, STOCKS["shares"])["val"].tolist(), [350.0])

    def test_split_factor_follows_a_two_for_one(self):
        c = np.array([[100.0], [101.0], [50.5], [51.0]], dtype=np.float32)
        ret = np.array([[np.nan], [0.01], [0.0], [0.0099]], dtype=np.float32)
        f = split_factor(c, ret)[:, 0]
        self.assertAlmostEqual(f[1], 1.0)
        self.assertAlmostEqual(f[2], 2.0, places=4)
        self.assertAlmostEqual(f[3], 2.0, places=3)


class Blend(unittest.TestCase):
    def test_ranks_run_minus_one_to_one_over_members_only(self):
        S = np.array([[3.0, 1.0, 2.0, 9.0]], dtype=np.float32)
        member = np.array([[True, True, True, False]])
        r = xrank(S, member)[0]
        self.assertAlmostEqual(r[0], 1.0, places=5)
        self.assertAlmostEqual(r[1], -1.0, places=5)
        self.assertAlmostEqual(r[2], 0.0, places=5)
        self.assertTrue(np.isnan(r[3]))

    def test_a_stock_one_signal_cannot_see_is_scored_by_the_others(self):
        a = np.array([[1.0, np.nan]], dtype=np.float32)
        b = np.array([[0.0, 0.5]], dtype=np.float32)
        out = composite({"a": 1.0, "b": 1.0}, {"a": a, "b": b})[0]
        self.assertAlmostEqual(out[0], 0.5)
        self.assertAlmostEqual(out[1], 0.5)


if __name__ == "__main__":
    unittest.main()


class Core(unittest.TestCase):
    def test_the_index_core_is_kept_and_not_sold_as_unranked(self):
        from stocks.portfolio import TopK
        from stocks.types import BookView, Holding
        top = TopK(k=2, hold_frac=0.5, max_new=2, core=0.5)
        view = BookView(10000.0, 0.0, {"SPY": Holding("SPY", 0.5, 3, "2026-01-01", 0.0),
                                       "AAA": Holding("AAA", 0.25, 3, "2026-01-01", 0.0)})
        orders = top.orders(["AAA", "BBB", "CCC", "DDD"], view)
        self.assertNotIn(("SPY", 0.0), [(o.symbol, o.weight) for o in orders])
        self.assertIn(("BBB", 0.25), [(o.symbol, o.weight) for o in orders])     # (1 - core) / k each
        self.assertFalse(any(o.symbol == "SPY" for o in orders))                 # at its share: left alone

    def test_the_core_is_bought_into_an_empty_book(self):
        from stocks.portfolio import TopK
        from stocks.types import BookView
        orders = TopK(k=2, core=0.25).orders(["AAA", "BBB", "CCC"], BookView(10000.0, 1.0, {}))
        self.assertEqual([(o.symbol, o.weight) for o in orders], [("AAA", 0.375), ("BBB", 0.375), ("SPY", 0.25)])
