"""The day trader's Rust book (scorer/src/intraday.rs) against a plain Python replay of the same rules, on a made-up
5-minute market with gaps, a half day and stocks leaving the universe. Needs stocks_scorer (PYTHONPATH /search/lib);
skipped without it."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import stocks_scorer
except ImportError:                                     # pragma: no cover
    stocks_scorer = None

B = 78


def market(seed: int = 1, D: int = 7, N: int = 9) -> dict:
    rng = np.random.default_rng(seed)
    lr = rng.normal(0, 0.003, (D, B, N)).astype(np.float64)
    px = 50 * np.exp(np.cumsum(lr.reshape(D * B, N), axis=0)).reshape(D, B, N)
    o = (px * np.exp(rng.normal(0, 0.0005, px.shape))).astype(np.float32)
    c = px.astype(np.float32)
    gaps = rng.random((D, B, N)) < 0.04
    o[gaps], c[gaps] = np.nan, np.nan
    o[3, 42:], c[3, 42:] = np.nan, np.nan               # a half day
    member = (rng.random((D, N)) < 0.85).astype(np.uint8)
    spy = 400 * np.exp(np.cumsum(rng.normal(0, 0.001, D * B))).reshape(D, B)
    return {"o": o, "c": c, "member": member, "half": rng.uniform(0.5, 6, (D, N)).astype(np.float32),
            "tod": np.linspace(2.0, 0.9, B).astype(np.float32), "adv": rng.uniform(1e7, 1e9, (D, N)).astype(np.float32),
            "sig": rng.uniform(0.01, 0.03, (D, N)).astype(np.float32), "spy_o": (spy * 0.9999).astype(np.float32),
            "spy_c": spy.astype(np.float32), "days": np.arange(20200101, 20200101 + D, dtype=np.int32)}


def write(m: dict, d: Path) -> None:
    for k, v in m.items():
        np.save(d / f"{k}.npy", v)
    N = m["o"].shape[2]
    (d / "meta.json").write_text(json.dumps({"syms": [f"S{j}" for j in range(N)], "slip_bps": 1.0, "impact": 1.0,
                                             "start_cash": 10000.0}))


def replay(m: dict, sigs: list[np.ndarray], w: list[float], rule: dict, d0: int, d1: int) -> tuple[list[float], int]:
    o, c, member = m["o"], m["c"], m["member"]
    D, _, N = o.shape
    k, hf, mn, mh = rule["k"], rule["hold_frac"], rule["max_new"], rule.get("max_hold")
    first, last_new = rule.get("first", 0), rule.get("last_new", 70)

    def rate(d, b, j, usd):
        h = float(m["half"][d, j])
        half = h * float(m["tod"][b]) if math.isfinite(h) and h > 0 else 20.0
        a, s = float(m["adv"][d, j]), float(m["sig"][d, j])
        push = 1.0 * s * math.sqrt(max(usd, 0) / a) if math.isfinite(a) and a > 0 else 0.0
        return (half + 1.0) / 1e4 + push

    def score(d, b, j):
        tot, anyv = 0.0, False
        for sg, wk in zip(sigs, w):
            if wk == 0:
                continue
            v = int(sg[d, b, j])
            if v == 255:
                tot += np.float32(wk) * np.float32(125.0)
            else:
                tot += np.float32(wk) * np.float32(v)
                anyv = True
        return tot if anyv else None

    cash, eq, fills = 10000.0, [10000.0], 0
    for d in range(d0, d1 + 1):
        held: list[dict] = []
        for b in range(B):
            for p in held:
                x = float(c[d, b, p["j"]])
                if math.isfinite(x) and x > 0 and p["px"] > 0:
                    p["value"] *= x / p["px"]
                    p["px"] = x
                p["bars"] += 1
            if b == B - 1:
                break
            cands = []
            for j in range(N):
                if member[d, j] and math.isfinite(float(c[d, b, j])):
                    s = score(d, b, j)
                    if s is not None:
                        cands.append((-float(np.float32(s)), j))
            cands.sort()
            rank = {j: r for r, (_, j) in enumerate(cands)}
            keep_to = max(k, math.ceil(hf * len(cands)))
            sells = [i for i, p in enumerate(held) if p["j"] in rank and
                     (rank[p["j"]] >= keep_to or (mh is not None and p["bars"] >= mh and rank[p["j"]] >= k))]
            buys = []
            if first <= b <= last_new:
                room = k - (len(held) - len(sells))
                for _, j in cands[:k]:
                    if len(buys) >= min(room, mn):
                        break
                    if all(p["j"] != j for p in held):
                        buys.append(j)
            if not sells and not buys:
                continue
            nb = b + 1
            for p in held:
                x = float(o[d, nb, p["j"]])
                if math.isfinite(x) and x > 0 and p["px"] > 0:
                    p["value"] *= x / p["px"]
                    p["px"] = x
            equity = cash + sum(p["value"] for p in held)
            gone = []
            for i in sells:
                p = held[i]
                if not math.isfinite(float(o[d, nb, p["j"]])):
                    continue
                cash += p["value"] * (1 - rate(d, nb, p["j"], p["value"]))
                fills += 1
                gone.append(i)
            held = [p for i, p in enumerate(held) if i not in gone]
            target = equity / k
            ok = [j for j in buys if math.isfinite(float(o[d, nb, j])) and float(o[d, nb, j]) > 0]
            if ok and cash > 1e-6:
                need = sum(target * (1 + rate(d, nb, j, target)) for j in ok)
                scale = min(cash / need, 1.0)
                for j in ok:
                    spend = target * scale
                    if spend < 0.05 * target:
                        continue
                    r = rate(d, nb, j, spend)
                    cash -= spend
                    fills += 1
                    held.append({"j": j, "value": spend / (1 + r), "px": float(o[d, nb, j]), "bars": 0})
                if -1e-6 < cash < 0:
                    cash = 0.0
        for p in held:
            cash += p["value"] * (1 - rate(d, B - 1, p["j"], p["value"]))
            fills += 1
        eq.append(cash)
    return eq, fills


def _rate(m: dict, d: int, b: int, j: int, usd: float) -> float:
    h = float(m["half"][d, j])
    half = h * float(m["tod"][b]) if math.isfinite(h) and h > 0 else 20.0
    a, s = float(m["adv"][d, j]), float(m["sig"][d, j])
    return (half + 1.0) / 1e4 + (s * math.sqrt(max(usd, 0) / a) if math.isfinite(a) and a > 0 else 0.0)


@unittest.skipIf(stocks_scorer is None, "stocks_scorer is not built")
class IntradayBook(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.m = market()
        write(self.m, self.dir)
        rng = np.random.default_rng(7)
        D, _, N = self.m["o"].shape
        self.sigs = []
        for _ in range(3):
            s = rng.integers(0, 251, (D, B, N)).astype(np.uint8)
            s[rng.random(s.shape) < 0.05] = 255
            self.sigs.append(s)
        self.mk = stocks_scorer.Intraday(str(self.dir), self.sigs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matches_python(self):
        rules = [dict(k=1, hold_frac=0.0, max_new=1), dict(k=3, hold_frac=0.3, max_new=2, max_hold=4),
                 dict(k=5, hold_frac=0.5, max_new=5, first=6, last_new=40), dict(k=2, hold_frac=0.2, max_new=1, max_hold=1)]
        weights = [[1.0, 0.0, 0.0], [0.5, -1.0, 0.25], [0.0, 0.0, -2.0]]
        D = self.m["o"].shape[0]
        for rule in rules:
            for w in weights:
                r = self.mk.many([], [{"w": w, "d0": 1, "d1": D - 1, "equity": True, **rule}])[0]
                eq, fills = replay(self.m, self.sigs, w, rule, 1, D - 1)
                self.assertEqual(r["fills"], fills, (rule, w))
                np.testing.assert_allclose(r["equity"], eq, rtol=1e-10, err_msg=str((rule, w)))

    def test_live_book_matches(self):
        """stocks/intraday/book.py, the live book, decides and fills as the Rust scorer does."""
        from stocks.intraday.book import Day, Rule
        m, D = self.m, self.m["o"].shape[0]
        N = m["o"].shape[2]
        syms = [f"S{j}" for j in range(N)]
        for rule_d, w in ((dict(k=3, hold_frac=0.3, max_new=2, max_hold=4), [0.5, -1.0, 0.25]),
                          (dict(k=1, hold_frac=0.0, max_new=1), [0.0, 0.0, -2.0])):
            rule = Rule.of(rule_d)
            r = self.mk.many([], [{"w": w, "d0": 1, "d1": D - 1, "equity": True, **rule_d}])[0]
            cash, eq = 10000.0, [10000.0]
            for d in range(1, D):
                day = Day(cash)
                for b in range(B):
                    day.mark({syms[j]: float(m["c"][d, b, j]) for j in range(N)})
                    if b == B - 1:
                        break
                    scores = {}
                    for j in range(N):
                        if m["member"][d, j] and np.isfinite(m["c"][d, b, j]):
                            tot, anyv = np.float32(0), False
                            for sg, wk in zip(self.sigs, w):
                                if wk:
                                    v = int(sg[d, b, j])
                                    tot += np.float32(wk) * np.float32(125.0 if v == 255 else v)
                                    anyv |= v != 255
                            if anyv:
                                scores[syms[j]] = float(tot)
                    day.decide(scores, b, rule)
                    nb = b + 1
                    rate = lambda s, usd, d=d, nb=nb: _rate(m, d, nb, syms.index(s), usd)
                    day.fill({syms[j]: float(m["o"][d, nb, j]) for j in range(N)}, rate, rule.k)
                cash = day.close(lambda s, usd, d=d: _rate(m, d, B - 1, syms.index(s), usd))
                eq.append(cash)
            np.testing.assert_allclose(r["equity"], eq, rtol=1e-10, err_msg=str(rule_d))

    def test_table_equals_one_signal_blend(self):
        D = self.m["o"].shape[0]
        a = self.mk.many([self.sigs[1]], [{"s": 0, "d0": 0, "d1": D - 1, "k": 3, "equity": True}])[0]
        b = self.mk.many([], [{"w": [0.0, 1.0, 0.0], "d0": 0, "d1": D - 1, "k": 3, "equity": True}])[0]
        np.testing.assert_allclose(a["equity"], b["equity"], rtol=1e-12)

    def test_cash_every_night_and_session_index(self):
        D = self.m["o"].shape[0]
        ix = self.mk.index(0, D - 1)
        want = [10000.0]
        for d in range(D):
            so = self.m["spy_o"][d][np.isfinite(self.m["spy_o"][d])][0]
            sc = self.m["spy_c"][d][np.isfinite(self.m["spy_c"][d])][-1]
            want.append(want[-1] * float(sc) / float(so))
        np.testing.assert_allclose(ix["equity"], want, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
