"""The search's view of the market: the exported price table as a lab Panel (so the lab's own feature code runs
on it unchanged), the event tables put onto its rows and columns, and the windows."""
from __future__ import annotations

import copy
import json
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..features import Base
from ..panel import FIELDS, Panel
from . import CLIMB, EXAM_START, JUDGE

PANEL_DIR = Path("/search/panel")
FUND_DIR = Path("/search/fund")
CACHE_DIR = Path("/cache")


class Data:
    def __init__(self, panel_dir: Path = PANEL_DIR, cache_dir: Path = CACHE_DIR):
        self.dir, self.cache = Path(panel_dir), Path(cache_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        days = np.load(self.dir / "days.npy")
        data = {f: np.load(self.dir / f"{f}.npy") for f in FIELDS if f != "n"}
        data["n"] = np.full_like(data["c"], np.nan)                 # trade counts are not exported (not used)
        member = np.load(self.dir / "member.npy").astype(bool)
        self.panel = Panel(days, self.meta["syms"], data, member)
        self.panel._cache["dv"] = np.load(self.dir / "dv.npy")
        self.panel._cache["ovn"] = np.load(self.dir / "ovn.npy")
        self.panel._cache["intr"] = np.load(self.dir / "intr.npy")
        self.index = self.meta["index"]
        self.cut: int | None = None
        self.fund_dir = FUND_DIR

    @classmethod
    def from_panel(cls, panel: Panel, index: str, cache_dir: Path, fund_dir=None) -> "Data":
        """The live evening's market (the lab's own panel), for a found model to score. `fund_dir`: a folder of
        accounts tables for this panel, or a mapping that makes them (fundamentals.Accounts)."""
        d = cls.__new__(cls)
        d.dir, d.cache, d.meta = None, Path(cache_dir), {}
        d.panel, d.index, d.cut, d.fund_dir = panel, index, None, fund_dir
        return d

    def upto(self, t: int) -> "Data":
        """The same market as it stood at the close of row t: nothing after it (the leak check)."""
        d = copy.copy(self)
        d.__dict__ = {k: v for k, v in self.__dict__.items() if k not in ("base", "earnings", "insider_buys")}
        d.panel = self.panel.upto(t)
        d.cut = t + 1
        if "earnings" in self.__dict__:
            d.__dict__["earnings"] = self.earnings[: t + 1]
        if "insider_buys" in self.__dict__:
            d.__dict__["insider_buys"] = tuple(a[: t + 1] for a in self.insider_buys)
        return d

    @property
    def T(self) -> int:
        return self.panel.T

    @property
    def N(self) -> int:
        return self.panel.N

    @cached_property
    def base(self) -> Base:
        return Base(self.panel, self.index)

    def rows(self, d0: int, d1: int) -> tuple[int, int]:
        days = self.panel.days
        return int(np.searchsorted(days, d0)), int(np.searchsorted(days, d1, side="right")) - 1

    @property
    def climb(self) -> tuple[int, int]:
        return self.rows(*CLIMB)

    @property
    def judge(self) -> tuple[int, int]:
        return self.rows(*JUDGE)

    @property
    def exam(self) -> tuple[int, int]:
        return self.rows(EXAM_START, 99991231)

    def fund(self, name: str) -> np.ndarray:
        """A company-accounts variable on the panel (`fundamentals.build`): what was filed before that day."""
        if self.fund_dir is None:
            raise RuntimeError("no company accounts for this panel")
        a = self.fund_dir[name] if not isinstance(self.fund_dir, Path) else np.load(self.fund_dir / f"{name}.npy")
        return a if self.cut is None else a[: self.cut]

    # ── events, as [T, N] tables: row t holds what was public by that evening ──────────────────────
    def _event_rows(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        p = self.panel
        df = df[df["sym"].isin(p.ix)]
        t = np.searchsorted(p.days, df["day"].to_numpy())           # the first trading day on or after it
        ok = t < p.T
        df = df[ok]
        return t[ok], df["sym"].map(p.ix).to_numpy(), df

    @cached_property
    def earnings(self) -> np.ndarray:
        """[T, N] bool: a results day (the first session that could react to the release)."""
        df = pd.read_parquet(self.cache / "events" / "earnings.parquet", columns=["sym", "day"])
        t, j, _ = self._event_rows(df)
        out = np.zeros((self.T, self.N), dtype=bool)
        out[t, j] = True
        return out

    @cached_property
    def insider_buys(self) -> tuple[np.ndarray, np.ndarray]:
        """([T, N] distinct officers/directors buying that day, [T, N] dollars bought that day)."""
        df = pd.read_parquet(self.cache / "events" / "insiders.parquet",
                             columns=["sym", "day", "owner", "officer", "director", "usd"])
        df = df[df["officer"] | df["director"]]
        t, j, df = self._event_rows(df)
        g = pd.DataFrame({"t": t, "j": j, "owner": df["owner"].to_numpy(), "usd": df["usd"].to_numpy()})
        agg = g.groupby(["t", "j"]).agg(n=("owner", "nunique"), usd=("usd", "sum")).reset_index()
        n = np.zeros((self.T, self.N), dtype=np.float32)
        usd = np.zeros((self.T, self.N), dtype=np.float32)
        n[agg["t"], agg["j"]] = agg["n"].to_numpy()
        usd[agg["t"], agg["j"]] = agg["usd"].to_numpy()
        return n, usd
