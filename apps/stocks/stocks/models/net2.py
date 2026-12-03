"""net2 on the live evening: the weights trained on Filip's PC (stocks/net2), its seeds (four training runs from
different random starts) averaged by rank, read on Plint's CPU; its holding rule is the one the climb picked for it.
The weights and their settings are in data/models/net2/ (spec.json and seed_*.pt), written by the training run;
until they are there it waits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..portfolio import TopK
from ..util import quiet
from .base import ScoreModel

HERE = Path("/data/models/net2")


def _spec() -> dict | None:
    try:
        return json.loads((HERE / "spec.json").read_text())
    except (FileNotFoundError, ValueError):
        return None


class Net2(ScoreModel):
    id, title, kind = "net2", "Neural network 2", "learned"
    what = ("A second network, trained on Filip's PC to make money rather than to rank: its next-day return over "
            "the index after costs, with a bonus for every trade.")
    _s = _spec()
    top = TopK(**_s["rule"]) if _s else TopK(k=15, hold_frac=0.2, max_new=8, every="day", max_hold=5)
    horizon = 5

    def score_table(self) -> np.ndarray:
        p = self.panel
        S = np.full((p.T, p.N), np.nan, dtype=np.float32)
        self._wait = ""
        spec = _spec()
        seeds = sorted(HERE.glob("seed_*.pt"))
        if spec is None or not seeds:
            self._wait = "waiting for its weights from the PC"
            return S
        import torch
        from ..net2 import features
        from ..net2.model import Net2 as Network
        from ..search.data import Data
        from ..search.signals import xrank
        cache = self.env.events.dir.parent if self.env.events is not None else Path("/cache")
        d = Data.from_panel(p, self.env.index, cache, self.env.cache.get("accounts_dir"))
        t = p.T - 1
        try:
            with quiet():
                X = features.table(d, rows=slice(t, t + 1))[t]
        except RuntimeError as e:                       # no company accounts read yet
            self._wait = f"waiting for company accounts ({e})"
            return S
        cols = np.flatnonzero(p.member[t])
        x = torch.from_numpy(X[cols].astype(np.float32))[None]
        pad = torch.zeros(1, len(cols), dtype=torch.bool)
        parts = []
        for path in seeds:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            c = blob["cfg"]
            net = Network(blob["F"], c["width"], c["depth"], c.get("heads", 4), c.get("dropout", 0.1), c.get("features", "all"))
            net.load_state_dict(blob["state"])
            net.eval()
            with torch.no_grad():
                row = np.full(p.N, np.nan, dtype=np.float32)
                # rounded as the backtest stored its scores (float16), so close calls fall as they did there
                row[cols] = net(x, pad)[0].numpy().astype(np.float16).astype(np.float32)
            parts.append(xrank(row[None], p.member[t:t + 1])[0])
        S[t] = np.nanmean(np.stack(parts), axis=0)
        self.fit_day = spec.get("fit_day")
        return S

    def waiting(self) -> str:
        return getattr(self, "_wait", "")
