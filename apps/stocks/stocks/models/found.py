"""Models found by the search (stocks/search, 2026-12-02): each a blend of published signals, ranked by day,
with its own holding rule, picked on the climb stretch and chosen on the judge stretch by rules written down
before either was looked at. One JSON file per model in models/found/; the signals are the search's own code,
so the live model and the one that was scored are the same thing (`tests/test_found.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..portfolio import TopK
from ..util import quiet
from .base import ScoreModel

SPECS = Path(__file__).parent / "found"


class Found(ScoreModel):
    kind = "rule"
    spec: dict = {}

    def score_table(self) -> np.ndarray:
        from ..search.data import Data
        from ..search.signals import compute, xrank
        from ..search.tables import composite
        self._wait = ""
        cache = self.env.events.dir.parent if self.env.events is not None else Path("/cache")
        d = Data.from_panel(self.panel, self.env.index, cache, self.env.cache.get("accounts_dir"))
        try:
            with quiet():
                # ranks rounded as the search kept them (float16), so the blend is the one that was scored
                ranks = {name: xrank(compute(d, name), self.panel.member).astype(np.float16).astype(np.float32)
                         for name in self.spec["w"]}
        except RuntimeError as e:                       # no company accounts read yet
            self._wait = f"waiting for company accounts ({e})"
            return np.full((self.panel.T, self.panel.N), np.nan, dtype=np.float32)
        return composite(self.spec["w"], ranks)

    def waiting(self) -> str:
        return getattr(self, "_wait", "")


def load() -> tuple[type, ...]:
    out = []
    for path in sorted(SPECS.glob("*.json")):
        spec = json.loads(path.read_text())
        rule = {k: v for k, v in spec["rule"].items()}
        horizon = {"day": 5, "week": 5, "month": 20}[rule["every"]]
        out.append(type(f"Found_{spec['id']}", (Found,), {
            "id": spec["id"], "title": spec["title"], "what": spec["what"], "spec": spec,
            "top": TopK(**rule), "horizon": horizon}))
    return tuple(out)
