"""The contestants. Each is a Model: given the market up to an evening and its own book, it says what to
hold from the next open."""
from __future__ import annotations

from .base import Env, Model, ScoreModel
from .events import Drift, Insiders
from .learned import Blend, Net, NetFast, Ridge, Trees
from .net2 import Net2
from .rules import Index, Momentum, Reversal, Trend
from .copy import Copy
from .found import load as _found

# the order the page lists them in when nothing else decides
FOUND = _found()                     # the models the search found (models/found/*.json)
CLASSES = (Index, Net, NetFast, Net2, Trees, Ridge, Blend, Momentum, Reversal, Drift, Insiders, Copy, Trend) + FOUND
AGENT = {"id": "agent", "title": "API agent", "kind": "agent",
         "what": "Claude reads the day's filings and news, writes a memo and trades at most four names a day, on $200 a month."}
DAYTRADER = {"id": "daytrader", "title": "Day trader", "kind": "intraday",
             "what": "Trades the 100 most traded stocks through the session, deciding every 5 minutes; all cash by the close."}
ORDER = ("index", "net", "netfast", "net2", "daytrader", "trees", "ridge", "blend", "agent", "momentum", "reversal", "drift", "insiders", "copy",
         "trend") + tuple(c.id for c in FOUND)


def build(enabled: tuple[str, ...] = ()) -> list[Model]:
    """Fresh instances of the models that run (all of them when `enabled` is empty). The agent is not one of
    these: it decides through the desk (agent/), and the pipeline gives it a book like the rest."""
    return [c() for c in CLASSES if not enabled or c.id in enabled]


__all__ = ["Env", "Model", "ScoreModel", "build", "CLASSES", "AGENT", "DAYTRADER", "ORDER"]
