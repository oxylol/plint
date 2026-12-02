"""The price table as plain arrays for the Rust scorer: one .npy per field, read once, shared by every run.

Everything the Book needs to move a position through a day (the night, the open, the session), what the
cost model reads (Costs.adv and Costs.sig, computed here by the lab's own code so the two cannot drift
apart), the universe, and the companies known to have been bought out."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..book import Costs
from ..config import Config
from ..pipeline import Lab
from ..research import full_panel
from ..util import quiet


def export(out: Path) -> None:
    lab = Lab(Config.from_env())
    panel = full_panel(lab)
    costs = Costs(panel, lab.cfg.slip_bps, lab.cfg.impact_coef)
    out.mkdir(parents=True, exist_ok=True)
    gone = set(lab.assets.gone())
    with quiet():
        arrays = {
            "o": panel.o, "c": panel.c, "h": panel.h, "l": panel.l, "v": panel.v, "vw": panel.vw,
            "ret": panel.ret, "ovn": panel.ovn, "intr": panel.intr, "dv": panel.dv,
            "adv": costs.adv, "sig": costs.sig,
        }
    for k, a in arrays.items():
        np.save(out / f"{k}.npy", np.ascontiguousarray(a, dtype=np.float32))
    np.save(out / "member.npy", np.ascontiguousarray(panel.member, dtype=np.uint8))
    np.save(out / "days.npy", panel.days.astype(np.int32))
    np.save(out / "gone.npy", np.array([s in gone for s in panel.syms], dtype=np.uint8))
    meta = {"syms": panel.syms, "index": lab.cfg.index_symbol, "cash": lab.cfg.cash_symbol,
            "slip_bps": lab.cfg.slip_bps, "impact": lab.cfg.impact_coef, "fx_fee_bps": lab.cfg.fx_fee_bps,
            "start_cash": lab.cfg.start_cash, "T": panel.T, "N": panel.N,
            "first": int(panel.days[0]), "last": int(panel.days[-1])}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{panel.T} days x {panel.N} symbols, {int(panel.days[0])}..{int(panel.days[-1])} -> {out}")


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "/search/panel"))
