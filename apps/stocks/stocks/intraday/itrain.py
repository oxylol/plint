"""The day trader network's walk-forward training, on the PC's GPU. Standalone (numpy + torch), run by the PC's
worker (stocks/net2/worker.py, jobs with "kind": "iday") or by hand:

    python itrain.py <job.json>

job: {"id", "data": folder of export.py's files, "out": folder, "cfg": {...}, "fits": [rows], "predict_to": row}

What it is taught (the reward), a whole session at a time: at each bar's close the scores of the day's stocks and
one score for cash become a portfolio, softmax(score / tau); it earns that portfolio's return to the next decision,
pays the cost of every change from the bar before (buying from cash at the first bar, selling everything at the
close), and is measured against the index over the same session. Profit after costs only (Filip's choice): no
bonus for trading. Fits are made every half year on the days before, the last VAL days held out to stop training,
each starting from the one before (fewer epochs), as net2."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

VAL = 63                        # a quarter held out before each fit
START = 30                      # the first days have no volume history
B = 78
INIT = threading.Lock()

GROUPS = {"all": None, "signals": ("sig_",), "raw": ("rel_", "surge_", "bar", "tod_", "mkt_", "half", "size", "vol_day")}


class Net(nn.Module):
    def __init__(self, F: int, width: int, depth: int, heads: int, dropout: float, mask: np.ndarray):
        super().__init__()
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.float32))
        self.enc = nn.Sequential(nn.Linear(F, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width), nn.GELU())
        self.mix = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True,
                                                                    norm_first=True), depth) if depth else None
        self.head = nn.Linear(width, 1)
        self.cash = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1))

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, M, F], pad [S, M] -> stock scores [S, M], cash score [S]."""
        h = self.enc(x * self.mask)
        if self.mix is not None:
            h = self.mix(h, src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        return self.head(h).squeeze(-1), self.cash(pooled).squeeze(-1)


def feature_mask(names: list[str], group: str) -> np.ndarray:
    pre = GROUPS[group]
    return np.array([1.0 if pre is None or n.startswith(pre) else 0.0 for n in names], dtype=np.float32)


def load(folder: Path, dev: str) -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    Xm = np.load(folder / "X.npy", mmap_mode="r")
    X = torch.empty(Xm.shape, dtype=torch.float16, device=dev)
    for a in range(0, Xm.shape[0], 32):                    # a little at a time: the PC's memory is its own
        X[a:a + 32] = torch.from_numpy(np.ascontiguousarray(Xm[a:a + 32])).to(dev)
    del Xm
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    idx = np.load(folder / "idx.npy")
    return {"X": X, "pad": t(idx < 0), "R": t(np.load(folder / "R.npy")), "rate": t(np.load(folder / "rate.npy")),
            "spy": t(np.load(folder / "spy.npy")), "D": X.shape[0], "M": X.shape[2], "meta": meta}


def day_weights(model: Net, D: dict, cfg: dict, days: torch.Tensor, train: bool):
    """Scores and portfolios of whole days: w [n, B, M] (stocks), wc [n, B] (cash), s [n, B, M]."""
    n = len(days)
    x = D["X"][days].reshape(n * B, D["M"], -1).float()
    pad = D["pad"][days].unsqueeze(1).expand(n, B, D["M"]).reshape(n * B, D["M"])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=train and cfg.get("prec") == "bf16" and x.is_cuda):
        s, sc = model(x, pad)
    s = s.float().masked_fill(pad, -1e9)
    logits = torch.cat([s, sc.float().unsqueeze(-1)], -1) / cfg["tau"]
    p = torch.softmax(logits, -1)
    return p[:, :-1].reshape(n, B, -1), p[:, -1].reshape(n, B), s.reshape(n, B, -1)


def rewards(D: dict, cfg: dict, w: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
    """Each day's log return over the session index, after costs. The last bar's decision is to sell all."""
    w = w.clone()
    w[:, B - 1] = 0.0
    R, rate = D["R"][days], D["rate"][days] * cfg.get("cost_mult", 1.0)
    port = (w * R).sum(-1)                                                       # [n, B]
    prev = torch.cat([torch.zeros_like(w[:, :1]), w[:, :-1]], 1)
    cost = ((w - prev).abs() * rate).sum(-1)
    r = torch.log1p(port.clamp_min(-0.99)).sum(-1) - cost.sum(-1) - torch.log1p(D["spy"][days].clamp_min(-0.99)).sum(-1)
    return r


def evaluate(model: Net, D: dict, cfg: dict, lo: int, hi: int) -> float:
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(lo, hi, 8):
            days = torch.arange(a, min(a + 8, hi), device=D["X"].device)
            w, _, _ = day_weights(model, D, cfg, days, False)
            out.append(rewards(D, cfg, w, days))
    model.train()
    return float(torch.cat(out).mean()) * 252


def run(job: dict, D: dict) -> None:
    cfg = job["cfg"]
    dev = D["X"].device.type
    rng = np.random.default_rng(cfg.get("seed", 0))
    tic = time.time()
    F = D["X"].shape[-1]
    mask = feature_mask(D["meta"]["features"], cfg.get("features", "all"))
    with INIT:
        torch.manual_seed(cfg.get("seed", 0))
        model = Net(F, cfg["width"], cfg["depth"], cfg.get("heads", 4), cfg.get("dropout", 0.1), mask).to(dev)
    S = np.full((D["D"], B, D["M"]), np.nan, dtype=np.float16)
    fits, log = job["fits"], []
    bs = cfg.get("batch", 8)
    for i, tf in enumerate(fits):
        va0, va1 = tf - VAL, tf
        tr1 = va0 - 1
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))
        best, best_state, bad = -1e9, None, 0
        max_ep = cfg.get("epochs", 30) if i == 0 else cfg.get("epochs_next", 8)
        patience = cfg.get("patience", 3) if i == 0 else 2
        steps = max(1, (tr1 - START) // bs // cfg.get("thin", 2))
        for ep in range(max_ep):
            for _ in range(steps):
                days = torch.from_numpy(rng.integers(START, tr1, bs)).to(dev)
                w, _, _ = day_weights(model, D, cfg, days, True)
                loss = -rewards(D, cfg, w, days).mean() * 10
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            v = evaluate(model, D, cfg, va0, va1)
            if v > best + 1e-6:
                best, bad = v, 0
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        t_end = fits[i + 1] if i + 1 < len(fits) else job["predict_to"] + 1
        model.eval()
        with torch.no_grad():
            for a in range(tf, t_end, 8):
                days = torch.arange(a, min(a + 8, t_end), device=dev)
                _, _, s = day_weights(model, D, cfg, days, False)
                pad = D["pad"][days].unsqueeze(1).expand_as(s)
                s = s.masked_fill(pad, float("nan"))
                S[a:a + len(days)] = s.cpu().numpy().astype(np.float16)
        model.train()
        log.append({"fit": int(tf), "epochs": ep + 1, "val_reward_year": best, "seconds": round(time.time() - tic)})
        print(f"fit {i + 1}/{len(fits)} row {tf}: {ep + 1} epochs, validation {best:+.3f} a year, {time.time() - tic:.0f}s", flush=True)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{job['id']}.npy", S)
    if job.get("save_model"):
        torch.save({"cfg": cfg, "F": F, "features": D["meta"]["features"], "state": model.state_dict()}, out / f"{job['id']}.pt")
    (out / f"{job['id']}.json").write_text(json.dumps({"id": job["id"], "cfg": cfg, "fits": log, "device": dev,
                                                        "seconds": round(time.time() - tic)}))


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run(job, load(Path(job["data"]), dev))


if __name__ == "__main__":
    main(sys.argv[1])
