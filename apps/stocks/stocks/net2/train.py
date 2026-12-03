"""net2's walk-forward training, on the PC's GPU. Standalone (numpy + torch + model.py beside it):

    python train.py <job.json>

job: {"id", "data": folder of export.py's files, "out": folder, "cfg": {...}, "fits": [rows], "predict_to": row}

Each fit is made on the row it lists, from rows whose outcome was complete before it (hold + 2 sessions of gap),
with the last VAL rows before it held out to stop training; it then scores the rows up to the next fit. A fit
starts from the one before it (fewer epochs), as the lab refits.

What it is taught (the reward): each evening the scores become a portfolio, softmax(score / tau) over the day's
universe; the reward is that portfolio's return from the next open over `hold` sessions (a day's worth), less the
index's, less what changing the portfolio from the day before costs (the lab's spread and slip per stock), plus the
declared bonus per trade: 0.5 points a year per 1,000 trades a year, a trade being one name bought or sold
(Filip's choice). Training maximises its average. With cfg "clip", each stock's move in the reward is capped at
that (0.15: +-15 % a day), in training and in the held-out check only: the climb of 2026-12-03 without it learned to
chase 2021's meme spikes and lost on the judge years. The score that picks a version stays the real book's."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import Net2  # noqa: E402

BONUS_PER_TRADE_DAY = 0.005 / 1000
VAL = 126
START = 273                     # a year of history before the signals mean anything
M = 1024                        # stocks per day, padded (the universe is 1,000)


def load(folder: Path, dev: str):
    Xm = np.load(folder / "X.npy", mmap_mode="r")                                          # float16, 1 GB
    X = torch.empty(Xm.shape, dtype=torch.float16, device=dev)
    for a in range(0, Xm.shape[0], 128):                       # a little at a time: the PC's memory is its own
        X[a:a + 128] = torch.from_numpy(np.ascontiguousarray(Xm[a:a + 128])).to(dev)
    del Xm
    member = np.load(folder / "member.npy").astype(bool)
    T, N = member.shape
    idx = np.zeros((T, M), dtype=np.int64)
    pad = np.ones((T, M), dtype=bool)
    for t in range(T):
        cols = np.flatnonzero(member[t])[:M]
        idx[t, :len(cols)] = cols
        pad[t, :len(cols)] = False
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    data = {"X": X, "idx": t(idx), "pad": t(pad),
            "R1": t(np.load(folder / "R1.npy")), "R5": t(np.load(folder / "R5.npy")),
            "idx1": t(np.load(folder / "idx1.npy")), "idx5": t(np.load(folder / "idx5.npy")),
            "cost": t(np.load(folder / "cost.npy")), "T": T, "N": N}
    return data


def day_batch(D, rows: torch.Tensor):
    """Inputs of these rows, gathered to the day's universe: x [B, M, F], pad [B, M], cols [B, M]."""
    cols = D["idx"][rows]
    x = D["X"][rows.unsqueeze(1), cols].float()
    return x, D["pad"][rows], cols


def rewards(D, cfg, w_full: torch.Tensor, rows: torch.Tensor, w_prev: torch.Tensor | None):
    """Per-day reward of the full-width weights w_full [B, N] (consecutive rows)."""
    h = cfg["hold"]
    R = D["R1"] if h == 1 else D["R5"] / 5.0
    I = D["idx1"] if h == 1 else D["idx5"] / 5.0
    Rr = R[rows]
    if cfg.get("clip"):
        Rr = Rr.clamp(-cfg["clip"], cfg["clip"])
    rp = (w_full * Rr).sum(-1)
    prev = torch.cat([w_prev.unsqueeze(0) if w_prev is not None else w_full[:1], w_full[:-1]], 0)
    dw = (w_full - prev).abs()
    fill_row = torch.clamp(rows + 1, max=D["T"] - 1)
    cost = (dw * D["cost"][fill_row]).sum(-1) * cfg.get("cost_mult", 1.0)
    neff = 1.0 / (w_full * w_full).sum(-1).clamp_min(1e-6)
    bonus = BONUS_PER_TRADE_DAY * dw.sum(-1) * neff * cfg.get("bonus_mult", 1.0)
    r = torch.log1p(rp.clamp_min(-0.99)) - torch.log1p(I[rows].clamp_min(-0.99)) - cost + bonus
    if w_prev is None:
        r = r[1:]
    return r


def weights(model, D, cfg, rows, train: bool = False):
    x, pad, cols = day_batch(D, rows)
    # training in bfloat16 (four times faster on the RX 9070 XT, measured); scores for use in full precision, so
    # close ranks do not tie
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=train and cfg.get("prec") == "bf16" and x.is_cuda):
        s = model(x, pad)
    s = s.float().masked_fill(pad, -1e9)
    w = torch.softmax(s / cfg["tau"], dim=-1)
    full = torch.zeros(len(rows), D["N"], device=w.device)
    full.scatter_add_(1, cols, w.masked_fill(pad, 0.0))
    return s, full, pad, cols


def evaluate(model, D, cfg, lo: int, hi: int, chunk: int = 32) -> float:
    model.eval()
    out, prev = [], None
    with torch.no_grad():
        for a in range(lo, hi + 1, chunk):
            rows = torch.arange(a, min(a + chunk, hi + 1), device=D["X"].device)
            _, w, _, _ = weights(model, D, cfg, rows)
            out.append(rewards(D, cfg, w, rows, prev))
            prev = w[-1]
    model.train()
    return float(torch.cat(out).mean()) * 252


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run(job, load(Path(job["data"]), dev))


INIT = __import__("threading").Lock()


def run(job: dict, D: dict) -> None:
    """One job on data already loaded (the worker keeps it on the card for every job)."""
    cfg = job["cfg"]
    dev = D["X"].device.type
    rng = np.random.default_rng(cfg.get("seed", 0))
    tic = time.time()
    F = D["X"].shape[-1]
    with INIT:                                      # the starting weights follow the seed, whichever thread
        torch.manual_seed(cfg.get("seed", 0))
        model = Net2(F, cfg["width"], cfg["depth"], cfg.get("heads", 4), cfg.get("dropout", 0.1), cfg.get("features", "all")).to(dev)
    S = np.full((D["T"], D["N"]), np.nan, dtype=np.float16)
    fits, log = job["fits"], []
    h, L = cfg["hold"], cfg.get("seq", 16)
    for i, tf in enumerate(fits):
        known = tf - h - 2
        va0, va1 = known - VAL, known
        tr1 = va0 - h - 2
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))
        best, best_state, bad = -1e9, None, 0
        max_ep = cfg.get("epochs", 40) if i == 0 else cfg.get("epochs_next", 12)
        patience = cfg.get("patience", 5) if i == 0 else 2
        steps = max(1, (tr1 - START) // L)
        for ep in range(max_ep):
            for _ in range(steps):
                s0 = int(rng.integers(START, tr1 - L))
                rows = torch.arange(s0, s0 + L, device=dev)
                _, w, _, _ = weights(model, D, cfg, rows, train=True)
                loss = -rewards(D, cfg, w, rows, None).mean() * 100
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if (ep + 1) % cfg.get("val_every", 1) and ep < max_ep - 1:
                continue                                # the held-out half year is checked every val_every epochs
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
            for a in range(tf, t_end, 64):
                rows = torch.arange(a, min(a + 64, t_end), device=dev)
                s, _, pad, cols = weights(model, D, cfg, rows)
                s, pad, cols = s.float().cpu().numpy(), pad.cpu().numpy(), cols.cpu().numpy()
                for k, t in enumerate(rows.cpu().numpy()):
                    ok = ~pad[k]
                    S[t, cols[k][ok]] = s[k][ok]
        model.train()
        log.append({"fit": int(tf), "epochs": ep + 1, "val_reward_year": best, "seconds": round(time.time() - tic)})
        print(f"fit {i + 1}/{len(fits)} row {tf}: {ep + 1} epochs, validation {best:+.3f} a year, {time.time() - tic:.0f}s", flush=True)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{job['id']}.npy", S)
    if job.get("save_model"):
        torch.save({"cfg": cfg, "F": F, "state": model.state_dict()}, out / f"{job['id']}.pt")
    (out / f"{job['id']}.json").write_text(json.dumps({"id": job["id"], "cfg": cfg, "fits": log, "device": dev,
                                                        "seconds": round(time.time() - tic)}))


if __name__ == "__main__":
    main(sys.argv[1])
