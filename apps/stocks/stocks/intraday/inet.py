#!/usr/bin/env python3
"""The day trader network's climb, run on Plint's host (standard library only), through the PC's job queue of
net2 (stocks/net2/orchestrate.py): each version is four seeds trained walk-forward on the PC, scored on the climb
stretch by the Rust day-trader book over a grid of holding rules; one setting changed at a time until an iteration
gains under 0.05 points (Filip's rule). Then every step's best on the judge stretch (judge), and the pick's live
weights (final).

    python3 stocks/intraday/inet.py climb <run> | judge <run> | final <run> <iteration>"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "net2"))
import orchestrate as o2  # noqa: E402

ROOT = Path("/mnt/storage/plint/stocks-search/intraday/netruns")
APP = o2.APP
DATA = f"{o2.PC}/iday"
STOP = 0.0005
SEEDS = (0, 1, 2, 3)
PARALLEL = 3

BASE = {"width": 128, "depth": 1, "heads": 4, "dropout": 0.1, "features": "all", "tau": 0.1, "lr": 0.001,
        "epochs": 30, "epochs_next": 8, "cost_mult": 1.0, "prec": "bf16", "patience": 3, "batch": 8, "thin": 2}
STARTS = [dict(BASE), {**BASE, "depth": 0}, {**BASE, "tau": 0.03}, {**BASE, "tau": 0.3}, {**BASE, "features": "signals"},
          {**BASE, "features": "raw"}]
LADDERS = {"depth": [0, 1, 2], "width": [64, 128, 256], "tau": [0.01, 0.03, 0.1, 0.3, 1.0],
           "lr": [0.0003, 0.001, 0.003], "dropout": [0.0, 0.1, 0.3], "features": ["all", "signals", "raw"],
           "cost_mult": [0.5, 1.0, 2.0, 4.0]}


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)


def meta() -> dict:
    return json.loads(Path("/mnt/storage/plint/stocks-search/intraday/net/meta.json").read_text())


def train(cfg: dict, seed: int, fits: list[int], predict_to: int, tag: str, save_model: bool = False) -> Path:
    return o2.train(cfg, seed, fits, predict_to, tag, save_model, kind="iday", data=DATA, root=ROOT)


def score(stretch: str, rule: str, tables: list[Path]) -> dict:
    out = o2.sh(["docker", "run", "--rm", "--user", "1002:1002", "-v", f"{APP}:/app:ro", "-w", "/app",
                 "-e", "PYTHONPATH=/app:/search/lib", "-e", "HOME=/tmp", "-v", "/mnt/storage/plint/stocks-search:/search",
                 "--cpus", "3", "--memory", "3g", "plint/stocks:dev", "python", "-m", "stocks.intraday.iscore", stretch, rule]
                + [f"/search/intraday/netruns/out/{t.name}" for t in tables], 1800)
    return json.loads(out.strip().splitlines()[-1])


def short(c: dict) -> str:
    return " ".join(f"{k}={c[k]}" for k in LADDERS)


def evaluate(cfgs: list[dict], seen: dict, log) -> list[dict]:
    mt = meta()
    todo = [c for c in cfgs if o2.key(c) not in seen]
    jobs = [(c, s) for c in todo for s in SEEDS]
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        futs = {pool.submit(train, c, s, mt["fits_climb"], mt["climb"][1], "climb"): (o2.key(c), s) for c, s in jobs}
        done = {}
        for f in cf.as_completed(futs):
            done.setdefault(futs[f][0], []).append(f.result())
    for c in todo:
        r = score("climb", "grid", sorted(done[o2.key(c)]))
        rec = {"key": o2.key(c), "cfg": c, "score": r["best"]["score"], "best": r["best"], "top": r["top"]}
        seen[rec["key"]] = rec
        log.write(json.dumps(rec) + "\n")
        log.flush()
        b = r["best"]
        say(f"  {o2.name(c)} {short(c)}: {rec['score']:+.2%} ({b['trades_day']:.1f} trades a day, k={b['rule']['k']})")
    return [seen[o2.key(c)] for c in cfgs]


def moves(cfg: dict) -> list[dict]:
    out = []
    for k, ladder in LADDERS.items():
        if cfg[k] not in ladder:
            continue
        i = ladder.index(cfg[k])
        near = [ladder[j] for j in (i - 1, i + 1) if 0 <= j < len(ladder)] if k != "features" else [v for v in ladder if v != cfg[k]]
        out += [{**cfg, k: v} for v in near]
    return out


def climb(run: str) -> None:
    d = ROOT / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    seen = {}
    if (d / "tried.jsonl").exists():
        for line in (d / "tried.jsonl").read_text().splitlines():
            r = json.loads(line)
            seen[r["key"]] = r
    log = open(d / "tried.jsonl", "a")
    path = d / "iterations.json"
    steps = json.loads(path.read_text()) if path.exists() else []
    if not steps:
        say(f"iteration 1: {len(STARTS)} starting versions")
        res = evaluate(STARTS, seen, log)
        best = max(res, key=lambda r: r["score"])
        steps = [{**best, "iteration": 1, "gain": None, "why": "best start", "tried": len(seen)}]
        path.write_text(json.dumps(steps, indent=1))
        say(f"iteration 1: {best['score']:+.2%}  {short(best['cfg'])}")
    while True:
        best = steps[-1]
        cands = moves(best["cfg"])
        say(f"iteration {len(steps) + 1}: {len(cands)} changes to try")
        res = evaluate(cands, seen, log)
        top = max(res, key=lambda r: r["score"])
        gain = top["score"] - best["score"]
        if gain <= 0:
            steps.append({**best, "iteration": len(steps) + 1, "gain": 0.0, "why": "no change helps", "tried": len(seen)})
            path.write_text(json.dumps(steps, indent=1))
            say(f"iteration {len(steps)}: no change helps; best stays {best['score']:+.2%}: the climb stops")
            break
        changed = [k for k in LADDERS if top["cfg"][k] != best["cfg"][k]]
        steps.append({**top, "iteration": len(steps) + 1, "gain": gain, "why": ", ".join(f"{k}={top['cfg'][k]}" for k in changed),
                      "tried": len(seen)})
        path.write_text(json.dumps(steps, indent=1))
        say(f"iteration {len(steps)}: {steps[-1]['why']}: {top['score']:+.2%} (+{gain * 100:.3f} pt)")
        if gain < STOP:
            say(f"gain under {STOP * 100:.2f} points: the climb stops")
            break


def judge(run: str) -> None:
    d = ROOT / "runs" / run
    steps = json.loads((d / "iterations.json").read_text())
    mt = meta()
    fits = mt["fits_climb"] + mt["fits_judge"]
    uniq = {}
    for s in steps:
        uniq.setdefault(s["key"], s)
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        futs = {pool.submit(train, s["cfg"], seed, fits, mt["judge"][1], "judge"): k for k, s in uniq.items() for seed in SEEDS}
        tabs = {}
        for f in cf.as_completed(futs):
            tabs.setdefault(futs[f], []).append(f.result())
    res = {k: score("judge", json.dumps(s["best"]["rule"]), sorted(tabs[k]))["best"] for k, s in uniq.items()}
    out = []
    for s in steps:
        j = res[s["key"]]
        out.append({"iteration": s["iteration"], "why": s["why"], "cfg": s["cfg"], "rule": s["best"]["rule"],
                    "climb": s["score"], "judge": j["score"], "judge_detail": j})
        say(f"iteration {s['iteration']}: climb {s['score']:+.2%}  judge {j['score']:+.2%} ({j['trades_day']:.1f} trades a day)  {s['why']}")
    best = max(r["judge"] for r in out)
    pick = next(r for r in out if r["judge"] >= best - 0.005)
    (d / "judge.json").write_text(json.dumps({"rows": out, "pick": pick["iteration"]}, indent=1))
    say(f"pick: iteration {pick['iteration']}")


def final(run: str, iteration: int) -> None:
    d = ROOT / "runs" / run
    s = next(x for x in json.loads((d / "iterations.json").read_text()) if x["iteration"] == iteration)
    mt = meta()
    fits = mt["fits_all"] + [mt["D"] - 1]
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda seed: train(s["cfg"], seed, fits, mt["D"] - 1, "final", save_model=True), SEEDS))
    say("final models trained")


if __name__ == "__main__":
    cmd, run = sys.argv[1], sys.argv[2]
    {"climb": climb, "judge": judge}.get(cmd, lambda r: final(r, int(sys.argv[3])))(run)
