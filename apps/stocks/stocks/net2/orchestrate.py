#!/usr/bin/env python3
"""The net2 climb, run on Plint's host (standard library only): trains each version on the PC over SSH, fetches
its scores, scores them in the stocks image with the Rust scorer, keeps the best, until an iteration gains less
than 0.05 points (Filip's rule). Each version is four seeds averaged by rank, in the climb as live: one seed's
score moved by 15 points with the seed alone (runs/fast/noise.json), so a one-seed climb picks lucky seeds.

    python3 orchestrate.py climb <run>        the climb, on the climb stretch only
    python3 orchestrate.py judge <run>        every iteration's best on the judge stretch (after the climb)
    python3 orchestrate.py final <run> <it>   train the picked version over all the years and keep its model

Iteration 1 is the best of the starting versions below, written down before any net2 figure existed; each next
iteration tries one change to each setting of the best version so far."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/storage/plint/stocks-search/net2")
APP = Path("/opt/plint/apps/stocks")
PC = "D:/plint-train"
STOP = 0.0005
SEEDS = (0, 1, 2, 3)            # a version is these seeds averaged, in the climb, the judge and live
FINAL_SEEDS = SEEDS
PARALLEL = 3                    # jobs in flight: the PC's two workers train one each, a third waits in the queue

BASE = {"width": 128, "depth": 2, "heads": 4, "dropout": 0.1, "features": "all", "tau": 0.1, "hold": 1,
        "lr": 0.001, "seq": 16, "epochs": 40, "epochs_next": 12, "cost_mult": 1.0,
        "prec": "bf16", "val_every": 2, "patience": 3,
        "clip": 0.15}                   # Filip's OK 2026-12-03, after run seeds4 (no clip) lost on the judge years
STARTS = [dict(BASE), {**BASE, "depth": 0}, {**BASE, "tau": 0.03}, {**BASE, "tau": 0.3}, {**BASE, "hold": 5},
          {**BASE, "features": "prices_only"}]
LADDERS = {"depth": [0, 1, 2, 3], "width": [32, 64, 128, 256, 512], "tau": [0.01, 0.03, 0.1, 0.3, 1.0],
           "hold": [1, 5], "lr": [0.0001, 0.0003, 0.001, 0.003], "dropout": [0.0, 0.1, 0.3],
           "features": ["all", "prices_only", "no_seq", "seq_only"], "cost_mult": [0.5, 1.0, 2.0]}


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)


def key(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True)


def name(cfg: dict) -> str:
    return "n2_" + hashlib.sha1(key(cfg).encode()).hexdigest()[:10]


def meta() -> dict:
    return json.loads((ROOT / "data" / "meta.json").read_text())


def sh(cmd: list[str], timeout: int = 7200) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])}…: {r.stderr.strip()[-400:] or r.stdout.strip()[-400:]}")
    return r.stdout


def train(cfg: dict, seed: int, fits: list[int], predict_to: int, tag: str, save_model: bool = False,
          kind: str = "net2", data: str = f"{PC}/data", root: Path = ROOT) -> Path:
    """One training on the PC; returns the local path of its score table. Retried when the PC is away. `kind`,
    `data` and `root` let the day trader's network (stocks/intraday/inet.py) use the same queue."""
    jid = f"{name(cfg)}_{tag}_s{seed}"
    local = root / "out" / f"{jid}.npy"
    if local.exists():
        return local
    job = {"id": jid, "kind": kind, "data": data, "out": f"{PC}/out", "cfg": {**cfg, "seed": seed}, "fits": fits,
           "predict_to": predict_to, "save_model": save_model}
    path = root / "jobs" / f"{jid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job))
    for attempt in range(10 ** 6):                  # the PC asleep or off: the climb waits for it
        try:
            if worker_alive():                      # the worker on the PC: queue the job, wait for its results
                sh(["scp", "-q", str(path), f"pc:{PC}/queue/{jid}.json"], 120)
                while True:
                    time.sleep(30)
                    state = sh(["plint", "pc", "run", f"if (Test-Path {PC}/out/{jid}.json) {{'done'}} elseif "
                                f"(Test-Path {PC}/queue/{jid}.failed) {{'failed'}} else {{'wait'}}"], 120).strip().splitlines()[-1]
                    if state == "done":
                        break
                    if state == "wait" and not worker_alive():
                        raise RuntimeError("the worker on the PC stopped")
                    if state == "failed":
                        err = sh(["plint", "pc", "run", f"Get-Content {PC}/out/{jid}.err -Tail 5"], 120)
                        raise RuntimeError(f"failed on the PC: {err.strip()[-300:]}")
            else:                                   # no worker: one process per job, as before
                sh(["scp", "-q", str(path), f"pc:{PC}/jobs/{jid}.json"], 120)
                script = "train.py" if kind == "net2" else "itrain.py"
                sh(["plint", "pc", "run", f"& {PC}/venv/Scripts/python.exe -W ignore {PC}/net2/{script} {PC}/jobs/{jid}.json"])
            files = [f"pc:{PC}/out/{jid}.npy", f"pc:{PC}/out/{jid}.json"] + ([f"pc:{PC}/out/{jid}.pt"] if save_model else [])
            (root / "out").mkdir(parents=True, exist_ok=True)
            sh(["scp", "-q", *files, str(root / "out") + "/"], 900)
            return local
        except Exception as e:                      # the PC asleep, off or busy: wait and try again
            if "failed on the PC" in str(e) and attempt >= 2:
                raise
            wait = min(10, 2 + 2 * attempt)
            say(f"{jid}: {str(e)[-160:]}; trying again in {wait} min")
            time.sleep(60 * wait)
    raise RuntimeError(f"{jid}: the PC did not answer")


def worker_alive() -> bool:
    try:
        out = sh(["plint", "pc", "run", f"if (Test-Path {PC}/worker.alive) {{ [int]((Get-Date) - (Get-Item {PC}/worker.alive).LastWriteTime).TotalSeconds }} else {{ 9999 }}"], 120)
        return int(out.strip().splitlines()[-1]) < 60
    except Exception:
        return False


def score(stretch: str, rule: str, tables: list[Path]) -> dict:
    out = sh(["docker", "run", "--rm", "--user", "1002:1002", "-v", f"{APP}:/app:ro", "-w", "/app",
              "-e", "PYTHONPATH=/app:/search/lib", "-e", "HOME=/tmp", "-v", "/mnt/storage/plint/stocks:/cache:ro",
              "-v", "/mnt/storage/plint/stocks-search:/search", "--cpus", "3", "plint/stocks:dev",
              "python", "-m", "stocks.net2.score", stretch, rule] + [f"/search/net2/out/{t.name}" for t in tables], 900)
    return json.loads(out.strip().splitlines()[-1])


def evaluate(cfgs: list[dict], seen: dict, log) -> list[dict]:
    """Train (every seed) and score every new version; returns their records."""
    mt = meta()
    todo = [c for c in cfgs if key(c) not in seen]
    jobs = [(c, s) for c in todo for s in SEEDS]
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        futs = {pool.submit(train, c, s, mt["fits_climb"], mt["climb"][1], "climb"): (key(c), s) for c, s in jobs}
        done = {}
        for f in cf.as_completed(futs):
            done.setdefault(futs[f][0], []).append(f.result())
    for c in todo:
        r = score("climb", "grid", sorted(done[key(c)]))
        rec = {"key": key(c), "cfg": c, "score": r["best"]["score"], "best": r["best"], "top": r["top"]}
        seen[rec["key"]] = rec
        log.write(json.dumps(rec) + "\n")
        log.flush()
        say(f"  {name(c)} {short(c)}: {rec['score']:+.2%} (edge {r['best']['vs_index_ann']:+.2%}, "
            f"{r['best']['trades_year']:.0f} trades a year, k={r['best']['rule']['k']})")
    return [seen[key(c)] for c in cfgs]


def short(c: dict) -> str:
    return " ".join(f"{k}={c[k]}" for k in ("depth", "width", "tau", "hold", "lr", "dropout", "features", "cost_mult"))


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
        say(f"iteration {len(steps)}: {steps[-1]['why']}: {top['score']:+.2%} (+{gain * 100:.3f} pt, {len(seen)} versions so far)")
        if gain < STOP:
            say(f"gain under {STOP * 100:.2f} points: the climb stops")
            break


def judge(run: str) -> None:
    """Every iteration's best, trained on through the judge stretch (fits made on its own rows, as live) and
    scored there with the holding rule the climb picked for it."""
    d = ROOT / "runs" / run
    steps = json.loads((d / "iterations.json").read_text())
    mt = meta()
    fits = mt["fits_climb"] + mt["fits_judge"]
    out = []
    uniq = {}
    for s in steps:
        uniq.setdefault(s["key"], s)
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        futs = {pool.submit(train, s["cfg"], seed, fits, mt["judge"][1], "judge"): (k, seed)
                for k, s in uniq.items() for seed in FINAL_SEEDS}
        tabs = {}
        for f in cf.as_completed(futs):
            tabs.setdefault(futs[f][0], []).append(f.result())
    res = {k: score("judge", json.dumps(s["best"]["rule"]), sorted(tabs[k]))["best"] for k, s in uniq.items()}
    for s in steps:
        j = res[s["key"]]
        out.append({"iteration": s["iteration"], "why": s["why"], "cfg": s["cfg"], "rule": s["best"]["rule"],
                    "climb": s["score"], "judge": j["score"], "judge_detail": j})
        say(f"iteration {s['iteration']}: climb {s['score']:+.2%}  judge {j['score']:+.2%} (edge {j['vs_index_ann']:+.2%}, "
            f"{j['trades_year']:.0f} trades a year)  {s['why']}")
    best = max(r["judge"] for r in out)
    pick = next(r for r in out if r["judge"] >= best - 0.005)
    (d / "judge.json").write_text(json.dumps({"rows": out, "pick": pick["iteration"]}, indent=1))
    say(f"pick: iteration {pick['iteration']}")


def final(run: str, iteration: int) -> None:
    """The picked version trained over every year up to now (the live model), every seed's weights kept."""
    d = ROOT / "runs" / run
    steps = json.loads((d / "iterations.json").read_text())
    s = next(x for x in steps if x["iteration"] == iteration)
    mt = meta()
    fits = mt["fits_all"] + [mt["T"] - 1]
    with cf.ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(lambda seed: train(s["cfg"], seed, fits, mt["T"] - 1, "final", save_model=True), FINAL_SEEDS))
    say("final models trained")


def noise(run: str) -> None:
    """How much a version's climb score moves with the seed alone: the run's best and the base version, six
    seeds each, scored one by one and as averages of 2, 3 and 6 seeds."""
    import itertools
    import statistics
    steps = json.loads((ROOT / "runs" / run / "iterations.json").read_text())
    mt = meta()
    out = {}
    for label, cfg in (("best", steps[-1]["cfg"]), ("base", BASE)):
        with cf.ThreadPoolExecutor(PARALLEL) as pool:
            tabs = list(pool.map(lambda s: train(cfg, s, mt["fits_climb"], mt["climb"][1], "climb"), range(6)))
        one = [score("climb", "grid", [t])["best"]["score"] for t in tabs]
        groups = {n: [score("climb", "grid", list(g))["best"]["score"] for g in itertools.islice(itertools.combinations(tabs, n), 6)]
                  for n in (2, 3)}
        six = score("climb", "grid", tabs)["best"]["score"]
        out[label] = {"one": one, "two": groups[2], "three": groups[3], "six": six}
        say(f"{label}: one seed {' '.join(f'{x:+.1%}' for x in one)} (sd {statistics.pstdev(one):.1%}); "
            f"two {' '.join(f'{x:+.1%}' for x in groups[2])}; three {' '.join(f'{x:+.1%}' for x in groups[3])}; six {six:+.1%}")
    (ROOT / "runs" / run / "noise.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, run = sys.argv[1], sys.argv[2]
    {"climb": climb, "judge": judge, "noise": noise}.get(cmd, lambda r: final(r, int(sys.argv[3])))(run)
