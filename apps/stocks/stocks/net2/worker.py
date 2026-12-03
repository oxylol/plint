"""net2's training worker on the PC: loads the training data onto the GPU once and trains the jobs Plint puts in
the queue, one at a time, until a STOP file appears. Plint starts two of them (slots 0 and 1), each in its own ssh
session; that two separate processes share the card has run for hours, while four trainings side by side in one
process (threads and GPU streams) froze the PC hard on 2026-12-02. Each takes at most MEMORY of the card's memory.

    python worker.py <slot>

    queue/<id>.json      a job (as for train.py); renamed <id>.running while it trains, <id>.done or <id>.failed after
    out/<id>.npy|.json   its results, as train.py writes them
    worker.log           what it did; worker.alive is touched every few seconds by every slot"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402

ROOT = Path("D:/plint-train")
QUEUE, DATA = ROOT / "queue", ROOT / "data"
MEMORY = 0.25                   # of the card's 16 GB, per worker (VoiceStudio keeps its model there too): far from the point where Windows spills to RAM


def awake(busy: bool) -> None:
    """While jobs train, ask Windows not to sleep (as a video player does); when the queue is empty, let it."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if busy else 0))
    except Exception:
        pass


def log(text: str) -> None:
    with open(ROOT / "worker.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")


def main(slot: int) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if slot == 0:
        for stale in QUEUE.glob("*.running"):      # jobs cut off by a restart go back in the queue
            if stale.with_suffix(".json").exists():
                stale.unlink()
            else:
                stale.rename(stale.with_suffix(".json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(MEMORY)
    stamp = (DATA / "X.npy").stat().st_mtime
    D = train.load(DATA, dev)
    log(f"slot {slot} started on {dev} ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}), data {D['T']}x{D['N']}")
    busy = threading.Event()

    def heartbeat() -> None:                        # also while a job trains
        while True:
            (ROOT / "worker.alive").write_text(str(time.time()))
            awake(busy.is_set() or any(QUEUE.glob("*.json")))
            time.sleep(5)

    threading.Thread(target=heartbeat, daemon=True).start()
    while not (QUEUE / "STOP").exists():
        if (DATA / "X.npy").stat().st_mtime != stamp:   # new data from Plint: load it between jobs
            stamp = (DATA / "X.npy").stat().st_mtime
            del D
            torch.cuda.empty_cache()
            D = train.load(DATA, dev)
            log(f"slot {slot}: data reloaded")
        for path in sorted(QUEUE.glob("*.json")):
            running = path.with_suffix(".running")
            try:
                path.rename(running)
            except OSError:                             # the other slot took it
                continue
            busy.set()
            job = json.loads(running.read_text())
            tic = time.time()
            try:
                train.run(job, D)
                running.rename(running.with_suffix(".done"))
                log(f"{job['id']}: done in {time.time() - tic:.0f}s (slot {slot})")
            except Exception:
                (ROOT / "out" / f"{job['id']}.err").write_text(traceback.format_exc())
                running.rename(running.with_suffix(".failed"))
                log(f"{job['id']}: failed (slot {slot})\n{traceback.format_exc()}")
            finally:
                busy.clear()
                if dev == "cuda":
                    torch.cuda.empty_cache()
            break
        else:
            time.sleep(2)
    log(f"slot {slot} stopped (STOP file)")


if __name__ == "__main__":
    try:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    except Exception:
        log("crashed\n" + traceback.format_exc())
        raise
