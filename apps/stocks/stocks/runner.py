"""The clock: one evening run per trading day, the heavy jobs between them.

Every job is a child process (`python -m stocks run|research|fit|review`), one at a time. The parent only
serves the page and keeps time, so it stays small, a runaway fit is the child's problem, and whatever a
job held in memory is given back when it ends."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone

from . import cal
from .config import Config
from .store import Store

log = logging.getLogger("stocks.runner")


class Runner:
    def __init__(self, cfg: Config, store: Store, stop: threading.Event):
        self.cfg, self.store, self.stop = cfg, store, stop
        self.day: subprocess.Popen | None = None        # the day trader's session, beside everything else

    def day_trader(self, now: datetime) -> None:
        """Start the day trader's session (`stocks daytrade`) before a trading day's open, once a day, when it has
        a pick. It runs beside the clock's other jobs: it is small, and the session does not wait."""
        if self.day is not None and self.day.poll() is not None:
            if self.day.returncode != 0:
                self.store.log(f"the day trader ended with an error (code {self.day.returncode}); see the container's log", "warn")
            self.day = None
        if self.day is not None or not (self.cfg.data_dir / "models" / "daytrader" / "spec.json").exists():
            return
        ny = now.astimezone(cal.NY)
        today = ny.date().isoformat()
        minute = ny.hour * 60 + ny.minute
        started = self.store.get("daytrade_started") == today
        # a new session only before the close; one cut off may resume until its settlement is due
        if not cal.is_trading_day(ny.date()) or not (9 * 60 + 20 <= minute < (16 * 60 + 30 if started else 16 * 60)):
            return
        # once a day; again (three tries at most) if a restart cut the session off before it was settled: it picks
        # up the decisions it had made
        tries = self.store.get("daytrade_tries") or 0
        if self.store.get("daytrade_started") == today:
            from .intraday.live import read_ledger
            settled = any(r["date"] == today for r in read_ledger(self.cfg.data_dir))
            if settled or tries >= 3:
                return
            self.store.put("daytrade_tries", tries + 1)
        else:
            self.store.put("daytrade_started", today)
            self.store.put("daytrade_tries", 1)
        log.info("starting: stocks daytrade")
        try:
            self.day = subprocess.Popen([sys.executable, "-m", "stocks", "daytrade"])
        except OSError as e:
            self.store.log(f"could not start the day trader: {e}", "warn")

    def child(self, *args: str, nice: int = 0) -> bool:
        """Run `python -m stocks <args>` and wait for it. Ends it if the container is stopping."""
        log.info("starting: stocks %s", " ".join(args))
        try:
            p = subprocess.Popen([sys.executable, "-m", "stocks", *args],
                                 preexec_fn=(lambda: os.nice(nice)) if nice else None)
        except OSError as e:
            self.store.log(f"could not start `stocks {' '.join(args)}`: {e}", "warn")
            return False
        while p.poll() is None:
            if self.stop.wait(2.0):
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                return False
        if p.returncode != 0:
            self.store.log(f"`stocks {' '.join(args)}` ended with an error (code {p.returncode}); see the container's log", "warn")
        return p.returncode == 0

    def heavy(self, now: datetime) -> None:
        """What is due besides the evening run: the first research, then a refit every week."""
        store = self.store
        if not store.get("history_done"):
            return
        today = now.strftime("%Y-%m-%d")
        if store.read_json("reports/index.json") is None:
            if store.get("research_tried") != today:           # once a day at most: a broken run must not spin
                store.put("research_tried", today)
                store.log("first backtests starting: several hours; nothing but the index trades until they are written")
                if self.child("research", nice=15) and self.child("fit", nice=15):
                    store.put("fitted_at", today)
                    store.log("backtests written and models fitted: they start at the next evening run")
                    self.child("run")                           # so the page shows the reports now
            return
        if store.get("filings_backfilled") and store.read_json("reports/drift.json") is None \
                and store.get("events_research_tried") != today:      # filings arrived after the first backtests
            store.put("events_research_tried", today)
            if self.child("research", "--only", "drift,insiders", nice=15):
                self.child("run")
        if store.read_json("reports/index.json") is not None and store.get("copy_tried") != today \
                and (not self.cfg.models or "copy" in self.cfg.models):
            try:
                from .copytrade.live import due
                from .bars import BarStore
                ready = due(store, BarStore(self.cfg.cache_dir).last_day(self.cfg.index_symbol))
            except Exception as e:                      # the clock must outlive a fault in one of its jobs
                store.put("copy_tried", today)
                store.log(f"copy study: could not tell whether it is due: {e}", "warn")
                ready = False
            if ready:
                store.put("copy_tried", today)          # once a day at most: a broken run must not spin
                store.log("copy study starting: House reports, every person's copy book, the picks (the first time, hours)")
                if self.child("copy", nice=15):
                    self.child("run")
        last = store.get("fitted_at")
        week_old = not last or (now.date() - datetime.fromisoformat(last).date()).days >= 7
        if week_old and now.astimezone(cal.NY).weekday() >= 5:   # at the weekend, when no run is waiting
            if self.child("fit", nice=15):
                store.put("fitted_at", today)
            if self.cfg.has_agent:
                self.child("review")

    def loop(self) -> None:
        try:
            self._loop()
        finally:
            if self.day is not None and self.day.poll() is None:
                self.day.terminate()

    def _loop(self) -> None:
        while not self.stop.is_set():
            self.child("run")
            if self.stop.is_set():
                return
            self.heavy(datetime.now(timezone.utc))
            nxt = cal.next_run(datetime.now(timezone.utc), self.cfg.run_at)
            log.info("next run %s New York", nxt.strftime("%Y-%m-%d %H:%M"))
            checked = None
            while not self.stop.is_set():
                now = datetime.now(timezone.utc)
                self.day_trader(now)
                if now >= nxt:
                    break
                hour = now.strftime("%Y-%m-%d %H")
                if hour != checked and now.astimezone(cal.NY).weekday() >= 5:   # the weekly refit comes due between runs
                    checked = hour
                    self.heavy(now)
                self.stop.wait(min(60.0, max(1.0, (nxt - now).total_seconds())))
