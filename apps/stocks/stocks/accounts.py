"""Company accounts for the models the search found (models/found): the SEC's XBRL facts, as filed.

The SEC rebuilds its bulk file of every company's facts each night. The evening run fetches it when it has
changed (asking with the date of the copy it has), reads the facts of the companies the lab can trade, and
the found models put them onto the evening's panel (search.fundamentals.Accounts). A filing made on a day is
in the next night's file and so first used the evening after: the timing the search scored them with.

Which company a symbol is: the search's list (today's tickers plus those of companies since gone, worked out
as filings.links does), with any symbol it lacks looked up in the SEC's ticker list of today."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

BULK = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
# every figure the signals use: net2 reads all 50 signals (the found models only profit and shares). With the
# lighter reader all of them fit in the evening run's memory (464 MB peak, 2026-12-03). A different list re-reads.
VARIABLES = None
EVER, ALWAYS = "0000-00-00", "9999-99-99"


class AccountsCache:
    def __init__(self, cache_dir: Path):
        self.dir = Path(cache_dir) / "accounts"
        self.zip = self.dir / "companyfacts.zip"
        self.facts_path = self.dir / "facts.parquet"
        self.links_path = self.dir / "links.json"
        self.meta_path = self.dir / "meta.json"
        self._facts: pd.DataFrame | None = None

    def meta(self) -> dict:
        try:
            return json.loads(self.meta_path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def ready(self) -> bool:
        return self.facts_path.exists() and self.links_path.exists()

    def links(self) -> dict:
        return json.loads(self.links_path.read_text()) if self.links_path.exists() else {}

    def refresh(self, sec, symbols: list[str], say=print) -> str:
        """Fetch and read the bulk file if the SEC has a newer one. Returns a line for the log."""
        self.dir.mkdir(parents=True, exist_ok=True)
        links = self.links()
        known = {s for rows in links.values() for s, _, _ in rows}
        missing = [s for s in symbols if s not in known]
        if missing:
            found = sec.ciks(missing)
            for s, cik in found.items():
                links.setdefault(str(cik), []).append([s, EVER, ALWAYS])
            if found:
                self.links_path.write_text(json.dumps(links))
        meta = self.meta()
        headers = dict(sec._headers)
        if meta.get("modified") and self.zip.exists():
            headers["If-Modified-Since"] = meta["modified"]
        tic = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(BULK, headers=headers), timeout=900) as r:
                part = self.zip.with_suffix(".part")
                with open(part, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                part.replace(self.zip)
                meta["modified"] = r.headers.get("Last-Modified") or meta.get("modified")
        except urllib.error.HTTPError as e:
            if e.code != 304:
                raise
            if self.ready() and meta.get("read_modified") == meta.get("modified") and meta.get("variables", "?") == VARIABLES:
                return "company accounts: the SEC has no newer file"
        from .search.fundamentals import read_facts, tags_for
        facts = read_facts(self.zip, self.links_path, say=lambda _t: None,
                           tags=None if VARIABLES is None else tags_for(VARIABLES))
        tmp = self.facts_path.with_suffix(".tmp")
        facts.to_parquet(tmp, index=False)
        tmp.replace(self.facts_path)
        meta["read_modified"] = meta.get("modified")
        meta["variables"] = VARIABLES
        meta["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.meta_path.write_text(json.dumps(meta))
        self._facts = None
        return (f"company accounts: {facts['cik'].nunique()} companies read from the SEC's file of "
                f"{meta.get('modified')}, in {time.time() - tic:.0f}s")

    def for_panel(self, panel):
        """The accounts tables for this panel, each made when a model first asks for it (None if not read yet)."""
        if not self.ready():
            return None
        from .search.fundamentals import Accounts
        if self._facts is None:
            self._facts = pd.read_parquet(self.facts_path)
        return Accounts(panel.days, panel.syms, panel.c, panel.ret, self._facts, self.links())
