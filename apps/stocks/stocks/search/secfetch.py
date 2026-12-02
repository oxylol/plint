"""What the search needs from the SEC, fetched once with the lab's own client (its contact, its pace):

- companyfacts.zip: every company's XBRL facts as filed, with the day each was filed (about 1 GB);
- links.json: which company (CIK) each panel symbol was, from when to when, worked out as
  `filings.links` does for the event models (today's ticker list plus who filed under which ticker in the
  quarterly insider sets), so companies since bought or delisted are found too.

Run where SEC_CONTACT is set (the stocks container): `docker exec -i stocks python - < secfetch.py`, with the
panel's symbol list at /cache/search-sec/syms.json. Writes to /cache/search-sec."""
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

from stocks.filings import links
from stocks.sec import ISSUER_COLS, WWW, Sec, read_set_issuers

OUT = Path("/cache/search-sec")


def main() -> None:
    sec = Sec(os.environ.get("SEC_CONTACT", ""))
    syms = json.loads((OUT / "syms.json").read_text())
    if not (OUT / "links.json").exists():
        current = sec.ciks(syms)
        print(f"{len(current)} of {len(syms)} symbols on today's ticker list", flush=True)
        parts = []
        for year, quarter in sorted(sec.insider_quarters()):
            if year < 2015:
                continue
            try:
                parts.append(read_set_issuers(sec.insider_set(year, quarter)))
                print(f"set {year}q{quarter}: {len(parts[-1])} issuers", flush=True)
            except Exception as e:      # one quarter missing narrows the history, it does not stop it
                print(f"set {year}q{quarter}: {e}", flush=True)
        names = [p for p in parts if len(p)]
        issuers = (pd.concat(names, ignore_index=True).groupby(["cik", "sym"], as_index=False)
                   .agg(first=("first", "min"), last=("last", "max"), n=("n", "sum"))[ISSUER_COLS]
                   if names else pd.DataFrame(columns=ISSUER_COLS))
        spans = links(syms, current, issuers, "2016-01-01")
        (OUT / "links.json").write_text(json.dumps({str(k): v for k, v in spans.items()}))
        print(f"links: {len(spans)} companies, {sum(len(v) for v in spans.values())} spans", flush=True)
    dest = OUT / "companyfacts.zip"
    if not dest.exists():
        tic = time.time()
        req = urllib.request.Request(f"{WWW}/Archives/edgar/daily-index/xbrl/companyfacts.zip", headers=sec._headers)
        part = OUT / "companyfacts.zip.part"
        with urllib.request.urlopen(req, timeout=900) as r, open(part, "wb") as f:
            got = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if got % (100 << 20) < (1 << 20):
                    print(f"companyfacts: {got >> 20} MB", flush=True)
        part.replace(dest)
        print(f"companyfacts: {dest.stat().st_size >> 20} MB in {time.time() - tic:.0f}s", flush=True)


main()
