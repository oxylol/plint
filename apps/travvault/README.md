# Travvault

Plint's store of everything ATG shows about trot races: what is gone after the start (streck, odds and pools
minute by minute, the card as it changed, comment lines, careers as of the day) and the final documents
(results, payouts). Two halves: the **collector** (`collect/`) fetches into a plain spool on the array; the
**vault** (`vault/`) packs the spool into its own compact format. Spec and progress: `.scratch/spec-travvault.md`.

## What it collects

Every trot race ATG sells, in Sweden and abroad (no gallop), and every multi-race round on a trot track
(V75, V86, V85, GS75, V64, V65, V5, V4, V3, DD, LD, Top7, whatever the calendar lists).

| what | ATG document | when |
|---|---|---|
| the day's tracks, races, games, start times, statuses | `calendar/day/<date>` | today every 10 min (07-24 local, else 30 min), tomorrow hourly |
| a race's card, win and place odds, pool turnover, and its combination odds | `games/<primary>_<raceid>` | first sight, then every 3 h (>12 h out), hourly (1-12 h), every 5 min (last hour), **every minute over the last 15 minutes** and on after the start until the race's figures are final (30 min at most, then every 10 min up to 3 h) |
| a round's streck (`betDistribution`), turnover, system count, jackpot, and its legs' cards and odds | `games/<round id>` | the same, keyed on its first leg; every minute until 10 min past the close, then every 15 min until results |
| the race's other combination games | `games/tvilling_…`, `games/trio_…` | twice: in the last 15 min and in the last 3 |
| ATG's comment line per horse | `races/<raceid>/comments` | first sight, in the last hour, in the last 10 min (ATG gives `{}` after the start) |
| each runner's career as of that day | `races/<raceid>/start/<n>` | once per runner when the card appears; again if another horse takes the number |
| final documents: results, final odds, payouts | `races/<raceid>`, the per-race combination games, `games/<round id>` | from 23:30 on race day (or an hour after a late start), then hourly until the body says `results`, for 3 days at most |

The **primary** per-race game is the first sold of `komb`, `tvilling`, `trio`, `vp`, `vinnare`, `plats`. Probed
2026-12-19: every one of these documents carries the whole card plus the win and place pools (each start's
`vinnare.odds`, `plats.minOdds/maxOdds`, the pools' turnover and timestamp), about 30 KB; `komb` adds the full
exacta matrix (`comboOdds`), `tvilling` the quinella triangle, `trio` the most played combinations and a per-start
index. So one request a minute per race gets win, place and the richest combination odds sold; `vp_`/`vinnare_`
alone would cost the same and hold less. `races/<raceid>` before the start has no pools at all; it is fetched only
for races with no game sold, and in the night sweep (it then holds the result: places, km times, final odds,
prize money). `games/vinnare_`, `plats_` and `vp_` are not fetched when a combination game is sold: their figures
are inside it.

Left out to stay near the budget of about 5,000 requests a day: the other combination games on the full schedule
(they get two looks), horses' own pages (`horses/<id>`, `horses/<id>/results`: kept by ATG, the vault can fetch
them any time), cards more than a day ahead (tomorrow's calendar is the furthest), and the final documents of days
before the collector started (2026-12-19; `--sweep-from` moves that).

## Collector

Rust, `collect/` (`src/collector.rs` the loop, `schedule.rs` the timetable above, `limiter.rs` the politeness,
`spool.rs` the files, `watchdog.rs` + `push.rs` the alarm). Runs as `plint-travvault.service` (user `plint`).

**Politeness.** At most 30 request starts a minute, spread evenly (one every 2 s), up to 3 in flight. A 403, 429 or
5xx backs off 10, 20, 40, 80 s; the fifth in a row stops it for 30 minutes (logged as `STOPPED`, counted in the state
file, and the watchdog's push says so). No answer at all (network) backs off up to 2 min, without the stop. ATG's
documents are cached 60 s (`Cache-Control: max-age=60`, Varnish), so a minute is the finest there is; `age` in the
index is how old the cached body was, and **the moment a snapshot shows is `t - age`**. Measured 2026-12-19: past
60 s Varnish goes on serving the old copy (for 90 s and more) while it fetches a new one, so on a document nobody else
is reading every answer is the copy our previous request set off, `age` about 60: the pools as they stood a minute
before `t`. In the last 15 minutes of the first races that gave 14 distinct snapshots out of 15 (the 15th is the same
body twice, after a fresh copy). The current copy would take a second request a few seconds after each one; not
done, it would double the minute requests. Minute snapshots go first, then other snapshots and calendars, comments,
careers, and the night sweep last. The betting job (`/mnt/storage/plint/travmodellen/app`, its own timers) asks the
same address and is not touched.

**Spool** (`/mnt/storage/plint/travmodellen/vault-spool/`, read by the vault half):

```
<fetch date UTC>/<kind>/<id>/<YYYYMMDDTHHMMSSZ>.json   the body byte for byte as ATG sent it (after gzip)
<fetch date UTC>/index.jsonl                          one line per request
```

An index line: `t` (UTC, when the answer came), `kind`, `id`, `url`, `status` (0 = no answer), `bytes`, and for a
200 `sha256` plus either `file` (a new body) or `same_as` (the same bytes as the last body kept for that id that UTC
day; no new file); optionally `age` (Varnish Age, s) and `err`. Kinds and ids:

| kind | id | path |
|---|---|---|
| `cal` | `2026-12-19` | `calendar/day/<id>` |
| `game` | `V75_2026-12-19_18_5`, `komb_2026-12-19_18_3`, … | `games/<id>` |
| `race` | `2026-12-19_18_3` | `races/<id>` |
| `start` | `2026-12-19_18_3_7` (race, start number) | `races/<raceid>/start/<n>` |
| `comments` | `2026-12-19_18_3` | `races/<id>/comments` |

A day folder is written only while its UTC date lasts; from 00:05 UTC the day before is closed and belongs to the
vault half. Times: ATG gives start times as Stockholm wall-clock time without a zone (foreign tracks too); the
collector turns them into UTC (the doubled October hour reads as the first, the missing March hour as the hour after).

**State** (`/mnt/storage/plint/travmodellen/vault-collect/`): `state.json` (per document: last attempt, last body's
sha, status and start time; careers fetched; runner lists; a stop in force), rebuilt from the spool's index on start,
so a crash or reboot loses nothing but the request in flight; `stats.jsonl` (one line an hour: requests, new
bodies, same, bytes, refusals, stops); `watchdog.json`.

**Watchdog** (`plint-travvault-watchdog.timer`, every 5 min, separate from the collector): one push when nothing has
been saved for 30 minutes while a trot race is within an hour before to ten minutes after its start (by the latest
saved calendar; with no calendar saved today, any time 10-22), and one push when it saves again. No repeats. The push
goes the way that rings on Filip's iPhone: straight through ntfy.sh on the private topic `TM_PUSH_TOPIC` (`.env`),
Plint's own ntfy if that fails (as `scripts/travmodellen-notify.py`).

**Use**

```
journalctl -u plint-travvault -f                      every request: status, new/same, kind, id, bytes; "hour" lines
apps/travvault/collect/deploy/travvault-collect status [YYYY-MM-DD]   a day in the spool: requests, new, same, MB, per hour
apps/travvault/collect/deploy/travvault-collect check [YYYY-MM-DD]    every index line against its file (sha256, same_as); a closed day, or expect one stray file mid-write
apps/travvault/collect/deploy/travvault-collect plan                  what is due now (asks ATG nothing)
apps/travvault/collect/deploy/travvault-collect watchdog --dry        what the watchdog would say
sudo systemctl stop|start|restart plint-travvault
apps/travvault/collect/build.sh && sudo systemctl restart plint-travvault       after a change
apps/travvault/collect/build.sh --test                                          unit tests: schedule, cap and back-off, spool
apps/travvault/collect/test/watchdog.sh                                         the watchdog on a scratch spool, sender stubbed
```

A scratch run against ATG (own spool and state, small cap, stops by itself):
`travvault-collect run --spool <dir>/spool --state <dir>/state --cap 6 --for 120`, then `check --spool <dir>/spool`.
Never point a scratch run at the live spool or state.

## Vault

(agent B)
