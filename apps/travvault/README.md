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

Rust, `vault/` (one binary, `travvault`). The store of everything the collector fetched and of the PC's
2012–2026 download, in a format written for ATG's JSON: **every document comes back byte for byte** (same
sha256, same file name, same modification time). The PC download takes about half of what `xz -9e` needs; the
spool days measured so far a quarter to a third less than xz (numbers below).

**Where things live**

| what | where |
|---|---|
| the store (final, checked files only; never rewritten; in Kopia's nightly backup) | `/opt/plint/data/travmodellen/vault/` |
| · the PC download, cal + games + races by year | `archive/<year>.tvlt` (a block per quarter) |
| · the PC download, horse careers by id | `horses/<lo>-<hi>.tvlt` (100,000 ids a file, a block per 25,000) |
| · the spool, a file per UTC day | `spool/<year>/<day>.tvlt` |
| staging (packing writes here, then `promote`/`nightly` moves checked files in) | `/mnt/storage/plint/travmodellen/vault-stage/out/` |
| the plain day folders, kept 30 days after packing (Filip was told: in case the format has a fault) | `/mnt/storage/plint/travmodellen/vault-spool/<day>.tar.zst` |
| the program the timer runs | `apps/travvault/vault/deploy/travvault` (`vault/build.sh`) |

**Use** (Filip sees no page; Claude runs these when he asks)

```
V=apps/travvault/vault/deploy/travvault
$V status                          documents by kind, days covered, missing days, size, ratio, last write, per-day requests
$V verify [FILE|DIR]               decode every document and check its sha256 (default: the whole store); exit 1 on any fault
$V export DEST --day 2026-12-20    the original files of a day (spool folder layout, or the PC layout for archive days)
$V export DEST --id V75_2026-12-20_5_5   every snapshot of one document;  --kind start;  --all
$V csv 2026-12-20_5_3 [--out F]    one race (or round: V75_...): streck, win and place odds, pools, per start, per fetch
$V pack DIR                        an import folder (cal/ games/ races/ horses/) or a spool day: packed and checked into the stage
$V promote                         staged files into the store (checked again before and after; never over a file)
$V nightly [--dry]                 what the timer does (below)
apps/travvault/vault/build.sh [--test]   build deploy/travvault; --test: cargo test + test/run.sh
TV_DUMP=1 $V pack DIR --stage /tmp/x     also prints the 60 biggest streams (for work on the format)
```

`csv` columns: `t_utc` (when the fetch answered), `age_s` and `as_of_utc` (Varnish's age of the answer from the
index line, and `t - age`: the moment the figures show, see "Collector"), `doc`, `same` (1: the fetch returned the same body as before),
`race`, `start`, `horse`, `scratched`, `streck_pct` (the round's betDistribution, %), `win_odds`, `place_min_odds`,
`place_max_odds`, `win_pool_kr`, `place_pool_kr`, `round_pool_kr`, `pool_timestamp` (ATG's own time of the pool
figures). Odds and kronor are ATG's integers / 100. It reads the race day and the UTC days either side, from the store
and from spool days not packed yet.

**Nightly** (`plint-travvault-pack.timer`, 02:50 Stockholm, before Kopia's 03:30; `systemd/plint-travvault-pack.*`):
every spool day folder whose UTC date has passed (and is 30 minutes into the next, its index quiet for 10 minutes) is
packed into the stage, read back and checked, copied into the store (compared, renamed, checked again there), then
the folder becomes `<day>.tar.zst` beside it (GNU tar, pax, nanosecond mtimes; read back and compared file by file
before the folder is removed). A `.tar.zst` is removed 31 days after its day, and only if that day is in the store.
It moves nothing if that would leave less than 10 GB free on the root disk. `journalctl -u plint-travvault-pack`
says what it did; a fault leaves the day folder in place and the unit failed (`status` then lists the day as closed
but not packed).

### The format

A reader can be written from this; the code is `vault/src` (`file.rs`, `codec.rs`, `spoolidx.rs`, `json.rs`).
Varints are LEB128; signed ones zigzag (`(v << 1) ^ (v >> 63)`). "bytes" = varint length + the bytes.

**File** (`.tvlt`): `TRVVLT` + u16le format version (1) · blocks back to back · the index · a 72-byte footer:
u64le index offset, u64le index stored length, u64le index raw length, u8 index codec, 7 zero bytes, sha256 of every
byte before the footer, `TRVVEND\0`. Written to a temporary name, read back from disk with every document decoded
and checked, then renamed; never opened for writing again.

**Compressors** (codec byte): 0 stored · 1 a zstd frame (window ≤ 2^27) · 2, 3, 4 an LZMA (`.lzma`, LZMA1) stream
without its 13-byte header, which is always: properties byte `(pb*5+lp)*9+lc` with (lc,lp,pb) = (3,0,2), (0,0,0),
(1,0,0) for codec 2, 3, 4; dictionary size u32le = the raw length rounded up to a power of two, kept within
64 KiB..64 MiB; eight 0xFF bytes (size unknown, end marker). Put the header back and any LZMA decoder reads it.

**Index** (decompressed): u8 1 · bytes `info` (JSON: where the file came from, and for a spool day its counts:
requests, new bodies, unchanged, not-200, odd lines, extra files, first and last time, longest pause) · varint kinds,
each bytes (`cal`, `game`, `race`, `start`, `comments`, `horse`, `_index`, `_extra`, ...) · varint blocks, each:
varint offset, varint length, varint document count, sha256 of the block's bytes · varint documents, then one
column after another for all documents in file order: kind (u8 index), method (u8: 0 shredded, 1 stored as it is,
2 the spool's index.jsonl), length (varint), fetch time in ns (zigzag difference to the previous document's),
mtime in ns (zigzag difference to its fetch time), id (bytes), path in the source layout (bytes), sha256 (32 bytes).
Block 0 holds the first count documents, and so on.

**Spool index block** (one document, method 2, always the last block): u8 2 · varint raw length · codec-2 payload.
The payload: varint lines, then six byte strings: flags, times, numbers, strings, hashes, raw lines. Per line a flag
word (varint): bit 0 a parsed line (else the next raw line follows as it is; bit 20 = the file's last line, without
newline); bits 1-5 sha256, file, same_as, age, err present; bits 6-12 kind, id, url, bytes, sha256, file, same_as
written out because they were not as predicted. Then the time as a zigzag step in seconds; numbers in this order:
for a predicted same_as how many bodies back it is, the kind (if written: 0 = new, its name in strings; k = the k-th
new one), status, bytes (if written), age; strings: kind, id, url, file, same_as, err (each only if written);
hashes: 1 + 32 bytes, or 0 + bytes if the text was not 64 lowercase hex. A `file` line is predicted from the next
body in the file (kind, id, length, sha256, path) and moves on to the one after only if it was that body; a `same_as`
line from an earlier body; the url follows from kind and id (`https://www.atg.se/services/racinginfo/v1/api/` +
`calendar/day/<id>`, `games/<id>`, `races/<id>`, `races/<id>/comments`, `races/<race>/start/<n>`). The line is
written back in the collector's order `{"t","kind","id","url","status","bytes"[,"sha256"][,"file"][,"same_as"][,"age"][,"err"]}`
with no spaces; a line that does not come back exactly so is stored as a raw line.

**Codec block**: u8 1 · u16le option bits (0 refs, 1 ids, 2 dict, 3 digits, 4 decimal, 5 sib, 6 derived, 7 gstr;
the files written so far use 0,1,2,3,4,6,7) · u8 grouping · u8 codec choice (writer's notes only) · varint sections,
each: varint raw length, u8 codec, bytes. Section 0 is the table: varint paths, each varint parent+1 (0 none) and a
step (u8 0 + u8 kind index = a kind's root; 1 + bytes = object key; 2 = array element); varint streams, each:
varint path+1 (0 = per-document streams), u8 stream kind, u8 transform (0 zigzag varints, 1 the same of the
differences between neighbours), varint count (values; bytes for byte streams), varint byte length, varint group.
Sections 1.. are the groups (group g = section g+1): their streams back to back in table order. A byte stream's item
lengths are the int stream of kind +64 at the same path.

Documents are decoded in block order with the index's kind, id and method. Method 1: the next item of byte stream
32 (RAW) at path 0. Method 0: int 30 (style: bit 0 Python's `", "`/`": "` instead of compact, bit 1 whitespace before
and after follows as two items of byte stream 31), then the root's tag (int 5 at the kind's root path) and the value
with `r` = the previous document of the same kind and id in this block (refs). Paths get numbers in the order the
walk first visits them (the table says the same; a reader can check). Tags: 0 null, 1 bool, 2 integer (exactly
i64's text), 3 other number, 4 string, 5 array, 6 object. Per value at path P with earlier version `r`:

- bool: `r` bool → int 7 is xor with it; else int 6. Integer: `r` integer → int 9 is the difference; else int 8.
- other number: `r` number → int 10 (0 = same text). Then int 11: 0 = byte stream 13 holds the text; else
  f-1 = 2·decimals + sign, int 12 = the digits without the point (`-0.0349` = sign 1, 4 decimals, 349).
- string (the raw bytes between the quotes, escapes as sent): `r` string → int 14: 0 same, 2 same template as `r`
  with int 21 differences of the digit runs and int 20 leading zeros, 1 coded fresh. Fresh (dict): int 15: k>0 is
  the k-th string seen at P (first-seen order); 0 = new, added to the list. Then (digits) int 17: 0 = byte stream 16
  holds it; 1 = a new template (byte stream 18; 0xFF marks a run of up to 18 digits), k ≥ 2 = template k-2 of P;
  per run int 19 = value minus the same run of the last string with that template at P (or 0) and int 20 = its
  leading zeros.
- array: `r` array → int 4 = length difference, else int 3 = length. Elements at path P+[]: int 5 = tag, then the
  element with `r[i]`.
- object: int 1 = shape: 0 = keys and tags as `r`; k ≥ 1 = shape k-1 of P, and if k-1 is new its definition is the
  next item of byte stream 2 (varint fields, each u8 tag + bytes key). If a field is `id` (its first `id`, integer or
  string) it is decoded first (with `r`'s `id`); then `r` becomes the last object decoded with that id and the same
  last key name (`horse`, `starts[]`, ...), or with no such object and a string id, the last object with that id
  under any name. With no id and no `r` (derived), the object-valued fields are decoded first and the first of them
  that has an id names this object (`r` = the last object so named under this key name): a career record is known by
  its race. Then the other fields in order, each with `r`'s first field of the same key.

### Measurements

(2026-12-19.) The bar is `tar` of the same files, then `zstd -19 --long=27` or `xz -9e` (one thread each). Vault sizes
are whole files: the documents plus the index (name, kind, id, fetch time, mtime and a 32-byte sha256 per document)
and the checksums. Nothing is dropped or rounded.

| data | files | raw | zstd -19 --long=27 | xz -9e | vault | xz ÷ vault |
|---|---:|---:|---:|---:|---:|---:|
| PC download: calendars (packed on their own) | 5,458 | 349.5 MB | 11.12 MB | 8.27 MB | 4.09 MB | 2.0 |
| PC download: cards (`games`, on their own) | 29,140 | 5.42 GB | 209.9 MB | 183.7 MB | 99.1 MB | 1.85 |
| PC download: races (on their own) | 226,342 | 5.88 GB | 217.2 MB | 181.7 MB | 157.1 MB | 1.16 |
| PC download: horse careers (as stored) | 60,183 | 791.8 MB | 36.65 MB | 30.88 MB | 24.88 MB | 1.24 |
| **PC download, all of it as stored** (cal+cards+races in year files, so a race document is predicted from the card that holds it) | 321,123 | 12.44 GB | 474.9 MB | 404.5 MB | **212.1 MB** | **1.91** |
| spool, real: 2026-12-19 12:40-13:20 UTC (283 game snapshots of 134 games, 690 careers, comments, calendars, index) | 1,062 | 21.4 MB | 674.7 KB | 627.4 KB | 468.3 KB | 1.34 |
| spool, real: 2026-12-19 12:40-16:32 UTC (1,484 game snapshots of 169 games, 905 careers, 2,888 requests) | 2,511 | 91.7 MB | 1.33 MB | 1.25 MB | 851 KB | 1.47 |
| spool, simulated full day (real first snapshots, 30 more a minute apart with nudged numbers, `test/simday.py`) | 4,155 | 160.0 MB | 1.73 MB | 1.70 MB | 1.18 MB | 1.44 |
| spool, the first real full day (2026-12-19) | | | | | | packed 2026-12-20 02:50, then `status` |

No document of the PC download needed the "store as it is" fallback (0 of 321,123); the spool so far: 0. Plainly:
**race documents on their own gain only 14% on xz, and careers 19%**. In the store a race document is packed with
the card it belongs to and costs little (cal + cards + races as stored: 187.3 MB, against 260.2 MB packed kind by
kind and 373.6 MB for xz); careers stay in this format because it is still the smallest, not by much.
The careers (`horses`, and `start` in the spool) gain least: each is a horse's list of past races, and the race id,
video id (`mediaId`), odds and driver of each line are close to random; the cards and the minute snapshots gain most.

**What each idea bought** (one at a time, each row on top of the one before; bytes):

| | 1,622 careers (33.7 MB) | archive month 2014-03 (51.5 MB) | real spool, 40 min (21.4 MB) |
|---|---:|---:|---:|
| tar \| zstd -19 --long=27 | 1,353,670 | 1,577,964 | 674,692 |
| tar \| xz -9e | 1,226,380 | 1,428,600 | 627,364 |
| JSON shredded into one stream per field path, all streams through one LZMA | 1,279,960 | 1,708,901 | 604,603 |
| streams grouped by what they hold, the best of three LZMA settings per group | 1,276,278 | 1,676,382 | 594,534 |
| a dictionary per path for strings seen before | 1,168,792 | 1,652,088 | 562,523 |
| strings as template + digit runs, the runs as differences | 1,156,398 | 1,640,029 | 556,355 |
| fractions as mantissa + decimals | 1,156,399 | 1,638,603 | 556,323 |
| **objects predicted from the last object with the same id** (a horse from its last start, a snapshot from the one before) | 979,736 | 1,048,160 | 474,567 |
| the previous version of the same document | 979,736 | 1,048,093 | 474,533 |
| an id-less object known by its first id-carrying field (a career record by its race); string ids shared across kinds (a race document from the card that holds it) | **898,234** | **1,040,015** | **468,307** |
| tried and dropped: an array element predicted from the one before it | +8% | +10% | |
| tried and dropped: zstd instead of LZMA for the groups | +5% | +6% | |
| tried and dropped: the last 8 values at a path for integers nothing predicts | -4% | +1.5% | 0% |

The spool's index.jsonl (375 KB for those 40 minutes, 1,139 lines) takes 865 bytes: a line costs its time step and a
flag word (xz needs 47.6 KB). Block size matters for the archive, where a horse comes back weeks later: of 2014's
cards and races, March alone packed to 1.05 MB, January-March as one block to 2.23 MB, the whole year as one block to
8.36 MB (xz: 18.1 MB for the year); so 12 month blocks would cost about 50% more than one year block, quarter blocks
about 6%. The store uses quarter blocks: one document or one day of the archive is a quarter to decode (about 6 s and
up to 1.2 GB of memory), a spool day one file.

Speed (Plint, one core, nice 19, while the betting job ran): the PC download packed in 78 min (49 min of CPU, 1.8 GB
at most) including the read-back check of every file; `export --all` gave all 321,123 files back in 8 min; `verify` of
the whole store took 325 s (1.2 GB at most).

The PC download was checked end to end: the PC's own sha256 of every file (streamed back, nothing written on the PC)
equal to the copy on Plint, and `export --all` of the vault identical to that copy under `diff -r`, mtimes to the
nanosecond equal; the copy was then removed (the PC keeps the originals).

### Checks

`vault/build.sh --test` runs `cargo test` (the exact JSON reader; every codec option on awkward documents; a flipped
byte in a block never panics; a whole file with every single byte flipped in turn fails `verify`; files are never
rewritten; index.jsonl round trip) and `vault/test/run.sh` on a scratch folder (removed after): awkward documents in
both layouts packed, promoted, exported and `diff -r` equal with nanosecond mtimes; ten flipped bytes in a day file
all caught; `nightly` on a closed day; a simulated day of minute snapshots against zstd and xz; `csv` rows checked
against the documents by a separate reader (`test/csvcheck.py`).
