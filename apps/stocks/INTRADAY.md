# The day trader (2026-12-03)

Filip: "I want a model that trades many many times a day". His answers: it may trade every 5 minutes; all cash by
the close; a network trained on his PC and searched rules, the judge years picking between them; scored on profit
after costs only (no bonus per trade); against the index held through the session only (open to close), since the
index makes most of its gain overnight (SPY since 2016: about +8 % a year overnight, +4 % in the session) and a day
trader is in cash then. After the rule search showed that more trading did worse, he chose the best profit whatever
the count. Spec and his answers: `.scratch/spec-stocks-intraday.md`.

## What it trades, and how it is priced (`stocks/intraday/`)

- **Market** (`fetch.py`, `panel.py`): 5-minute bars of the full feed (SIP), the regular session, for every stock
  that was among a month's 100 most traded since 2016-04 (296) and SPY; 2,684 days. On the array under
  `/mnt/storage/plint/stocks/intraday` (bars) and `stocks-search/intraday` (the tables).
- **Costs** (`costs.py`): the national best bid and offer of the day's top 100 at twelve moments of the session on
  127 sample days. Half the spread at midday: about 1.2-1.3 bp in every size bucket of the top 100 (the lab's
  table says 1.0-2.5); 2.9 times that in the first 5 minutes, 1.3 times at 10:00, two thirds at the last bar; about
  1.0 bp in 2016-17, 2.0 in 2025. A trade pays that half-spread (by the stock's size, the time of day and the
  year) plus the lab's 1 bp slip and square-root push.
- **Book** (`scorer/src/intraday.rs`, `book.py`): decide at a bar's close, fill at the next bar's open; buys are
  1/k of the book; whatever is held is sold at the session's last close. Long only. The Rust book is held to a
  plain Python replay and to the live book (`book.py`) to 1e-10 (`tests/test_intraday.py`).
- **Signals** (`signals.py`, 17): short-term reversal over 5 to 60 minutes, momentum since the open, the first
  half hour, the opening gap, yesterday's and the week's move, volume against the same bar's usual, VWAP distance,
  place in the day's range, calm, the day's move in the stock's own volatility, the day's dollar volume against
  its pace, cheapness to trade. Each ranked across the bar's top 100.

## The search

The model search's rule: climb on 2019-01-02..2023-06-30, a beam of 10 over signal blends and holding rules,
stop when the beam's average rises under 0.05 points; then every step's best scored on 2023-07-01..2025-05-13,
which picks (within half a point, the earlier step). 12,773 versions in 21 iterations, about a minute each.

Trading more did worse. On the climb stretch, the best version that traded at least 10 times a day made +17 a year
over the index's session, at least 20 -3, at least 50 -33, at least 100 -63, at 200 -92: the costs.

The pick (iteration 11): a blend of the opening gap (+1.5), the day's dollar volume against its pace (+0.62),
yesterday's move (-0.5), the week's (-0.38), the move since the open (+0.31) and volume surge (-0.22); it buys the
top stock at the first bar's close, 9:35 (filled at the next bar's open, the first trade after it), and keeps it while it stays in the top 10 %, which is nearly always
to the close: 2.1 trades a day. A gap up on heavy volume after a weak week, held for the day.

| stretch | what it is | against SPY held through each session, a year |
|---|---|---|
| climb 2019 to mid-2023 | searched on | +53 |
| judge 2023-07 to 2025-05 | picked it | +28 (range -24 to +113); the book +31 % a year, the index's session +3 % |

Costs on the judge stretch: 21 % a year; worst drop -35 %; Sharpe 0.81. Every step from iteration 7 on made +13 to
+28 on the judge stretch, so the idea, not one lucky setting, carried over.

The network (`export.py`, `itrain.py`, `inet.py`, `iscore.py`) is built but not trained: Filip's PC was asleep. When it
runs and beats +28 on the judge stretch, it becomes the pick (live code for a network is still to be written).

## Live (from 2026-12-03)

`stocks daytrade` (`live.py`), started by the clock at 9:20 New York on trading days when a pick is installed:
at each bar's close (+20 s) it reads the day's 5-minute bars of the month's top 100 from IEX (the free plan's
real-time feed: one exchange, about 2 % of the volume), works the signals out exactly as the search did on IEX bars
of today and the 23 days before (kept in `/cache/intraday/iex`), and lets the book decide. The page's line shows the
session as it goes. 16 minutes after the close, when the full feed may be read, the day is settled: the same
decisions at the full feed's prices (`data/stocks/daytrader/ledger.json`); the evening run puts the settled days on
the page, against the full index as every book.

Checked before it went live: on 30 sample days since mid-2025 the price signals made from IEX agree with the full
feed's (rank correlation 0.88 to 1.0), the volume ones less (surge 0.64, attention 0.78); the pick's first choice
of the day was the same stock on 21 of the 30 (`stocks-search/intraday/iex_check.json`). Eight past sessions
replayed through the live code and settled (`check_live.py`): where it chose the same stock as the backtest (5 of
8), the day's return agreed to 0.01 points.

What this does not show: live, the decision is made about 20 seconds after the bar closes, but the fill is priced
at the next bar's open, as the backtest did (a few seconds' advantage a paper book cannot avoid); the judge stretch is two years and the range spans zero; the exam stretch (2025-05-14 on)
has not been run; a busy day's spreads are wider than the sample's; live picks differ from the backtest's on about
a third of days. Paper only: nothing here can place an order.

## Run it again

```
docker exec -i -w /app stocks python - < stocks/intraday/fetch.py          # 5-minute history (resumable)
python -m stocks.intraday.panel                                            # in the stocks image, /search mounted
docker exec -i -e PART=0 -e PARTS=4 -w /app stocks python - < stocks/intraday/costs.py   # and PART=1..3
python -m stocks.intraday.costs fit && python -m stocks.intraday.panel && python -m stocks.intraday.signals
python -m stocks.intraday.climb <run>; python -m stocks.intraday.judge <run> [<network run>]
python -m stocks.intraday.install /data/models/daytrader /data/reports /cache
```
