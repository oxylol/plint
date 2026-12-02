# The model search (2026-12-02)

Filip: "do deep research into more and better stock models, keep iterating and finding better models that score
better, build a scorer in Rust so it's as fast as possible, and keep iterating until gains per iteration are under
0.05 %". His choices: the score is the yearly edge over the index after costs; the climb is kept honest by a stretch
it never sees, and the exam is run once at the end; company accounts from the SEC may be read; the best one or two
become paper books on the page. Spec and the rules written down before any judge figure: `.scratch/spec-stocks-search.md`.

## The scorer (`scorer/`, Rust)

The lab's own book, cost model and holding rule (`book.py`, `portfolio.py`) line by line: a score table in, the
book replayed from all cash, its record against the index out. Checked against the Python backtest on the same
scores (`scorer/build.sh` runs the check): the same fills and the same positions every day, equity equal to 1e-10.

| replay of 2019-01..2023-06 | Python | Rust |
|---|---|---|
| a daily trader (reversal, 17,263 fills) | 4.3 s | 27 ms |
| a monthly trader (momentum) | 3.5 s | 3 ms |
| 60 candidates on four cores | | 0.24 s |

It found one fault in the lab: under NumPy 2 the Python book's cash drops to single precision once a cost is
charged (`Costs.rate` returns a float32). The error is about a cent on $10,000; not changed.

Built as a Python module (`stocks_scorer`, PyO3) the search calls; the live lab does not use it.

## What was tried (`stocks/search/`)

- **50 signals**, each a published effect in its plain form (`signals.py` names the paper): 28 from prices,
  volume and the lab's events (momentum in six forms, reversal in five, low risk in seven, size and trading,
  results-day drift, results soon, insider buying) and 22 from company accounts (value in six forms,
  profitability in five, investment, issuance, accruals, Piotroski, safety, growth, the earnings surprise),
  plus two walk-forward LightGBM rankers over all of them (`ml.py`, the lab's own tree settings).
- **Accounts**: the SEC's companyfacts file (1.4 GB, 2,205 companies), every value used from the trading day
  after it was filed; a period keeps the value first filed; four quarters make a trailing year; shares follow
  the splits between filings (`fundamentals.py`, unit tests in `tests/test_search.py`).
- **No signal looks ahead**: each was computed with the market cut off at four different evenings and gave the
  same row as with the future present (`check_leak.py`).
- **Ranking skill** on the climb stretch (`runs/ic_climb.json`): profitability led, as the literature says
  (operating profit with research added back: IC 0.020 at 5 days, t 2.8; cash profitability t 2.4), with the
  LightGBM ranker (t 2.6). Value, low beta and growth showed nothing.
- Literature notes behind the list: `.scratch/stocks-search-literature.md`.

## The climb

A model is a weighted blend of signal ranks plus a holding rule (how many, how often, how long, an index-fund
core). Scored only on 2019-01-02..2023-06-30.

1. First version (run `main`): move the single best model one step at a time. It stopped after two steps:
   every addition to the best single signal (stocks furthest above their 200-day average, weekly) made it
   worse. Too short-sighted to find a blend.
2. The climb that counts (run `beam`): keep the ten best models, try every small change to each (add a signal
   at a quarter, half or the whole of the mean weight, reweigh, drop, one part of the rule to its neighbour),
   keep the ten best of old and new. Started from all 156 single-signal models and three published blends.
   An iteration's gain is the rise of the ten's average; it stopped at iteration 21, the first to gain under
   0.05 points. 24,072 models scored in 27 minutes.

| iteration | change that made the best | climb, vs index a year | gain of the ten | judge, vs index a year |
|---|---|---|---|---|
| 1 | trend_200 / week | +16.2 | | -4.4 |
| 2 | k=30 | +19.7 | +5.45 | +15.0 |
| 4 | hold_frac=0.1 | +24.9 | +1.32 | +4.7 |
| 5 | add mom_12_1 | +30.7 | +6.90 | +7.1 |
| 7 | k=20 | +37.5 | +2.78 | +18.0 |
| 9 | k=15 | +49.6 | +7.34 | +13.7 |
| 10 | sue x1.5 | +53.7 | +3.27 | +16.1 |
| **11** | **add resid_mom** | **+57.1** | +3.59 | **+20.4** (book 1) |
| 13 | frog x1.5 | +65.0 | +3.64 | +15.8 |
| 16 | max_hold=10 | +66.2 | +0.35 | +12.3 |
| **21** | (no change) | **+66.3** | +0.00 | **+13.2** (book 2) |

The climb's own figure rose to +66 points a year: it is fitted to 2019-2023 (mostly 2020) and means little.
The judge stretch (2023-07-03..2025-05-13) was computed only after the climb had stopped, for every step's best.
It did not fall to zero: every step from 2 on beat the index there, by +5 to +20 points a year.

## The two books and the exam

By the rule written down first: book 1 is the step that did best on the judge stretch (11), book 2 the climb's
own end (21). Both are a blend led by the earnings surprise (the latest quarter's profit against the same quarter
a year before, for the market value) with momentum in four forms and insider buying, 15 stocks, re-ranked daily,
a holding kept a week or two. Definitions: `stocks/models/found/*.json`; reports: `data/stocks/reports/found*.md`.

The exam (2025-05-14..2026-12-01), run once (`/search/exam_runs.json` = 1), costs in:

| | judge | exam | exam, costs doubled | exam, Swedish currency fee |
|---|---|---|---|---|
| book 1, "Search pick" (`found`) | +20.4 (-7.5..+54.6) | **+40.0** (-11.3..+117.2) | +38.5 | +30.6 |
| book 2, "Search, last step" (`found_last`) | +13.2 (-14.9..+47.3) | **+33.4** (-21.1..+121.0) | +32.3 | +26.7 |

The index made +17.5 % a year over the exam stretch. Every likely range spans zero: a 15-stock book swings far
too much for two years to tell skill from luck. The judge stretch's gains were spread over 156 stocks (the most
any one gave was a fifth); no single day carried it. Two prices inside the exam stretch look wrong or
extraordinary (AZN +103 % on 2026-02-02 when its US listing changed form, MRNA +177 % on 2026-08-19); if a book
held either it is flattered by up to about 11 points a year in all. That was not looked at, since it would mean
a second look at the exam.

## Live (since the 2026-12-01 close)

`models/found.py` runs each book with the search's own signal code; the scored table and the live one were
checked equal, and the lab's Python backtest equal to the Rust scorer (`check_found.py`). Each evening
`accounts.py` fetches the SEC's file when it is newer (it is rebuilt nightly, so a filing on day D is first used
the evening of D+1, as scored), reads the profit and share facts (100 s), and the books decide. The evening's
price table now reaches three years back (the momentum signals need about two). `portfolio.TopK` has an optional
index-fund core (unused by these two, 0 for every other model: their orders are unchanged).

## Run it again

```
apps/stocks/scorer/build.sh                 the scorer, and its check against the Python backtest
apps/stocks/scorer/search.sh fund           SEC accounts onto the panel (after python -m stocks.search.export)
apps/stocks/scorer/search.sh tables         every signal's daily ranks
apps/stocks/scorer/search.sh ml 21          a learned ranker over them
apps/stocks/scorer/search.sh climb <run>    the climb ("main" is the single-model version)
apps/stocks/scorer/search.sh judge <run>    every step's best on the judge stretch, the two books
apps/stocks/scorer/search.sh exam <run>     ONCE; counted
```

The search's data (panel export, tables, accounts, runs) is on the array: `/mnt/storage/plint/stocks-search`.
