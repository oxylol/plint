# Neural network 2 (2026-12-03)

Filip, after the model search: "Ah i meant an other neural network, also rewarded on more trades the training can
be done on the pc". His choices: the reward is profit after costs plus a bonus per trade, in training and in
picking the best version; the PC's GPU may be used any time it is on; the two search books stay. Declared before
any figure: the bonus is 0.5 points of yearly edge per 1,000 trades a year, so a version's score is its yearly edge
over the index after the lab's costs + 0.005 x trades a year / 1,000. The exam has not been run for it (not asked).
Spec and his answers: `.scratch/spec-stocks-net2.md`.

## What it is (`stocks/net2/`)

- **Inputs** (`features.py`, 82 a stock a day): the 50 signals of the model search as ranks, whether the company
  has accounts, its last 20 days against the market (in its own volatility), 5 days of volume against its usual,
  and 6 figures of the market's day. `export.py` writes them for every day since 2016 (1 GB, float16) with the
  next-day returns, the index's and each stock's trading cost, to `/mnt/storage/plint/stocks-search/net2/data`;
  the PC keeps a copy in `D:\plint-train\data`.
- **Network** (`model.py`): an encoder per stock, then 0 to 3 attention layers across the day's stocks, one
  score each. A day's scores become a portfolio, softmax(score / tau).
- **Reward** (`train.py`): that portfolio's next-day return over the index, less the cost of changing it from the
  day before (the lab's spread and slip), plus the trade bonus. Walk-forward: refitted every half year on what
  was known then, the last half year held out to stop training.
- **Scoring**: the scores of a version's four seeds (training runs from different random starts) averaged by
  rank, then the lab's book replayed by the Rust scorer under 240 daily holding rules; the best rule's score is
  the version's (`score.py`).
- **The PC** (`worker.py`): two workers, each holding the data on the card and training one job at a time from
  `D:\plint-train\queue`, at most a quarter of the card's memory each. Four trainings side by side in one
  process froze the PC hard on 2026-12-02; two separate processes ran for hours. bf16 training is four times
  faster than full precision on the RX 9070 XT (measured). `orchestrate.py` (Plint's host, standard library)
  queues jobs over SSH, fetches the scores and runs the Rust scorer in the stocks image.

## The searches

Same rule as the model search: climb on 2019-01-02..2023-06-30 one setting at a time until a step gains under
0.05 points, then every step's best is trained through and scored on 2023-07-01..2025-05-13, which picks.

| run | what | climb | judge, best step |
|---|---|---|---|
| fast | one seed per version | +46.0 % | not judged: the seed alone moved a version's score by 15 points (+2 to +46 %, `runs/fast/noise.json`), so it picked lucky seeds |
| seeds4 | four seeds averaged | +36.8 % (5 steps) | every step lost to the index: -3.5 % the best start, -10.1 % the climb's pick |
| clip15 | four seeds, each stock's move capped at +-15 % a day in the training reward only (Filip's call after seeds4) | +25.1 % (3 steps) | **+18.9 %** the best start; the climb's step +4.9 % |

Without the cap the network learned to chase 2021's meme-stock days (GameStop +853 % in one trade; ten days made
half of a version's growth), and that did not carry to the judge years. With it, the judge picked iteration 1:
no attention layer (each stock read on its own), width 128, all 82 inputs, tau 0.1, the next day's reward, lr
0.001; the book holds the best 5, re-ranked daily, each kept while it stays in the top 20 %.

On the judge stretch: +36.8 % a year against the index's +18.0 % (edge +18.8, likely range -29.6 to +85.8),
55 trades a year, costs 0.5 % a year, worst drop -35 %. The climb's own step (seq_only, 3,530 trades a year) did
worse there. For comparison the search books made +20.4 and +13.2 on the same stretch.

What this does not show: the judge stretch has now picked three times (the model search, seeds4, clip15), so its
figure flatters a little; five stocks are a concentrated book (k = 10 scored -6.8 % on the climb against +20.4 %
for k = 5); the trade bonus as declared is small against costs, so the picked version trades about once a week.

## Live (from the 2026-12-02 close)

`stocks/models/net2.py` ("Neural network 2") reads `data/stocks/models/net2/` (four `seed_*.pt`, `spec.json`, written
by `install.py`) and scores the day's universe on Plint's CPU, rounded as the backtest stored its scores. Checked
on a scratch copy on 2026-12-03: on the last exported day its scores equal the final weights' own (rank correlation
1.0000 over 1,000 stocks; one pair at fifth and sixth swapped by rounding); the found books decide the same with
every account figure read (the evening now reads all of them, 592 MB peak; `accounts.VARIABLES = None`).

Its weights were fitted on 2026-12-01 and are not refitted by themselves: the backtest refitted every half year,
and live that is a run on the PC (below).

## Run it again

```
# on Plint's host, from apps/stocks; the PC on, workers started (each in its own held ssh session):
nohup plint pc run "& D:\plint-train\venv\Scripts\python.exe -W ignore D:\plint-train\net2\worker.py 0" &
nohup plint pc run "& D:\plint-train\venv\Scripts\python.exe -W ignore D:\plint-train\net2\worker.py 1" &
python3 stocks/net2/orchestrate.py climb <run>        # the climb (waits when the PC is away)
python3 stocks/net2/orchestrate.py judge <run>        # every step's best on the judge stretch; writes the pick
python3 stocks/net2/orchestrate.py final <run> <it>   # the pick trained through every year: the live weights
docker run ... plint/stocks:dev python -m stocks.net2.install <run> /data/models/net2 /data/reports
# stop the workers: an empty file D:\plint-train\queue\STOP
```

A refit with new data: `export.py` again (in the stocks image), copy `data/` to the PC (the workers reload it
between jobs), then `final` and `install`.
