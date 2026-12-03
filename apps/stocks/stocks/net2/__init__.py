"""net2: a second neural network (Filip, 2026-12-02: "an other neural network, also rewarded on more trades, the
training can be done on the pc").

Unlike `net`, which is taught to rank stocks, net2 is taught to make money: each evening it gives every stock a
score, the scores become a portfolio (softmax), and training maximises that portfolio's next-day return over the
index after the lab's costs, plus a bonus for every trade (his choice). Trained walk-forward on Filip's PC
(RX 9070 XT, AMD's PyTorch for Windows); scored and run on Plint.

The bonus, declared before any net2 figure existed: 0.5 points of yearly edge per 1,000 trades a year. The score
that picks the best version is the same: vs_index_ann + BONUS_PER_TRADE_YEAR * trades a year."""
BONUS_PER_TRADE_YEAR = 0.005 / 1000      # yearly edge per trade a year
BONUS_PER_TRADE_DAY = 0.005 / 1000       # the same in a day's return per trade made that day (x252 / 252)
