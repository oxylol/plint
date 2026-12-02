"""The model search (2026-12-02): many candidate models scored fast by the Rust scorer (`apps/stocks/scorer`).

Three stretches, kept apart (Filip's choice):
    climb   2019-01-02 .. 2023-06-30   candidates are built, tuned and kept or dropped on this alone
    judge   2023-07-01 .. 2025-05-13   the climb's finalists are compared here; the climb never sees it
    exam    2025-05-14 ..              once, the final winner(s), at the very end
"""
CLIMB = (20190102, 20230630)
JUDGE = (20230701, 20250513)
EXAM_START = 20250514
