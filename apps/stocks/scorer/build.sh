#!/bin/sh
# Builds the scorer as a Python module (stocks_scorer) for the model search, and checks it against the
# lab's Python backtest when the reference records are there (stocks/search/reference.py).
set -e
cd "$(dirname "$0")"
SEARCH=/mnt/storage/plint/stocks-search
~/.cargo/bin/cargo build --release --features python --lib
~/.cargo/bin/cargo build --release --bin check
mkdir -p "$SEARCH/lib"
cp target/release/libstocks_scorer.so "$SEARCH/lib/stocks_scorer.abi3.so"
[ -d "$SEARCH/ref64" ] && ./target/release/check "$SEARCH/panel" "$SEARCH/ref64"
