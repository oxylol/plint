#!/bin/bash
# The recogniser on Filip's PC instead of on Plint (it is the slow half of a listening run here):
#   tools/pc_wer.sh [--model medium.en] DIR set.tsv [set.tsv ...]
# does what tools/wer_sets.py does with the same arguments, and prints what it prints: it copies
# DIR's WAVs, the sets and THIS checkout's wer_sets.py to the PC, runs it there with the PC's own
# faster-whisper (C:\Users\Filip\plint-tract\asr, a Python venv; the models are fetched on first
# use into plint-tract\models) on 12 threads, and brings DIR/asr*.tsv back, so
# `wer_sets.py --rescore DIR …` works here afterwards without the recogniser.
# The same model and settings as on Plint; what it hears can still differ in a word here and
# there (another build of the same library), so score a before and an after on the same machine.
# Needs the PC on and awake (`plint pc`). To set the venv up again:
#   plint pc run "cd C:\Users\Filip\plint-tract; python -m venv asr; .\asr\Scripts\python.exe -m pip install faster-whisper"
set -euo pipefail
model=()
if [ "${1:-}" = "--model" ]; then model=(--model "$2"); shift 2; fi
dir=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
name=$(basename "$(git -C "$here" rev-parse --show-toplevel)")
run="wer-$(basename "$dir")-$$"
remote="plint-tract\\$name\\$run"
ssh -o BatchMode=yes -o ConnectTimeout=8 pc "if not exist plint-tract\\$name mkdir plint-tract\\$name" \
  || { echo "pc_wer: the PC does not answer (plint pc)" >&2; exit 3; }
ssh pc "mkdir $remote\\wav $remote\\sets"
# the WAVs the sets name (not the .fx ones), the sets, the script with more threads for the PC
names=$(cat "$@" | grep -v '^#' | cut -f1 | grep -v '^$' | sort -u | sed 's/$/.wav/')
( cd "$dir" && tar -cf - $(for n in $names; do [ -f "$n" ] && echo "$n"; done) ) | ssh pc "tar -xmf - -C $remote\\wav"
sets=()
for s in "$@"; do scp -q "$s" "pc:plint-tract/$name/$run/sets/"; sets+=("sets\\$(basename "$s")"); done
for f in wer_sets.py asr.py; do
  tmp=$(mktemp); sed 's/cpu_threads=2/cpu_threads=12/' "$here/$f" > "$tmp"
  scp -q "$tmp" "pc:plint-tract/$name/$run/$f"; rm -f "$tmp"
done
ssh pc "cd $remote && set PYTHONIOENCODING=utf-8&& ..\\..\\asr\\Scripts\\python.exe wer_sets.py ${model[*]} wav ${sets[*]} 2>wer.err || type wer.err" | tr -d '\r'
scp -q "pc:plint-tract/$name/$run/wav/asr*.tsv" "$dir/" 2>/dev/null || true
ssh pc "rmdir /s /q $remote"
