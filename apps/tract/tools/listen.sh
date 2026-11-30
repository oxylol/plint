#!/bin/bash
# Render the voice crate's listening sets into DIR and score them with the recogniser
# (crates/voice/LISTEN.md).   tools/listen.sh DIR [say options, e.g. --opt key=value]
# Needs the release build of `say` in $CARGO_TARGET_DIR (default /mnt/storage/plint/tract/target-say)
# and the recogniser's venv in /mnt/storage/plint/tract/asr.
set -e
dir=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
sets="$here/../crates/voice/listen"
say="${CARGO_TARGET_DIR:-/mnt/storage/plint/tract/target-say}/release/say"
py=/mnt/storage/plint/tract/asr/.venv/bin/python
mkdir -p "$dir"
cat "$sets/harvard.tsv" "$sets/ultron.tsv" "$sets/words.tsv" > "$dir/all.tsv"
"$say" --list "$dir/all.tsv" --dir "$dir" --jobs 3 --threads 1 "$@" > "$dir/render.txt"
tail -1 "$dir/render.txt"
"$py" "$here/wer_sets.py" "$dir" "$sets/harvard.tsv" "$sets/ultron.tsv" "$sets/words.tsv" > "$dir/wer.txt" 2>/dev/null
sed -n '/^$/,$p' "$dir/wer.txt"
