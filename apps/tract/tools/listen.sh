#!/bin/bash
# Render the voice crate's listening sets into DIR and score them with the recogniser
# (crates/voice/LISTEN.md).   tools/listen.sh DIR [say options, e.g. --opt key=value]
# Needs the release build of `say` in $CARGO_TARGET_DIR (default /mnt/storage/plint/tract/target-say)
# and the recogniser's venv in /mnt/storage/plint/tract/asr.
#   LISTEN_SETS="pairs starts"            only these sets (default: all six)
#   LISTEN_MODELS="small.en medium.en"    the recognisers (default small.en; each writes DIR/wer[-model].txt)
#   LISTEN_JOBS=2                         lines rendered at a time, one thread each (default 3)
set -e
dir=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
sets="$here/../crates/voice/listen"
say="${CARGO_TARGET_DIR:-/mnt/storage/plint/tract/target-say}/release/say"
py=/mnt/storage/plint/tract/asr/.venv/bin/python
names=${LISTEN_SETS:-harvard ultron words manner pairs starts}
mkdir -p "$dir"
files=()
for n in $names; do files+=("$sets/$n.tsv"); done
cat "${files[@]}" > "$dir/all.tsv"
"$say" --list "$dir/all.tsv" --dir "$dir" --jobs "${LISTEN_JOBS:-3}" --threads 1 "$@" > "$dir/render.txt"
tail -1 "$dir/render.txt"
for model in ${LISTEN_MODELS:-small.en}; do
  out="$dir/wer.txt"; [ "$model" = small.en ] || out="$dir/wer-$model.txt"
  "$py" "$here/wer_sets.py" --model "$model" "$dir" "${files[@]}" > "$out" 2>/dev/null
  [ "$model" = small.en ] || echo "$model:"
  sed -n '/^$/,$p' "$out"
done
