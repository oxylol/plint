#!/bin/bash
# Render the voice crate's listening sets into DIR and score them with the recogniser
# (crates/voice/LISTEN.md).   tools/listen.sh DIR [say options, e.g. --opt key=value]
# Both halves run on Filip's PC (tools/pc_say.sh, tools/pc_wer.sh: this checkout's code, his 16
# threads; minutes instead of an hour), or here when the PC does not answer or LISTEN_ON=plint:
# then it needs the release build of `say` in $CARGO_TARGET_DIR (default
# /mnt/storage/plint/tract/target-say) and the recogniser's venv in /mnt/storage/plint/tract/asr.
# The two machines do not give the same samples to the last digit, nor the recogniser the same
# word every time: a before and an after are run on the same one.
#   LISTEN_SETS="pairs starts"            only these sets (default: all six)
#   LISTEN_MODELS="small.en medium.en"    the recognisers (default small.en; each writes DIR/wer[-model].txt)
#   LISTEN_ON=plint                       render and score here
#   LISTEN_JOBS=2                         here: lines rendered at a time, one thread each (default 3)
set -e
dir=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
sets="$here/../crates/voice/listen"
say="${CARGO_TARGET_DIR:-/mnt/storage/plint/tract/target-say}/release/say"
py=/mnt/storage/plint/tract/asr/.venv/bin/python
names=${LISTEN_SETS:-harvard ultron words manner pairs starts}
on=${LISTEN_ON:-pc}
mkdir -p "$dir"
files=()
for n in $names; do files+=("$sets/$n.tsv"); done
cat "${files[@]}" > "$dir/all.tsv"
if [ "$on" = pc ]; then
  "$here/pc_say.sh" "$dir/all.tsv" "$dir" "$@" > "$dir/render.txt" || { [ $? = 3 ] && on=plint; }
fi
if [ "$on" != pc ]; then
  "$say" --list "$dir/all.tsv" --dir "$dir" --jobs "${LISTEN_JOBS:-3}" --threads 1 "$@" > "$dir/render.txt"
fi
tail -1 "$dir/render.txt"
for model in ${LISTEN_MODELS:-small.en}; do
  out="$dir/wer.txt"; [ "$model" = small.en ] || out="$dir/wer-$model.txt"
  if [ "$on" = pc ]; then
    "$here/pc_wer.sh" --model "$model" "$dir" "${files[@]}" > "$out" 2>/dev/null || { [ $? = 3 ] && on=plint; }
  fi
  if [ "$on" != pc ]; then
    "$py" "$here/wer_sets.py" --model "$model" "$dir" "${files[@]}" > "$out" 2>/dev/null
  fi
  [ "$model" = small.en ] || echo "$model:"
  sed -n '/^$/,$p' "$out"
done
