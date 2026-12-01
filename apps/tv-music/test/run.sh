#!/usr/bin/env bash
# The screen tests: the desktop build with sample data, in a container with a virtual 1280x720 screen.
#   test/run.sh [script.txt ...]      default: every test/*.txt
# (xvfb-run hangs as a non-root user in the container, so Xvfb is started by hand.)
# Screenshots go to $OUT (default /tmp/tv-music-shots). Exit 1 if a check failed.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
T=/mnt/storage/plint/tv-music/target
OUT=${OUT:-/tmp/tv-music-shots}
mkdir -p "$OUT"
(cd "$here" && CARGO_TARGET_DIR=$T "$HOME/.cargo/bin/cargo" build --release --bin desk -q)
docker image inspect plint/tv-music-rig >/dev/null 2>&1 || docker build -q -t plint/tv-music-rig "$here/test" >/dev/null
scripts=("$@")
[ ${#scripts[@]} -gt 0 ] || scripts=("$here"/test/*.txt)
fail=0
for s in "${scripts[@]}"; do
  echo "== $(basename "$s" .txt)"
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e LIBGL_ALWAYS_SOFTWARE=1 \
    -v "$T/release/desk:/desk:ro" -v "$(realpath "$s"):/script.txt:ro" -v "$OUT:/out" -w /out \
    plint/tv-music-rig sh -c 'Xvfb :99 -screen 0 1280x720x24 -nolisten tcp >/dev/null 2>&1 & sleep 1; DISPLAY=:99 timeout 120 /desk --script /script.txt' 2>/dev/null || fail=1
done
exit $fail
