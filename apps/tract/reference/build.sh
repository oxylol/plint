#!/usr/bin/env bash
# Builds VocalTractLab's C++ backend at a pinned commit, and the oracle tools in oracle/ that print what it
# computes, so the Rust port's tests can compare against it. Nothing here is shipped.
#   reference/build.sh            everything (the backend only where a source changed)
#   reference/build.sh tube       one oracle (oracle/tube.cpp → bin/tube)
set -euo pipefail
REF=${TRACT_REF:-/mnt/storage/plint/tract}
COMMIT=df30392f18dc5e175b577c3ba734caaa65a3927f
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$REF/vtl-src OBJ=$REF/vtl-build/obj BIN=$REF/vtl-build/bin
[ -d "$SRC/.git" ] || git clone -q https://github.com/TUD-STKS/VocalTractLabBackend-dev.git "$SRC"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || git -C "$SRC" checkout -q "$COMMIT"
mkdir -p "$OBJ" "$BIN"
INC="-I$SRC/include -I$SRC/include/VocalTractLabBackend -I$SRC/include/VocalTractLabApi"
# -O2 without -march: no fused multiply-add, so the C++ rounds exactly as the Rust port does.
export CXX="g++ -O2 -std=c++17 -w -fPIC $INC" OBJ
for f in "$SRC"/src/VocalTractLabBackend/*.cpp "$SRC"/src/VocalTractLabApi/*.cpp; do
  o=$OBJ/$(basename "$f" .cpp).o
  [ "$o" -nt "$f" ] || echo "$f"
done | xargs -r -P"$(nproc)" -I{} sh -c '$CXX -c "$1" -o "$OBJ/$(basename "$1" .cpp).o"' _ {}
ls "$OBJ"/*.o >/dev/null
for f in "$HERE"/oracle/*.cpp; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .cpp)
  [ $# -eq 0 ] || [ "$n" = "$1" ] || continue
  $CXX "$f" "$OBJ"/*.o -o "$BIN/$n"
  echo "built $BIN/$n"
done
