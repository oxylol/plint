#!/usr/bin/env bash
# Plint · the vault's checks, on constructed cases and real documents, in a scratch folder on the array
# (removed afterwards; the live spool, the betting job's data and the store are only read).
#   apps/travvault/vault/test/run.sh [real spool day folder]
# 1 import layout: awkward documents packed, exported, diff -r and mtimes equal
# 2 spool day: snapshots, same_as, error and broken index lines, a stray file and a .tmp: diff -r equal
# 3 one flipped byte anywhere in a vault file makes verify fail
# 4 nightly: packs a closed day into the store, leaves <day>.tar.zst with the same files, removes nothing unpacked
# 5 a simulated day of minute snapshots: sizes against tar|zstd -19 --long=27 and tar|xz -9e, diff -r equal
# 6 csv: one race's rows checked against its documents
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
B="${TRAVVAULT:-$HERE/../deploy/travvault}"
REAL_SPOOL="${1:-$(ls -d /mnt/storage/plint/travmodellen/vault-spool/20??-??-?? 2>/dev/null | head -1)}"
REAL_HORSES=/mnt/storage/plint/travmodellen/data/horses
W=$(mktemp -d /mnt/storage/plint/travmodellen/vault-stage/test.XXXXXX)
trap 'rm -rf "$W"' EXIT
fail() { echo "FAIL: $*"; exit 1; }
pass() { echo "ok   $*"; }
# real documents are copied first, so nothing below reads the live folders twice
mkdir -p "$W/real"
cp -a "$REAL_SPOOL" "$W/real/day"
mkdir -p "$W/real/horses"; hs=("$REAL_HORSES"/*.json); cp -p "${hs[@]:0:40}" "$W/real/horses/"
python3 -I "$HERE/nasty.py" "$W/in" "$W/real/day" "$W/real/horses" >/dev/null
touch -d '2026-12-18 00:00:00 UTC' "$W/in/spool/2026-12-17/index.jsonl"   # a closed day: its index is quiet

same_tree() {  # same_tree A B: identical files and mtimes (to the nanosecond)
  diff -r "$1" "$2" >/dev/null || { diff -r "$1" "$2" | head -5; return 1; }
  diff <(cd "$1" && find . -type f -printf '%P %T@\n' | sort) <(cd "$2" && find . -type f -printf '%P %T@\n' | sort) >/dev/null
}

# 1 import layout
"$B" pack "$W/in/import" --stage "$W/stage" --store "$W/store" >"$W/log1" || { cat "$W/log1"; fail "pack import"; }
"$B" promote --stage "$W/stage" --store "$W/store" >>"$W/log1" || { cat "$W/log1"; fail "promote"; }
"$B" verify --store "$W/store" >>"$W/log1" || { cat "$W/log1"; fail "verify import"; }
"$B" export "$W/out1" --all --store "$W/store" >>"$W/log1"
same_tree "$W/in/import" "$W/out1" || fail "import: export differs from the input"
n=$(find "$W/in/import" -type f | wc -l)
raw=$(grep -c 'not JSON, kept as it is' "$W/log1" || true)
pass "import layout: $n files back byte for byte with their mtimes ($raw not JSON, kept as they are)"

# 2 spool day
"$B" pack "$W/in/spool/2026-12-17" --stage "$W/stage" --store "$W/store" >"$W/log2" || { cat "$W/log2"; fail "pack spool day"; }
"$B" promote --stage "$W/stage" --store "$W/store" >>"$W/log2"
"$B" export "$W/out2" --day 2026-12-17 --store "$W/store" >>"$W/log2"
same_tree "$W/in/spool/2026-12-17" "$W/out2/2026-12-17" || fail "spool day: export differs"
pass "spool day: $(find "$W/in/spool/2026-12-17" -type f | wc -l) files incl. index.jsonl back byte for byte"

# 3 flipped bytes
f="$W/store/spool/2026/2026-12-17.tvlt"
size=$(stat -c %s "$f")
caught=0; tried=0
for pos in 0 7 8 100 $((size / 3)) $((size / 2)) $((size - 200)) $((size - 72)) $((size - 40)) $((size - 1)); do
  [[ $pos -ge 0 && $pos -lt $size ]] || continue
  mkdir -p "$W/flip"; cp "$f" "$W/flip/x.tvlt"
  python3 -I -c 'import sys; p = int(sys.argv[2]); b = bytearray(open(sys.argv[1], "rb").read()); b[p] ^= 0x20; open(sys.argv[1], "wb").write(b)' "$W/flip/x.tvlt" "$pos"
  cmp -s "$f" "$W/flip/x.tvlt" && fail "flip at $pos did not change the copy"
  tried=$((tried + 1))
  if "$B" verify "$W/flip/x.tvlt" >/dev/null 2>&1; then echo "  flip at byte $pos went unnoticed"; else caught=$((caught + 1)); fi
done
[[ $caught -eq $tried ]] || fail "verify missed $((tried - caught)) of $tried flipped bytes"
pass "one flipped byte: verify failed loudly in $caught of $tried places (header, blocks, index, footer)"

# 4 nightly
mkdir -p "$W/sp"; cp -a "$W/in/spool/2026-12-17" "$W/sp/"
cp -a "$W/in/spool/2026-12-17" "$W/sp-copy"
: | zstd -q -o "$W/sp/2026-10-01.tar.zst"          # an old plain copy with no packed day: must stay
"$B" nightly --spool "$W/sp" --store "$W/store2" --stage "$W/stage2" >"$W/log4" || { cat "$W/log4"; fail "nightly"; }
[[ -f "$W/store2/spool/2026/2026-12-17.tvlt" ]] || fail "nightly: day not in the store"
[[ ! -e "$W/sp/2026-12-17" && -f "$W/sp/2026-12-17.tar.zst" ]] || fail "nightly: folder not turned into .tar.zst"
[[ -f "$W/sp/2026-10-01.tar.zst" ]] || fail "nightly removed a plain copy whose day is not in the store"
mkdir -p "$W/untar"; zstd -dc "$W/sp/2026-12-17.tar.zst" | tar -C "$W/untar" -xf -
same_tree "$W/sp-copy" "$W/untar/2026-12-17" || fail "nightly: the .tar.zst differs from the folder"
"$B" nightly --spool "$W/sp" --store "$W/store2" --stage "$W/stage2" >>"$W/log4" || fail "nightly second run"
pass "nightly: closed day packed, checked, moved in; folder kept as .tar.zst (same files and mtimes); rerun does nothing"

# 5 a simulated day of minute snapshots
python3 -I "$HERE/simday.py" "$W/real/day" "$W/sim" 30 >"$W/log5"
"$B" pack "$W/sim/2026-12-18" --stage "$W/stage" --store "$W/store" >>"$W/log5"
"$B" promote --stage "$W/stage" --store "$W/store" >>"$W/log5"
v=$(stat -c %s "$W/store/spool/2026/2026-12-18.tvlt")
raw=$(du -sb --apparent-size "$W/sim/2026-12-18" | cut -f1)
z=$(tar -C "$W/sim" --sort=name -cf - 2026-12-18 | nice zstd -19 --long=27 -q -c -T1 | wc -c)
x=$(tar -C "$W/sim" --sort=name -cf - 2026-12-18 | nice xz -9e -c -T1 | wc -c)
"$B" export "$W/out5" --day 2026-12-18 --store "$W/store" >>"$W/log5"
same_tree "$W/sim/2026-12-18" "$W/out5/2026-12-18" || fail "simulated day: export differs"
pass "simulated day ($(head -1 "$W/log5")): raw $raw, zstd $z, xz $x, vault $v (xz needs $(python3 -I -c "print(round($x / $v, 2))")x the vault's size)"

# 6 csv for one race, checked against its documents with a separate reader
race=$(python3 -I -c "import json,sys; o=json.load(open(sys.argv[1])); print(o['races'][0]['id'])" "$(find "$W/sim/2026-12-18/game" -path '*komb_*' -name '*.json' | sort | head -1)")
"$B" csv "$race" --store "$W/store" --spool "$W/none" --out "$W/race.csv" >/dev/null || fail "csv"
python3 -I "$HERE/csvcheck.py" "$W/race.csv" "$W/sim" "$race" || fail "csv differs from the documents"
pass "csv: $(($(wc -l < "$W/race.csv") - 1)) rows for $race match the documents"
echo "all checks passed"
