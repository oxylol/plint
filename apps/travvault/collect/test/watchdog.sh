#!/usr/bin/env bash
# The watchdog against a scratch spool, sender stubbed (TVC_PUSH_OUT): one push when nothing is saved for 30 min
# while a trot race is within its window, none while it stays down, one when it saves again, none outside race
# windows. Uses a real calendar body from the live spool (read only). Exits non-zero on the first wrong answer.
#   apps/travvault/collect/test/watchdog.sh
set -euo pipefail
BIN=/opt/plint/apps/travvault/collect/deploy/travvault-collect
LIVE=/mnt/storage/plint/travmodellen/vault-spool
T=$(mktemp -d /tmp/tvc-watchdog-test.XXXXXX)
trap 'rm -rf "$T"' EXIT
export TVC_PUSH_OUT="$T/pushes.jsonl"     # never a real push from this script
S="$T/spool"; ST="$T/state"; mkdir -p "$S/2026-12-19/cal/2026-12-19" "$ST"
cal=$(grep -h '"kind":"cal","id":"2026-12-19"' "$LIVE"/2026-12-19/index.jsonl | grep '"file"' | head -1 | sed 's/.*"file":"\([^"]*\)".*/\1/')
cp "$LIVE/$cal" "$S/2026-12-19/cal/2026-12-19/20261219T100000Z.json"
line() { echo "{\"t\":\"$1\",\"kind\":\"$2\",\"id\":\"$3\",\"url\":\"u\",\"status\":200,\"bytes\":1,\"sha256\":\"x\",\"file\":\"$4\"}" >> "$S/2026-12-19/index.jsonl"; }
line 2026-12-19T10:00:00Z cal 2026-12-19 2026-12-19/cal/2026-12-19/20261219T100000Z.json
pushes() { [[ -f "$TVC_PUSH_OUT" ]] && wc -l < "$TVC_PUSH_OUT" || echo 0; }
expect() { # now, expected word in the output, expected number of pushes so far
  out=$("$BIN" watchdog --spool "$S" --state "$ST" --now "$1")
  n=$(pushes)
  if [[ "$out" != *"$2"* || "$n" != "$3" ]]; then echo "FAIL at $1: got '$out' with $n pushes, wanted '$2' and $3"; exit 1; fi
  echo "ok  $1  $out"
}
expect 2026-12-19T10:20:00Z fine 0            # saved 20 min ago
expect 2026-12-19T10:45:00Z DOWN 1            # 45 min quiet, Mantorp's race 3 (11:45 local) is in its window
grep -q '"title":"Travvault stopped"' "$TVC_PUSH_OUT"
expect 2026-12-19T10:50:00Z "already said" 1  # still down: no second push
expect 2026-12-19T11:30:00Z "already said" 1
line 2026-12-19T11:40:00Z game V75_2026-12-19_18_5 2026-12-19/cal/2026-12-19/20261219T100000Z.json
expect 2026-12-19T11:41:00Z BACK 2            # saving again: one push
grep -q '"title":"Travvault saving again"' "$TVC_PUSH_OUT"
expect 2026-12-19T11:46:00Z fine 2            # and quiet after that
# outside race windows: last save 22:00Z, now 00:30 local the next day (no calendar for that day, night hours)
expect 2026-12-19T23:30:00Z "no trot race" 2
# with no calendar saved for today at all, in racing hours that alone is an alarm (the collector fetches one at least
# every half hour): a fresh state, 13:00 local on the 20th, last save the evening before
rm -f "$ST/watchdog.json"
expect 2026-12-20T12:00:00Z DOWN 3
# stopped by ATG's refusals: the push says so
rm -f "$ST/watchdog.json"
echo "{\"paused_until\": $(date -d 2026-12-20T13:06:00Z +%s)}" > "$ST/state.json"
out=$("$BIN" watchdog --spool "$S" --state "$ST" --now 2026-12-20T12:30:00Z)
[[ "$out" == *"refused it repeatedly"* ]] || { echo "FAIL: refusal not named: $out"; exit 1; }
echo "ok  refusal named: $out"
echo "watchdog: all checks passed ($(pushes) stubbed pushes, none sent)"
