#!/usr/bin/env bash
# The night sweep against a fake ATG on localhost (never the real one): yesterday's final documents are fetched, a
# final body ends a document's sweep, a body not yet final is left for the hourly retry, covered games (vp beside komb)
# and gallop are skipped. Exits non-zero on the first wrong answer.
#   apps/travvault/collect/test/sweep.sh
set -euo pipefail
BIN=/opt/plint/apps/travvault/collect/deploy/travvault-collect
T=$(mktemp -d /tmp/tvc-sweep-test.XXXXXX)
PORT=$((20000 + RANDOM % 20000))
cleanup() { [[ -n "${SRV:-}" ]] && kill "$SRV" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
A="$T/atg"; mkdir -p "$A/calendar/day" "$A/races" "$A/games"
D=$(date -d yesterday +%F)            # the sweep's day: yesterday (Stockholm and UTC agree away from midnight)
cat > "$A/calendar/day/$D" <<J
{"date":"$D","tracks":[
 {"id":5,"name":"Bergsåker","sport":"trot","countryCode":"SE","races":[
   {"id":"${D}_5_1","startTime":"${D}T18:00:00","status":"results"},
   {"id":"${D}_5_2","startTime":"${D}T18:30:00","status":"results"}]},
 {"id":97,"name":"Gulfstream Park","sport":"gallop","countryCode":"US","races":[
   {"id":"${D}_97_1","startTime":"${D}T19:00:00","status":"results"}]}],
 "games":{"komb":[{"id":"komb_${D}_5_1","startTime":"${D}T18:00:00","status":"results"}],
          "tvilling":[{"id":"tvilling_${D}_5_1","startTime":"${D}T18:00:00","status":"results"}],
          "vp":[{"id":"vp_${D}_5_1","startTime":"${D}T18:00:00","status":"results"},
                {"id":"vp_${D}_5_2","startTime":"${D}T18:30:00","status":"results"}],
          "V4":[{"id":"V4_${D}_5_1","startTime":"${D}T18:00:00","status":"results"},
                {"id":"V4_${D}_97_1","startTime":"${D}T19:00:00","status":"results"}]}}
J
race() { echo "{\"id\":\"$1\",\"status\":\"$2\",\"startTime\":\"$3\",\"starts\":[{\"number\":1,\"horse\":{\"id\":7}}]}" > "$A/races/$1"; }
game() { echo "{\"id\":\"$1\",\"status\":\"$2\",\"races\":[{\"id\":\"$3\",\"startTime\":\"$4\",\"starts\":[]}]}" > "$A/games/$1"; }
race "${D}_5_1" results "${D}T18:00:00"
race "${D}_5_2" ongoing "${D}T18:30:00"          # payouts not in yet: must stay open
game "komb_${D}_5_1" results "${D}_5_1" "${D}T18:00:00"
game "tvilling_${D}_5_1" results "${D}_5_1" "${D}T18:00:00"
game "vp_${D}_5_1" results "${D}_5_1" "${D}T18:00:00"
game "vp_${D}_5_2" results "${D}_5_2" "${D}T18:30:00"
game "V4_${D}_5_1" results "${D}_5_1" "${D}T18:00:00"
game "V4_${D}_97_1" results "${D}_97_1" "${D}T19:00:00"
python3 -I -m http.server "$PORT" --bind 127.0.0.1 --directory "$A" > "$T/server.log" 2>&1 &
SRV=$!
sleep 1
run() { "$BIN" run --base "http://127.0.0.1:$PORT" --spool "$T/spool" --state "$T/state" --cap 120 --for "$1" --sweep-from "$D" > "$T/run$2.log" 2>&1; }
run 20 1
IDX=$(cat "$T"/spool/*/index.jsonl)
has() { grep -q "\"kind\":\"$1\",\"id\":\"$2\",[^}]*\"status\":200" <<< "$IDX" || { echo "FAIL: no 200 for $1 $2"; exit 1; }; echo "ok  fetched $1 $2"; }
hasnt() { ! grep -q "\"id\":\"$1\"" <<< "$IDX" || { echo "FAIL: fetched $1, should not"; exit 1; }; echo "ok  left out $1"; }
has cal "$D"
has race "${D}_5_1"; has race "${D}_5_2"
has game "komb_${D}_5_1"; has game "tvilling_${D}_5_1"; has game "vp_${D}_5_2"; has game "V4_${D}_5_1"
hasnt "vp_${D}_5_1"; hasnt "V4_${D}_97_1"; hasnt "${D}_97_1"
python3 -I - "$T/state/state.json" "$D" <<'PY'
import json, sys
k = json.load(open(sys.argv[1]))["keys"]; d = sys.argv[2]
assert k[f"race|{d}_5_1"]["sweep_done"] is True, "final race not marked done"
assert k[f"race|{d}_5_2"]["sweep_done"] is False and k[f"race|{d}_5_2"]["sweep_last"], "unfinished race should stay open"
assert k[f"game|V4_{d}_5_1"]["sweep_done"] is True
print("ok  final bodies end the sweep, the unfinished one stays open")
PY
n1=$(grep -c "\"id\":\"${D}_5_2\"" <<< "$IDX")
run 8 2                                        # straight after: the open one waits an hour
n2=$(cat "$T"/spool/*/index.jsonl | grep -c "\"id\":\"${D}_5_2\"")
[[ "$n1" == "$n2" ]] || { echo "FAIL: retried the open race at once ($n1 -> $n2)"; exit 1; }
echo "ok  the open race is not asked again within the hour"
"$BIN" check --spool "$T/spool" "$(date -u +%F)" | tail -1
echo "sweep: all checks passed"
