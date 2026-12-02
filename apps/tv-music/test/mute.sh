#!/usr/bin/env bash
# mute.sh on|off — mute the stick for a test (music volume 0, key clicks off) and put it back after.
# Saves what it found in mute.saved; refuses to unmute without it. Filip's rule: tests on the TV are muted.
# `cmd media_session volume --set` is refused on this Android 14 (AppOps bug), so it uses the volume keys,
# which only work while the stick is awake (waking it makes no sound) and change only the stick's own volume
# (hdmi_control_volume_control_enabled=0).
set -euo pipefail
cd /opt/plint
H=$(python3 -c "import json;print(json.load(open('data/tv/stick.json'))['host'])")
export HOME=/opt/plint/data/tv ANDROID_ADB_SERVER_PORT=$(grep -m1 -oP 'ADB_PORT\s*=\s*"\K\d+' scripts/tv.py)
A=(adb -s "$H:5555" shell)
S=/opt/plint/data/tv-music/mute.saved
# the HDMI (TV) entry of the music volume; the stick keeps one per output and reports "speaker" while asleep
vol() { "${A[@]}" 'dumpsys audio' | sed -n '/^- STREAM_MUSIC:/,/Volume Group/p' | grep -oP '400 \(hdmi\): \K\d+' | head -1; }
fx()  { "${A[@]}" 'settings get system sound_effects_enabled' | tr -d '\r'; }
# press one volume key at a time and read back until the HDMI volume is $2 (a press can be swallowed)
step() {
  for _ in $(seq 30); do
    [ "$(vol)" = "$2" ] && return 0
    "${A[@]}" "input keyevent $1"; sleep 0.3
  done
}
case "${1:-}" in
  on)
    v=$(vol); f=$(fx); [[ "$v" =~ ^[0-9]+$ ]] || { echo "cannot read the volume"; exit 1; }
    [ -f "$S" ] || echo "$v $f" > "$S"          # keep the first reading if a run was interrupted
    "${A[@]}" 'settings put system sound_effects_enabled 0; input keyevent 224; sleep 2'
    step 25 0
    [ "$(vol)" = 0 ] && [ "$(fx)" = 0 ] || { echo "NOT MUTED"; exit 1; }
    echo "muted (was volume $(cut -d' ' -f1 $S), clicks $(cut -d' ' -f2 $S))" ;;
  off)
    [ -f "$S" ] || { echo "nothing saved"; exit 1; }
    read v f < "$S"
    "${A[@]}" 'input keyevent 224; sleep 1'
    step 24 "$v"
    "${A[@]}" "settings put system sound_effects_enabled $f"
    [ "$(vol)" = "$v" ] && [ "$(fx)" = "$f" ] || { echo "NOT RESTORED"; exit 1; }
    rm -f "$S"; echo "restored volume $v, clicks $f" ;;
  *) echo "mute.sh on|off"; exit 1 ;;
esac
