# Drive Gotaku on the stick and read its page (the page is a WebView: plint tv screen cannot read it).
#   . apps/tv-gotaku/test/stick.sh; conn; k down down ok; tv "$R"; SHOT=name tv "$R"; adb -s $H:5555 forward --remove-all
# conn after each start of the app (the socket name changes). Tests on the TV only when it is free, muted:
# apps/tv-music/test/mute.sh on ... off.
export HOME=/opt/plint/data/tv ANDROID_ADB_SERVER_PORT=5038
H=$(python3 -c "import json;print(json.load(open('/opt/plint/data/tv/stick.json'))['host'])")
conn(){ S=$(adb -s $H:5555 shell "cat /proc/net/unix | grep -o 'webview_devtools_remote_[0-9]*'" | head -1 | tr -d '\r'); adb -s $H:5555 forward --remove-all; adb -s $H:5555 forward tcp:9333 localabstract:$S >/dev/null; }
tv(){ docker run --rm --network host -e SHOT -v /opt/plint/apps/tv-gotaku/test:/t -v /opt/plint/.scratch/gotaku:/shots -v /tmp/plint-sketch/node_modules:/nm:ro -e NODE_PATH=/nm mcr.microsoft.com/playwright:v1.48.2-jammy node /t/cdp.js "$1" 2>&1 | tail -1; }
R='(()=>{const e=document.querySelector(".plint-ring");const a=document.activeElement;return location.pathname+location.search+" | "+(e?e.tagName+" "+(e.innerText||e.getAttribute("aria-label")||e.placeholder||"").trim().replace(/\s+/g," ").slice(0,50):"none")+" | active "+(a&&a.tagName)})()'
k(){ for x in "$@"; do /opt/plint/bin/plint tv key $x >/dev/null; sleep 0.6; done; }
