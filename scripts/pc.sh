#!/usr/bin/env bash
# Plint · Filip's PC (filips-pc, Windows): Plint gets in over Tailscale, the PC comes back over the LAN.
#
#   plint pc                 is it on, can Plint get in, its GPU and Claude
#   plint pc on              wake it (wake-on-LAN over the home network) and wait until Plint is in
#   plint pc off             shut it down: open programs are closed, unsaved work is lost
#   plint pc sleep           put it to sleep: everything stays open, `on` wakes it
#   plint pc run <command>   run PowerShell on the PC (quote it once; output and exit code come back)
#   plint pc ask "<job>"     give Claude on the PC a job (or the job on stdin); prints its answer
#   plint pc setup [user]    first time, and to repair: makes the script to run on the PC, or, once
#                            Plint can get in, sets up the PC's way back (key, ssh config, its CLAUDE.md)
#                            and lets its network card wake it
#
# Files: scp <file> pc:Downloads/  ·  scp pc:Desktop/x.txt .   (`pc` is a host in ~/.ssh/config)
# The other way: the PC runs `ssh plint …`, and `echo "<job>" | ssh plint plint ask` (bin/plint).
set -euo pipefail
PLINT_DIR="${PLINT_DIR:-/opt/plint}"
# shellcheck source=lib.sh
source "$PLINT_DIR/scripts/lib.sh"

[[ $(id -un) == plint ]] || exec sudo -u plint -H "$0" "$@"   # the keys are plint's

PC_NAME=filips-pc        # on the tailnet
PC_IP=100.99.42.72
PC_MAC=2c:f0:5d:d6:0e:92   # its Ethernet card (Realtek 2.5GbE): where the wake signal goes
# The PC comes back over the home network: Plint's Tailscale SSH takes every port-22 connection on
# the tailnet and wants a browser check, which no Claude can pass (Filip chose the LAN, 2026-11-29).
PLINT_LAN=$(ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
KEY="$HOME/.ssh/plint_pc"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 pc)

# PowerShell over SSH, sent as -EncodedCommand so no quoting survives to be mangled on the way.
# Anything on stdin reaches the script as StdIn (raw UTF-8, whatever the console's code page).
pc_ps() {
  local head='$ProgressPreference="SilentlyContinue"; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $OutputEncoding=[Text.UTF8Encoding]::new($false)
function StdIn { $m = New-Object IO.MemoryStream; [Console]::OpenStandardInput().CopyTo($m); [Text.Encoding]::UTF8.GetString($m.ToArray()) }'
  local enc; enc=$(printf '%s\n%s' "$head" "$1" | iconv -f utf-8 -t utf-16le | base64 -w0)
  "${SSH[@]}" "powershell -NoProfile -NonInteractive -EncodedCommand $enc"
}

pc_line() { tailscale status 2>/dev/null | awk -v n="$PC_NAME" '$2 == n' || true; }

can_get_in() { "${SSH[@]}" exit 2>/dev/null; }
# A short knock. `timeout` because a PC that goes down in the middle of the handshake leaves ssh
# hanging for minutes, past its own ConnectTimeout (seen 2026-12-20: a sleep read as "still answers").
quick_in() { timeout 6 ssh -o BatchMode=yes -o ConnectTimeout=3 pc exit 2>/dev/null; }

need_in() {
  can_get_in && return 0
  local line; line=$(pc_line)
  [[ $line == *offline* ]] && die "the PC is off or asleep ($(sed 's/.*offline/offline/' <<<"$line")): plint pc on"
  die "the PC is on but won't let Plint in: plint pc setup"
}

# ── status ───────────────────────────────────────────────────
cmd_status() {
  local line; line=$(pc_line)
  [[ -n $line ]] || die "$PC_NAME is not on the tailnet"
  if [[ $line == *offline* ]]; then warn "off or asleep ($(sed 's/.*offline/offline/' <<<"$line")): plint pc on wakes it"; exit 1; fi
  can_get_in || die "on, but won't let Plint in: plint pc setup"
  ok "$PC_NAME is on and Plint is in"
  pc_ps '
$os = Get-CimInstance Win32_OperatingSystem
$up = (Get-Date) - $os.LastBootUpTime
"user     $env:USERNAME"
"up       {0}d {1}h" -f $up.Days, $up.Hours
"memory   {0:N1} of {1:N1} GB free" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB)
# Its card is AMD (RX 9070 XT, 2026-11-29): the name from WMI, the real VRAM from the driver key
# (WMI stops at 4 GB). nvidia-smi only if a card that has it is ever put in.
$v = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch "Basic|Virtual|Parsec" } | Select-Object -First 1
$vram = Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*" -ErrorAction SilentlyContinue |
  ForEach-Object { $_."HardwareInformation.qwMemorySize" } | Where-Object { $_ } | Select-Object -First 1
"gpu      $($v.Name)" + $(if ($vram) { ", {0:N0} GB" -f ($vram / 1GB) } else { "" })
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "         " + (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) }
if (Get-Command claude -ErrorAction SilentlyContinue) { "claude   " + (& claude --version) } else { "claude   not found" }
$back = & ssh -o BatchMode=yes -o ConnectTimeout=5 plint true 2>$null; if ($LASTEXITCODE -eq 0) { "back     ssh plint works" } else { "back     ssh plint does not work yet" }'
}

# ── on · off · sleep ─────────────────────────────────────────
# Only on Filip's word (2026-12-19): the desktop is his. Off always forces, his choice.

# The wake signal: six ff bytes, then the card's address 16 times, broadcast on the home network.
wake_signal() {
  local dev brd
  dev=$(ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "dev") print $(i + 1)}')
  brd=$(ip -4 -o addr show dev "$dev" | awk '{for (i = 1; i < NF; i++) if ($i == "brd") print $(i + 1)}' | head -n1)
  python3 -c '
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
s.sendto(b"\xff" * 6 + bytes.fromhex(sys.argv[1].replace(":", "")) * 16, (sys.argv[2], 9))' "$PC_MAC" "$brd"
}

# Waits up to $1 seconds until the PC stops answering (twice running: one dropped connection is not "off").
wait_gone() {
  local t0=$SECONDS miss=0
  while (( SECONDS - t0 < $1 )); do
    if quick_in; then miss=0; else (( ++miss >= 2 )) && return 0; fi
    sleep 2
  done
  return 1
}

cmd_on() {
  if can_get_in; then ok "$PC_NAME is already on"; return; fi
  say "waking $PC_NAME"
  local t0=$SECONDS
  while (( SECONDS - t0 < 180 )); do
    wake_signal
    if quick_in; then ok "on after $((SECONDS - t0)) s, Plint is in"; return; fi
    sleep 2
  done
  die "sent the wake signal, no answer after 3 min"
}

cmd_off() {
  need_in
  say "shutting down $PC_NAME (open programs are closed)"
  local t0=$SECONDS
  pc_ps 'shutdown.exe /s /f /t 0' || true   # the connection may go down with it
  wait_gone 120 || die "told to shut down, but it still answers after 2 min"
  ok "off: stopped answering after $((SECONDS - t0)) s"
}

cmd_sleep() {
  need_in
  say "putting $PC_NAME to sleep"
  local t0=$SECONDS
  # Started through WMI with a pause: it outlives this SSH session, which ends cleanly first.
  pc_ps '
$sleep = "Start-Sleep 2; Add-Type -AssemblyName System.Windows.Forms; [void][Windows.Forms.Application]::SetSuspendState([Windows.Forms.PowerState]::Suspend, `$false, `$false)"
$enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($sleep))
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "powershell -NoProfile -NonInteractive -EncodedCommand $enc" }
if ($r.ReturnValue -ne 0) { "could not start it (Win32_Process.Create said $($r.ReturnValue))"; exit 1 }'
  wait_gone 60 || die "told to sleep, but it still answers after 1 min"
  ok "asleep: stopped answering after $((SECONDS - t0)) s"
}

# ── run ──────────────────────────────────────────────────────
cmd_run() {
  (( $# )) || die 'plint pc run "<PowerShell>"'
  need_in
  pc_ps "$*"'
$ok = $?; if ($LASTEXITCODE) { exit $LASTEXITCODE } elseif (-not $ok) { exit 1 }'
}

# ── ask ──────────────────────────────────────────────────────
cmd_ask() {
  local job; if (( $# )); then job="$*"; else job=$(cat); fi
  [[ -n ${job//[[:space:]]/} ]] || die 'plint pc ask "<job>"  (or the job on stdin)'
  need_in
  printf '%s' "$job" | pc_ps '
$job = StdIn
Set-Location $HOME
$note = "This job comes from Claude on Plint, the home server, over SSH. Nobody can answer questions while it runs: if something needs a decision from Filip, stop and say so in your answer. Do not hand it back to Plint."
$job | claude -p --permission-mode auto --append-system-prompt $note
exit $LASTEXITCODE'
}

# ── setup ────────────────────────────────────────────────────
ssh_config() {   # the `pc` host in plint's ~/.ssh/config
  local user="$1" cfg="$HOME/.ssh/config"
  touch "$cfg"; chmod 600 "$cfg"
  awk '/^# plint:pc start/{skip=1} !skip{print} /^# plint:pc end/{skip=0}' "$cfg" > "$cfg.new"
  cat >> "$cfg.new" <<EOF
# plint:pc start (plint pc setup)
Host pc $PC_NAME
  HostName $PC_IP
  User $user
  IdentityFile ~/.ssh/plint_pc
  IdentitiesOnly yes
  ServerAliveInterval 30
  StrictHostKeyChecking accept-new
# plint:pc end
EOF
  mv "$cfg.new" "$cfg"
}

cmd_setup() {
  local user="${1:-Filip}"
  mkdir -p -m 700 "$HOME/.ssh"
  [[ -f $KEY ]] || ssh-keygen -q -t ed25519 -N '' -C plint-to-pc -f "$KEY"
  ssh_config "$user"

  if ! can_get_in; then
    local out="$PLINT_DIR/.scratch/plint-pc-setup.ps1"
    mkdir -p "$PLINT_DIR/.scratch"
    { printf '\xef\xbb\xbf'; sed "s|__PLINT_KEY__|$(cat "$KEY.pub")|; s/\$/\r/" "$PLINT_DIR/scripts/pc-setup.ps1"; } > "$out"   # BOM + CRLF for PowerShell 5.1
    warn "Plint can't get into the PC yet. On the PC, in Terminal (Admin):"
    echo "    powershell -ExecutionPolicy Bypass -File <where you saved it>\\plint-pc-setup.ps1"
    echo "  the script: $out"
    echo "  then run plint pc setup again"
    exit 1
  fi
  ok "Plint gets into the PC as $user"

  say "the PC's own key for Plint"
  local pub; pub=$(pc_ps '
$ErrorActionPreference = "Stop"
$k = "$HOME\.ssh\id_plint"
New-Item -ItemType Directory -Force "$HOME\.ssh" | Out-Null
if (-not (Test-Path $k)) {
  # Start-Process passes the line as written: PowerShell 5.1 drops an empty -N "" otherwise.
  Start-Process ssh-keygen -ArgumentList "-q -t ed25519 -N `"`" -C filips-pc-to-plint -f `"$k`"" -Wait -NoNewWindow
}
Get-Content "$k.pub"' | tr -d '\r')
  [[ $pub == ssh-ed25519\ * ]] || die "no key came back from the PC: $pub"
  local ak="$HOME/.ssh/authorized_keys"
  touch "$ak"; chmod 600 "$ak"
  { grep -v 'filips-pc-to-plint$' "$ak" || true; echo "from=\"${PLINT_LAN%.*}.0/24,$PC_IP\" $pub"; } > "$ak.new"
  mv "$ak.new" "$ak"

  say "the PC's ssh config, its CLAUDE.md and its allow list"
  pc_ps '
$ErrorActionPreference = "Stop"
function Put($path, $text) { [IO.File]::WriteAllText($path, $text, [Text.UTF8Encoding]::new($false)) }
function Swap($path, $start, $end, $block) {   # replace the block between the markers, or add it at the end
  $old = if (Test-Path $path) { [IO.File]::ReadAllText($path) } else { "" }
  $re = "(?s)\r?\n?" + [regex]::Escape($start) + ".*?" + [regex]::Escape($end) + "[^\n]*\r?\n?"
  $old = [regex]::Replace($old, $re, "`n")
  $old = $old.TrimEnd()
  Put $path (($(if ($old) { $old + "`n`n" } else { "" })) + $block.Trim() + "`n")
}
$cfg = @"
# plint:start (plint pc setup on Plint)
Host plint
  HostName '"$PLINT_LAN"'
  User plint
  IdentityFile ~/.ssh/id_plint
  IdentitiesOnly yes
  ServerAliveInterval 30
  StrictHostKeyChecking accept-new
# plint:end
"@
Swap "$HOME\.ssh\config" "# plint:start" "# plint:end" $cfg
New-Item -ItemType Directory -Force "$HOME\.claude" | Out-Null
Swap "$HOME\.claude\CLAUDE.md" "<!-- plint:start" "<!-- plint:end" (StdIn)
"ok"' < "$PLINT_DIR/scripts/pc-claude.md"

  # Claude Code on the PC may run ssh plint and scp without asking (Filip's word, 2026-11-29).
  # JSON through node, so the rest of his settings keep their shape.
  pc_ps '
$js = @"
const fs = require("fs"), p = require("os").homedir() + "/.claude/settings.json";
const s = fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : {};
s.permissions = s.permissions || {}; s.permissions.allow = s.permissions.allow || [];
for (const r of ["Bash(ssh plint *)", "Bash(scp *)", "PowerShell(ssh plint *)", "PowerShell(scp *)"])
  if (!s.permissions.allow.includes(r)) s.permissions.allow.push(r);
fs.writeFileSync(p, JSON.stringify(s, null, 2) + "\n");
"@
$js | node -'

  # Waking from off hangs on the BIOS (Settings\Advanced\Wake Up Event Setup: Resume By PCI-E Device,
  # set by Filip 2026-12-20); Windows had the magic packet on already. What is set here is the card's
  # leave to wake the PC from sleep, on the wake signal only, as Device Manager's three boxes
  # (powercfg /deviceenablewake alone is gone after a restart).
  # -NoRestart: the card is not restarted under whatever he is doing; it holds from the PC's next start.
  say "the PC's network card may wake it, on the wake signal only"
  pc_ps '
$ErrorActionPreference = "Stop"
$a = Get-NetAdapter -Physical | Where-Object { ($_.MacAddress -replace "-", ":") -eq "'"$PC_MAC"'" }
if (-not $a) { throw "no network card with the address '"$PC_MAC"'" }
Set-NetAdapterPowerManagement -Name $a.Name -WakeOnMagicPacket Enabled -WakeOnPattern Disabled -NoRestart
foreach ($c in "MSPower_DeviceEnable", "MSPower_DeviceWakeEnable", "MSNdis_DeviceWakeOnMagicPacketOnly") {
  $i = Get-CimInstance -Namespace root\wmi -ClassName $c | Where-Object { $_.InstanceName -like "$($a.PnPDeviceID)*" }
  if (-not $i) { throw "no $c for $($a.InterfaceDescription)" }
  $name = if ($c -like "MSNdis*") { "EnableWakeOnMagicPacketOnly" } else { "Enable" }
  Set-CimInstance -InputObject $i -Property @{ $name = $true }
}
"ok"'

  # Woken with nobody at it (the wake signal counts as that), Windows sleeps again after 2 minutes.
  # Each power plan gets its ordinary sleep timer for that case too, so "on" stays on.
  say "a PC woken by Plint stays awake as long as one he woke himself"
  pc_ps '
$ErrorActionPreference = "Stop"
$unattended = "7bc4a2f9-d8fc-4469-b07b-33eb785aaca0"
foreach ($line in (powercfg /list)) {
  if ($line -notmatch "([0-9a-f]{8}-[0-9a-f-]{27})") { continue }
  $plan = $Matches[1]
  $idle = (powercfg /q $plan SUB_SLEEP STANDBYIDLE | Select-String "AC Power Setting Index: (0x[0-9a-f]+)").Matches.Groups[1].Value
  if (-not $idle) { throw "could not read the sleep timer of plan $plan" }
  powercfg /setacvalueindex $plan SUB_SLEEP $unattended ([Convert]::ToInt32($idle, 16))
}
powercfg /setactive SCHEME_CURRENT
"ok"'

  # Tailscale on Windows goes off the tailnet when nobody is logged in, unless it runs unattended:
  # without this a woken PC waits at its login screen where Plint cannot see it or get in.
  say "the PC stays on the tailnet when nobody is logged in"
  pc_ps '& tailscale set --unattended=true; if ($LASTEXITCODE) { exit $LASTEXITCODE }; "ok"'

  say "checking the way back"
  if pc_ps '& ssh -o BatchMode=yes -o ConnectTimeout=8 plint "echo `$(whoami)@`$(hostname)"'; then
    ok "both ways work"
  else
    die "the PC can't get into Plint: check sshd on Plint and ~/.ssh/authorized_keys"
  fi
}

case "${1:-status}" in
  status) cmd_status;;
  on|off|sleep|run|ask|setup) c="$1"; shift; "cmd_$c" "$@";;
  -h|--help|help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//';;
  *) die "plint pc [status|on|off|sleep|run|ask|setup]  (plint pc help)";;
esac
