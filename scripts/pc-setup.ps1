# Plint · let Plint into this PC: OpenSSH server, Plint's key, Tailscale only.
# `plint pc setup` fills in the key. Run in Terminal (Admin), or paste it there. Safe to run again.
& {
$ErrorActionPreference = 'Stop'
$key = '__PLINT_KEY__'

$me = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]$me).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  Write-Host 'Needs admin: Win+X, Terminal (Admin), then run this again.' -ForegroundColor Red; return
}

Write-Host '1/5 OpenSSH server (a minute or two the first time)'
$cap = Get-WindowsCapability -Online -Name 'OpenSSH.Server*' | Select-Object -First 1
if ($cap.State -ne 'Installed') { Add-WindowsCapability -Online -Name $cap.Name | Out-Null }
Set-Service sshd -StartupType Automatic
Start-Service sshd   # the first start writes C:\ProgramData\ssh\sshd_config

Write-Host '2/5 keys only, no passwords'
$cfg = "$env:ProgramData\ssh\sshd_config"
$text = Get-Content $cfg -Raw
$text = $text -replace '(?m)^#?\s*PasswordAuthentication\s+\w+', 'PasswordAuthentication no'
if ($text -notmatch '(?m)^PasswordAuthentication no') { $text = "PasswordAuthentication no`r`n" + $text }
[IO.File]::WriteAllText($cfg, $text)
# The login shell stays cmd: a PowerShell one loads the profile, which AllSigned refuses on every
# command. `plint pc` starts PowerShell itself, with -NoProfile.
foreach ($v in 'DefaultShell', 'DefaultShellCommandOption') {
  Remove-ItemProperty HKLM:\SOFTWARE\OpenSSH -Name $v -ErrorAction SilentlyContinue
}

Write-Host "3/5 Plint's key"
# Admin accounts read administrators_authorized_keys; the user's own file covers the rest.
# SIDs, not names: the groups are called something else on a Swedish Windows.
$admins = "$env:ProgramData\ssh\administrators_authorized_keys"
$mine = "$env:USERPROFILE\.ssh\authorized_keys"
New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
foreach ($f in $admins, $mine) {
  $lines = @(if (Test-Path $f) { Get-Content $f | Where-Object { $_ -notmatch 'plint-to-pc$' } })
  [IO.File]::WriteAllLines($f, [string[]]($lines + $key))
}
icacls $admins /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F' | Out-Null

Write-Host '4/5 firewall: SSH from Tailscale only'
Get-NetFirewallRule -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -like 'OpenSSH*' -or $_.Name -eq 'Plint-SSH' } | Remove-NetFirewallRule
New-NetFirewallRule -Name Plint-SSH -DisplayName 'SSH from Plint (Tailscale only)' -Direction Inbound `
  -Protocol TCP -LocalPort 22 -RemoteAddress 100.64.0.0/10 -Action Allow -Profile Any | Out-Null

Write-Host '5/5 restart'
Restart-Service sshd
Write-Host ''
Write-Host "Done. Plint can now reach this PC as $env:USERNAME over Tailscale." -ForegroundColor Green
}
