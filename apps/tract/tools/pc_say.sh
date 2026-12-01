#!/bin/bash
# Render a list of lines on Filip's PC instead of on Plint: the PC has 16 threads to Plint's 4, and
# Filip said to use it (2026-12-01). Same interface as `say --list`:
#   tools/pc_say.sh LIST.tsv OUTDIR [say options, e.g. --effect --opt key=value --character plain]
# It copies THIS checkout's crates to the PC (C:\Users\Filip\plint-tract\<name of the checkout>), builds
# `say` there with the PC's own Rust (the first build takes about a minute, later ones only what
# changed), renders LIST there, 12 lines at a time, and brings the WAVs back into OUTDIR.
# Environment variables that steer the voice go across when named in PC_ENV: PC_ENV="TRACT_SPEECH=x A=b".
#
# Not the same bits as on Plint: the PC's maths library is Windows', so the samples differ in their
# last digits (nothing to hear). Compare a before and an after rendered on the same machine. The
# tests against the C++ run on Plint only. Needs the PC on and awake (`plint pc`); it shows no
# window there.
set -euo pipefail
list=$1; out=$2; shift 2
here=$(cd "$(dirname "$0")/.." && pwd)                      # apps/tract of this checkout
name=$(basename "$(git -C "$here" rev-parse --show-toplevel)")
jobs=${PC_JOBS:-12}
remote="plint-tract\\$name"
ssh -o BatchMode=yes -o ConnectTimeout=8 pc "if not exist $remote mkdir $remote" \
  || { echo "pc_say: the PC does not answer (plint pc)" >&2; exit 3; }
# the source: the crates (no tests, no build output), the workspace files
tar -C "$here" -cf - --exclude='crates/*/tests' --exclude='target' Cargo.toml Cargo.lock crates \
  | ssh pc "tar -xmf - -C $remote"
ssh pc "cd $remote && cargo build --release -p voice --bin say 2>&1" | grep -E "^(error|warning: unused)|Finished|could not" | tail -5
scp -q "$list" "pc:plint-tract/$name/list.tsv"
envs=""
for kv in ${PC_ENV:-}; do envs+="set \"$kv\"&& "; done
opts=""
for a in "$@"; do opts+=" \"$a\""; done
ssh pc "cd $remote && (if exist out rmdir /s /q out) && ${envs}target\\release\\say.exe --list list.tsv --dir out --jobs $jobs --threads 1$opts" | tail -1
mkdir -p "$out"
ssh pc "tar -cf - -C $remote\\out ." | tar -xf - -C "$out"
