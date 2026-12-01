#!/usr/bin/env bash
# Plint · build Tract's server on the host and put it where the `tract` stack runs it: deploy/tract-serve
# and deploy/tract.speaker (the speaker file is copied too, so a new fit of the shapes is heard only after
# the next build; it is crates/voice/speaker/ultron.speaker, the vowels half of the way to the actor's own). Needs rustup's Rust (~/.cargo); the cargo in /usr/bin is too old.
#   apps/tract/build.sh && plint restart tract
# TRACT_ENGINE=standin builds the stand-in voice (a hum on the planned pitch) instead of the real one.
set -euo pipefail
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/mnt/storage/plint/tract/target-serve}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"   # the box keeps serving while it builds
engine="${TRACT_ENGINE:-voice}"
"$HOME/.cargo/bin/cargo" build --release -p tract-serve --no-default-features --features "$engine"
# the stack runs these copies, so later builds in target/ leave the live voice alone
mkdir -p deploy
install -m 0755 "$CARGO_TARGET_DIR/release/tract-serve" deploy/tract-serve.new
mv deploy/tract-serve.new deploy/tract-serve
install -m 0644 crates/voice/speaker/ultron.speaker deploy/tract.speaker.new
mv deploy/tract.speaker.new deploy/tract.speaker
echo "built: deploy/tract-serve (voice: $engine) and deploy/tract.speaker"
