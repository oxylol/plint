#!/usr/bin/env bash
# Plint · build the Travvault vault on the host and put it where plint-travvault-pack.service runs it:
# apps/travvault/vault/deploy/travvault. Needs rustup's Rust (~/.cargo).
#   apps/travvault/vault/build.sh            build and install deploy/travvault
#   apps/travvault/vault/build.sh --test     the unit tests (cargo test), then test/run.sh (the real-data checks)
set -euo pipefail
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/mnt/storage/plint/travvault/target-vault}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"   # the box keeps serving while it builds
if [[ "${1:-}" == "--test" ]]; then
  nice "$HOME/.cargo/bin/cargo" test --release
  exec test/run.sh
fi
nice "$HOME/.cargo/bin/cargo" build --release
# the timer runs this copy, so later builds in target/ leave a running pack alone
mkdir -p deploy
install -m 0755 "$CARGO_TARGET_DIR/release/travvault" deploy/travvault.new
mv deploy/travvault.new deploy/travvault
echo "built: deploy/travvault"
