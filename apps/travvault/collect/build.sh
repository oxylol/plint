#!/usr/bin/env bash
# Plint · build the Travvault collector on the host and put it where plint-travvault.service runs it:
# apps/travvault/collect/deploy/travvault-collect. Needs rustup's Rust (~/.cargo).
#   apps/travvault/collect/build.sh && sudo systemctl restart plint-travvault
# The tests: apps/travvault/collect/build.sh --test (unit tests of the schedule, the cap and the spool).
set -euo pipefail
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/mnt/storage/plint/travvault/target-collect}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"   # the box keeps serving while it builds
if [[ "${1:-}" == "--test" ]]; then
  exec "$HOME/.cargo/bin/cargo" test --release
fi
"$HOME/.cargo/bin/cargo" build --release
# the service runs this copy, so later builds in target/ leave the running collector alone
mkdir -p deploy
install -m 0755 "$CARGO_TARGET_DIR/release/travvault-collect" deploy/travvault-collect.new
mv deploy/travvault-collect.new deploy/travvault-collect
echo "built: deploy/travvault-collect (restart: sudo systemctl restart plint-travvault)"
