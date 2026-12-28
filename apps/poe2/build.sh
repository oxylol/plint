#!/usr/bin/env bash
# Plint · build the PoE2 build planner's image from its own private repo (oxylol/poe2-build-sim, cloned in
# data/poe2/app with the key ~/.ssh/poe2sim_deploy). Nothing of that repo may be copied into this one: this
# one is public.
#   apps/poe2/build.sh [--pull] && plint up poe2
# --pull takes the newest commits of the branch that is checked out first. It compiles in a builder of its own,
# held to three cores and 3 GB, so the box keeps serving: a quarter of an hour from nothing, less after a change.
set -euo pipefail
app="$(cd "$(dirname "$0")/../.." && pwd)/data/poe2/app"
[[ "${1:-}" != "--pull" ]] || git -C "$app" pull --ff-only
docker buildx inspect poe2 >/dev/null 2>&1 || docker buildx create --name poe2 --driver docker-container \
  --driver-opt memory=3g,memory-swap=6g,cpuset-cpus=0-2 >/dev/null
docker buildx build --builder poe2 --load --build-arg UID="$(id -u)" -t plint/poe2:local "$app"
# the builder's own container is only needed while it builds; what it compiled stays in its volume
docker buildx stop poe2
echo "built: plint/poe2:local from $(git -C "$app" log -1 --format='%h %s')"
