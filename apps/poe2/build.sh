#!/usr/bin/env bash
# Plint · build the PoE2 build planner's image from its own private repo (oxylol/poe2-build-sim, cloned in
# data/poe2/app with the key ~/.ssh/poe2sim_deploy). Nothing of that repo may be copied into this one: this
# one is public.
#   apps/poe2/build.sh [--pull] && plint up poe2
#   docker tag plint/poe2:previous plint/poe2:local && plint up poe2      (back to the version before)
# --pull takes the newest commits of the branch that is checked out first. It compiles in a builder of its own,
# held to three cores and 3 GB, so the box keeps serving: a quarter of an hour from nothing, less after a change.
set -euo pipefail
app="$(cd "$(dirname "$0")/../.." && pwd)/data/poe2/app"
[[ "${1:-}" != "--pull" ]] || git -C "$app" pull --ff-only
# its cache (7 GB) is on the array, not on the system disk: the builder takes the volume that has its name
if ! docker buildx inspect poe2-array >/dev/null 2>&1; then
  sudo install -d -m 700 /mnt/storage/plint/poe2/buildkit
  docker volume create --driver local --opt type=none --opt o=bind --opt device=/mnt/storage/plint/poe2/buildkit \
    buildx_buildkit_poe2-array0_state >/dev/null
  docker buildx create --name poe2-array --driver docker-container \
    --driver-opt memory=3g,memory-swap=6g,cpuset-cpus=0-2 >/dev/null
fi
older="$(docker images -q plint/poe2:previous)"
if docker image inspect plint/poe2:local >/dev/null 2>&1; then docker tag plint/poe2:local plint/poe2:previous; fi
docker buildx build --builder poe2-array --load --build-arg UID="$(id -u)" -t plint/poe2:local "$app"
# one version back is enough
if [[ -n "$older" && "$older" != "$(docker images -q plint/poe2:previous)" ]]; then docker rmi "$older" >/dev/null 2>&1 || true; fi
# what no build used for three days goes
docker buildx prune --builder poe2-array -f --filter until=72h >/dev/null || true
# the builder's own container is only needed while it builds; what it compiled stays in its volume
docker buildx stop poe2-array
echo "built: plint/poe2:local from $(git -C "$app" log -1 --format='%h %s')"
