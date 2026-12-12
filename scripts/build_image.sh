#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the serving image $IMAGE_TAG from docker/Dockerfile (the pinned base image + openai 2.8.0, torchaudio 2.11.1
# and decord 0.6.0 from PyPI, hash-checked), then check the packages inside it. Existing images are not removed.
# Usage: bash scripts/build_image.sh [--pull] [--no-cache]      (both flags are passed to docker build)
#   IMAGE_TAG=<name:tag> builds under another tag.
# Writes $RUN_DIR/image.json (tag, image Id, Dockerfile and sources.lock.json sha256).
# Exit code: 0 built and checked; 2 bad argument; 4 build or check failed.
set -uo pipefail
source "$(dirname "$0")/env.sh"
flags=()
for a in "$@"; do
  case $a in --pull|--no-cache) flags+=("$a") ;; *) die 2 "usage: $0 [--pull] [--no-cache]" ;; esac
done
df=$REPO_DIR/docker/Dockerfile
base=$(lockq 'd["base_image"]["repository"] + "@" + d["base_image"]["digest"]')
grep -qxF "FROM $base" "$df" || die 4 "docker/Dockerfile does not start FROM $base"
log "docker build -t $IMAGE_TAG ${flags[*]+${flags[*]}} docker/"
docker build -q -t "$IMAGE_TAG" ${flags[@]+"${flags[@]}"} -f "$df" "$REPO_DIR/docker" >/dev/null || die 4 "docker build failed"
id=$(docker image inspect -f '{{.Id}}' "$IMAGE_TAG") || die 4 "no image $IMAGE_TAG after the build"

# Check the three packages and that SGLang is the one of the base image.
want=$(python3 -c 'import json,sys; print(" ".join(f"{p["name"]}=={p["version"]}" for p in json.load(open(sys.argv[1]))["python_packages"]))' "$REPO_DIR/sources.lock.json")
docker run --rm -i --entrypoint python3 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$IMAGE_TAG" - "$want" <<'PY' || die 4 "package check in $IMAGE_TAG failed"
import importlib.metadata as m, sys
bad = []
for spec in sys.argv[1].split():
    name, ver = spec.split("==")
    try:
        got = m.version(name)
    except m.PackageNotFoundError:
        got = None
    print(f"{name} {got}")
    if got != ver:
        bad.append(f"{name} {got} != {ver}")
for name in ("sglang", "sglang-neuron"):   # from the base image (reported only)
    try:
        print(name, m.version(name))
    except m.PackageNotFoundError:
        print(name, "not found")
sys.exit("; ".join(bad) if bad else 0)
PY
python3 - "$RUN_DIR/image.json" "$IMAGE_TAG" "$id" "$df" "$REPO_DIR/sources.lock.json" <<'PY'
import hashlib, json, sys
out, tag, iid, df, lock = sys.argv[1:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"tag": tag, "image_id": iid, "dockerfile_sha256": sha(df), "sources_lock_sha256": sha(lock)},
          open(out, "w"), indent=1)
PY
log "built $IMAGE_TAG, image Id $id (recorded in $RUN_DIR/image.json)"
