#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the pinned revision of XiaomiMiMo/MiMo-V2.6-Flash-MOPD (178 GB, 154 files, public, no token needed)
# into $HF_HOME and check every file against weights.lock.json. The checkpoint is used as is: no conversion.
# It must include audio_tokenizer/ (audio towers) and dflash/ (DFlash draft); the script checks both.
# The download runs huggingface_hub inside the serving image as the current user (run scripts/build_image.sh first);
# the check runs on the host with python3 (standard library only).
# Usage: bash scripts/download_weights.sh [--verify-only] [--size-only]
#   --verify-only  do not download, only check an existing snapshot
#   --size-only    check file count and sizes only (quick re-check; do not use for the first deployment)
# Re-running resumes an interrupted download.
# Exit code: 0 ready; 2 bad argument or no image; 3 download or check failed.
set -uo pipefail
source "$(dirname "$0")/env.sh"
verify_only=false vargs=()
while [ $# -gt 0 ]; do
  case $1 in
    --verify-only) verify_only=true; shift ;;
    --size-only) vargs+=(--size-only); shift ;;
    *) die 2 "usage: $0 [--verify-only] [--size-only]" ;;
  esac
done
if ! $verify_only; then
  docker image inspect "$IMAGE_TAG" >/dev/null 2>&1 || die 2 "no image $IMAGE_TAG; run scripts/setup.sh first"
  mkdir -p "$HF_HOME"
  log "downloading $HF_REPO@$HF_REVISION into $HF_HOME"
  docker run --rm -i --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME="$CTR_HF" -e HF_HUB_OFFLINE=0 \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_REPO -e HF_REVISION -v "$HF_HOME:$CTR_HF" \
    --entrypoint python3 "$IMAGE_TAG" - <<'PY' || die 3 "snapshot_download failed (run the script again to resume)"
import os
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id=os.environ["HF_REPO"], revision=os.environ["HF_REVISION"], max_workers=8)
print("snapshot:", p)
PY
fi
[ -d "$HF_SNAPSHOT/audio_tokenizer" ] || die 3 "the checkpoint at $HF_SNAPSHOT has no audio_tokenizer/ (required)"
[ -d "$HF_SNAPSHOT/dflash" ] || die 3 "the checkpoint at $HF_SNAPSHOT has no dflash/ (DFlash draft)"
nice -n 10 python3 "$REPO_DIR/scripts/verify_weights.py" --snapshot "$HF_SNAPSHOT" ${vargs[@]+"${vargs[@]}"} || die 3 "weights check failed"
log "weights ready: $HF_SNAPSHOT"
