# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Paths and settings shared by the scripts in this directory. Sourced, not executed.
# Override any variable by exporting it before you run a script, for example
#   export MIMO_ROOT=/mnt/nvme/mimo-sglang
# Everything large (source checkout, weights, compile cache, logs) goes under MIMO_ROOT, which must be on a local
# disk (the instance-store NVMe RAID): the Neuron compile cache uses file locks, which are not reliable on NFS.
# No secrets here: the weights are public and need no Hugging Face token.

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export REPO_DIR

export MIMO_ROOT=${MIMO_ROOT:-/mnt/nvme/mimo-sglang}
export SRC_DIR=${SRC_DIR:-$MIMO_ROOT/src}
export SGLANG_NEURON_DIR=${SGLANG_NEURON_DIR:-$SRC_DIR/sglang-neuron}

# Container images. BASE_IMAGE is pinned by digest in sources.lock.json; IMAGE_TAG is the image that
# scripts/build_image.sh builds from docker/Dockerfile (base image + three PyPI wheels).
export IMAGE_TAG=${IMAGE_TAG:-mimo-sglang-neuron:openai-2.8.0-mm}
export CONTAINER=${CONTAINER:-mimo-sglang}

# Weights: one pinned revision of the original Hugging Face checkpoint (no conversion step).
export HF_HOME=${HF_HOME:-$MIMO_ROOT/hf}
export HF_REPO=XiaomiMiMo/MiMo-V2.6-Flash-MOPD
export HF_REVISION=b12f5573350bb1704513fcf119fca48e498b0423
export HF_SNAPSHOT=$HF_HOME/hub/models--XiaomiMiMo--MiMo-V2.6-Flash-MOPD/snapshots/$HF_REVISION

# Compile caches: serve.sh uses $CACHE_BASE/<image tag>/<first 12 chars of the plugin tree>/<profile>-<spec>/.
export CACHE_BASE=${CACHE_BASE:-$MIMO_ROOT/cache}

export LOG_DIR=${LOG_DIR:-$MIMO_ROOT/logs}
export RUN_DIR=${RUN_DIR:-$MIMO_ROOT/run}
export RESULTS_DIR=${RESULTS_DIR:-$MIMO_ROOT/results}

# Fixed paths inside the container. The plugin path must stay fixed: the compile cache key depends on where the
# plugin is installed.
export CTR_PLUGIN=/opt/mimo/sglang-neuron
export CTR_HF=/opt/mimo/hf
export CTR_SNAPSHOT=$CTR_HF/hub/models--XiaomiMiMo--MiMo-V2.6-Flash-MOPD/snapshots/$HF_REVISION
export CTR_CACHE=/opt/mimo/cache
export CTR_REPO=/opt/mimo/repo
export CTR_RESULTS=/opt/mimo/results

# The server port (config/serve_args.json binds 127.0.0.1:30000).
export PORT=${PORT:-30000}
export BASE_URL=${BASE_URL:-http://127.0.0.1:$PORT}

die() { local rc=$1; shift; echo "ERROR: $*" >&2; exit "$rc"; }
log() { echo "[$(basename "$0")] $(date -u +%FT%TZ) $*"; }
lockq() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$REPO_DIR/sources.lock.json" "$1"; }
mkdir -p "$LOG_DIR" "$RUN_DIR" "$RESULTS_DIR" 2>/dev/null || true
