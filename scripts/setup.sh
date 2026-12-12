#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Step 1 in one command: pull the base image (pull_image.sh), clone and patch sglang-neuron (setup_source.sh), build
# the serving image (build_image.sh). Each part can also be run on its own.
# Usage: bash scripts/setup.sh [--pull] [--no-cache]        (flags are passed to build_image.sh)
# Exit code: the first failing part's exit code; 0 when all parts succeed.
set -uo pipefail
here=$(dirname "$0")
bash "$here/pull_image.sh" || exit $?
bash "$here/setup_source.sh" || exit $?
bash "$here/build_image.sh" "$@" || exit $?
source "$here/env.sh"
log "setup done: image $IMAGE_TAG, sglang-neuron checkout $SGLANG_NEURON_DIR"
