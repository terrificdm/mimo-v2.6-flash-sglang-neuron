#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Functional smoke test of the running server: model list, chat (English / Chinese / arithmetic), completions,
# streaming, thinking, tool calling, JSON schema output, 4 concurrent requests, and image / video / audio input.
# Runs scripts/api_tests/smoke.py with the host's python3 (standard library only).
# Usage: bash scripts/smoke_test.sh [--no-mm]     (--no-mm is chosen automatically for the text-only 8k-host profile)
# Results: $RESULTS_DIR/smoke-<profile>-<spec>.{json,md}. Exit code: 0 all pass; 1 a case failed; 2 server unreachable.
set -uo pipefail
source "$(dirname "$0")/env.sh"
tag=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["profile"] + "-" + d["spec"])' "$RUN_DIR/serve.json" 2>/dev/null || echo unknown)
extra=()
[ "${tag%-*}" = 8k-host ] && extra=(--no-mm)
export MIMO_API_BASE=$BASE_URL
exec python3 "$REPO_DIR/scripts/api_tests/smoke.py" --out "$RESULTS_DIR/smoke-$tag" ${extra[@]+"${extra[@]}"} "$@"
