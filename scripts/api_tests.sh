#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# API functional tests of the running server (scripts/api_tests/api_tests.py, host python3, standard library only):
# SGLang's /generate, reasoning on / off with and without streaming, tool calling (auto, several tools, streamed,
# required, named), regex / EBNF / JSON-schema output, sampling parameters, seeds, n=2, penalties, logprobs, prompt
# logprobs, /v1/responses, the request options the device sampler refuses (HTTP 400), every test media file, and a
# final request showing the server still serves. The expectations follow the running profile (from $RUN_DIR/serve.json).
# Usage: bash scripts/api_tests.sh [--cases a,b]
# Results: $RESULTS_DIR/api_tests-<profile>-<spec>.{json,md}. Exit code: 0 no case failed; 1 a case failed; 2 server
#   unreachable or no serve.json.
set -uo pipefail
source "$(dirname "$0")/env.sh"
[ -f "$RUN_DIR/serve.json" ] || die 2 "no $RUN_DIR/serve.json (start the server with scripts/serve.sh)"
profile=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["profile"])' "$RUN_DIR/serve.json")
spec=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spec"])' "$RUN_DIR/serve.json")
export MIMO_API_BASE=$BASE_URL
exec python3 "$REPO_DIR/scripts/api_tests/api_tests.py" --profile "$profile" --out "$RESULTS_DIR/api_tests-$profile-$spec" "$@"
