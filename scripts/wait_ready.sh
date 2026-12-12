#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wait until the server started by scripts/serve.sh is ready: the log shows SGLang's
# "The server is fired up and ready to roll!" (printed after the built-in warm-up request) and /v1/models answers.
# Prints the last log line every 5 minutes.
# Usage: bash scripts/wait_ready.sh [--timeout 14400]
# Exit code: 0 ready; 1 timeout or the container exited; 2 bad argument.
set -uo pipefail
source "$(dirname "$0")/env.sh"
timeout=14400
while [ $# -gt 0 ]; do
  case $1 in
    --timeout) timeout=${2:-}; shift 2 ;;
    *) die 2 "usage: $0 [--timeout SECONDS]" ;;
  esac
done
READY='The server is fired up and ready to roll!'
t0=$(date +%s) last=0
while ! { docker logs "$CONTAINER" 2>&1 | grep -qF "$READY" && curl -sf -m 10 "$BASE_URL/v1/models" >/dev/null; }; do
  now=$(( $(date +%s) - t0 ))
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != true ]; then
    log "container $CONTAINER is not running (exit code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER" 2>/dev/null || echo none))"
    docker logs --tail 30 "$CONTAINER" 2>&1
    [ -s "$RUN_DIR/memwatch.json" ] && log "memwatch: $(cat "$RUN_DIR/memwatch.json")"
    exit 1
  fi
  [ "$now" -ge "$timeout" ] && { log "not ready after $timeout s"; exit 1; }
  if [ $((now - last)) -ge 300 ]; then
    last=$now
    log "waiting ($now s); last log line: $(docker logs --tail 1 "$CONTAINER" 2>&1 | cut -c1-160)"
  fi
  sleep 15
done
started=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["started_utc"])' "$RUN_DIR/serve.json" 2>/dev/null || echo "")
since=""
[ -n "$started" ] && since=" ($(( $(date +%s) - $(date -u -d "$started" +%s) )) s since serve.sh)"
log "ready$since: $(curl -s "$BASE_URL/v1/models" | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
