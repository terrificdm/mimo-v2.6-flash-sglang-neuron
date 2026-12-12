#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stop the server container started by scripts/serve.sh (docker stop -t 120, then docker rm), stop its log follower
# and memory watchdog, then check that the NeuronCores are free. Other containers and processes are never touched.
# Usage: bash scripts/stop.sh
# Exit code: 0 stopped and NeuronCores idle; 1 NeuronCores still in use; 2 no such container.
set -uo pipefail
source "$(dirname "$0")/env.sh"
docker inspect "$CONTAINER" >/dev/null 2>&1 || die 2 "no container $CONTAINER"
log "docker stop -t 120 $CONTAINER"
docker stop -t 120 "$CONTAINER" >/dev/null
docker rm "$CONTAINER" >/dev/null
for f in memwatch logs; do
  p=$RUN_DIR/$f.pid
  if [ -f "$p" ]; then
    for _ in $(seq 10); do kill -0 "$(cat "$p")" 2>/dev/null || break; sleep 1; done
    kill "$(cat "$p")" 2>/dev/null
    rm -f "$p"
  fi
done
[ -s "$RUN_DIR/memwatch.json" ] && log "memwatch: $(cat "$RUN_DIR/memwatch.json")"
for _ in $(seq 60); do
  busy=$(neuron-ls --json-output 2>/dev/null | python3 -c 'import json,sys; print(sum(len(x.get("neuron_processes") or []) for x in json.load(sys.stdin)))' 2>/dev/null || echo 0)
  [ "${busy:-0}" = 0 ] && { log "stopped; NeuronCores idle"; exit 0; }
  sleep 2
done
log "NeuronCores still in use; check neuron-ls (do not kill processes you did not start)"
exit 1
