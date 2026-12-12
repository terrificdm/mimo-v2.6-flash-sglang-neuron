#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host-memory watchdog for the server container (started by scripts/serve.sh). Every second it reads /proc/meminfo;
# when MemAvailable drops below MEMWATCH_MIN_AVAIL_GIB (default 150 GiB) or the used memory (MemTotal - MemAvailable)
# reaches MEMWATCH_MAX_USED_BYTES (default 1.36e12 B), it runs `docker kill <container>` and records the top
# processes, so that a runaway start cannot take the whole instance down (a host out-of-memory can make SSH
# unreachable and force a reboot, and a reboot loses the instance-store data).
# It also records the peak used host memory of the run in <out.json>. It exits when the container stops.
# Usage: bash scripts/memwatch.sh <container> <out.json>
set -uo pipefail
ctr=${1:?container}; out=${2:?out.json}
min_kib=$(( ${MEMWATCH_MIN_AVAIL_GIB:-150} * 1048576 ))
max_used=${MEMWATCH_MAX_USED_BYTES:-1360000000000}
peak=0 peak_ts="" tripped="" last_write=0
write() {
  printf '{"container": "%s", "peak_used_bytes": %s, "peak_utc": "%s", "tripped": "%s", "updated_utc": "%s"}\n' \
    "$ctr" "$peak" "$peak_ts" "$tripped" "$(date -u +%FT%TZ)" > "$out.tmp" && mv "$out.tmp" "$out"
}
for _ in $(seq 60); do [ "$(docker inspect -f '{{.State.Running}}' "$ctr" 2>/dev/null)" = true ] && break; sleep 1; done
while [ "$(docker inspect -f '{{.State.Running}}' "$ctr" 2>/dev/null)" = true ]; do
  read -r total avail < <(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{print t, a}' /proc/meminfo)
  used=$(( (total - avail) * 1024 ))
  if [ "$used" -gt "$peak" ]; then peak=$used; peak_ts=$(date -u +%FT%TZ); fi
  if [ "$avail" -lt "$min_kib" ] || [ "$used" -ge "$max_used" ]; then
    tripped="MemAvailable $((avail / 1048576)) GiB, used $used B at $(date -u +%FT%TZ)"
    echo "memwatch: $tripped; docker kill $ctr"
    ps -eo pid,rss,comm --sort=-rss | head -20
    docker kill "$ctr" >/dev/null 2>&1
    write
    exit 1
  fi
  now=$(date +%s)
  if [ $((now - last_write)) -ge 30 ]; then write; last_write=$now; fi
  sleep 1
done
write
echo "memwatch: container $ctr stopped; peak used host memory $peak B at $peak_ts"
