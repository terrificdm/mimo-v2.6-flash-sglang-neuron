#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Read-only checks before the deployment: instance type, Neuron driver and tools, 16 idle Neuron devices, Docker,
# host memory, local (non-network) disk for MIMO_ROOT and enough free space for the weights, the compile cache and
# the image.
# Usage: bash scripts/check_host.sh
# Exit code: 0 all checks pass; 1 at least one check failed (each failure is printed).
set -uo pipefail
source "$(dirname "$0")/env.sh"

WEIGHTS_GB=178        # 177,765,031,044 bytes in weights.lock.json
CACHE_FLOOR_GB=60     # compile cache of a few (profile, speculative option) pairs, logs and results
DOCKER_FLOOR_GB=50    # the base image is about 41 GB; the derived image adds a few hundred MB
MEM_TOTAL_GIB=1900    # the first start traces, compiles and loads on 64 ranks at once
MEM_AVAIL_GB=1500     # free host memory needed before a start (decimal GB)
fail=0
bad() { log "FAIL: $*"; fail=1; }
ok() { log "ok: $*"; }
warn() { log "WARN: $*"; }

tok=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)
itype=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/instance-type || true)
[ "$itype" = trn2.48xlarge ] && ok "instance type $itype" || bad "instance type '${itype:-unknown}', expected trn2.48xlarge"

for c in git curl python3 docker neuron-ls; do command -v "$c" >/dev/null && ok "command $c" || bad "command $c not found"; done
if command -v docker >/dev/null; then
  docker info >/dev/null 2>&1 && ok "docker daemon reachable as $(id -un)" \
    || bad "cannot talk to the Docker daemon as $(id -un) (add the user to the docker group, then log in again)"
fi

# Driver and tools: the validated host versions (sources.lock.json "host"). Other versions are reported, not refused.
want_dkms=$(lockq 'd["host"]["neuron_driver"]' 2>/dev/null || echo "")
have_dkms=$(dpkg-query -W -f='${Version}' aws-neuronx-dkms 2>/dev/null || echo "")
if [ -z "$have_dkms" ]; then bad "aws-neuronx-dkms is not installed (use the Neuron DLAMI)"
elif [ "$have_dkms" = "$want_dkms" ]; then ok "aws-neuronx-dkms $have_dkms"
else warn "aws-neuronx-dkms $have_dkms, validated with $want_dkms"; fi
[ -e /dev/neuron0 ] && ok "/dev/neuron0 present" || bad "no /dev/neuron* devices"

if command -v neuron-ls >/dev/null; then
  js=$(neuron-ls --json-output 2>/dev/null || echo '[]')
  ndev=$(python3 -c 'import json,sys; print(len(json.load(sys.stdin)))' <<<"$js" 2>/dev/null || echo 0)
  [ "$ndev" = 16 ] && ok "$ndev Neuron devices" || bad "$ndev Neuron devices, expected 16"
  busy=$(python3 -c 'import json,sys; print(sum(len(x.get("neuron_processes") or []) for x in json.load(sys.stdin)))' <<<"$js" 2>/dev/null || echo 0)
  [ "${busy:-0}" = 0 ] && ok "NeuronCores idle" || bad "$busy process(es) hold NeuronCores (see neuron-ls); stop them first"
fi

mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
[ "$mem" -ge $MEM_TOTAL_GIB ] && ok "host memory ${mem} GiB" || bad "host memory ${mem} GiB < ${MEM_TOTAL_GIB} GiB"
avail=$(awk '/MemAvailable/{print int($2*1024/1e9)}' /proc/meminfo)
[ "$avail" -ge $MEM_AVAIL_GB ] && ok "MemAvailable ${avail} GB" \
  || bad "MemAvailable ${avail} GB < ${MEM_AVAIL_GB} GB: stop other large processes before starting the server"

fs_of() { local p=$1; while [ ! -e "$p" ]; do p=$(dirname "$p"); done; echo "$p"; }
avail_gb() { df -BG --output=avail "$(fs_of "$1")" | tail -1 | tr -dc 0-9; }
fstype() { df --output=fstype "$(fs_of "$1")" | tail -1 | tr -d ' '; }
for d in "$MIMO_ROOT" "$CACHE_BASE"; do
  case $(fstype "$d") in
    nfs*|cifs|smb*|fuse.*) bad "$d is on a network file system ($(fstype "$d")); the compile-cache locks are not reliable there";;
  esac
done
if [ -d "$HF_SNAPSHOT" ]; then ok "checkpoint already present at $HF_SNAPSHOT (download_weights.sh will verify it)"
else
  av=$(avail_gb "$HF_HOME")
  [ "${av:-0}" -ge $WEIGHTS_GB ] && ok "HF_HOME free ${av} GB >= ${WEIGHTS_GB} GB" || bad "HF_HOME ($(fs_of "$HF_HOME")) free ${av} GB < ${WEIGHTS_GB} GB"
fi
av=$(avail_gb "$CACHE_BASE")
[ "${av:-0}" -ge $CACHE_FLOOR_GB ] && ok "CACHE_BASE free ${av} GB" || bad "CACHE_BASE ($(fs_of "$CACHE_BASE")) free ${av} GB < ${CACHE_FLOOR_GB} GB"
droot=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
if docker image inspect "$(lockq 'd["base_image"]["repository"] + "@" + d["base_image"]["digest"]')" >/dev/null 2>&1; then
  ok "base image already pulled"
else
  av=$(avail_gb "$droot")
  [ "${av:-0}" -ge $DOCKER_FLOOR_GB ] && ok "Docker root $droot free ${av} GB" || bad "Docker root $droot free ${av} GB < ${DOCKER_FLOOR_GB} GB"
fi

[ $fail = 0 ] && log "all checks passed" || log "some checks failed (FAIL lines above)"
exit $fail
