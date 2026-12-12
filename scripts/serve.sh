#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start the server in a detached container (name $CONTAINER) with one profile and speculative option of
# config/serve_args.json, and return. Follow it with scripts/wait_ready.sh; stop it with scripts/stop.sh.
#   bash scripts/serve.sh                          # profile 1m, MTP k=3 (default)
#   bash scripts/serve.sh --profile 8k             # --spec mtp3 | mtp1 | mtp2 | dflash | off (docs/configuration.md)
#   bash scripts/serve.sh --dry-run                # print the environment and command, do not start
#   SERVE_ARGS=my_serve_args.json bash scripts/serve.sh   # use a modified copy of config/serve_args.json
# What it does:
#   - checks the image, the patched checkout (tree hash from sources.lock.json), the checkpoint, free NeuronCores and
#     free host memory;
#   - compile cache: $CACHE_BASE/<image tag>/<first 12 chars of the plugin tree>/<profile>-<spec>/{neff,hlo,nki};
#   - docker run --init --ipc=host --cap-add SYS_NICE --network host, every /dev/neuron* device, the checkout at
#     /opt/mimo/sglang-neuron (installed with pip install -e --no-deps when the container starts), the weights
#     read-only at /opt/mimo/hf, the cache at /opt/mimo/cache, this repository read-only at /opt/mimo/repo and
#     $RESULTS_DIR at /opt/mimo/results (scripts/run_bench.sh runs its clients in the container and writes there);
#   - the server listens on 127.0.0.1:30000 of the host only (no authentication; do not expose it);
#   - the container log goes to $LOG_DIR/serve-<profile>-<spec>-<time>.log (also $LOG_DIR/serve-latest.log);
#   - scripts/memwatch.sh runs beside it and kills the container before the host runs out of memory
#     (MEMWATCH=0 turns it off; not recommended).
# Exit code: 0 started; 2 bad argument or missing setup; 5 refused (server already running, NeuronCores busy or
#   not enough free memory); 10 docker run failed.
set -uo pipefail
source "$(dirname "$0")/env.sh"
profile="" spec="" dry=false
while [ $# -gt 0 ]; do
  case $1 in
    --profile) profile=${2:-}; shift 2 ;;
    --spec) spec=${2:-}; shift 2 ;;
    --dry-run) dry=true; shift ;;
    *) die 2 "unknown argument $1 (usage: $0 [--profile P] [--spec S] [--dry-run])" ;;
  esac
done
SERVE_ARGS=${SERVE_ARGS:-$REPO_DIR/config/serve_args.json}
[ -f "$SERVE_ARGS" ] || die 2 "no $SERVE_ARGS"
want_tree=$(lockq 'd["sglang_neuron"]["expected_tree"]')
tree=$(git -C "$SGLANG_NEURON_DIR" rev-parse 'HEAD^{tree}' 2>/dev/null || echo "")
if ! $dry; then
  [ "$tree" = "$want_tree" ] || die 2 "$SGLANG_NEURON_DIR has tree '${tree:-none}', expected $want_tree; run scripts/setup_source.sh"
  [ -z "$(git -C "$SGLANG_NEURON_DIR" status --porcelain --untracked-files=no)" ] || die 2 "$SGLANG_NEURON_DIR has modified files"
  docker image inspect "$IMAGE_TAG" >/dev/null 2>&1 || die 2 "no image $IMAGE_TAG; run scripts/setup.sh"
  [ -f "$HF_SNAPSHOT/config.json" ] || die 2 "no checkpoint at $HF_SNAPSHOT; run scripts/download_weights.sh"
fi
tree=${tree:-$want_tree}
render() {   # render <format>
  python3 "$REPO_DIR/scripts/render_serve_args.py" --file "$SERVE_ARGS" --model "$CTR_SNAPSHOT" \
    --cache-dir "$CTR_CACHE/$rel" ${profile:+--profile "$profile"} ${spec:+--spec "$spec"} --format "$1"
}
rel=PLACEHOLDER
js=$(render json) || exit 2
profile=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["profile"])' <<<"$js")
spec=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["spec"])' <<<"$js")
rel=${IMAGE_TAG##*:}/${tree:0:12}/$profile-$spec
cache=$CACHE_BASE/$rel
js=$(render json) || exit 2
log "profile=$profile spec=$spec image=$IMAGE_TAG plugin tree=$tree"
log "compile cache: $cache"
if $dry; then render shell; exit 0; fi

if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = true ]; then
  die 5 "container $CONTAINER is already running (scripts/stop.sh stops it)"
fi
curl -sf -m 3 "$BASE_URL/v1/models" >/dev/null 2>&1 && die 5 "a server already answers on $BASE_URL"
busy=$(neuron-ls --json-output 2>/dev/null | python3 -c 'import json,sys; print(sum(len(x.get("neuron_processes") or []) for x in json.load(sys.stdin)))' 2>/dev/null || echo 0)
[ "${busy:-0}" = 0 ] || die 5 "$busy process(es) hold NeuronCores (neuron-ls); one server per instance"
avail=$(awk '/MemAvailable/{print int($2*1024/1e9)}' /proc/meminfo)
[ "$avail" -ge "${MIN_START_AVAIL_GB:-1500}" ] || die 5 "MemAvailable $avail GB < ${MIN_START_AVAIL_GB:-1500} GB; stop other large processes first"
docker rm "$CONTAINER" >/dev/null 2>&1

mkdir -p "$cache/neff" "$cache/hlo" "$cache/nki" "$MIMO_ROOT/work"
ENVV=()
while IFS= read -r l; do ENVV+=(-e "$l"); done < <(python3 -c 'import json,sys; [print(f"{k}={v}") for k, v in json.load(sys.stdin)["env"].items()]' <<<"$js")
ARGV=()
while IFS= read -r l; do ARGV+=("$l"); done < <(python3 -c 'import json,sys; [print(a) for a in json.load(sys.stdin)["argv"]]' <<<"$js")
DEVS=()
for d in /dev/neuron*; do DEVS+=(--device "$d"); done
[ ${#DEVS[@]} -gt 0 ] || die 2 "no /dev/neuron* devices"
# In the container: install the patched checkout over the image's plugin (editable, no dependencies, no network),
# check that sglang_neuron is imported from it, give the egg-info back to the host user, then start the server.
BOOT="set -e; python3 -m pip install -q --root-user-action=ignore --disable-pip-version-check --no-deps \
--no-build-isolation -e $CTR_PLUGIN; \
python3 -c 'import sglang_neuron,sys; f=sglang_neuron.__file__; print(\"sglang_neuron from\", f); sys.exit(0 if f.startswith(\"$CTR_PLUGIN/\") else 1)' \
 || { echo 'serve.sh: sglang_neuron is not imported from $CTR_PLUGIN' >&2; exit 41; }; \
chown -R $(id -u):$(id -g) $CTR_PLUGIN/*.egg-info 2>/dev/null || true"
cmd=$(printf '%q ' "${ARGV[@]}")
ts=$(date -u +%Y%m%dT%H%M%SZ)
logf=$LOG_DIR/serve-$profile-$spec-$ts.log
docker run -d --name "$CONTAINER" --init --ipc=host --cap-add SYS_NICE --network host "${DEVS[@]}" \
  -v "$SGLANG_NEURON_DIR:$CTR_PLUGIN" -v "$HF_HOME:$CTR_HF:ro" -v "$CACHE_BASE:$CTR_CACHE" \
  -v "$REPO_DIR:$CTR_REPO:ro" -v "$RESULTS_DIR:$CTR_RESULTS" -v "$MIMO_ROOT/work:/opt/mimo/work" -w /opt/mimo/work \
  "${ENVV[@]}" -e "PLUGIN_TREE_HASH=$tree" \
  --label "mimo.profile=$profile" --label "mimo.spec=$spec" --label "mimo.plugin_tree=$tree" \
  --label "mimo.compile_cache=$cache" \
  --entrypoint bash "$IMAGE_TAG" -c "$BOOT; exec $cmd" >/dev/null || die 10 "docker run failed"
ln -sfn "$logf" "$LOG_DIR/serve-latest.log"
nohup docker logs -f "$CONTAINER" > "$logf" 2>&1 &
echo $! > "$RUN_DIR/logs.pid"
if [ "${MEMWATCH:-1}" = 1 ]; then
  nohup bash "$REPO_DIR/scripts/memwatch.sh" "$CONTAINER" "$RUN_DIR/memwatch.json" > "$LOG_DIR/memwatch-$ts.log" 2>&1 &
  echo $! > "$RUN_DIR/memwatch.pid"
fi
python3 - "$RUN_DIR/serve.json" "$CONTAINER" "$profile" "$spec" "$tree" "$cache" "$logf" "$IMAGE_TAG" <<'PY'
import datetime, json, subprocess, sys
out, ctr, profile, spec, tree, cache, logf, tag = sys.argv[1:]
iid = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", tag], capture_output=True, text=True).stdout.strip()
json.dump({"container": ctr, "profile": profile, "spec": spec, "plugin_tree": tree, "image": tag, "image_id": iid,
           "compile_cache": cache, "log": logf,
           "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
          open(out, "w"), indent=1)
PY
log "started container $CONTAINER; log $logf (also $LOG_DIR/serve-latest.log)"
log "next: bash scripts/wait_ready.sh (first start from an empty cache: about 1-1.5 hours, see README)"
