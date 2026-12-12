#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Benchmark suite for the RUNNING server (started with scripts/serve.sh). The workloads, lengths, concurrencies,
# prompt counts and seeds are those of the vLLM Neuron deployment of the same model
# (terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native, scripts/run_bench.sh), so the numbers can be compared.
# The clients run inside the server container (docker exec; SGLang's bench_serving and the tokenizer are there) and
# talk to the server over HTTP only.
#
# Items (ITEMS selects a subset; items that do not fit the running profile are skipped and recorded):
#   1 short     W1 random 512 in / 128 out, concurrency 1 (8 prompts, seed 0); W2 concurrency 4 (16 prompts, seed 1)
#   2 medium    W3 random 8192 / 512, c1 (4 prompts, seed 2); W4 c4 (8 prompts, seed 3)           [1m only]
#   3 long      W5 random 32768 / 256, c1 (4 prompts, seed 4); W6 131072 / 128, c1 (3 prompts, seed 5) [1m only]
#   4 ultra     W7 / W8: needle.py prompt (seed 0) of 30K / about 940K tokens, sent cold, then identical (prefix-cache
#               hit), then one follow-up turn; the prefix cache is flushed before each prompt            [1m only]
#   5 mm        ask.py (streamed, thinking off, greedy): number_739.png, digits_1234.mp4, audio/jfk.wav, 3 runs each
#   6 natural   bench_natural.py: 32 natural-text prompts, concurrency 1, 256 output tokens (speculative decoding
#               accepts drafts on natural text; random tokens are its worst case)
#   7 accuracy  task_eval.py GSM8K + MMLU, 200 questions each, 0-shot, greedy, 4 workers
# Random workloads: python3 -m sglang.bench_serving --backend sglang (SGLang's native /generate) --dataset-name random-ids
#   --tokenize-prompt (the random token ids are sent as input_ids, so the prefill length is exactly the input length; no
#   dataset download) --random-range-ratio 1.0 (fixed lengths) --warmup-requests 0 --flush-cache (the prefix cache is
#   flushed before every run, so every repeat starts from the same empty cache), EOS ignored (bench_serving's default);
#   a warm-up of 2 requests (256 / 16, seed 100) runs first and is not counted. Distinct seeds keep the prompts of
#   different workloads from sharing a prefix.
#
# Usage (on the instance, server ready):
#   bash scripts/run_bench.sh                         # all items that fit the profile
#   ITEMS="1 6" bash scripts/run_bench.sh             # subset
#   REPEATS=3 bash scripts/run_bench.sh               # repeat every random workload 3 times (W1..W6 _r1.._r3)
# Output: OUT (default $RESULTS_DIR/bench/<profile>-<spec>-<time>; must be under $RESULTS_DIR):
#   master.log, status.tsv, item<N>/..., snapshots/ (per-core HBM from neuron-monitor, free -g),
#   summary.json and summary.md.
# Exit code: 0 the suite ran (failed steps are listed in status.tsv and at the end); 2 no server or bad OUT.
set -u
set -o pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/env.sh"

ITEMS=${ITEMS:-1 2 3 4 5 6 7}
REPEATS=${REPEATS:-1}
[ -f "$RUN_DIR/serve.json" ] || die 2 "no $RUN_DIR/serve.json (start the server with scripts/serve.sh)"
profile=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["profile"])' "$RUN_DIR/serve.json")
spec=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["spec"])' "$RUN_DIR/serve.json")
OUT=${OUT:-$RESULTS_DIR/bench/$profile-$spec-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"/snapshots || exit 2
OUT=$(cd "$OUT" && pwd)
RES=$(cd "$RESULTS_DIR" && pwd)
case $OUT/ in "$RES"/*) ;; *) die 2 "OUT ($OUT) must be under RESULTS_DIR ($RES): the container writes there" ;; esac
COUT=$CTR_RESULTS/${OUT#"$RES"/}
LOG=$OUT/master.log
STATUS=$OUT/status.tsv
[ -f "$STATUS" ] || printf 'item\tstep\trc\tstart_utc\tend_utc\tseconds\n' > "$STATUS"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
X=(docker exec --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HF_HUB_OFFLINE=1
   -e "MIMO_API_BASE=$BASE_URL" "$CONTAINER")
API=$CTR_REPO/scripts/api_tests

# run_step <item> <step> <logfile> <cmd...>: run, log rc and duration to status.tsv; never aborts the suite.
run_step() {
  local item=$1 step=$2 lf=$3; shift 3
  local t0 s0 rc
  t0=$(date -u +%FT%TZ); s0=$(date +%s)
  log "item $item: $step start"
  "$@" > "$lf" 2>&1; rc=$?
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$item" "$step" "$rc" "$t0" "$(date -u +%FT%TZ)" "$(( $(date +%s) - s0 ))" >> "$STATUS"
  log "item $item: $step rc=$rc ($(( $(date +%s) - s0 )) s)"
  return $rc
}
skip() { printf '%s\t%s\tskipped\t\t\t\n' "$1" "$2" >> "$STATUS"; log "item $1: skipped ($2)"; }

snapshot() {  # snapshot <tag>: per-core HBM in use (one neuron-monitor sample) and free -g
  local d=$OUT/snapshots
  date -u +%FT%TZ > "$d/$1_time.txt"
  free -g > "$d/$1_free.txt" 2>&1
  if command -v neuron-monitor >/dev/null; then
    timeout 60 neuron-monitor 2>/dev/null | head -1 | python3 -c '
import json, sys
line = sys.stdin.readline()
if not line.strip():
    print("neuron-monitor: no sample"); sys.exit(0)
d, G = json.loads(line), 2 ** 30
rows = []
for r in d.get("neuron_runtime_data") or []:
    mu = ((r.get("report") or {}).get("memory_used") or {}).get("neuron_runtime_used_bytes") or {}
    rows.append((r.get("pid"), mu.get("neuron_device", 0) / G, mu.get("host", 0) / G))
print("per neuron runtime (one per server rank / logical NeuronCore): device HBM in use GiB, host GiB")
for pid, dev, host in rows:
    print(f"  pid={pid} device={dev:.2f} host={host:.2f}")
if rows:
    dv = [x[1] for x in rows]
    print(f"runtimes={len(rows)} device_GiB min={min(dv):.2f} max={max(dv):.2f} mean={sum(dv)/len(dv):.2f}")
' > "$d/$1_hbm.txt" 2>&1
  else
    echo "neuron-monitor not found" > "$d/$1_hbm.txt"
  fi
  log "snapshot $1: $(tail -1 "$d/$1_hbm.txt")"
}

# bench <item> <name> <input_len> <output_len> <concurrency> <num_prompts> <seed> [--flush-cache]
bench() {
  local item=$1 name=$2 d=item$1
  mkdir -p "$OUT/$d"
  run_step "$item" "$name" "$OUT/$d/$name.log" \
    "${X[@]}" python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port "$PORT" \
      --model "$CTR_SNAPSHOT" --tokenizer "$CTR_SNAPSHOT" --dataset-name random-ids --tokenize-prompt \
      --random-input-len "$3" --random-output-len "$4" --random-range-ratio 1.0 --max-concurrency "$5" \
      --num-prompts "$6" --seed "$7" --warmup-requests 0 ${8:+"$8"} --output-file "$COUT/$d/$name.jsonl" --output-details
}
workloads() {  # workloads <item> "<W> <in> <out> <conc> <n> <seed>"...
  local item=$1 r w wn wi wo wc wp wsd; shift
  local ws=("$@")
  for r in $(seq 1 "$REPEATS"); do
    for w in "${ws[@]}"; do
      read -r wn wi wo wc wp wsd <<<"$w"
      bench "$item" "$( [ "$REPEATS" = 1 ] && echo "$wn" || echo "${wn}_r$r")" "$wi" "$wo" "$wc" "$wp" "$wsd" --flush-cache
    done
  done
}
item1() { workloads 1 "W1 512 128 1 8 0" "W2 512 128 4 16 1"; }
item2() { [ "$profile" = 1m ] || { skip 2 "context of $profile"; return; }; workloads 2 "W3 8192 512 1 4 2" "W4 8192 512 4 8 3"; }
item3() { [ "$profile" = 1m ] || { skip 3 "context of $profile"; return; }; workloads 3 "W5 32768 256 1 4 4" "W6 131072 128 1 3 5"; }

flush() { curl -s -m 120 -X POST "$BASE_URL/flush_cache" > "$OUT/item4/flush_$1.txt" 2>&1; }
pc_case() {  # pc_case <W> <name> <length> <depths> <id>
  local w=$1 name=$2 d=$OUT/item4
  mkdir -p "$d/prompts"
  run_step 4 "${w}_${name}_build" "$d/${name}_build.log" \
    "${X[@]}" python3 "$API/needle.py" --dry-run --ctx 1048576 --lengths "$3" --depths "$4" --seed 0 \
      --tokenizer "$CTR_SNAPSHOT" --out "$COUT/item4/prompts/$name" || return 1
  flush "$name"
  run_step 4 "${w}_${name}" "$d/$name.log" \
    "${X[@]}" python3 "$API/prefix_cache_test.py" --prompts "$COUT/item4/prompts/${name}_prompts.json" --ids "$5" \
      --max-tokens 64 --timeout 3600 --out "$COUT/item4/$name.json"
}
item4() {
  [ "$profile" = 1m ] || { skip 4 "context of $profile"; return; }
  pc_case W7 pc_30k 30000 0.1,0.5 N2@30000@50
  pc_case W8 pc_940k 940000 0.1 N1@940000@10
  snapshot item4_after
}

item5() {
  [ "$profile" = 8k-host ] && { skip 5 "text-only profile"; return; }
  local i m kind rest f q name
  mkdir -p "$OUT/item5"
  for i in 1 2 3; do
    for m in "image number_739.png What number is written in the image? Answer with the number only." \
             "video digits_1234.mp4 Which digits appear in the video, in order? Answer with the digits separated by commas." \
             "audio audio/jfk.wav Transcribe this audio exactly."; do
      kind=${m%% *}; rest=${m#* }; f=${rest%% *}; q=${rest#* }
      name=${kind}_$(basename "${f%.*}")_run$i
      run_step 5 "$name" "$OUT/item5/$name.txt" \
        python3 "$REPO_DIR/scripts/api_tests/ask.py" --no-think --temperature 0 --max-tokens 64 --"$kind" \
          "$REPO_DIR/assets/$f" --url "$BASE_URL/v1/chat/completions" "$q"
    done
  done
}

item6() {
  mkdir -p "$OUT/item6"
  run_step 6 natural_c1 "$OUT/item6/natural_c1.log" \
    "${X[@]}" python3 "$API/bench_natural.py" --tokenizer "$CTR_SNAPSHOT" --out "$COUT/item6/natural_c1.json"
}

item7() {
  local t
  mkdir -p "$OUT/item7"
  for t in gsm8k mmlu; do
    run_step 7 "$t" "$OUT/item7/$t.log" \
      env MIMO_API_BASE="$BASE_URL" python3 "$REPO_DIR/scripts/api_tests/task_eval.py" --task "$t" --n 200 --workers 4 \
        --out "$OUT/item7/$t"
  done
}

summarize() {
  python3 - "$OUT" <<'EOF' > "$OUT/summary.md"
import glob, json, os, re, statistics, sys
out = sys.argv[1]
S = {"bench": {}, "prefix_cache": {}, "mm": {}, "natural": None, "accuracy": {}}
KEYS = ["completed", "duration", "request_throughput", "output_throughput", "mean_ttft_ms", "median_ttft_ms",
        "p90_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "median_itl_ms",
        "p99_itl_ms", "mean_e2e_latency_ms", "median_e2e_latency_ms", "total_input_tokens", "total_output_tokens"]
for f in sorted(glob.glob(os.path.join(out, "item[1-3]", "*.jsonl"))):
    lines = [ln for ln in open(f) if ln.strip()]
    if lines:
        d = json.loads(lines[-1])
        S["bench"][os.path.basename(f)[:-6]] = {k: d.get(k) for k in KEYS}
for f in sorted(glob.glob(os.path.join(out, "item4", "*.json"))):
    for c in json.load(open(f)).get("cases", []):
        S["prefix_cache"][os.path.basename(f)[:-5]] = {
            "id": c["id"], "prompt_tokens": c["prompt_tokens"], "ttft_s": c["ttft_s"],
            "cached_tokens": c["cached_tokens"], "repeat_identical": c["repeat_identical"],
            "answer_cold": c["records"]["cold"]["text"][:80]}
pat = re.compile(r"\[首字时间\]\s*([0-9.]+).*\[总耗时\]\s*([0-9.]+)")
groups = {}
for f in sorted(glob.glob(os.path.join(out, "item5", "*_run*.txt"))):
    txt = open(f, errors="replace").read()
    m = pat.search(txt)
    ans = txt.split("========== 回答 ==========")[-1].split("[结束原因]")[0].split("[用量]")[0].strip()[:120] if "回答" in txt else None
    groups.setdefault(re.sub(r"_run\d+$", "", os.path.basename(f)[:-4]), []).append(
        {"ttft_s": float(m.group(1)) if m else None, "total_s": float(m.group(2)) if m else None, "answer": ans})
for k, runs in groups.items():
    tt = [r["ttft_s"] for r in runs if r["ttft_s"] is not None]
    S["mm"][k] = {"runs": runs, "median_ttft_s": statistics.median(tt) if tt else None}
f = os.path.join(out, "item6", "natural_c1.json")
if os.path.exists(f):
    d = json.load(open(f))
    S["natural"] = {k: d.get(k) for k in ("failed", "completion_tokens", "measured_wall_s", "output_throughput_tok_s",
                                          "ttft_s", "tpot_s")}
for t in ("gsm8k", "mmlu"):
    f = os.path.join(out, "item7", t + ".json")
    if os.path.exists(f):
        S["accuracy"][t] = json.load(open(f))["summary"]
json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
f2 = lambda v: "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
print("# benchmark summary\n")
print("| run | completed | mean TTFT ms | p50 | p99 | mean TPOT ms | p50 | p99 | mean ITL ms | mean E2E ms | out tok/s |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in S["bench"].items():
    print(f"| {k} | {f2(v['completed'])} | {f2(v['mean_ttft_ms'])} | {f2(v['median_ttft_ms'])} | {f2(v['p99_ttft_ms'])} | "
          f"{f2(v['mean_tpot_ms'])} | {f2(v['median_tpot_ms'])} | {f2(v['p99_tpot_ms'])} | {f2(v['mean_itl_ms'])} | "
          f"{f2(v['mean_e2e_latency_ms'])} | {f2(v['output_throughput'])} |")
print("\n| prefix-cache case | prompt tokens | TTFT cold s | TTFT repeat s | TTFT follow-up s | cached tokens (cold/repeat/follow-up) |")
print("|---|---|---|---|---|---|")
for k, v in S["prefix_cache"].items():
    t, c = v["ttft_s"], v["cached_tokens"]
    print(f"| {k} {v['id']} | {v['prompt_tokens']} | {t['cold']} | {t['repeat']} | {t['follow_up']} | "
          f"{c['cold']}/{c['repeat']}/{c['follow_up']} |")
print("\n| media | TTFT s per run | median TTFT s | answer (run 1) |")
print("|---|---|---|---|")
for k, v in S["mm"].items():
    print(f"| {k} | {[r['ttft_s'] for r in v['runs']]} | {f2(v['median_ttft_s'])} | "
          f"{(v['runs'][0]['answer'] or '').replace('|', '/')[:60]} |")
if S["natural"]:
    n = S["natural"]
    print(f"\nnatural text, concurrency 1: {f2(n['output_throughput_tok_s'])} output tok/s, "
          f"{n['completion_tokens']} tokens, failed {n['failed']}")
print("\n| task | n | correct | accuracy | unparsed | wall s |")
print("|---|---|---|---|---|---|")
for k, v in S["accuracy"].items():
    print(f"| {k} | {v['n']} | {v['correct']} | {v['accuracy']} | {v['unparsed']} | {v['wall_s']} |")
EOF
}

log "run_bench.sh start: profile=$profile spec=$spec ITEMS='$ITEMS' REPEATS=$REPEATS OUT=$OUT"
curl -sf -m 20 "$BASE_URL/v1/models" > "$OUT/models.json" || { log "server not reachable at $BASE_URL/v1/models"; exit 2; }
cp "$RUN_DIR/serve.json" "$OUT/serve.json"
snapshot start
mkdir -p "$OUT/item0"
log "warm-up: 2 x 256 / 16, seed 100 (not counted)"
bench 0 warmup 256 16 1 2 100
for it in $ITEMS; do
  case $it in
    1) item1 ;; 2) item2 ;; 3) item3 ;; 4) item4 ;; 5) item5 ;; 6) item6 ;; 7) item7 ;;
    *) log "unknown item '$it' (valid: 1-7)" ;;
  esac
done
snapshot end
summarize || log "summarize failed"
curl -sf -m 20 "$BASE_URL/v1/models" > /dev/null && log "server still answering /v1/models" || log "server NOT answering /v1/models"
log "run_bench.sh done; failed steps: $(awk -F'\t' 'NR>1 && $3!=0 && $3!="skipped" {printf "%s/%s(rc=%s) ", $1, $2, $3}' "$STATUS")"
