# Tutorial: Deploy MiMo-V2.6-Flash-MOPD with SGLang on AWS Trainium (sglang-neuron)

[中文版](README.zh-CN.md)

This tutorial deploys [XiaomiMiMo/MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) on one
AWS **trn2.48xlarge** with [SGLang](https://github.com/sgl-project/sglang) and the
[sglang-neuron](https://github.com/sgl-project/sglang-neuron) plugin, serving a 1M-token context together with image,
video and audio input, prefix caching and MTP speculative decoding from one server.
The model support is a set of patches on sglang-neuron in [patches/](patches/); the server runs in the official SGLang
Neuron container image (pinned by digest) plus three PyPI packages; the original checkpoint is used as is.

Flow: launch the instance → pull the image, patch sglang-neuron, build the serving image → download the weights →
start the server → send requests → test → benchmark.

This release adds a first round of performance work ([Performance](#performance)); further directions are in the
[last section](#performance-roadmap-stay-tuned).

## Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Step 1. Set up the software](#step-1-set-up-the-software)
- [Step 2. Download the weights](#step-2-download-the-weights)
- [Step 3. Start the server](#step-3-start-the-server)
- [Step 4. Send requests](#step-4-send-requests)
- [Step 5. Smoke test and API tests](#step-5-smoke-test-and-api-tests)
- [Step 6. Benchmark](#step-6-benchmark)
- [Restarting and recovery](#restarting-and-recovery)
- [Other configurations](#other-configurations)
- [Accuracy](#accuracy)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Related resources](#related-resources)
- [License](#license)
- [Performance roadmap (stay tuned)](#performance-roadmap-stay-tuned)

## Overview

What the default configuration (`1m` profile, MTP k=3) provides:

- **1M context** (1,048,576 tokens) with FP8 weights (block-scaled FP8 linear layers; experts FP8-encoded from the
  checkpoint's MXFP4, exactly), FP8 dynamic activation quantization and a BF16 KV cache: the precision scheme of the
  official H100 deployment.
- **Image, video and audio** in the same server; the vision encoder and both audio towers run on Trainium.
- **Prefix caching** (SGLang radix cache, including the sliding-window layers).
- **MTP speculative decoding** with the checkpoint's 3 MTP layers (EAGLE, k=3); DFlash (on `8k`) and no speculation
  are options.
- Up to **8 running requests**; reasoning and tool calling with SGLang's `mimo` parsers; structured outputs (JSON
  schema, regex, EBNF); OpenAI chat / completions / responses APIs and SGLang's native `/generate`; logprobs (up to
  20 alternatives) and prompt logprobs.
- An `8k` profile (8K context, 32 running requests, same features, DFlash as an option) and a text-only `8k-host`
  profile.

Measured results of this release (benchmark, start times, HBM, host memory): [results/](results/).

### Performance

`1m` profile, MTP k=3, one trn2.48xlarge; random token ids (the worst case for speculative decoding), median of 3.
The last two columns divide this deployment's number by the vLLM Neuron deployment's on the same workload (below 1 is
faster here). Full table and method: [results/bench_summary.md](results/bench_summary.md).

| Input / output, concurrency | TTFT | TPOT | Output tok/s | TTFT vs vLLM | TPOT vs vLLM |
|---|--:|--:|--:|--:|--:|
| 512 / 128, c1 | 280 ms | 13.1 ms | 65.5 | 1.34 | 0.88 |
| 512 / 128, c4 | 478 ms | 33.5 ms | 102.5 | 1.34 | 1.22 |
| 8,192 / 512, c1 | 1,407 ms | 10.7 ms | 74.4 | 1.61 | 0.93 |
| 8,192 / 512, c4 | 3,443 ms | 23.8 ms | 130.1 | 2.15 | 0.97 |
| 32,768 / 256, c1 | 5,435 ms | 14.6 ms | 27.9 | 1.48 | 0.86 |
| 131,072 / 128, c1 | 22,780 ms | 23.4 ms | 5.0 | 1.45 | 1.42 |
| 30K needle prompt, first request | 5.26 s | — | — | 1.63 | — |
| 940K needle prompt, first request | 205.7 s | — | — | 1.38 | — |

### Optimizations in this release

Each one is kept only after passing the same accuracy checks as the rest of the model. Numbers compare with the
previous release of this repository.

- **Long-prompt prefill**: sequence parallelism over the attention TP, and the KV pages of the 4096 / 8192-token chunks
  written with `index_put`. TTFT of 8K–131K prompts is 2.4–2.9 times lower (32K: 15.7 → 5.4 s); the 940K needle's first
  request went from 505 to 206 s.
- **Short prompts**: the prefill writes whole KV pages, which removes the slow path of padded chunks. Natural-text TTFT
  1.42 → 0.25 s, image / video / audio TTFT about 1.25 → 0.3 s.
- **Decode**: a step of at most 4 rows runs only the local experts its rows selected (TPOT at concurrency 1: 17.6 →
  13.1 ms).
- **Startup**: the warm-up queues the graph compiles first; first start `1m` 5,560 → 3,170 s, `8k` 4,475 → 3,050 s
  (empty compile cache; previous release from the server container start to ready,
  [results/validation.md](results/validation.md) section 1; this release from `scripts/serve.sh` to ready,
  [results/bench_summary.md](results/bench_summary.md) section 3).

## Prerequisites

**Instance**

- One **trn2.48xlarge** (16 Trainium2 devices, 64 logical NeuronCores at LNC=2, 24 GiB HBM per logical core, 2 TB
  host memory), from an EC2 Capacity Block for ML or on-demand capacity.
- Inbound **SSH only** in the security group. The server listens on `127.0.0.1:30000` of the instance; reach it with
  `ssh -L 30000:127.0.0.1:30000 ...`.
- A root volume of at least 512 GB: Docker keeps its images there (the base image is about 41 GB). The weights,
  sources and compile cache go on the local NVMe drives (below).

**AMI**: the Neuron multi-framework DLAMI for **Neuron SDK 2.33.1** on Ubuntu 24.04 (validated:
`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1`, Neuron driver 2.31.8). Find its ID in your Region with:

```bash
aws ec2 describe-images --region <region> --owners amazon \
  --filters "Name=name,Values=Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1*" \
  --query 'sort_by(Images, &CreationDate)[-1].[ImageId, Name]' --output text
```

The DLAMI provides the Neuron driver, `neuron-ls` / `neuron-monitor` and Docker. Your user must be able to run
`docker` (`sudo usermod -aG docker $USER`, then log in again).

> [!IMPORTANT]
> Validated only on these versions:
>
> | Component | Version |
> |---|---|
> | Base container image | `public.ecr.aws/neuron/pytorch-inference-sglang-neuron` at the digest in [sources.lock.json](sources.lock.json) (tag `v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04`) |
> | SGLang | 43881a7 (in the image, unmodified) |
> | sglang-neuron | `4e24326` + the 4 patches in this repository (tree `283aae02`) |
> | Neuron SDK in the container | 2.33.0 |
> | Host | DLAMI Neuron SDK 2.33.1, Ubuntu 24.04, Neuron driver 2.31.8 |
>
> Do not add or upgrade packages in the serving image.

**Disk**: weights 178 GB + compile cache for each configuration you start + logs. Use the four instance-store NVMe
drives in RAID 0 (about 6.9 TiB; check the device names with `lsblk`):

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=4 /dev/nvme1n1 /dev/nvme2n1 /dev/nvme3n1 /dev/nvme4n1
sudo mkfs.xfs /dev/md0
sudo mkdir -p /mnt/nvme && sudo mount -o noatime /dev/md0 /mnt/nvme && sudo chown "$USER:$USER" /mnt/nvme
mkdir -p /mnt/nvme/mimo-sglang
```

> [!WARNING]
> Instance-store data is lost when the instance stops. After a reboot:
> `sudo mdadm --assemble --scan && sudo mount -o noatime /dev/md0 /mnt/nvme`.

All scripts put their files under `MIMO_ROOT` (default `/mnt/nvme/mimo-sglang`); export it to use another directory
on a local disk. Paths and defaults: [scripts/env.sh](scripts/env.sh).

## Step 1. Set up the software

```bash
cd /mnt/nvme/mimo-sglang
git clone https://github.com/terrificdm/mimo-v2.6-flash-sglang-neuron.git
cd mimo-v2.6-flash-sglang-neuron
bash scripts/check_host.sh      # read-only: instance type, driver, 16 idle devices, Docker, memory, disk
bash scripts/setup.sh           # pull the base image, clone + patch sglang-neuron, build the serving image
```

- `check_host.sh` ends with `all checks passed`.
- `setup.sh` runs three scripts that can also be run one by one:
  - `pull_image.sh` pulls the base image by its digest (about 41 GB) and checks the digest;
  - `setup_source.sh` clones sgl-project/sglang-neuron, checks out `4e24326`, checks every patch against its sha256
    in [sources.lock.json](sources.lock.json), applies the 4 patches with `git am` and requires the resulting tree
    to be `283aae025ef454b72d21c523eddb34e415715dc1`;
  - `build_image.sh` builds `mimo-sglang-neuron:openai-2.8.0-mm` from [docker/Dockerfile](docker/Dockerfile): the base
    image plus `openai==2.8.0` (needed for `/v1/responses`), `torchaudio==2.11.1` (audio) and `decord==0.6.0` (video),
    each installed with `--no-deps --require-hashes`; it then checks the versions inside the image and records the
    image Id in `$MIMO_ROOT/run/image.json`.
- It ends with `setup done`. Nothing is installed on the host; the patched sglang-neuron is installed into the
  container (editable) each time the server starts.

## Step 2. Download the weights

```bash
tmux new -d -s download "bash scripts/download_weights.sh > /mnt/nvme/mimo-sglang/download.log 2>&1"
tail -f /mnt/nvme/mimo-sglang/download.log      # ends with "weights ready: ..."; exit code 3 on failure
```

178 GB, 154 files, revision `b12f5573350bb1704513fcf119fca48e498b0423`, into `$MIMO_ROOT/hf`. The weights are public;
no token is needed. The download runs `huggingface_hub` inside the serving image as your user; then every file's size
and sha256 is checked against [weights.lock.json](weights.lock.json). Re-run the same command after an interruption:
the download resumes. The checkpoint must include `audio_tokenizer/` (audio towers) and `dflash/` (DFlash draft); the
script checks both.

## Step 3. Start the server

```bash
bash scripts/serve.sh            # profile 1m, MTP k=3; starts container "mimo-sglang" and returns
bash scripts/wait_ready.sh       # prints the last log line every 5 minutes; ends with "ready ..."
```

**Time**: the first start of a configuration compiles every graph (one per prefill chunk size and decode batch size,
plus the encoders and the speculative graphs, on 64 ranks in parallel): about **53 minutes** for `1m` and about 51 minutes
for `8k`. Later starts of the same configuration load the graphs from the compile cache and take about 50 minutes:
loading the weights onto 64 cores and SGLang's warm-up take most of it (measured: section 3 of
[results/bench_summary.md](results/bench_summary.md)). The log is
`$MIMO_ROOT/logs/serve-latest.log`; ready means SGLang printed "The server is fired up and ready to roll!" and
`/v1/models` answers.

`scripts/serve.sh` renders the command from [config/serve_args.json](config/serve_args.json) (`--dry-run` prints
it). For the `1m` profile with MTP k=3 the server environment and command are:

```bash
env TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400 SGLANG_NEURON_SAMPLER=topk_topp SGLANG_NEURON_MAX_TOP_LOGPROBS=20 \
  SGLANG_NEURON_HYBRID_SWA_RADIX=1 SGLANG_NEURON_MIMO_PROMPT_LP=20 \
  CACHE_DIR=<cache dir> TORCH_NEURONX_NEFF_CACHE_DIR=<cache dir>/neff TORCH_NEURONX_HLO_CACHE_DIR=<cache dir>/hlo \
  NKI_COMPILE_CACHE_URL=<cache dir>/nki HF_HUB_OFFLINE=1 \
  python3 -m sglang.launch_server --model-path <checkpoint> --trust-remote-code --tp-size 64 --ep-size 64 \
  --context-length 1048576 --chunked-prefill-size 8192 --max-running-requests 8 --max-total-tokens 1114112 \
  --mem-fraction-static 0.65 --swa-full-tokens-ratio 0.035 --page-size 128 \
  --reasoning-parser mimo --tool-call-parser mimo --enable-multimodal \
  --speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --host 127.0.0.1 --port 30000
```

Use `scripts/serve.sh` rather than typing this: it also runs the container with the devices and mounts the plugin
needs, installs the patched plugin in it, uses a separate compile-cache directory per configuration, checks free
NeuronCores and host memory, and starts a host-memory watchdog ([details](docs/configuration.md#3-容器与路径)).

| Parameter | Why |
|---|---|
| `--tp-size 64 --ep-size 64` | all 64 logical cores; the 256 experts split 64 ways |
| `--context-length 1048576`, `--chunked-prefill-size 8192` | 1M context; longer prompts are prefilled in 8192-token chunks |
| `--max-running-requests 8`, `--max-total-tokens 1114112` | up to 8 running requests sharing a KV pool of 1,114,112 tokens |
| `--swa-full-tokens-ratio 0.035` | the KV pool of the 39 sliding-window layers: 38,912 tokens, 1.57 times what 8 requests with MTP need |
| `--mem-fraction-static 0.65`, `--page-size 128` | memory split and KV page size the graphs are compiled for |
| `--enable-multimodal` | image, video and audio input (without `--skip-server-warmup`: SGLang's warm-up runs) |
| `--speculative-algorithm EAGLE ...` | MTP speculative decoding with the 3 MTP layers, k=3 ([options](docs/speculative-decoding.md)) |
| `--reasoning-parser mimo --tool-call-parser mimo` | thinking and tool calls in the OpenAI response fields |
| `SGLANG_NEURON_SAMPLER=topk_topp` | sampling on the device (temperature, top-k, top-p, min-p, seeds) |
| `SGLANG_NEURON_MAX_TOP_LOGPROBS=20`, `SGLANG_NEURON_MIMO_PROMPT_LP=20` | up to 20 top logprobs; prompt logprobs |
| `SGLANG_NEURON_HYBRID_SWA_RADIX=1` | prefix caching that also covers the sliding-window layers |
| `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400` | required: without it the first start can run the host out of memory ([why](#troubleshooting)) |

Stop the server with `bash scripts/stop.sh`.

> [!CAUTION]
> The server has **no authentication**. Keep `--host 127.0.0.1`; put an authenticating proxy in front of it if other
> machines must reach it.

## Step 4. Send requests

SGLang serves the model under its checkpoint path; read the name from `/v1/models`. Thinking is on by default (the
reply first fills `reasoning_content`, then `content`).

```bash
MODEL=$(curl -s http://127.0.0.1:30000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "'"$MODEL"'", "max_tokens": 2048, "temperature": 1.0, "top_p": 0.95,
  "messages": [{"role": "user", "content": "Introduce the Great Wall in three sentences."}]}'
```

Thinking off: add `"chat_template_kwargs": {"enable_thinking": false}`. Streaming: add `"stream": true`.

[scripts/api_tests/ask.py](scripts/api_tests/ask.py) is a small streaming client (standard library only) that sends
local image / video / audio files as base64 data URLs:

```bash
python3 scripts/api_tests/ask.py "What is 17×23?"
python3 scripts/api_tests/ask.py --no-think --image assets/number_739.png "What number is in the image?"
python3 scripts/api_tests/ask.py --no-think --video assets/digits_1234.mp4 "Which digits appear, in order?"
python3 scripts/api_tests/ask.py --no-think --audio assets/audio/jfk.wav "Transcribe this audio exactly."
```

It prints `思考` (reasoning), `回答` (answer), `[结束原因]` (finish reason), `[用量]` (usage) and `[首字时间]`
(time to first token).

Tool calling (OpenAI format, `"tools": [...]`), structured outputs (`response_format` with a JSON schema, or SGLang's
`regex` / `ebnf` fields), `/v1/completions`, `/v1/responses` and SGLang's `/generate` work as with any SGLang server.

From your own computer, forward the port over SSH and use any OpenAI-compatible client:

```bash
ssh -i <your SSH key file> -N -L 30000:127.0.0.1:30000 ubuntu@<instance public DNS or IP>     # keep it open
```

```python
# pip install openai
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")   # the server checks no key
model = client.models.list().data[0].id
r = client.chat.completions.create(
    model=model, max_tokens=2048, temperature=1.0, top_p=0.95,
    messages=[{"role": "user", "content": "Introduce the Great Wall in three sentences."}])
print(getattr(r.choices[0].message, "reasoning_content", None))   # thinking (SGLang's extra field)
print(r.choices[0].message.content)                              # answer
```

## Step 5. Smoke test and API tests

```bash
bash scripts/smoke_test.sh       # 13 checks, about 1 minute
bash scripts/api_tests.sh        # 36 checks, a few minutes
```

- `smoke_test.sh`: model list, English / Chinese / arithmetic chat, completions, streaming, thinking, tool calling,
  JSON schema, 4 concurrent requests, image, video and audio. Expected: `smoke: 13 pass, 0 fail`
  (`8k-host`: 10 checks, no media).
- `api_tests.sh`: SGLang's `/generate` (also streamed), thinking on / off with and without streaming, tool calls
  (several tools, streamed, `required`, a named function), regex / EBNF / JSON-schema output, sampling parameters,
  seeds, `n=2`, penalties, logprobs, prompt logprobs, `/v1/responses`, the request options the device sampler refuses
  (HTTP 400 with a reason), every file in `assets/`, and a final request showing the server still serves. The
  expectations follow the running profile. Expected: `api_tests: N pass, 0 fail`.
- Results: `$MIMO_ROOT/results/{smoke,api_tests}-<profile>-<spec>.{json,md}`.

## Step 6. Benchmark

```bash
bash scripts/run_bench.sh        # 1m: random workloads, 30K / 940K needle prompts, media, natural text, GSM8K / MMLU
```

[scripts/run_bench.sh](scripts/run_bench.sh) uses the workloads of the vLLM Neuron deployment of this model (same
lengths, concurrencies, prompt counts and seeds), so the numbers can be compared:

| Item | Workload |
|---|---|
| 1 | random 512 in / 128 out, concurrency 1 (8 prompts) and 4 (16 prompts) |
| 2 | random 8192 / 512, concurrency 1 (4) and 4 (8) — `1m` only |
| 3 | random 32768 / 256 and 131072 / 128, concurrency 1 — `1m` only |
| 4 | needle prompts of 30K and about 940K tokens: first request, identical repeat (prefix-cache hit), follow-up turn — `1m` only |
| 5 | image / video / audio requests (`assets/`), 3 runs each |
| 6 | 32 natural-text prompts at concurrency 1 (where speculative decoding shows its effect) |
| 7 | GSM8K and MMLU, 200 questions each, 0-shot, greedy |

Random workloads run SGLang's `bench_serving` (`--backend sglang --dataset-name random-ids --tokenize-prompt
--random-range-ratio 1 --flush-cache`) inside the server container: random token ids are sent as they are, so the prefill
length equals the requested length; the prefix cache is flushed before every run, so repeats get no prefix hit; no
dataset download is needed. Random tokens are the worst case for speculative decoding. `ITEMS="1 6"` runs a subset,
`REPEATS=3` repeats each random workload. Output: `$MIMO_ROOT/results/bench/<profile>-<spec>-<time>/summary.md`.
Results of this release: [results/](results/).

## Restarting and recovery

| Situation | What is left | What to do |
|---|---|---|
| server stopped (`scripts/stop.sh`) or crashed | everything | `bash scripts/serve.sh` again; ready in about 50 minutes from the cache |
| instance rebooted | data on the NVMe RAID (not mounted) and the Docker images on the root volume | re-assemble and mount the RAID, then `bash scripts/serve.sh` |
| instance stopped and started, or replaced (for example at the end of a Capacity Block) | the root volume only if it is kept; instance storage is erased | repeat the RAID setup and Steps 1-3, including the download and the first compile |
| another profile or speculative option | the other configurations' caches | `bash scripts/stop.sh`, then `bash scripts/serve.sh --profile ... --spec ...`; the first start of a new combination compiles its graphs |

To skip the download on a new instance, copy `$MIMO_ROOT/hf` to durable storage (EBS or S3) beforehand and put it back
before Step 2; `scripts/download_weights.sh` then only checks it. Reusing a compile cache on another instance has not
been tested.

Disk: `$MIMO_ROOT/cache/<image tag>/<plugin tree>/<profile>-<spec>` belongs to one configuration (deleting it makes that
configuration compile again on its next start); directories of an older tree are unused after the code changed.
`$MIMO_ROOT/logs`, `results` and `work` can be deleted while no server runs.

## Other configurations

[config/serve_args.json](config/serve_args.json) has three profiles:

| Profile | Context | Running requests | Multimodal | Speculative options | Notes |
|---|---|---|---|---|---|
| `1m` (default) | 1M | 8 | yes | `mtp3` (default), `off` | recommended |
| `8k` | 8K | 32 | yes | `mtp3` (default), `mtp2`, `mtp1`, `dflash`, `off` | many short requests |
| `8k-host` | 8K | 32 | no | `off` | SGLang's own sampler for every request |

```bash
bash scripts/serve.sh --profile 8k                  # --spec mtp3 | mtp2 | mtp1 | dflash | off
```

Optional performance settings (off by default; each compiles different graphs; measure before relying on them): a
4096-token prefill chunk on `8k`, and an FP8 qkv NKI kernel for prefill. Their measured gains and costs are in
[docs/configuration.md](docs/configuration.md).

Use `--spec off` for evaluations, regression tests or data generation that need bit-exact greedy output. Each new
(profile, option) compiles its own graphs on its first start. Details: [docs/configuration.md](docs/configuration.md),
[docs/speculative-decoding.md](docs/speculative-decoding.md).

## Accuracy

Checked on the code of this release and its development, against an FP32 reference, a CPU emulation of the GPU
algorithm with the same weights, and GPU SGLang ([design notes](docs/design-notes.md#7-精度核对)):

- Per-layer error relative to FP32 within the GPU emulation's own error (ratio q95 1.07, q99 1.02 over 48 layers);
  router top-8 identical to the reference (0 / 240,687 differences).
- FP8 against BF16 weights: GSM8K (1,319 questions) paired difference +0.0023, MMLU-Pro +0.014.
- Default profiles: GSM8K-200 0.98, MMLU-200 0.78 (0-shot, greedy, thinking off).
- Audio: word error rate 2.168 % on 280 LibriSpeech test-clean sentences (GPU with the same audio processing: 2.045 %).
- Long context: needle retrieval at about 1M tokens 3/3, at 32K and 128K 20/20 each.

The measurements of this release, with their sources, are in [results/](results/) (accuracy:
[results/validation.md](results/validation.md) sections 3, 4 and 7).

## Limitations

Details: [docs/limitations.md](docs/limitations.md).

- Validated only on the versions above (Neuron SDK 2.33.0 in the container, 2.33.1 on the host).
- `1m`: KV pool of 1,114,112 tokens (the vLLM Neuron deployment has 1,234,784); per-core HBM headroom while serving
  about 3.75 GiB (2.5 GiB is the warning line) — do not raise the KV pool, the concurrency or the encoder cache.
- `1m`, prompts above 2048 tokens: there is no frozen check that speculative and non-speculative output agree
  numerically (that check used short `8k` prompts).
- Requests with penalties, `logit_bias`, `min_new_tokens`, structured output or a constrained `tool_choice` are served
  through a host fallback that makes the whole batch wait for that step.
- top-k / top-p work within the top 256 tokens; `top_k` > 256, more than 20 top logprobs, `token_ids_logprob`, beam
  search and a seeded sampled request with `n > 1` return HTTP 400.
- Greedy output with MTP / DFlash, with a different concurrency, or on a prefix-cache hit is not bit-identical to the
  plain cold run (as with GPU SGLang without deterministic mode).
- One media item can have at most 114,688 tokens on `1m` (8,192 on `8k`), and the media in one prefill chunk share an
  encoder-cache budget; videos with an audio track return HTTP 400.
- First start about 53 minutes; weights and compile cache live on instance storage.

## Troubleshooting

More cases: [docs/troubleshooting.md](docs/troubleshooting.md).

- **Not ready after an hour**: the first start compiles; follow `scripts/wait_ready.sh`.
- **The host runs out of memory during the first start (SSH hangs, the watchdog kills the container)**: the server
  environment lacks `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400`. Without it the NEFF cache lock times out after
  1200 s while a large graph is still compiling, the other 63 ranks break the lock (log `breaking stale lock ...
  timeout_seconds=1200`) and compile the same graph again, and host memory climbs within
  minutes until it runs out. Keep it as in `config/serve_args.json`.
- **Start fails with a RoPE table check error**: the plugin checks its cos / sin tables against an independent
  computation and refuses to start if a value is wrong (a math-library error would silently degrade long-context
  output). Start once more (`scripts/stop.sh`, `scripts/serve.sh`); if it fails again, check the image and the host
  ([details](docs/troubleshooting.md#1-启动时-rope-自检报错)). Do not disable the check.
- **`Failed to initialize Neuron Runtime` and `page allocation failure` in the kernel log**: host memory is
  fragmented (the page cache holds most of it). Compact it with `sudo sh -c 'echo 1 > /proc/sys/vm/compact_memory'`
  (keeps the page cache, changes no data), then restart the server
  ([details](docs/troubleshooting.md#10-failed-to-initialize-neuron-runtime内核日志有-page-allocation-failure)).
- **`/v1/responses` returns 404**: the base image was used instead of the image built by `scripts/build_image.sh`.
- **HTTP 400 with `encoder cache limit`**: a media item, or the media in one chunk, are too large; send fewer or
  smaller items, or put text between them.
- **Only reasoning, no answer**: raise `max_tokens` or turn thinking off.
- **The root disk fills up within hours with kernel OOM reports** (`/var/log/kern.log`, `/var/log/syslog`): a
  memory-capped process inherited `oom_score_adj -1000` from sshd and nothing in its cgroup can be killed. Kill that
  cgroup first ([details](docs/troubleshooting.md#12-根盘被-varlogkernlog-与-varlogsyslog-写满)).
- **`/mnt/nvme` empty after reboot**: re-assemble the RAID (after stop / start the data is gone).

## Repository layout

| Path | Content |
|---|---|
| [patches/sglang-neuron/](patches/sglang-neuron/) | the model support: 4 patches on sglang-neuron `4e24326` |
| [sources.lock.json](sources.lock.json) | sglang-neuron base commit, patch sha256 values, expected tree; base image digest; PyPI packages |
| [docker/Dockerfile](docker/Dockerfile) | the serving image |
| [weights.lock.json](weights.lock.json) | the pinned checkpoint's 154 files with size and sha256 |
| [config/serve_args.json](config/serve_args.json) | all profiles and speculative options |
| [scripts/](scripts/) | host check, setup, weights, serve / wait / stop, smoke test, API tests, benchmark; `scripts/api_tests/` HTTP clients; `scripts/dev/` release checks |
| [assets/](assets/), [data/](data/) | test media with expected answers; natural-text prompts; GSM8K / MMLU questions |
| [docs/](docs/) | configuration, design notes, speculative decoding, limitations, troubleshooting, development (in Chinese) |
| [results/](results/) | measured results of this release |

Every file is described in [docs/development.md](docs/development.md).

## Related resources

- [XiaomiMiMo/MiMo-V2.6-Flash-MOPD on Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)
- [sgl-project/sglang](https://github.com/sgl-project/sglang), [sgl-project/sglang-neuron](https://github.com/sgl-project/sglang-neuron)
- [mimo-v2.6-flash-vllm-neuron-pytorch-native](https://github.com/terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native):
  the same model with vLLM and vllm-neuron; differences: [design notes](docs/design-notes.md#8-与-vllm-neuron-部署的不同)
- [Neuron multi-framework DLAMI (2.33.1)](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/setup/multiframework-dlami.html)

## License

Apache-2.0, see [LICENSE](LICENSE). The model weights are MIT-licensed by Xiaomi and are not included. Third-party
sources are listed in [NOTICE](NOTICE).

## Performance roadmap (stay tuned)

The measured numbers of this release are in [results/](results/). The gaps to the vLLM Neuron deployment that remain
are mostly the prefill of long prompts, TPOT at concurrency 4 and at 131K context, and the cold start. The directions
below are candidates, ordered by expected gain per device hour; each one is measured and checked for accuracy before
it is kept.

- **KV write of short chunks**: the `index_put` write used on long chunks, for chunks below 4096 rows too. First find
  out why switching every chunk to `index_put` changed the result of the check that speculative and non-speculative
  greedy output agree.
- **Prefill collectives and data-parallel attention**: the collectives are a large share of a prefill chunk.
- **FP8 prefill qkv kernel and the operators around it**: the kernel exists as an optional setting; fuse it with its
  neighbours and keep accuracy before it becomes the default.
- **Decode at concurrency 4 and long context**: profile the step first, then fix the largest part.
- **Common operator fusion**: the BF16 rounding steps, RMSNorm + FP8 activation quantization + GEMM, residual add +
  norm, the router as one kernel, RoPE and the KV write inside the attention kernel.
- **Expert placement**: place the experts by load and replicate hot experts for prefill.
- **Cold start**: compile the graphs of a first start with more parallelism.
- **Megakernel** (whole-layer or whole-step fusion): under evaluation.

Stay tuned.
