# 配置说明

全部启动参数都在 [config/serve_args.json](../config/serve_args.json) 里（`SERVE_ARGS=<文件>` 可以换成另一份）。
`scripts/serve.sh` 把其中一个 profile 和一个投机选项渲染成服务端的环境变量与 `python3 -m sglang.launch_server` 命令行
（`scripts/render_serve_args.py`）；`bash scripts/serve.sh --dry-run` 只打印结果、不启动。

## 1. profile

一台 trn2.48xlarge 同一时间只跑一个 server。部署时选定 profile，运行中的 server 不能切换。

| | `1m`（默认） | `8k` | `8k-host` |
|---|---|---|---|
| 用途 | 长文档（最长 1M context）、图像 / 视频 / 音频与文本同一个 server、重复或追加的长提示 | 8K 以内的对话、多并发短请求，也支持多模态 | 只在需要把 penalties / 结构化输出等 host 兜底类请求与普通请求分开部署时使用 |
| `--context-length` / `--chunked-prefill-size` | 1,048,576 / 8192 | 8192 / 2048 | 8192 / 2048 |
| `--max-running-requests` | 8 | 32 | 32 |
| `--max-total-tokens`（KV 池） | 1,114,112 | 262,144 | 262,144 |
| `--swa-full-tokens-ratio`（滑窗池） | 0.035（38,912 token） | SGLang 默认 | SGLang 默认 |
| `--mem-fraction-static` / `--page-size` | 0.65 / 128 | 0.65 / 128 | 0.65 / 128 |
| 多模态（`--enable-multimodal`） | 开（视觉塔与两个音频塔在设备上） | 开 | 关（文本） |
| encoder cache | 224 块 × 512 行（单个媒体 ≤ 114,688 个 embedding token） | 16 块 × 512 行（单个媒体 ≤ 8,192） | — |
| 前缀缓存 | 开（hybrid SWA radix） | 开 | 开 |
| sampler | 设备 sampler `topk_topp`，top logprobs ≤ 20，prompt logprobs | 同左 | SGLang 自己的 sampler（host），`--disable-overlap-schedule` |
| 投机（默认） | MTP k = 3（`mtp3`）；另有 `off` | MTP k = 3；另有 `mtp1`、`mtp2`、`dflash`、`off` | 无（`off`） |
| warmup | SGLang 自带的 server warmup（不带 `--skip-server-warmup`） | 同左 | `--skip-server-warmup` |

共同部分：`--tp-size 64 --ep-size 64`（64 个逻辑 NeuronCore，LNC = 2；256 个专家每个 rank 4 个）、`--trust-remote-code`、
`--reasoning-parser mimo --tool-call-parser mimo`、`--host 127.0.0.1 --port 30000`。

```bash
bash scripts/serve.sh                              # 1m，MTP k = 3
bash scripts/serve.sh --profile 1m --spec off      # 1m，无投机
bash scripts/serve.sh --profile 8k                 # 8k，MTP k = 3
bash scripts/serve.sh --profile 8k --spec dflash   # 8k，DFlash k = 7
bash scripts/serve.sh --profile 8k-host            # 文本，host sampler
```

需要逐位可复现的 greedy 输出（回归测试、评测数据生成）时用 `--spec off`，并固定并发；前缀缓存命中也会带来数值差异，
见 [limitations.md](limitations.md) 第 4 节。

## 2. 环境变量（serve_args.json 的 `env` 与 profile 的 `env`）

| 变量 | 值 | 作用 |
|---|---|---|
| `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT` | 14400 | NEFF 编译缓存锁的超时（秒），必须设，见第 4 节 |
| `SGLANG_NEURON_SAMPLER` | `topk_topp`（`8k-host`：`host`） | 设备 sampler 的类型 |
| `SGLANG_NEURON_MAX_TOP_LOGPROBS` | 20 | 编译进图的 top logprobs 宽度 |
| `SGLANG_NEURON_HYBRID_SWA_RADIX` | 1 | 前缀缓存的 hybrid SWA radix 模式（滑窗层也能命中） |
| `SGLANG_NEURON_MIMO_PROMPT_LP` | 20 | prefill 图返回 prompt logprobs |
| `CACHE_DIR`、`TORCH_NEURONX_NEFF_CACHE_DIR`、`TORCH_NEURONX_HLO_CACHE_DIR`、`NKI_COMPILE_CACHE_URL` | 配置的缓存目录及其 `neff/`、`hlo/`、`nki/` | 编译缓存（`cache_env`） |
| `HF_HUB_OFFLINE` | 1 | 服务时不访问 Hugging Face |
| `PLUGIN_TREE_HASH` | checkout 的 tree hash | `scripts/serve.sh` 设置；只写进插件的记录 |

`8k-host` 去掉 `SGLANG_NEURON_MAX_TOP_LOGPROBS` 与 `SGLANG_NEURON_MIMO_PROMPT_LP`。可以按需加的开关：
`SGLANG_NEURON_HOST_FALLBACK=0` 让设备 sampler profile 对 penalties、logit_bias、min_new_tokens、结构化输出与受约束
tool_choice 直接返回 400（默认由 host 兜底服务，[limitations.md](limitations.md) 第 3.3 节）。插件全部环境变量的登记表在
sglang-neuron checkout 的 `docs/guides/reference-configuration.md`；只用于测试的开关不要在服务中打开。

## 3. 容器与路径

`scripts/serve.sh` 用 `docker run -d` 启动名为 `mimo-sglang`（`CONTAINER`）的容器：

- 选项：`--init --ipc=host --cap-add SYS_NICE --network host`，逐个 `--device /dev/neuron*`。
- 挂载：sglang-neuron checkout → `/opt/mimo/sglang-neuron`（容器启动时 `pip install -e --no-deps` 覆盖镜像自带的插件，
  并核对 `sglang_neuron` 从这里 import）；`$HF_HOME` → `/opt/mimo/hf`（只读）；`$CACHE_BASE` → `/opt/mimo/cache`；
  本 repo → `/opt/mimo/repo`（只读）；`$RESULTS_DIR` → `/opt/mimo/results`；`$MIMO_ROOT/work` → `/opt/mimo/work`（工作目录）。
- 插件的挂载路径必须固定：编译缓存的 key 与插件的安装位置有关。
- `--network host` 加上 `--host 127.0.0.1`：server 只监听主机的回环地址，主机上的客户端（curl、`scripts/api_tests/*.py`）
  直接访问 `http://127.0.0.1:30000`，从其他机器用 SSH 端口转发。server **没有鉴权**，不要改成监听 0.0.0.0。

`scripts/env.sh` 里的路径都可以用环境变量覆盖，默认都在 `MIMO_ROOT=/mnt/nvme/mimo-sglang` 下：`src/`（checkout）、`hf/`
（权重）、`cache/`（编译缓存）、`logs/`、`run/`（`serve.json`、`memwatch.json`、`image.json`）、`results/`、`work/`。

## 4. 必须设置 TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT

- `config/serve_args.json` 设 `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400`（秒，不小于最长单图冷编译时间的 3 倍）。插件
  的启动代码也给出同一默认值，serve_args.json 仍显式设置。
- 不设时的现象：torch-neuronx 的 NEFF 缓存锁默认 1200 s 超时。大的 prefill 图单次编译可能超过这个时间，持锁编译的 rank 还
  没写完缓存，其余 63 个 rank 等满 1200 s 后把锁当作失效的锁打破（日志
  `FileLock.cpp:182 "Lock acquisition timed out, breaking stale lock … timeout_seconds=1200"`），各自重新编译同一张图：
  容器里出现 64 个 `neuron_compile_service_*` 进程，主机内存在几分钟内急剧上涨直到耗尽，触发内核 OOM killer，
  严重时 SSH 不可用、只能重启实例（重启后实例存储上的缓存和权重可能需要重新准备）。

## 5. 编译缓存与启动时长

- 目录：`$CACHE_BASE/<镜像 tag>/<插件 tree hash 前 12 位>/<profile>-<spec>/{neff,hlo,nki}`。镜像、插件代码或任何影响图的
  参数（context、chunk、并发、KV 池、投机、多模态、top logprobs 宽度、prompt logprobs）一变，就是新的目录，第一次启动
  要冷编译。
- 启动时长（`scripts/serve.sh` 到 "The server is fired up and ready to roll!"，含容器创建、插件安装和 SGLang warmup），
  本 release 的验证运行实测（[results/validation.md](../results/validation.md) 第 1 节）：

  | 配置 | 空缓存（冷编译） | 命中缓存 |
  |---|---|---|
  | `1m`，MTP k = 3 | 5560 s（约 1.5 小时） | 3731–3765 s（约 1 小时） |
  | `8k`，MTP k = 3 | 4475 s（约 1 小时 15 分钟） | 3513–3524 s（约 1 小时） |
  | `8k-host` | 5401 s（此前在同一代码上的运行，validation.md 第 7 节） | — |
- 缓存与权重都在实例存储 NVMe 上，实例停止（或 Capacity Block 结束、换实例）即丢失；要保留时先复制到 EBS / S3。在另一台
  实例上复用编译缓存没有验证过。

## 6. 主机内存与看门狗

- 启动前主机 MemAvailable 至少 1.5 TB（`scripts/serve.sh` 检查，`MIN_START_AVAIL_GB` 可改）。验证运行中主机内存峰值最高
  约 0.89 TB（`1m` 冷启动，[limitations.md](limitations.md) 第 1.4 节）。
- `scripts/memwatch.sh` 随 server 启动，每秒读 `/proc/meminfo`：MemAvailable 低于 150 GiB 或已用内存达到 1.36e12 B 时
  `docker kill` server 容器并记录进程表，避免整机 OOM；本次运行的主机内存峰值写在 `$RUN_DIR/memwatch.json`。
  `MEMWATCH=0` 关闭（不建议）。
- 建议再给 sshd 设 `OOMScoreAdjust=-1000`（systemd drop-in），主机内存紧张时仍能登录。

## 7. RoPE 表自检

- 插件启动时为每个 theta（1e7 与 1e4）构造一张 BF16 cos / sin 表（1M 时每核约 0.25 GiB，两个图共享）：取值用 numpy FP64
  计算 FP32 角度的 cos / sin、舍入成 FP32 后转 BF16；随后用 Python `math.cos` / `math.sin` 逐元素独立核对，差超过 1 个
  FP32 ulp 的元素先重算一次，仍不符才拒绝启动。
- 这个自检防的是三角函数库偶发的错误值；错误的 RoPE 表会让长上下文的输出悄悄变差，所以宁可拒绝启动。报错的含义与处理见
  [troubleshooting.md](troubleshooting.md) 第 1 节。

## 8. 改参数之前

- 不要在 `1m` 上提高 `--max-total-tokens`、`--swa-full-tokens-ratio`、`--max-running-requests` 或 encoder cache
  （`SGLANG_NEURON_MIMO_ENC_CACHE_BLOCKS`）：每核 HBM 余量约 2.49 GiB（[limitations.md](limitations.md) 第 1.2 节）。
- 调小 `--swa-full-tokens-ratio` 时，开 MTP 的窗口池至少要等于含 draft token 的需求（[limitations.md](limitations.md) 第 1.3 节）。
- 改任何影响图的参数都要冷编译；改完后用 neuron-monitor 测服务期全程的每核最小 HBM，并跑 `scripts/smoke_test.sh` 与
  `scripts/api_tests.sh`。
