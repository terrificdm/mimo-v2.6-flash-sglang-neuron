# Benchmark 结果

全部数字测于一台 trn2.48xlarge，当前版本的 sglang-neuron 代码（基线加本仓库 patch；测量时的代码与发布的 patch 只差注释和测试结果字段里的字符串，编译出的设备程序相同），镜像与 [docker/Dockerfile](../docker/Dockerfile) 指令相同，server 参数与 [config/serve_args.json](../config/serve_args.json) 渲染结果相同（测量条件见 [validation.md](validation.md) 第 0 节）；每个 profile 在新起的 server 上测（这次从空编译缓存启动）。W1–W6 的客户端参数与 [scripts/run_bench.sh](../scripts/run_bench.sh) 第 1–3 项相同（用 `REPEATS=3` 重复 3 次）。随机负载用 `python3 -m sglang.bench_serving --backend sglang --dataset-name random-ids --tokenize-prompt --random-range-ratio 1.0 --flush-cache`：直接发送随机 token id，prefill 长度等于指定长度；忽略 EOS；长度 / 并发 / 条数 / seed 与 vLLM Neuron 版 `scripts/run_bench.sh` 相同。每组重复 3 次，每次之前清空前缀缓存（三次都没有前缀命中），表中是 3 次的中位数（最小–最大）。汇总：`bench/`。

与 vLLM Neuron 版的口径差别：请求发到 SGLang 原生 `/generate`（vLLM 版是 `/v1/completions`）；ITL 按服务端返回的 completion_tokens 增量均分每个流式 chunk 的间隔（vLLM 版按 chunk 计），所以两边 ITL 不直接可比；TTFT 与 TPOT 的定义相同。

## 1. `1m` profile，MTP k = 3

| 负载 | TTFT 均值 | TPOT 均值 | 输出吞吐 tok/s |
|---|---|---|---|
| 512 in / 128 out, concurrency 1 | 280（280–282） ms | 13.1（13.0–13.1） ms | 65.5（65.4–65.9） |
| 512 in / 128 out, concurrency 4 | 478（478–479） ms | 33.5（33.2–33.5） ms | 102.5（102.3–103.2） |
| 8,192 in / 512 out, concurrency 1 | 1,407（1,407–1,408） ms | 10.7（10.7–10.7） ms | 74.4（74.3–74.4） |
| 8,192 in / 512 out, concurrency 4 | 3,443（3,443–3,446） ms | 23.8（23.8–23.8） ms | 130.1（129.9–130.3） |
| 32,768 in / 256 out, concurrency 1 | 5,435（5,433–5,436） ms | 14.6（14.6–14.6） ms | 27.9（27.9–27.9） |
| 131,072 in / 128 out, concurrency 1 | 22,780（22,779–22,781） ms | 23.4（23.4–23.4） ms | 5.0（5.0–5.0） |
| 30K needle 提示：首次 / 重复 / 追加 | 5.26 / 0.28 / 0.32 s | — | — |
| 940K needle 提示：首次 / 重复 / 追加 | 205.7 / 0.95 / 3.14 s | — | — |
| 图像 / 视频 / 音频（TTFT，3 次中位数） | 0.29 / 0.36 / 0.30 s | — | — |
| 自然文本 32 条 × 256 token，c1 | 0.25 s | 15.7 ms | 60.2 |

needle 提示每个 case 之前清空前缀缓存，"重复"与"追加"是前缀命中的读数。

## 2. `8k` profile，MTP k = 3

| 负载 | TTFT 均值 | TPOT 均值 | 输出吞吐 tok/s |
|---|---|---|---|
| 512 in / 128 out, concurrency 1 | 293（293–294） ms | 12.9（12.8–12.9） ms | 66.1（66.0–66.5） |
| 512 in / 128 out, concurrency 4 | 495（495–496） ms | 33.1（33.0–33.2） ms | 103.1（102.8–103.5） |

更长的负载超出 8,192 的上下文，不适用。

## 3. 启动时长

| profile | 空缓存首次启动 | 命中编译缓存 |
|---|--:|--:|
| `1m` | 3,170 s | 2,847 s |
| `8k` | 3,050 s | 2,754 s |

空缓存首次启动取自按 [README](../README.md) 从零部署的一次演练（新建的镜像与空的编译缓存，`scripts/serve.sh` 开始到
`scripts/wait_ready.sh` 报 ready，代码与发布的 patch 相同）；命中编译缓存取自同一默认配置命中缓存启动的会话（`1m` 长时负载
会话、`8k` 自然文本会话），这两个读数在测量用代码上测得、没有在发布的 patch 上重测，两者编译出的设备程序逐程序相同。其余
配置的空缓存启动时长见 [docs/configuration.md](../docs/configuration.md) 第 5 节。

服务期每核 HBM 最小可用：`1m` 3.75 GiB，`8k` 7.62 GiB；主机内存峰值：`1m` 812.2 GiB（含 940K 请求），`8k` 687.0 GiB。

## 4. 与 vLLM Neuron 部署的对比（`1m`，MTP k = 3）

vLLM 列取 vLLM Neuron 部署 repo（terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native）的 `results/bench/1m-mtp3.summary.json`：同样的负载，各负载在新起的 server 上测 1 次，没有前缀命中。本部署的 W1–W6 是 3 次中位数，W7 / W8、图像 / 视频 / 音频是上面第 1 节的读数。W1–W6 是第 1 节表中的前 6 行（512 / 128 并发 1 与 4、8,192 / 512 并发 1 与 4、32,768 / 256、131,072 / 128），W7 / W8 是 30K 与 940K 的 needle 提示。输出吞吐包含 TTFT。

| 项 | 本部署 | vLLM | 本部署 / vLLM |
|---|--:|--:|--:|
| W1 TTFT 均值（ms） | 280.5 | 208.7 | 1.34 |
| W2 TTFT 均值（ms） | 478.3 | 356.1 | 1.34 |
| W3 TTFT 均值（ms） | 1,406.7 | 875.2 | 1.61 |
| W4 TTFT 均值（ms） | 3,443.3 | 1,603.5 | 2.15 |
| W5 TTFT 均值（ms） | 5,434.8 | 3,671.8 | 1.48 |
| W6 TTFT 均值（ms） | 22,779.8 | 15,692.5 | 1.45 |
| W1 TPOT 均值（ms） | 13.12 | 14.91 | 0.88 |
| W2 TPOT 均值（ms） | 33.45 | 27.53 | 1.22 |
| W3 TPOT 均值（ms） | 10.71 | 11.52 | 0.93 |
| W4 TPOT 均值（ms） | 23.79 | 24.57 | 0.97 |
| W5 TPOT 均值（ms） | 14.62 | 17.08 | 0.86 |
| W6 TPOT 均值（ms） | 23.43 | 16.49 | 1.42 |
| W1 输出吞吐（tok/s） | 65.5 | 60.9 | 1.08 |
| W2 输出吞吐（tok/s） | 102.5 | 123.4 | 0.83 |
| W3 输出吞吐（tok/s） | 74.4 | 75.7 | 0.98 |
| W4 输出吞吐（tok/s） | 130.1 | 130.2 | 1.00 |
| W5 输出吞吐（tok/s） | 27.9 | 31.9 | 0.87 |
| W6 输出吞吐（tok/s） | 5.0 | 7.2 | 0.69 |
| W7（30K needle）首次 TTFT（s） | 5.257 | 3.219 | 1.63 |
| W8（约 940K needle）首次 TTFT（s） | 205.741 | 148.556 | 1.38 |
| 图像 TTFT 中位数（s） | 0.29 | 0.22 | 1.32 |
| 视频 TTFT 中位数（s） | 0.36 | 0.29 | 1.24 |
| 音频 TTFT 中位数（s） | 0.30 | 0.22 | 1.36 |
| 空缓存冷启动（s） | 3,170 | 1,853 | 1.71 |

差距主要在长提示的 prefill：W3–W6 的首个 token 时间是 vLLM 版的 1.45–2.15 倍，W7 / W8（30K / 940K needle）是 1.63 / 1.38 倍。其余差距：W1 / W2 短提示 TTFT 1.34 倍，并发 4 与 131K 上下文的 TPOT 1.2–1.4 倍，空缓存冷启动 1.71 倍。单并发的 decode（W1 / W3 / W5 TPOT）和 W1 输出吞吐已经不低于 vLLM 版。后续优化方向见 [README](../README.zh-CN.md) 末尾。
