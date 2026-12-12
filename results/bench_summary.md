# Benchmark 结果

全部数字测于一台 trn2.48xlarge，sglang-neuron tree 995208da（基线加本仓库 patch），镜像与 [docker/Dockerfile](../docker/Dockerfile) 指令相同，server 参数与 [config/serve_args.json](../config/serve_args.json) 渲染结果相同（测量条件见 [validation.md](validation.md) 第 0 节）；每个 profile 新起 server（命中编译缓存）。W1–W6 的客户端参数与 [scripts/run_bench.sh](../scripts/run_bench.sh) 第 1–3 项相同（用 `REPEATS=3` 重复 3 次）。随机负载用 `python3 -m sglang.bench_serving --backend sglang --dataset-name random-ids --tokenize-prompt --random-range-ratio 1.0 --flush-cache`：直接发送随机 token id，prefill 长度等于指定长度；忽略 EOS；长度 / 并发 / 条数 / seed 与 vLLM Neuron 版 `scripts/run_bench.sh` 相同。每组重复 3 次，每次之前清空前缀缓存（三次都没有前缀命中），表中是 3 次的中位数（最小–最大）。汇总：`bench/`。

与 vLLM Neuron 版的口径差别：请求发到 SGLang 原生 `/generate`（vLLM 版是 `/v1/completions`）；ITL 按服务端返回的 completion_tokens 增量均分每个流式 chunk 的间隔（vLLM 版按 chunk 计），所以两边 ITL 不直接可比；TTFT 与 TPOT 的定义相同。

## 1. `1m` profile，MTP k = 3

| 负载 | TTFT 均值 | TPOT 均值 | 输出吞吐 tok/s |
|---|---|---|---|
| 512 in / 128 out, concurrency 1 | 368（367–368） ms | 17.6（15.8–17.8） ms | 49.1（48.6–53.6） |
| 512 in / 128 out, concurrency 4 | 582（582–582） ms | 36.4（35.8–36.7） ms | 92.9（92.1–94.2） |
| 8,192 in / 512 out, concurrency 1 | 3,979（3,977–3,982） ms | 13.7（13.4–13.8） ms | 46.5（46.4–47.2） |
| 8,192 in / 512 out, concurrency 4 | 8,403（8,401–8,406） ms | 35.4（35.3–35.4） ms | 76.9（76.8–77.0） |
| 32,768 in / 256 out, concurrency 1 | 15,715（15,712–15,717） ms | 18.8（18.5–18.9） ms | 12.5（12.5–12.5） |
| 131,072 in / 128 out, concurrency 1 | 63,847（63,841–63,847） ms | 26.8（26.7–26.8） ms | 1.9（1.9–1.9） |
| 30K needle 提示：首次 / 重复 / 追加 | 20.26 / 1.39 / 1.34 s | — | — |
| 940K needle 提示：首次 / 重复 / 追加 | 505.2 / 2.09 / 4.47 s | — | — |
| 图像 / 视频 / 音频（TTFT，3 次中位数） | 1.25 / 1.24 / 1.27 s | — | — |
| 自然文本 32 条 × 256 token，c1 | 1.42 s | 20.1 ms | 39.1 |

needle 提示每个 case 之前清空前缀缓存，"重复"与"追加"是前缀命中的读数。

## 2. `8k` profile，MTP k = 3

| 负载 | TTFT 均值 | TPOT 均值 | 输出吞吐 tok/s |
|---|---|---|---|
| 512 in / 128 out, concurrency 1 | 392（391–395） ms | 16.2（15.2–16.5） ms | 52.1（51.3–54.9） |
| 512 in / 128 out, concurrency 4 | 619（618–619） ms | 35.9（35.6–36.0） ms | 93.5（93.2–94.1） |

更长的负载超出 8,192 的上下文，不适用。

## 3. 启动时长

| profile | 空缓存首次启动 | 命中编译缓存 |
|---|--:|--:|
| `1m` | 5,560 s | 3,765 s |
| `8k` | 4,475 s | 3,513 s |

服务期每核 HBM 最小可用：`1m` 2.54 GiB，`8k` 7.02 GiB；主机内存峰值：`1m` 803.9 GiB（含 940K 请求），`8k` 681.1 GiB。

## 4. 与 vLLM Neuron 部署的对比（`1m`，MTP k = 3）

vLLM 列取 vLLM Neuron 部署 repo（terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native）的 `results/bench/1m-mtp3.summary.json`：同样的负载，各负载在新起的 server 上测 1 次，没有前缀命中。本部署的 W1–W6 是 3 次中位数，W7 / W8、图像 / 视频 / 音频是上面第 1 节的读数。W1–W6 是第 1 节表中的前 6 行（512 / 128 并发 1 与 4、8,192 / 512 并发 1 与 4、32,768 / 256、131,072 / 128），W7 / W8 是 30K 与 940K 的 needle 提示。输出吞吐包含 TTFT。

| 项 | 本部署 | vLLM | 本部署 / vLLM |
|---|--:|--:|--:|
| W1 TTFT 均值（ms） | 368.4 | 208.7 | 1.77 |
| W2 TTFT 均值（ms） | 581.9 | 356.1 | 1.63 |
| W3 TTFT 均值（ms） | 3,978.9 | 875.2 | 4.55 |
| W4 TTFT 均值（ms） | 8,402.8 | 1,603.5 | 5.24 |
| W5 TTFT 均值（ms） | 15,715.3 | 3,671.8 | 4.28 |
| W6 TTFT 均值（ms） | 63,846.5 | 15,692.5 | 4.07 |
| W1 TPOT 均值（ms） | 17.57 | 14.91 | 1.18 |
| W2 TPOT 均值（ms） | 36.40 | 27.53 | 1.32 |
| W3 TPOT 均值（ms） | 13.75 | 11.52 | 1.19 |
| W4 TPOT 均值（ms） | 35.37 | 24.57 | 1.44 |
| W5 TPOT 均值（ms） | 18.77 | 17.08 | 1.10 |
| W6 TPOT 均值（ms） | 26.75 | 16.49 | 1.62 |
| W1 输出吞吐（tok/s） | 49.1 | 60.9 | 0.81 |
| W2 输出吞吐（tok/s） | 92.9 | 123.4 | 0.75 |
| W3 输出吞吐（tok/s） | 46.5 | 75.7 | 0.61 |
| W4 输出吞吐（tok/s） | 76.9 | 130.2 | 0.59 |
| W5 输出吞吐（tok/s） | 12.5 | 31.9 | 0.39 |
| W6 输出吞吐（tok/s） | 1.9 | 7.2 | 0.26 |
| W7（30K needle）首次 TTFT（s） | 20.261 | 3.219 | 6.29 |
| W8（约 940K needle）首次 TTFT（s） | 505.237 | 148.556 | 3.40 |
| 图像 TTFT 中位数（s） | 1.25 | 0.22 | 5.68 |
| 视频 TTFT 中位数（s） | 1.24 | 0.29 | 4.28 |
| 音频 TTFT 中位数（s） | 1.27 | 0.22 | 5.77 |
| 空缓存冷启动（s） | 5,560 | 1,853 | 3.00 |

差距最大的是 8K 以上提示的 prefill（W3–W8 的首个 token）与文本输入请求的短提示 TTFT：直接发送 token id 的 W1 是 368 ms，而文本、图像、视频、音频请求的 TTFT 约 1.2–1.5 s（自然文本 1.42 s），原因还没有定位。性能优化在后续版本（[README](../README.zh-CN.md) 末尾）。
