# 已知限制与差异

本文列出这个部署相对 GPU 上的 SGLang（commit 43881a7，第一参照）与同一模型的 vLLM Neuron 部署
（terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native，第二参照）的全部限制与差异：降级的功能、不支持的请求选项、
不在本版本范围内的功能，以及数值上不逐位一致的地方。每一项写明现象、原因和可以怎么做。

文中的实测数字都取自 [results/validation.md](../results/validation.md)，那里写明测量条件、负载与每个数字的来源。来源分两类，都在
上一版代码与 `docker/Dockerfile` 同一指令构建的镜像上测得：本 release 的验证运行（发布前
整体重跑门槛项目）；此前在同一代码与镜像上的运行（验证运行没有重复其中已覆盖的项目）。没有在这份代码上测量过的代价或
数值，文中只写现象与原因，并注明"本 release 未在这份代码上测量，后续版本补测"。
benchmark 见 [results/bench_summary.md](../results/bench_summary.md)。

本版本在上一版基础上做了性能优化。性能数字（benchmark、启动时长、第 6 节）是在当前版本的代码上重测的（发布的 patch 与测量时的代码
只差注释和测试结果字段里的字符串，编译出的设备程序相同）；本文中其余标注"验证运行"的数字是在上一版上测得的，功能、精度与
HBM 门槛在当前版本上按同样的判据复核通过。

## 1. `1m` profile 的容量与 HBM 余量

### 1.1 KV 池比 vLLM 版小约 10%

- `1m` 的 KV 池是 1,114,112 token，vLLM 版 1m profile 是 1,234,784 token。一个 1M token 的请求驻留时，其余并发请求
  只共享约 65,536 token；更多的并发请求排队，KV 不够时按 SGLang 的规则 retract（重新排队、之后重新 prefill）。
- 验证运行：920,000 token 的长请求与 7 条短请求并发，8/8 完成，长请求 TTFT 503.2 s（[results/validation.md](../results/validation.md) 第 3 节）。
- 原因：多模态的 encoder 图族（视觉 4 个 bucket、音频 3 个）与 encoder cache 要占每核 HBM，用 `--max-total-tokens 1114112`
  与 `--swa-full-tokens-ratio 0.035` 腾出这部分空间。encoder 部分单独的每核占用本 release 未在这份代码上测量，后续版本补测。

### 1.2 HBM 余量

- 判断标准：每核 2.5 GiB 是预警线，不是通过标准。真正的要求是服务期间不出现 ENOMEM、dmem_alloc 失败、NRT_TIMEOUT、
  collective 超时或卡死。
- 当前版本 `1m`（MTP k = 3）长时负载与 benchmark 会话的服务期每核最小可用为 3.75–3.79 GiB（prefill 改动后程序内存减少）；
  无投机配置的三档滑窗比例长时负载为 3.46–3.80 GiB。下面的判定经过记录上一版的读数。
- 上一版 `1m` 服务期稳态每核最低约 **2.49 GiB**：同一长时负载（三段负载，约 2 小时 48 分钟）测了两次，本 release 的验证运行
  2.4979 GiB（64 个核中 1 个低于 2.5 GiB），此前在同一代码上 2.4924 GiB（64 个核中 2 个低于 2.5 GiB）。两次期间日志里
  上述四类错误都是 0，没有卡死（[results/validation.md](../results/validation.md) 第 2 节）。普通会话的服务期最小：冷启动会话 2.6173 GiB，benchmark 会话
  2.5408–2.5805 GiB（第 1 节）。
- **ready 时的读数比稳态高约 1.4 GiB**：验证运行中 `1m` 的 ready 值每核最小 3.9224–4.0034 GiB，服务一段时间后降到上面的
  稳态（长时负载会话降 1.42 GiB，冷启动会话降 1.39 GiB；[results/validation.md](../results/validation.md) 第 2 节）。按 ready 读数估余量会高估。
- 增长来源与收敛：增长全部在 neuron-monitor 的 model_code 类别，来自首次出现的 batch / 序列长度组合，实测收敛：
  三段负载（同一多轮负载两次、再把提示加长到约 100K token）每段的全核平均增量，验证运行为 +1132.6 → +319.2 → +2.7 MiB，
  此前在同一代码上为 +1180 → +239 → +32 MiB，之后平坦，静置不下降，服务期没有新编译的图。增长里包含运行时生成的部分（NEFF 的静态指令段只有每核 841 MiB，[results/validation.md](../results/validation.md) 第 7 节），
  上界还没有从构造上确定；查明来源、让 warmup 覆盖这些组合是后续版本的工作。
- **判定经过**：`1m` 的这个读数在最初冻结的验收标准（"预热后每核可用 ≥ 2.5 GiB"）下判为不通过（判定 A，2.4924 GiB；
  验证运行在同一标准下同样判 A，2.4979 GiB）。
  之后标准改为上面的"2.5 GiB 为预警线 + 长时负载无错误且增长收敛"，`1m` 按修订后的标准通过。这个修订是在看到
  2.4924 GiB 这个结果**之后**作出的，依据是项目负责人的明确授权（依据：增长收敛；同一模型的 vLLM 版在 1M + MTP3、
  余量约 2.06 GiB 时全套测试稳定；2.5 GiB 原本只是在另一个模型上的经验值）。确定每核余量门槛的实测工作在后续版本做。
- `8k` 的 ready 与服务期每核最小值：冷启动会话 8.3229 / 7.8013 GiB，benchmark 会话服务期 7.0168–7.1524 GiB（[results/validation.md](../results/validation.md) 第 1 节）。
- 不要在 `1m` 上放大 encoder cache、提高 `--max-total-tokens` 或 `--swa-full-tokens-ratio`、增加并发或再加功能。需要时
  先用 neuron-monitor 测服务期全程的每核最小值（[troubleshooting.md](troubleshooting.md) 第 6 节）。

### 1.3 滑窗池与启动时的窗口池校验

- `1m` 的滑窗池（39 个滑窗注意力层的 KV）是 38,912 token，是含 MTP 与 radix 检查点的需求（SGLang
  `compute_swa_request_cap` 口径，8 条请求、2 个 chunk 在途：24,768 token）的 1.57 倍。窗口池压力测试（多轮对话、长续写、
  在途多 chunk prefill、abort 与强制 retract）中实测最大占用约为容量的 28%，没有出现窗口池不够、请求卡住或日志错误；
  多轮对话的 cached_tokens 都等于上一轮提示加输出（按 128 页取整）。这个压力测试是此前在同一代码与镜像上做的，验证运行
  没有重复（[results/validation.md](../results/validation.md) 第 7 节）。
- 插件启动时会校验窗口池，但它算的需求不含 MTP 的 draft 位置（`1m` 下它要求 22,656 token，含 draft 的口径是 24,768）。
  开 MTP 时窗口池至少要等于含 draft 的需求，推荐不低于它的 1.5 倍。自己调小 `--swa-full-tokens-ratio` 时，启动校验
  通过不代表够用。

### 1.4 主机内存

- 64 个 rank 在启动时同时追踪、编译与装载图，主机内存峰值是部署的主要约束。每次启动的主机内存峰值都不超过 1.4 TB
  （[results/validation.md](../results/validation.md) 第 1、7 节）：验证运行中 `1m` 冷启动最高约 0.89 TB（885,507,166,208 B），`8k` 冷启动约 0.72 TB，`1m` 无投机
  约 0.81 TB；此前在同一代码上 `1m` 冷启动会话最高 887,488,016,384 B（峰值出现在服务阶段），`8k-host` 约 0.48 TB。
- `1m` 默认 profile 带多模态，验证运行中冷启动会话的主机内存峰值 885,507,166,208 B，`1m` 无投机 + 多模态 811,649,212,416 B
  （[results/validation.md](../results/validation.md) 第 1 节）。纯文本 `1m` 与加多模态后的主机常驻量之差、以及 encoder 图族与 collective 在主机侧的
  占用，本 release 未在这份代码上测量，后续版本补测。
- 启动前主机可用内存（MemAvailable）至少 1.5 TB（`scripts/serve.sh` 检查），不要与其他大内存进程同时运行；
  `scripts/memwatch.sh` 在主机内存将要耗尽前停掉 server 容器（[configuration.md](configuration.md) 第 6 节）。

### 1.5 `1m` 不提供的选项

- DFlash：`1m` 下 DFlash 的 KV 每核约 2.9 GiB，超过余量，没有验证。
- MTP k = 1、2：没有在 `1m` 上验证（`8k` 提供；验证运行在 `8k` 上带多模态从空缓存启动了 k = 1、2，[results/validation.md](../results/validation.md) 第 1、3 节）。
- `1m` 无投机（`--spec off`）提供。当前版本带多模态的空缓存启动 3024 s（从启动 server 容器到 ready，[configuration.md](configuration.md)
  第 5 节，[results/bench/cold_start.json](../results/bench/cold_start.json)）。验证运行（上一版）做了它带多模态的空缓存
  启动（ready 5194 s，服务期每核最小 4.1454 GiB）与功能冒烟（smoke、API smoke 22/22、测试媒体问答 8/8）；精度、长上下文
  与长时负载的验证只在 `1m` 的 MTP k = 3 上做（[results/validation.md](../results/validation.md) 第 1、3 节）。

## 2. 多模态

- 单个媒体（一张图、一段视频或一段音频）的 embedding token 上限：`8k` 8,192，`1m` 114,688；超过时返回 HTTP 400
  （消息含 "encoder cache limit"），server 继续服务。验证运行：115,712 行的视频在 `1m` 上返回 400，之后 /health 200，
  后续文本与图像请求正常；跨 chunk 的媒体在 `8k` 与 `1m` 上结果一致，4 个媒体逐位相同（[results/validation.md](../results/validation.md) 第 3 节）。
- 一个 prefill chunk 窗口（`8k` 2048 token，`1m` 8192 token）触及的全部媒体按每个媒体整块计数（512 行一块，每个媒体
  至少 1 块），块数之和不能超过 encoder cache 容量（`8k` 16 块，`1m` 224 块），否则返回 400。实际有两类请求受影响：
  (a) 相邻的大媒体，例如 `8k` 下两张合计超过 8,192 行的图；(b) 媒体个数，`8k` 下一个 2048 token 窗口内超过 16 个媒体、
  `1m` 下一个 8192 token 窗口内超过 224 个媒体时，不论每个多小都返回 400（例如 `8k` 下 17 张小图挨在一起）。在媒体之间
  加文本或减少媒体即可。vLLM 版在放不下时截短 chunk、照常服务；本移植计划在后续版本做同样的处理，并把小媒体按行打包。
- 带音轨的视频返回 400：镜像里 torchcodec 不可用（缺 FFmpeg 共享库），插件改用 PyAV 检查音轨。视频音轨的理解
  （video_audio）不在本版本范围，vLLM 版同样不支持。无音轨的视频解码结果与 GPU 上 torchcodec 的结果相同。
- 音频需要重采样（不是 24 kHz）时，服务端走 SGLang `load_audio` 的 soundfile + torchaudio 分支；装了 torchcodec 的 GPU
  环境由 FFmpeg 重采样，两者的 mel 有小的数值差（差值本 release 未在这份代码上测量，后续版本补测）。LibriSpeech（16 kHz）280 句 6,505 词的 ASR 词错误率
  设备 2.168%，GPU 同一处理路径 2.045%（+0.123 个百分点；此前在同一代码与镜像上的运行，[results/validation.md](../results/validation.md) 第 7 节）。
- 视觉塔与音频塔的权重按 TP 行分片、在图内 all_gather，encoder 输出与复制权重时不逐位相同（编译器对图内权重
  的 bias 融合与舍入不同；音频 tokenizer 的差经 RVQ 放大为个别码翻转；差的大小本 release 未在这份代码上测量）；数值精度按与 FP32 参考的误差比判定，在允许范围内（验证运行 14 项，
  视觉 bucket 最大 1.1139，图像与视频 0.7648–1.0483，音频 0.5816–0.8417，要求 ≤ 1.2；[results/validation.md](../results/validation.md) 第 3 节）。
- encoder cache 以 SGLang 的 item 为键：同一张图单独发送与放在多图请求里时键不同，会再编码一次（只多一次计算，不影响
  正确性）。
- SGLang 的 `--mm-enable-dp-encoder` 不提供；视觉塔按 vLLM 版的做法行分片，效果相当于 DP encoder。
- 多模态与各投机方式的组合：验证运行在 `8k` 上带多模态从空缓存启动了 MTP k = 1、2、3、无投机与 DFlash，在 `1m` 上带
  多模态启动了 MTP k = 3 与无投机，6 个带多模态的会话测试媒体问答各 8/8。`8k` DFlash + 多模态：测试媒体问答 8/8，
  GSM8K-200 0.98，自然文本 c = 1 输出 34.897 tok/s（[results/validation.md](../results/validation.md) 第 1、3 节）。

## 3. 采样与请求选项

### 3.1 设备 sampler 的语义差异

- 两个默认 profile 用设备上的 sampler（`SGLANG_NEURON_SAMPLER=topk_topp`）。top-k / top-p 在全局 top 256 的候选池内计算
  （与 vLLM 版相同），所以 top-p 不是全词表的；`top_k > 256` 返回 400。
- `sampling_seed`：设备 sampler 按 seed、位置与 token id 生成噪声，同一请求同一 seed 可以复现（GPU SGLang 只在
  `--enable-deterministic-inference` 下读 seed）。带 seed 的采样请求同时 `n > 1` 返回 400（n 份会完全相同）。
- 输出 logprobs：top_logprobs 最多 20（与 vLLM 及 OpenAI 的上限一致），更多返回 400；与 CPU FP64 参考的最大绝对差
  5.79e-6（此前在同一代码与镜像上的运行，[results/validation.md](../results/validation.md) 第 7 节）。prompt logprobs（`logprob_start_len` 落在提示内）在两个默认 profile 上支持；`8k-host` 不支持。
- `/v1/completions` 不读模型的 generation_config：没写采样参数的 completions 请求生效 temperature 1.0、top_p 1.0，只有
  `/v1/chat/completions` 套用 generation_config（temperature 1.0、top_p 0.95）。这是 SGLang 本身的行为，GPU 上相同。

### 3.2 返回 HTTP 400 的请求选项（消息写明原因）

验证运行中 `1m` 的 API 错误用例 14 项通过（另 3 项不适用于 `1m`），`8k` 的同一组用例此前在同一代码上通过（[results/validation.md](../results/validation.md) 第 3、7 节）。

| 请求选项 | 本部署 | GPU SGLang 43881a7 |
|---|---|---|
| `top_k` > 256 | 400 "exceeds this Neuron device sampler's filter pool (256 tokens)" | 支持 |
| `top_logprobs` > 20 | 400 "at most 20 top logprobs" | 任意宽度 |
| `token_ids_logprob`（指定 token 的 logprob） | 400 "Arbitrary token-ID logprobs" | 支持 |
| `return_sampling_mask` | 400 | 支持 |
| beam search（`beam_width` > 1） | 400 "Beam search is not supported on Neuron" | 支持 |
| 采样请求带 `sampling_seed` 且 `n > 1` | 400 "would return n identical samples" | 支持（不读 seed） |
| `custom_logit_processor` | 400（SGLang 默认也拒绝；开 `--enable-custom-logit-processor` 后插件仍拒绝） | 开启后支持 |
| `input_embeds` | 400（radix 开时 SGLang 自身拒绝；radix 关时插件拒绝） | radix 关时支持 |
| 权重更新接口（`update_weights_*`） | 400 "not supported by sglang-neuron" | 支持 |
| 文本 profile（`8k-host`）上的图像 / 视频 / 音频 | 400 "serves text only" | — |
| `8k-host` 上带 `sampling_seed` 的采样请求 | 400 "sampling_seed is not applied"（SGLang 自己的 sampler 不按 seed 采样） | 非 deterministic 模式下忽略 seed |
| prompt logprobs（`8k-host`） | 400 | 支持 |
| 与 GPU 相同的 SGLang 自身校验：词表外 token id、`top_k` 0、seed 超出 int64、`logprob_start_len` 为列表、temperature < 0、top_p > 1、max_tokens 超过 context | 400 | 400 |

### 3.3 host 兜底的请求：混合负载的性能代价

- 默认 profile 也接受 penalties（frequency / presence / repetition）、`min_new_tokens`、`logit_bias`、结构化输出
  （json_schema、regex、ebnf、structural_tag）与受约束的 `tool_choice`（required、指定函数）。这些请求的行由 host 用
  SGLang 自己的 sampler 重采，结果与 SGLang CPU sampler 在相同 logits 上逐 token 一致。
- 代价：一步中只要有一行这样的请求，这一步就同步执行（读回该行 logits、TP 组 all_gather 全词表、host 采样）并关闭
  overlap，**同一 batch 的所有请求都要等这一步**。没有这类请求时性能不变：验证运行中 512 / 128、8 并发的 TPOT 兜底开
  51.897 ms、关 51.905 ms，比值 0.9999（[results/validation.md](../results/validation.md) 第 5 节）。
- 混合负载：同一 batch 中有这类请求时，普通请求的 decode 会明显变慢。结构化输出请求另有进入代价：不断有新的结构化输出
  请求进入时，每条新请求从发出到首 token 期间，同 batch 的其他请求几乎不解码（原因尚未定位）。这两项代价的大小本 release
  未在这份代码上测量，后续版本补测并处理。
- 兜底行的随机数：兜底行不用 SGLang 带 seed 的 CUDA 路径，而是按各行的 seed 与位置派生 torch generator。同一请求单独运行
  可以复现，但并发时一步内全部兜底行一起决定随机数，batch 组成不同结果就不同。
- 建议：对延迟敏感的服务，把带 penalties / logit_bias / 结构化输出 / 受约束 tool_choice 的请求放到单独的实例上：可以用
  `8k-host` profile（整机 host sampler，关闭 overlap；它的 decode 性能与这类请求在它上面的混合负载代价本 release 未在
  这份代码上测量），或在设备 sampler 实例上设 `SGLANG_NEURON_HOST_FALLBACK=0`，让这类请求直接返回 400。

### 3.4 retract 之后的 input logprobs

- 被 retract 后重新 prefill 的请求，响应里不带已生成部分的 `input_token_logprobs`（GPU SGLang 会把它们当 input
  logprob 重算）。output token 与 output logprobs 不受影响：验证运行中 `1m` 强制 retract 的 8 条请求与同 batch 对照逐 token
  相同；8k 文本配置上强制 retract 14 次，8 条兜底请求全部 HTTP 200 且结果合法（[results/validation.md](../results/validation.md) 第 3、5 节）。

## 4. 数值上不逐位一致的地方

GPU 上的 SGLang 不开 deterministic 模式时同样不保证下面几项；本移植不提供 deterministic 模式
（`--enable-deterministic-inference`）。

- **批大小**：同一请求在不同并发（batch 形状）下的 temperature 0 输出可能不同。不同 decode 图里同一运算可差 1 个 ulp，
  经 FP8 动态激活量化放大，若干步之后可以改变 argmax。没有行间串扰。同时发送与逐个发送时分叉的条数与位置，本 release
  未在这份代码上测量，后续版本补测。batch 形状相同时可以复现：验证运行中强制 retract 的 8 条请求与同 batch 对照 8/8 逐 token 相同（第 3 节）。
- **前缀缓存命中与冷启动**：命中长度与 GPU SGLang 相同，命中路径读到的 KV 正确。命中请求与同一请求的冷启动只有在计算
  划分相同（命中位置在冷启动的 chunk 边界上，且前缀由同样的 chunk 算出）时才逐位一致；划分不同时 prefill attention 对
  缓存 key 与同 chunk key 的分组不同，greedy 输出可能在若干步后分叉（分叉处的名次与 logit 差
  本 release 未在这份代码上测量，后续版本补测）。此前在同一代码上实测：命中长度 `8k` 140/140、`1m` 40/40 与 GPU SGLang 的规则相同；计算划分
  相同的命中 `8k` 15/15、`1m` 4/4 与冷启动逐位相同，划分不同的 `8k` 13/37、`1m` 0/12 逐位相同（[results/validation.md](../results/validation.md) 第 7 节）。
  后续版本计划让 prefill kernel 按绝对页位置分组。需要逐位可复现时：关闭前缀缓存
  （`--disable-radix-cache`）并固定并发。
- **前缀缓存与投机**：开 MTP（两个默认 profile 都是 k = 3）时 radix 按 GPU SGLang 的 EAGLE bigram key 匹配，共享 c 个
  token 只能匹配 c − 1 个位置，所以 chunk 边界与整段重发的命中比不开投机少一页（例如 2048 → 1920 token），与 GPU 相同。
- **在 prefill 中结束的请求**（max_new_tokens 1、首 token 停止、prefill 中 abort）：插件在插入前释放这类请求最后一个
  chunk 的窗口 KV，GPU SGLang 不释放，所以之后共享该 chunk 中部前缀的请求命中更少。只影响命中长度。
- **MTP（EAGLE k = 3）**：temperature 0 的输出与不开投机的同一请求可能在某个位置之后不同：verify 图（每请求 k + 1 行）与
  普通 decode 图（1 行）的舍入不同，经 FP8 激活量化放大并在长续写中累积。实测（`8k`，256 token）：48 条自然文本中 2 条
  在近似平局（logit 差 0.375）处分叉；作为对照，无投机只把并发从 1 改到 16 时是 3 条（此前在同一代码与镜像上的运行，
  [results/validation.md](../results/validation.md) 第 7 节）。个别 FP8 敏感位置（GPU 的 FP8 路径
  本身对 FP32 的误差就很大的位置）可能在非近似平局处翻转 argmax。投机输出的数值精度与 decode 同级；采样请求的分布与
  无投机一致。需要逐位可复现时关闭投机（`--spec off`）。
- **DFlash（k = 7，只在 `8k`）**：与 MTP 同理；48 条自然文本中 4 条分叉（无投机 c = 16 对
  c = 1 为 3 条；[results/validation.md](../results/validation.md) 第 7 节）；采样分布与无投机一致。DFlash 的 verify 行没有做单独的误差比测量（它的草稿在程序内生成，没有办法注入
  固定草稿），数值上的支持证据来自分叉前被选 token 的 logprob 漂移与无投机同级。
- **FP8**：权重为 FP8（块缩放的线性层；专家由 checkpoint 的 MXFP4 无损转成 FP8），激活按块动态量化为 FP8，KV 为 BF16，
  与官方 H100 部署的精度方案相同。验证运行的全深度比较：设备对 FP32 参考的误差是 GPU 算法 CPU 仿真误差的 q95 1.0684、
  q99 1.0243 倍；FP8 对 BF16 权重的 GSM8K 1,319 题配对差 +0.0023、MMLU-Pro +0.014（[results/validation.md](../results/validation.md) 第 4 节）。
- **KV 池第 0 页**：prefill 的填充行把 K / V 写进第 0 页（不分配给任何请求的保留页）。设备上同一次写入有两组以上填充行时，
  第 0 页本身的内容不可重复（个别槽位是不同组的字节拼起来的）。第 0 页在 attention 中只出现在被屏蔽的位置，所以不影响
  输出（插件的设备测试 `tests/mimo_v2/device/test_kv_page0_masked.py` 检查第 0 页换成不同的有限值时输出逐位相同）；它的确定性
  只靠这层屏蔽保证。

## 5. 投机解码的其他限制

- 带结构化输出的请求在 MTP 下逐行在 host 上验证草稿（语义与 GPU 的 grammar tree 验证相同），这一步整步同步，同 batch
  的普通请求变慢；同时带 grammar 和 penalty（或 min_new_tokens）的请求不起草，每步只出 1 个 token（语义精确；GPU 的
  EAGLE 对所有草稿行施加同一个 penalty，是近似）。
- DFlash 下结构化输出请求不起草，每步只出 1 个 token。
- DFlash 的收益小：c = 1 自然文本输出吞吐只比无投机高约 15%（MTP k = 3 约 36%），vLLM 版 DFlash 为 2.0–2.3 倍。
  此前在同一代码上实测：DFlash 1.146 倍，MTP k = 3 1.356 倍（[results/validation.md](../results/validation.md) 第 7 节）；验证运行中 `8k` DFlash + 多模态的 c = 1
  自然文本输出 34.897 tok/s（第 3 节）。默认用 MTP k = 3。
- 并发达到 17 及以上时暂停起草（与 vLLM 版 `spec_disable_by_batch_size 17` 相同）。
- `1m` 长提示（超过 2048 token，prefill 走序列并行与整页 KV 写入）上，投机与非投机输出的数值一致性**没有冻结的检查判据**：
  这项检查只用 8k 配置的短提示做过。长提示上的精度由全深度数值比较、前缀缓存与 needle 检索覆盖。
- `1m` 长提示 prefill 的整页 KV 写入（序列并行路径）有两个程序：4096 token chunk 的程序在全深度数值比较中（一条 2104 token
  的提示走这个程序）与改动前的写法逐位相同；8192 token chunk 的程序**只有功能性覆盖**（约 1M token 的 needle 检索与 30K / 940K
  needle 负载结果正确；8K–100K token 提示在并发 1–8 下的滑窗池负载请求全部成功），没有逐层的数值比较。

## 6. 性能

与 vLLM Neuron 部署同口径的 benchmark（[results/bench_summary.md](../results/bench_summary.md) 第 4 节）中，已知的差距：

- 长提示的首 token：8K 以上提示的 TTFT 是 vLLM 版的 1.45–2.15 倍（W3–W6），30K 与 940K needle 提示的首次 TTFT 是
  1.63 / 1.38 倍。
- 短提示 TTFT（W1 / W2）1.34 倍；多模态 1.24–1.36 倍。
- decode：单并发 TPOT 已不高于 vLLM 版（0.86–0.93 倍）；并发 4（W2）与 131K 上下文（W6）的 TPOT 是 1.22 / 1.42 倍。
- FP8 prefill：上一版实测 2048 token 的 prefill TTFT 是 BF16 权重同一配置的约 1.52 倍（975.5 对 642.0 ms，
  [results/validation.md](../results/validation.md) 第 6 节）。
- DFlash 吞吐（第 5 节）；host 兜底请求的混合负载代价与结构化输出进入阻塞（第 3.3 节，未在这份代码上测量）。
- 冷启动：第一次启动要编译全部图，`1m` 约 53 分钟（3170 s；vLLM 版 1,853 s）、`8k` 约 51 分钟（3050 s），从 `scripts/serve.sh`
  开始到 ready（[results/bench_summary.md](../results/bench_summary.md) 第 3、4 节）；见 [configuration.md](configuration.md) 第 5 节。
- `8k` 的 prefill chunk 默认是 2048 token；`--chunked-prefill-size` 改为 4096 是可选参数，不是默认，打开前请自行测量（收益与代价见
  [configuration.md](configuration.md) 第 2 节"可选的性能参数（默认关闭）"）。
- 一次调用超过 64 行的 decode attention 拆成多次调用（只影响 DFlash 16 条并发的 verify 图）。

## 7. 不在本版本范围内的功能

下表的功能在启动时被拒绝，或请求返回 HTTP 400，不进入服务，所以没有性能或精度数字；请求级的 400 用例见第 3.2 节。

| 功能 | 参照 | 说明 |
|---|---|---|
| DP attention 与 `--enable-dp-lm-head` | GPU 模型卡命令 | 插件不支持聚合 server 上的 DP attention（启动时拒绝）；不改变输出语义，属于性能与容量手段 |
| `--mm-enable-dp-encoder` | GPU 模型卡命令 | 视觉塔行分片代替（第 2 节） |
| expert placement（专家放置） | vLLM 版 1m profile | 每个 rank 固定 4 个连续专家；放置优化在后续版本 |
| 视频音轨（video_audio） | GPU 只在 EPD 路径 | 带音轨的视频返回 400；vLLM 版也不支持 |
| PD 分离、流水线并行（PP）、prefill 上下文并行（zigzag）、EPD（分离式 encoder） | GPU | 单机部署范围外；启动时拒绝 |
| HiCache | GPU | 插件的 host pool 与 hybrid SWA 冲突，启动时拒绝 |
| LoRA、mixed chunk、embedding 模型、return_hidden_states / routed experts 返回 | GPU | 启动时拒绝 |
| deterministic 模式 | GPU | 范围外；设备 sampler 的 seed 本身可复现（第 3.1 节） |
| 权重更新接口 | GPU | 权重一次装进编译图，接口返回 400 |
| `/v1/audio/transcriptions` 的 MiMo ASR adapter | GPU（只对 MiMoV2ASR 架构） | 本模型的架构不是 MiMoV2ASR；ASR 用 chat 接口的音频输入 |
| vLLM 的 `--prefix-cache-retention-interval` | vLLM 版 | 前缀缓存按 GPU SGLang 的 radix 与 hybrid SWA radix 语义 |
| top-p 全词表 | GPU | 降级为 top 256 候选池（第 3.1 节），与 vLLM 版相同 |
| vLLM 的 `8k_torch` profile | vLLM 版 | 只提供 `1m`、`8k` 与 `8k-host` |
| vLLM 的 `1m_c4` profile | vLLM 版 | 改 `--max-running-requests` 会改编译图，需要冷编译并重新测 HBM |

## 8. 发布前部署演练的范围

发布前按本 repo 的 README 与 `scripts/` 在一台 trn2.48xlarge 上做过从零部署演练：与其他数据隔离的新目录、空的编译缓存、
重新下载并核对权重、`scripts/setup.sh --pull --no-cache` 重新构建镜像，两个默认 profile 依次 serve → wait_ready →
smoke_test → api_tests → stop。演练的限制：

- 演练与开发用的是同一台实例：官方基础镜像的层本地已有（按 digest 拉取时只做了校验），没有在全新实例上从零拉取。
- 演练时这一版还没有推送到 GitHub，repo 是同一内容的本地副本（复制到演练目录，检出同一 commit，工作区干净），代替 README
  第 1 步的 `git clone`。
- 权重目录：`HF_HOME` 指向此前一次演练用过的目录（不在新目录里）；`scripts/download_weights.sh` 在其中按固定 revision 重新获取
  154 个文件，并逐个核对大小与 sha256。
- `scripts/check_host.sh` 在设备与主机内存空闲时运行一次（它要求 16 个空闲设备与 1.5 TB 可用内存）。
- 启动 server 之前没有另做主机内存规整（[troubleshooting.md](troubleshooting.md) 第 10 节的做法）；演练中没有遇到那一节的
  故障（NRT 初始化失败、内核日志 page allocation failure）。
