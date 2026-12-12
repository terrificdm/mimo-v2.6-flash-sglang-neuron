# 设计说明

本文说明 MiMo-V2.6-Flash 在 sglang-neuron 上是怎么跑起来的，以及精度是怎么核对的。代码在
[patches/sglang-neuron/](../patches/sglang-neuron/)（相对 sglang-neuron `4e24326` 的 4 个 patch），文件清单见
[development.md](development.md)。

## 1. 软件栈

| 层 | 内容 |
|---|---|
| 主机 | trn2.48xlarge，Neuron DLAMI（Ubuntu 24.04，Neuron SDK 2.33.1），Neuron 驱动 2.31.8 |
| 容器 | 官方镜像 `public.ecr.aws/neuron/pytorch-inference-sglang-neuron`（按 digest 固定：SGLang 43881a7、Neuron SDK 2.33.0、Python 3.14、自带的 sglang-neuron 插件），加 openai 2.8.0、torchaudio 2.11.1、decord 0.6.0 三个 PyPI 包（[docker/Dockerfile](../docker/Dockerfile)） |
| 插件 | sglang-neuron `4e24326` + 本 repo 的 patch（tree 995208da），容器启动时以可编辑方式安装，覆盖镜像自带的插件 |
| SGLang | 镜像自带的 43881a7，不改源码；插件通过 SGLang 的平台插件机制接入，个别行为差异用运行时 hook 处理，每个 hook 启动时核对被 hook 函数的源码 |
| 权重 | Hugging Face 上 XiaomiMiMo/MiMo-V2.6-Flash-MOPD 的固定 revision，原样使用，不做转换 |

## 2. 并行与图

- TP64 × EP64：64 个逻辑 NeuronCore（LNC = 2）。注意力与 dense 层按 TP 切分，256 个专家按 EP 每个 rank 固定 4 个
  连续专家。
- 每个 prefill chunk 大小和每个 decode 批大小各编译一张图（`1m`：prefill 512–8192、decode 1–8 行；`8k`：prefill
  512–2048、decode 1–32 行），加上 encoder 图族与投机的 verify / draft 图；一步只跑一张编译好的图（不支持 mixed chunk）。
- KV cache 为 BF16，page 128。48 层中 39 层是滑窗注意力，SGLang 的 hybrid SWA 内存池把它们的 KV 放在单独的滑窗池里
  （`--swa-full-tokens-ratio`），前缀缓存在 hybrid SWA radix 模式下对两类层都能命中。
- 注意力用 MiMo 专用的 NKI kernel（分页 prefill 与 decode），MoE 专家与 FP8 块 GEMM 也有 NKI kernel。

## 3. 精度方案

与官方 H100 部署相同：

- 线性层权重为 FP8（E4M3，128 × 128 块缩放），激活按块动态量化为 FP8（W8A8）；第 0 层的 dense MLP 与 qkv 投影同样处理。
- 专家权重由 checkpoint 的 MXFP4 无损转成 FP8（每个输出行一个 2 的幂 scale，全部张量逐元素精确，没有回退）。
- KV 与注意力计算为 BF16；router（sigmoid 打分、top-8）按 GPU 的数据类型路径计算，专家输出在 FP32 中累加。
- RoPE：每个 theta 一张 cos / sin 表，numpy FP64 计算后舍入，启动时独立核对（[configuration.md](configuration.md) 第 7 节）。

## 4. 采样

- 设备 sampler（`topk_topp`）在图内完成 temperature、top-k、top-p、min-p 与随机数：先取全局 top 256 的候选池，再在池内
  采样；greedy 的平局按 BF16 值、小 token id 优先（与 GPU 上 torch.argmax 相同）。top logprobs 宽度（20）与 prompt
  logprobs 编进图里。
- 设备 sampler 做不了的请求选项（penalties、min_new_tokens、logit_bias、语法约束）由 host 兜底：插件读回这些行的 logits
  （TP 组 all_gather 全词表），在 host 上用 SGLang 自己的 sampler 重采，这一步同步执行（[limitations.md](limitations.md)
  第 3.3 节）。
- `8k-host` profile 让整机都用 SGLang 的 host sampler。

## 5. 投机解码

- MTP：checkpoint 的 3 个 MTP 层作为 EAGLE 草稿，插件的 speculative worker 支持 SGLang 的 overlap 调度；verify 每请求
  k + 1 行。带语法约束的请求在 host 上逐行验证草稿。
- DFlash：5 层草稿模型（从 target 的第 0、11、23、35、47 层捕获隐状态），与 target 在同一程序里生成草稿，k = 7。
- 并发 ≥ 17 时暂停起草。详见 [speculative-decoding.md](speculative-decoding.md)。

## 6. 多模态

- 视觉塔与两个音频塔（音频 tokenizer 的 RVQ 与音频 patch encoder）都在设备上运行。塔的 matmul 权重按 TP 行分片、在图内
  all_gather（vLLM 版的做法）。
- 图像、视频（decord 解码）与音频（torchaudio 的 log-mel 与重采样）在 host 上用 SGLang 原生的处理器预处理；encoder 输出
  放进设备上的 encoder cache（512 行一块），prefill 时按位置注入。
- 带音轨的视频返回 400；单个媒体与每个 chunk 窗口的媒体总量有上限（[limitations.md](limitations.md) 第 2 节）。

## 7. 精度核对

开发过程中做过的核对。本 release 发布前在本 release 的代码（tree 995208da）上重跑了这些核对（此前已在同一代码上独立
复核过的项目没有重复）；下面的数字取自这些运行，逐项的来源见 [results/validation.md](../results/validation.md) 第 3、4、7 节。

- 设备与 FP32 参考、GPU 算法的 CPU 仿真（同一权重）在 48 层上逐层比较：误差比 q95 1.07、q99 1.02（1.0 = 与 GPU 仿真
  同样接近 FP32）；router top-8 选择与参考不同 0 / 240,687。
- FP8 对 BF16 权重：GSM8K 1319 题配对差 +0.0023、MMLU-Pro +0.014（都不低于负一个配对标准误）。
- 默认 profile 下 GSM8K-200 0.98、MMLU-200 0.78（0-shot，greedy，thinking 关），6 条长文本连贯性检查 6/6。
- 多模态：encoder 输出 15 项与 FP32 的误差比 0.58–1.11（≤ 1.2）；测试媒体问答 8/8；LibriSpeech 280 句 ASR 词错误率
  2.168%（GPU 同一处理路径 2.045%）。
- 长上下文：约 1M token 的 needle 3/3，32K 与 128K 各 20/20；920K token 长请求与 7 条短请求并发 8/8。
- 服务层：chat / completions 的默认采样参数与 GPU 逐项相同；采样分布的总变差检验通过；logprobs 与 CPU FP64 的最大绝对差
  5.79e-6；结构化输出 json_schema 100、regex 50、ebnf 20 与受约束 tool_choice 30 全部合法。

benchmark、启动时长、HBM、主机内存的测量也在 [results/](../results/)。

## 8. 与 vLLM Neuron 部署的不同

| 项 | 本部署（SGLang） | vLLM Neuron 部署（PyTorch native） |
|---|---|---|
| 运行环境 | 官方 SGLang Neuron 镜像 + 3 个 PyPI 包，容器内可编辑安装插件 | DLAMI 的 vLLM venv 复制成新 venv |
| 1m KV 池 | 1,114,112 token | 1,234,784 token |
| 专家放置 | 每 rank 固定 4 个连续专家 | 静态放置 + 热点专家 prefill 副本 |
| 前缀缓存 | SGLang radix + hybrid SWA radix 语义 | vLLM prefix caching + retention interval |
| top-p 池 | top 256 | top 256 |
| 结构化输出等 | 设备 sampler + host 兜底（整步同步） | host 兜底 |
| DFlash | 8k 可选，收益约 1.15 倍 | 2.0–2.3 倍 |
| 冷启动 | `1m` 约 1.5 小时 | 约 31 分钟 |
