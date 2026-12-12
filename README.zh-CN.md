# 教程：用 SGLang 在 AWS Trainium（sglang-neuron）上部署 MiMo-V2.6-Flash-MOPD

[English](README.md)

本教程在一台 AWS **trn2.48xlarge** 上用 [SGLang](https://github.com/sgl-project/sglang) 与
[sglang-neuron](https://github.com/sgl-project/sglang-neuron) 插件部署
[XiaomiMiMo/MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)：一个 server 同时提供 1M token
上下文、图像 / 视频 / 音频输入、前缀缓存和 MTP 投机解码。模型支持是 [patches/](patches/) 里对 sglang-neuron 的一组 patch；
server 运行在官方 SGLang Neuron 容器镜像（按 digest 固定）加三个 PyPI 包上；直接使用原始 checkpoint，不做转换。

流程：启动实例 → 拉镜像、给 sglang-neuron 打 patch、构建服务镜像 → 下载权重 → 启动 server → 发请求 → 测试 → benchmark。

这个版本的目标是完整、可用的部署；性能优化在后续版本（[最后一节](#后续性能优化方向stay-tuned)）。

## 目录

- [概览](#概览)
- [前提条件](#前提条件)
- [第 1 步：安装软件](#第-1-步安装软件)
- [第 2 步：下载权重](#第-2-步下载权重)
- [第 3 步：启动 server](#第-3-步启动-server)
- [第 4 步：发请求](#第-4-步发请求)
- [第 5 步：冒烟测试与 API 测试](#第-5-步冒烟测试与-api-测试)
- [第 6 步：benchmark](#第-6-步benchmark)
- [重启与恢复](#重启与恢复)
- [其他配置](#其他配置)
- [精度](#精度)
- [限制](#限制)
- [故障排查](#故障排查)
- [repo 结构](#repo-结构)
- [相关资源](#相关资源)
- [许可证](#许可证)
- [后续性能优化方向（stay tuned）](#后续性能优化方向stay-tuned)

## 概览

默认配置（`1m` profile，MTP k = 3）提供：

- **1M 上下文**（1,048,576 token）：FP8 权重（块缩放的 FP8 线性层；专家由 checkpoint 的 MXFP4 无损转成 FP8）、FP8 动态
  激活量化、BF16 KV cache，与官方 H100 部署的精度方案相同。
- 同一个 server 支持**图像、视频和音频**；视觉塔和两个音频塔在 Trainium 上运行。
- **前缀缓存**（SGLang 的 radix cache，滑窗注意力层也能命中）。
- **MTP 投机解码**：使用 checkpoint 的 3 个 MTP 层（EAGLE，k = 3）；另可选 DFlash（`8k`）或不投机。
- 最多 **8 个并发请求**；用 SGLang 的 `mimo` 解析器支持思考与工具调用；结构化输出（JSON schema、regex、EBNF）；OpenAI 的
  chat / completions / responses 接口与 SGLang 原生的 `/generate`；logprobs（最多 20 个候选）与 prompt logprobs。
- 另有 `8k` profile（8K 上下文、32 个并发请求、功能相同，可选 DFlash）和纯文本的 `8k-host` profile。

本 release 的实测结果（benchmark、启动时长、HBM、主机内存）：[results/](results/)。

## 前提条件

**实例**

- 一台 **trn2.48xlarge**（16 个 Trainium2 设备，LNC = 2 时 64 个逻辑 NeuronCore，每个逻辑核 24 GiB HBM，2 TB 主机内存），
  EC2 Capacity Block for ML 或按需容量均可。
- 安全组只开放入站 **SSH**。server 只监听实例的 `127.0.0.1:30000`，用 `ssh -L 30000:127.0.0.1:30000 ...` 访问。
- 根卷至少 512 GB：Docker 的镜像放在根卷上（基础镜像约 41 GB）。权重、源码与编译缓存放在本地 NVMe 盘上（见下文）。

**AMI**：Neuron 多框架 DLAMI，**Neuron SDK 2.33.1**，Ubuntu 24.04（验证所用：
`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1`，Neuron 驱动 2.31.8）。在你的 Region 里查 AMI ID：

```bash
aws ec2 describe-images --region <region> --owners amazon \
  --filters "Name=name,Values=Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1*" \
  --query 'sort_by(Images, &CreationDate)[-1].[ImageId, Name]' --output text
```

DLAMI 自带 Neuron 驱动、`neuron-ls` / `neuron-monitor` 与 Docker。当前用户要能运行 `docker`
（`sudo usermod -aG docker $USER`，然后重新登录）。

> [!IMPORTANT]
> 只在下面这些版本上验证过：
>
> | 组件 | 版本 |
> |---|---|
> | 基础容器镜像 | `public.ecr.aws/neuron/pytorch-inference-sglang-neuron`，digest 见 [sources.lock.json](sources.lock.json)（tag `v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04`） |
> | SGLang | 43881a7（镜像自带，不修改） |
> | sglang-neuron | `4e24326` + 本 repo 的 4 个 patch（tree `995208da`） |
> | 容器内的 Neuron SDK | 2.33.0 |
> | 主机 | DLAMI Neuron SDK 2.33.1，Ubuntu 24.04，Neuron 驱动 2.31.8 |
>
> 不要在服务镜像里增加或升级软件包。

**磁盘**：权重 178 GB + 每个启动过的配置的编译缓存 + 日志。用 4 块实例存储 NVMe 组 RAID 0（约 6.9 TiB；设备名用 `lsblk`
确认）：

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=4 /dev/nvme1n1 /dev/nvme2n1 /dev/nvme3n1 /dev/nvme4n1
sudo mkfs.xfs /dev/md0
sudo mkdir -p /mnt/nvme && sudo mount -o noatime /dev/md0 /mnt/nvme && sudo chown "$USER:$USER" /mnt/nvme
mkdir -p /mnt/nvme/mimo-sglang
```

> [!WARNING]
> 实例停止后实例存储上的数据会丢失。重启（reboot）之后：
> `sudo mdadm --assemble --scan && sudo mount -o noatime /dev/md0 /mnt/nvme`。

所有脚本都把文件放在 `MIMO_ROOT` 下（默认 `/mnt/nvme/mimo-sglang`）；要用本地盘上的其他目录，先 export 它。路径与默认值见
[scripts/env.sh](scripts/env.sh)。

## 第 1 步：安装软件

```bash
cd /mnt/nvme/mimo-sglang
git clone https://github.com/terrificdm/mimo-v2.6-flash-sglang-neuron.git
cd mimo-v2.6-flash-sglang-neuron
bash scripts/check_host.sh      # 只读：实例类型、驱动、16 个空闲设备、Docker、内存、磁盘
bash scripts/setup.sh           # 拉基础镜像、克隆并给 sglang-neuron 打 patch、构建服务镜像
```

- `check_host.sh` 最后一行是 `all checks passed`。
- `setup.sh` 依次运行三个脚本（也可以单独运行）：
  - `pull_image.sh` 按 digest 拉基础镜像（约 41 GB）并核对 digest；
  - `setup_source.sh` 克隆 sgl-project/sglang-neuron，checkout `4e24326`，按 [sources.lock.json](sources.lock.json) 核对每个
    patch 的 sha256，用 `git am` 依次打上 4 个 patch，要求得到的 tree 等于 `995208da539cb1e3f013139fda80b6b564e759a9`；
  - `build_image.sh` 用 [docker/Dockerfile](docker/Dockerfile) 构建 `mimo-sglang-neuron:openai-2.8.0-mm`：基础镜像加
    `openai==2.8.0`（`/v1/responses` 需要）、`torchaudio==2.11.1`（音频）与 `decord==0.6.0`（视频），都用
    `--no-deps --require-hashes` 安装；再核对镜像里的版本，并把镜像 Id 记在 `$MIMO_ROOT/run/image.json`。
- 最后一行是 `setup done`。主机上不安装任何东西；打了 patch 的 sglang-neuron 在每次启动 server 时以可编辑方式装进容器。

## 第 2 步：下载权重

```bash
tmux new -d -s download "bash scripts/download_weights.sh > /mnt/nvme/mimo-sglang/download.log 2>&1"
tail -f /mnt/nvme/mimo-sglang/download.log      # 最后一行是 "weights ready: ..."；失败时退出码 3
```

178 GB，154 个文件，revision `b12f5573350bb1704513fcf119fca48e498b0423`，下载到 `$MIMO_ROOT/hf`。权重是公开的，不需要
token。下载在服务镜像里以当前用户运行 `huggingface_hub`；之后按 [weights.lock.json](weights.lock.json) 逐个核对文件大小与
sha256。中断后重跑同一条命令会续传。checkpoint 必须包含 `audio_tokenizer/`（音频塔）与 `dflash/`（DFlash 草稿），脚本会
检查。

## 第 3 步：启动 server

```bash
bash scripts/serve.sh            # profile 1m，MTP k = 3；启动容器 "mimo-sglang" 后返回
bash scripts/wait_ready.sh       # 每 5 分钟打印一次最后一行日志；最后一行是 "ready ..."
```

**时间**：一个配置第一次启动要编译全部图（每个 prefill chunk 大小、每个 decode 批大小各一张，加上 encoder 与投机的图，
64 个 rank 并行），`1m` 约 **1.5 小时**，`8k` 约 1 小时 15 分钟。之后同一配置的启动从编译缓存加载，`1m` 约 1 小时、`8k`
约 50–60 分钟，主要是把权重装到 64 个核上和 SGLang 的 warmup（实测见 [results/validation.md](results/validation.md) 第 1 节）。日志在 `$MIMO_ROOT/logs/serve-latest.log`；ready 指 SGLang
打印了 "The server is fired up and ready to roll!" 且 `/v1/models` 有响应。

`scripts/serve.sh` 从 [config/serve_args.json](config/serve_args.json) 渲染启动命令（`--dry-run` 只打印）。`1m` profile、
MTP k = 3 的服务端环境与命令是：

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

请用 `scripts/serve.sh` 而不是手敲这条命令：它还负责以插件需要的设备与挂载运行容器、在容器里安装打了 patch 的插件、为每个
配置用单独的编译缓存目录、检查 NeuronCore 是否空闲与主机内存是否足够，并启动主机内存看门狗
（[详情](docs/configuration.md#3-容器与路径)）。

| 参数 | 作用 |
|---|---|
| `--tp-size 64 --ep-size 64` | 用满 64 个逻辑核；256 个专家分到 64 个 rank |
| `--context-length 1048576`、`--chunked-prefill-size 8192` | 1M 上下文；长提示按 8192 token 一个 chunk 做 prefill |
| `--max-running-requests 8`、`--max-total-tokens 1114112` | 最多 8 个并发请求，共享 1,114,112 token 的 KV 池 |
| `--swa-full-tokens-ratio 0.035` | 39 个滑窗层的 KV 池：38,912 token，是 8 条开 MTP 的请求所需的 1.57 倍 |
| `--mem-fraction-static 0.65`、`--page-size 128` | 编译图所对应的内存划分与 KV 页大小 |
| `--enable-multimodal` | 图像、视频、音频输入（不带 `--skip-server-warmup`：运行 SGLang 的 warmup） |
| `--speculative-algorithm EAGLE ...` | 用 3 个 MTP 层做投机解码，k = 3（[选项](docs/speculative-decoding.md)） |
| `--reasoning-parser mimo --tool-call-parser mimo` | 思考与工具调用放进 OpenAI 响应的对应字段 |
| `SGLANG_NEURON_SAMPLER=topk_topp` | 在设备上采样（temperature、top-k、top-p、min-p、seed） |
| `SGLANG_NEURON_MAX_TOP_LOGPROBS=20`、`SGLANG_NEURON_MIMO_PROMPT_LP=20` | 最多 20 个 top logprobs；prompt logprobs |
| `SGLANG_NEURON_HYBRID_SWA_RADIX=1` | 前缀缓存也覆盖滑窗层 |
| `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400` | 必须设置：不设时第一次启动可能耗尽主机内存（[原因](#故障排查)） |

停止 server：`bash scripts/stop.sh`。

> [!CAUTION]
> server **没有鉴权**。保持 `--host 127.0.0.1`；其他机器需要访问时，在前面加一个带鉴权的代理。

## 第 4 步：发请求

SGLang 用 checkpoint 路径作为模型名，从 `/v1/models` 读取。思考默认开（回复先填 `reasoning_content`，再填 `content`）。

```bash
MODEL=$(curl -s http://127.0.0.1:30000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -s http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "'"$MODEL"'", "max_tokens": 2048, "temperature": 1.0, "top_p": 0.95,
  "messages": [{"role": "user", "content": "用三句话介绍一下长城。"}]}'
```

关闭思考：加 `"chat_template_kwargs": {"enable_thinking": false}`。流式：加 `"stream": true`。

[scripts/api_tests/ask.py](scripts/api_tests/ask.py) 是一个只用标准库的流式客户端，把本地的图像 / 视频 / 音频文件以
base64 data URL 发送：

```bash
python3 scripts/api_tests/ask.py "17×23 等于多少？"
python3 scripts/api_tests/ask.py --no-think --image assets/number_739.png "图里写的是什么数字？"
python3 scripts/api_tests/ask.py --no-think --video assets/digits_1234.mp4 "视频里依次出现了哪些数字？"
python3 scripts/api_tests/ask.py --no-think --audio assets/audio/jfk.wav "把这段音频逐字转写出来。"
```

它依次打印 `思考`、`回答`、`[结束原因]`、`[用量]` 与 `[首字时间]`。

工具调用（OpenAI 格式，`"tools": [...]`）、结构化输出（带 JSON schema 的 `response_format`，或 SGLang 的 `regex` / `ebnf`
字段）、`/v1/completions`、`/v1/responses` 与 SGLang 的 `/generate` 的用法与其他 SGLang server 相同。

在自己的电脑上，用 SSH 转发端口后，任何兼容 OpenAI 的客户端都可以使用：

```bash
ssh -i <你的 SSH 密钥文件> -N -L 30000:127.0.0.1:30000 ubuntu@<实例的公网 DNS 或 IP>     # 保持打开
```

```python
# pip install openai
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")   # server 不检查 key
model = client.models.list().data[0].id
r = client.chat.completions.create(
    model=model, max_tokens=2048, temperature=1.0, top_p=0.95,
    messages=[{"role": "user", "content": "用三句话介绍一下长城。"}])
print(getattr(r.choices[0].message, "reasoning_content", None))   # 思考（SGLang 的扩展字段）
print(r.choices[0].message.content)                              # 回答
```

## 第 5 步：冒烟测试与 API 测试

```bash
bash scripts/smoke_test.sh       # 13 项，约 1 分钟
bash scripts/api_tests.sh        # 36 项，几分钟
```

- `smoke_test.sh`：模型列表、英文 / 中文 / 算术对话、completions、流式、思考、工具调用、JSON schema、4 个并发请求、图像、
  视频与音频。期望结果：`smoke: 13 pass, 0 fail`（`8k-host`：10 项，不含媒体）。
- `api_tests.sh`：SGLang 的 `/generate`（含流式）、思考开 / 关与流式 / 非流式、工具调用（多个工具、流式、`required`、
  指定函数）、regex / EBNF / JSON schema 输出、采样参数、seed、`n=2`、penalties、logprobs、prompt logprobs、
  `/v1/responses`、设备 sampler 拒绝的请求选项（HTTP 400 并写明原因）、`assets/` 里的每个文件，最后一个请求确认 server
  仍在服务。期望按当前运行的 profile 确定。期望结果：`api_tests: N pass, 0 fail`。
- 结果：`$MIMO_ROOT/results/{smoke,api_tests}-<profile>-<spec>.{json,md}`。

## 第 6 步：benchmark

```bash
bash scripts/run_bench.sh        # 1m：随机负载、30K / 940K needle 提示、媒体、自然文本、GSM8K / MMLU
```

[scripts/run_bench.sh](scripts/run_bench.sh) 采用同一模型 vLLM Neuron 部署的负载（长度、并发、条数与 seed 相同），数字
可以直接比较：

| 项 | 负载 |
|---|---|
| 1 | 随机 512 输入 / 128 输出，并发 1（8 条）与 4（16 条） |
| 2 | 随机 8192 / 512，并发 1（4 条）与 4（8 条）—— 只在 `1m` |
| 3 | 随机 32768 / 256 与 131072 / 128，并发 1 —— 只在 `1m` |
| 4 | 30K 与约 940K token 的 needle 提示：首次请求、相同的重复（前缀缓存命中）、追加一轮 —— 只在 `1m` |
| 5 | 图像 / 视频 / 音频请求（`assets/`），各 3 次 |
| 6 | 32 条自然文本，并发 1（投机解码的效果在这里体现） |
| 7 | GSM8K 与 MMLU 各 200 题，0-shot，greedy |

随机负载在 server 容器里运行 SGLang 的 `bench_serving`（`--backend sglang --dataset-name random-ids --tokenize-prompt
--random-range-ratio 1 --flush-cache`）：直接发送随机 token id，prefill 长度等于指定长度；每次运行之前清空前缀缓存，重复
之间没有前缀命中；不需要下载数据集。随机 token 是投机解码最差的情况。`ITEMS="1 6"` 只跑部分项，`REPEATS=3` 把每个随机负载重复
3 次。输出：`$MIMO_ROOT/results/bench/<profile>-<spec>-<时间>/summary.md`。本 release 的结果：[results/](results/)。

## 重启与恢复

| 情况 | 还剩什么 | 怎么做 |
|---|---|---|
| server 停止（`scripts/stop.sh`）或崩溃 | 全部 | 再运行 `bash scripts/serve.sh`；从缓存启动约 1 小时 |
| 实例重启（reboot） | NVMe RAID 上的数据（未挂载）和根卷上的 Docker 镜像 | 重新组装并挂载 RAID，然后 `bash scripts/serve.sh` |
| 实例停止再启动，或换了实例（例如 Capacity Block 结束） | 只有保留下来的根卷；实例存储已清空 | 重新组 RAID，重做第 1–3 步，包括下载和第一次编译 |
| 换 profile 或投机选项 | 其他配置的缓存 | `bash scripts/stop.sh`，然后 `bash scripts/serve.sh --profile ... --spec ...`；新组合第一次启动要编译它的图 |

想在新实例上省掉下载：事先把 `$MIMO_ROOT/hf` 复制到持久存储（EBS 或 S3），第 2 步之前放回；`scripts/download_weights.sh`
这时只做核对。在另一台实例上复用编译缓存没有验证过。

磁盘：`$MIMO_ROOT/cache/<镜像 tag>/<插件 tree>/<profile>-<spec>` 属于一个配置（删掉后该配置下次启动重新编译）；代码改变后
旧 tree 的目录不再使用。没有 server 运行时，`$MIMO_ROOT/logs`、`results` 与 `work` 可以随时删除。

## 其他配置

[config/serve_args.json](config/serve_args.json) 有三个 profile：

| profile | 上下文 | 并发请求 | 多模态 | 投机选项 | 说明 |
|---|---|---|---|---|---|
| `1m`（默认） | 1M | 8 | 是 | `mtp3`（默认）、`off` | 推荐 |
| `8k` | 8K | 32 | 是 | `mtp3`（默认）、`mtp2`、`mtp1`、`dflash`、`off` | 大量短请求 |
| `8k-host` | 8K | 32 | 否 | `off` | 所有请求都用 SGLang 自己的 sampler |

```bash
bash scripts/serve.sh --profile 8k                  # --spec mtp3 | mtp2 | mtp1 | dflash | off
```

评测、回归测试或数据生成需要逐位可复现的 greedy 输出时用 `--spec off`。每个新的（profile，选项）组合第一次启动都要编译
自己的图。详见 [docs/configuration.md](docs/configuration.md)、[docs/speculative-decoding.md](docs/speculative-decoding.md)。

## 精度

在本 release 的代码及其开发过程中，对照 FP32 参考、同一权重下 GPU 算法的 CPU 仿真以及 GPU 上的 SGLang 做过核对
（[设计说明](docs/design-notes.md#7-精度核对)）：

- 48 层逐层与 FP32 的误差在 GPU 仿真自身误差之内（误差比 q95 1.07、q99 1.02）；router 的 top-8 选择与参考相同
  （240,687 个中不同 0 个）。
- FP8 对 BF16 权重：GSM8K（1,319 题）配对差 +0.0023，MMLU-Pro +0.014。
- 默认 profile：GSM8K-200 0.98，MMLU-200 0.78（0-shot，greedy，思考关）。
- 音频：LibriSpeech test-clean 280 句的词错误率 2.168%（GPU 上同一音频处理路径为 2.045%）。
- 长上下文：约 1M token 的 needle 检索 3/3，32K 与 128K 各 20/20。

本 release 的测量结果与来源见 [results/](results/)（精度：[results/validation.md](results/validation.md) 第 3、4、7 节）。

## 限制

详见 [docs/limitations.md](docs/limitations.md)。

- 只在上面列出的版本上验证过（容器内 Neuron SDK 2.33.0，主机 2.33.1）。
- `1m`：KV 池 1,114,112 token（vLLM Neuron 部署为 1,234,784）；服务期每核 HBM 余量约 2.49 GiB，低于 2.5 GiB 预警线——
  不要增大 KV 池、并发或 encoder cache。
- 带 penalties、`logit_bias`、`min_new_tokens`、结构化输出或受约束 `tool_choice` 的请求由 host 兜底服务，那一步整个 batch
  都要等。
- top-k / top-p 在 top 256 个 token 内计算；`top_k` > 256、超过 20 个 top logprobs、`token_ids_logprob`、beam search，
  以及带 seed 的采样请求同时 `n > 1`，返回 HTTP 400。
- 开 MTP / DFlash、改变并发或命中前缀缓存时，greedy 输出与不投机的冷启动不逐位一致（与不开 deterministic 模式的 GPU
  SGLang 一样）。
- 单个媒体在 `1m` 上最多 114,688 个 token（`8k` 8,192），一个 prefill chunk 里的媒体共享 encoder cache 预算；带音轨的
  视频返回 HTTP 400。
- 第一次启动约 1.5 小时；权重与编译缓存在实例存储上。

## 故障排查

更多情况见 [docs/troubleshooting.md](docs/troubleshooting.md)。

- **一小时后还没 ready**：第一次启动在编译；看 `scripts/wait_ready.sh` 的输出。
- **第一次启动时主机内存耗尽（SSH 卡住、看门狗停掉容器）**：服务端环境缺少 `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=14400`。
  不设时 NEFF 缓存锁在 1200 s 后超时，而大的图还在编译，其余 63 个 rank 打破这个锁（日志 `breaking stale lock ...
  timeout_seconds=1200`）并重新编译同一张图，主机内存几分钟内急剧上涨直到耗尽。保持 `config/serve_args.json`
  里的设置。
- **启动时报 RoPE 表核对失败**：插件用独立计算核对 cos / sin 表，有值不对就拒绝启动（数学库的错误值会让长上下文输出悄悄
  变差）。再启动一次（`scripts/stop.sh`、`scripts/serve.sh`）；仍失败时检查镜像与主机
  （[详情](docs/troubleshooting.md#1-启动时-rope-自检报错)）。不要关闭这个检查。
- **报 `Failed to initialize Neuron Runtime`，内核日志有 `page allocation failure`**：主机内存碎片化（大部分内存被页缓存
  占用）。先用 `sudo sh -c 'echo 1 > /proc/sys/vm/compact_memory'` 做内存规整（不丢页缓存，不改数据），再重启服务
  （[详情](docs/troubleshooting.md#10-failed-to-initialize-neuron-runtime内核日志有-page-allocation-failure)）。
- **`/v1/responses` 返回 404**：用了基础镜像，而不是 `scripts/build_image.sh` 构建的镜像。
- **HTTP 400，消息含 `encoder cache limit`**：单个媒体或一个 chunk 里的媒体太大；减少媒体、缩小媒体，或在媒体之间加文本。
- **只有思考、没有回答**：调大 `max_tokens` 或关闭思考。
- **重启后 `/mnt/nvme` 是空的**：重新组装 RAID（实例停止再启动后数据已经没有了）。

## repo 结构

| 路径 | 内容 |
|---|---|
| [patches/sglang-neuron/](patches/sglang-neuron/) | 模型支持：sglang-neuron `4e24326` 之上的 4 个 patch |
| [sources.lock.json](sources.lock.json) | sglang-neuron 基线 commit、patch 的 sha256、期望 tree；基础镜像 digest；PyPI 包 |
| [docker/Dockerfile](docker/Dockerfile) | 服务镜像 |
| [weights.lock.json](weights.lock.json) | 固定 checkpoint 的 154 个文件及其大小与 sha256 |
| [config/serve_args.json](config/serve_args.json) | 全部 profile 与投机选项 |
| [scripts/](scripts/) | 主机检查、安装、权重、启动 / 等待 / 停止、冒烟测试、API 测试、benchmark；`scripts/api_tests/` 是 HTTP 客户端，`scripts/dev/` 是发布前检查 |
| [assets/](assets/)、[data/](data/) | 测试媒体与期望答案；自然文本提示；GSM8K / MMLU 题目 |
| [docs/](docs/) | 配置、设计说明、投机解码、限制、故障排查、开发 |
| [results/](results/) | 本 release 的实测结果 |

每个文件的说明见 [docs/development.md](docs/development.md)。

## 相关资源

- [Hugging Face 上的 XiaomiMiMo/MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)
- [sgl-project/sglang](https://github.com/sgl-project/sglang)、[sgl-project/sglang-neuron](https://github.com/sgl-project/sglang-neuron)
- [mimo-v2.6-flash-vllm-neuron-pytorch-native](https://github.com/terrificdm/mimo-v2.6-flash-vllm-neuron-pytorch-native)：
  用 vLLM 与 vllm-neuron 部署同一模型；差异见[设计说明](docs/design-notes.md#8-与-vllm-neuron-部署的不同)
- [Neuron 多框架 DLAMI（2.33.1）](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/setup/multiframework-dlami.html)

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。模型权重由小米以 MIT 许可证发布，不包含在本 repo 中。第三方来源列在 [NOTICE](NOTICE)。

## 后续性能优化方向（stay tuned）

这个版本的目标是完整、可用的部署，实测数字见 [results/](results/)。后续版本做性能优化。下面是候选方向，不附预估数字：每一项
都先实测并核对精度，再决定是否保留。

- **MoE decode 只读被选中的专家**：decode batch 小时，专家 kernel 只处理至少被一行选中的本地专家，不再遍历全部本地专家。
- **FP8 prefill block GEMM kernel**：给 prefill 图中 FP8 块缩放的线性层写 NKI kernel。
- **decode attention 读 KV 的方式**：一次 kernel 调用处理多少行，长上下文怎样分段。
- **prefill bucket、decode 批档位与 prefill 序列并行**：按 profile 调整 prefill chunk 的 bucket 与 decode 批大小档位（少编译
  一些图）；prefill 的 norm、残差与路由按 rank 切分计算。
- **专家放置**：按负载放置专家，并为 prefill 复制热专家，代替按 rank 固定连续切分。
- **常规算子融合**：RMSNorm + FP8 激活量化 + GEMM；残差加和 + norm；router（打分、bias、top-8、归一化）合成一个 kernel；
  RoPE 与 KV cache 写入并进 attention kernel。
- **冷启动编译并发**：提高第一次启动时编译图的并行度，让新配置更快 ready。
- **OpenAI 兼容层的短提示开销**：找出并减少文本请求经 OpenAI 兼容 API 时、相比 token id 请求多出的首 token 前耗时。
- **megakernel**（整层或整步融合）：评估中。

Stay tuned.
