# 开发说明

## 1. repo 结构

| 路径 | 内容 |
|---|---|
| `README.md`、`README.zh-CN.md` | 部署教程（英文 / 中文） |
| `LICENSE`、`NOTICE` | Apache-2.0；复制或改写的第三方来源 |
| `sources.lock.json` | sglang-neuron 的 URL、基线 commit、每个 patch 的 sha256、期望 tree；基础镜像 digest；Dockerfile 的 sha256；三个 PyPI 包的版本与 wheel sha256；验证所用主机的驱动与工具版本 |
| `weights.lock.json` | Hugging Face 仓库、revision，以及 checkpoint 154 个文件的路径、大小与 sha256 |
| `.gitignore`、`.gitattributes` | 权重、缓存与日志不进 Git；patch 保持逐字节不变 |
| `patches/sglang-neuron/` | MiMo-V2.6-Flash 的支持：相对 sglang-neuron `4e24326` 的 4 个按主题划分的 patch（`git format-patch --zero-commit`） |
| `docker/Dockerfile` | 服务镜像：基础镜像 + openai、torchaudio、decord |
| `config/serve_args.json` | 全部 profile 与投机选项的启动参数（[configuration.md](configuration.md)） |
| `scripts/env.sh` | 全部脚本共用的路径与设置（`MIMO_ROOT` 及其下的目录、镜像 tag、容器名、端口） |
| `scripts/check_host.sh` | 只读的主机检查 |
| `scripts/pull_image.sh`、`scripts/setup_source.sh`、`scripts/build_image.sh`、`scripts/setup.sh` | 拉基础镜像；克隆 sglang-neuron、打 patch、核对 tree；构建并核对服务镜像；三步合一 |
| `scripts/download_weights.sh`、`scripts/verify_weights.py` | 下载 checkpoint；按 `weights.lock.json` 核对 |
| `scripts/render_serve_args.py` | 把 serve_args.json 的一个 profile 与投机选项渲染成环境变量与命令行 |
| `scripts/serve.sh`、`scripts/wait_ready.sh`、`scripts/stop.sh`、`scripts/memwatch.sh` | 启动容器、等待 ready、停止、主机内存看门狗 |
| `scripts/smoke_test.sh`、`scripts/api_tests.sh`、`scripts/run_bench.sh` | 冒烟测试、API 功能测试、benchmark |
| `scripts/api_tests/` | HTTP 客户端：`common.py`、`ask.py`、`smoke.py`、`api_tests.py`、`needle.py`、`prefix_cache_test.py`、`bench_natural.py`、`task_eval.py`（除 `needle.py`、`bench_natural.py` 需要 tokenizer、在容器里运行外，都只用标准库） |
| `scripts/dev/` | 发布前检查：`check_independence.sh`、`scan_sensitive.sh`、`check_doc_paths.py` |
| `assets/` | 测试媒体与期望答案（`SHA256SUMS`） |
| `data/` | `natural_prompts.json`（自然文本吞吐的 32 条提示）；`task_eval/`（GSM8K / MMLU 各 200 题） |
| `docs/` | 配置、设计、投机解码、限制、故障排查、开发 |
| `results/` | 本 release 的实测结果 |

## 2. patch

- 4 个 patch 按主题划分，依次修改 sglang-neuron：

  | patch | 内容 |
  |---|---|
  | `patches/sglang-neuron/0001-sglang-neuron-framework-changes-for-MiMo-V2.6-Flash.patch` | 插件框架的改动：模型目录项、FP8 透传量化配置、K / V 宽度不同的 KV pool 与 hybrid SWA 窗口池、graph runner 与异步执行的可选输出、设备 sampler 的 host 兜底与 prompt logprobs、平台检查、对 SGLang 行为的运行时 hook（`sglang_neuron/sglang_patches/`），以及插件文档（运行时设计说明、`docs/guides/reference-configuration.md` 的环境变量表） |
  | `patches/sglang-neuron/0002-mimo_v2-MiMo-V2.6-Flash-model-package-NKI-kernels-an.patch` | MiMo-V2 模型包的文本主干（`sglang_neuron/models/mimo_v2/`：模型、权重装载与 FP8 编码、RoPE、router、启动检查）、NKI kernel（`sglang_neuron/nki/mimo_v2/`：分页注意力 prefill / decode、MoE 专家）与算子（`sglang_neuron/ops/mimo_v2/`） |
  | `patches/sglang-neuron/0003-mimo_v2-multimodal-input-and-speculative-decoding.patch` | 多模态（视觉与音频塔、encoder cache、多模态 prefill）与投机解码（MTP 层上的 EAGLE、DFlash） |
  | `patches/sglang-neuron/0004-mimo_v2-CPU-and-device-tests.patch` | 测试（`tests/mimo_v2/`），部署不运行这些测试 |

- 开发时这些改动是一系列较小的 commit。本 repo 把它们按上表合成 4 个 patch：每个改动文件只属于一个 patch，内容取自开发分支
  最终 tree 中的完整文件，所以 4 个 patch 依次打上后的 tree 与开发分支相同（`995208da539cb1e3f013139fda80b6b564e759a9`），
  在 trn2.48xlarge 上验证过的就是这份代码。只打前 1–3 个 patch 的中间状态没有单独测试，部署总是打全部 4 个。
- patch 的作者是本 repo 的作者（patch 第 2 行 `From:`；`git am` 用它作 commit author，不影响 tree）。
- 代码注释与测试里有开发过程中的记录编号（例如 `D-…`、`P3-T…`、`GAP-…`、`AGG-…` 形式的标签），它们是开发记录的索引，
  只是文字标签，不含密钥、IP、账号或主机名，也不影响代码；改注释会改变 tree，所以这一版保留，后续版本清理。
  测试文件里的默认路径（例如开发服务器上的产物目录）只在开发环境的测试中使用，部署不用这些测试。
- `scripts/setup_source.sh` 先按 `sources.lock.json` 核对每个 patch 文件的 sha256，再依次 `git am`，最后要求
  `HEAD^{tree}` 等于 `expected_tree`。tree 只由代码内容决定，与 commit 的作者、时间和 message 无关。
- 更新 patch：在 checkout 的 `mimo-v2.6-flash` 分支上提交，把改动按上表的主题整理成 4 个 commit（每个文件只属于一个），然后
  `git format-patch --zero-commit 4e2432622bfab2c6663d12286a6813ef1a40bfe6..mimo-v2.6-flash -o patches/sglang-neuron/`，
  更新 `sources.lock.json` 里的文件名、sha256 与 `expected_tree`。改了代码，tree 就变了，编译缓存目录随之变化，第一次启动要
  冷编译；并且要重新做精度与 HBM 核对。

### 2.1 本版 patch 的核对

在一个新目录里从 GitHub 克隆 sglang-neuron，依次打上本 repo 的 4 个 patch（在 repo 根目录运行）：

```
git clone -q https://github.com/sgl-project/sglang-neuron /tmp/sglang-neuron-check
git -C /tmp/sglang-neuron-check checkout -q -b mimo-v2.6-flash 4e2432622bfab2c6663d12286a6813ef1a40bfe6
for p in patches/sglang-neuron/*.patch; do git -C /tmp/sglang-neuron-check am -q "$PWD/$p" || break; done
git -C /tmp/sglang-neuron-check rev-parse 'HEAD^{tree}'
# 995208da539cb1e3f013139fda80b6b564e759a9
git -C /tmp/sglang-neuron-check diff --stat 4e2432622bfab2c6663d12286a6813ef1a40bfe6 HEAD | tail -1
#  111 files changed, 25871 insertions(+), 50 deletions(-)
```

4 次 `git am` 都返回 0。与开发分支逐文件比较：`git ls-tree -r HEAD` 的 1146 个条目（路径、mode、blob）完全相同，111 个改动
文件逐字节相同。`scripts/setup_source.sh`（新的 `MIMO_ROOT`，只克隆、打 patch、核对 tree）的输出：

```
4 patch files match sources.lock.json
[setup_source.sh] ... cloning https://github.com/sgl-project/sglang-neuron
[setup_source.sh] ... applied 4 patches
[setup_source.sh] ... sglang-neuron tree 995208da539cb1e3f013139fda80b6b564e759a9 matches sources.lock.json (...)
```

退出码 0。

## 3. 发布前检查

在 repo 根目录运行，全部通过才发布：

| # | 检查 | 命令 | 通过 |
|---|---|---|---|
| 1 | 自包含 | `bash scripts/dev/check_independence.sh` | `== result: PASS` |
| 2 | 文档中的路径 | `python3 scripts/dev/check_doc_paths.py` | `missing=0` |
| 3 | 敏感信息模式 | `bash scripts/dev/scan_sensitive.sh`（`SHOW=1` 打印命中） | `total_findings=0` |
| 4 | patch 与 lock 一致、打 patch 后的 tree | `bash scripts/setup_source.sh`（新的 `MIMO_ROOT`） | `tree … matches sources.lock.json` |
| 5 | 测试媒体 | `(cd assets && sha256sum -c SHA256SUMS)` | 全部 `OK` |
| 6 | 没有权重、NEFF 或缓存 | `find . -path ./.git -prune -o -type f \( -name '*.safetensors' -o -name '*.neff' -o -name '*.bin' -o -name '*.pt' \) -print` | 无输出 |
| 7 | 在一台 trn2.48xlarge 上端到端 | 在新的 `MIMO_ROOT` 里按 README 第 1–6 步 | `smoke_test.sh`、`api_tests.sh` 全部通过；`run_bench.sh` 没有失败的步骤 |

`check_independence.sh` 把 repo（不含 `.git`）复制到临时目录，在那里运行检查 2、3，加上每个 `.py` 的 `py_compile`、每个
`.sh` 的 `bash -n`，并搜索开发引用（内部记录编号、开发路径）与 commit hash。`patches/` 不参加后两项搜索（原因见第 2 节）；
读者需要的固定上游引用（Hugging Face revision、sglang-neuron 基线 commit 与期望 tree、SGLang commit）在允许清单里。
`scan_sensitive.sh` 扫描包括 `patches/` 在内的全部文本文件。
