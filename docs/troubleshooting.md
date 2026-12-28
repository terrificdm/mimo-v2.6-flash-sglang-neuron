# 故障排查

先看三处：`$LOG_DIR/serve-latest.log`（容器日志）、`docker ps -a`（容器状态与退出码）、`$RUN_DIR/memwatch.json`
（主机内存峰值与是否触发看门狗）。

## 1. 启动时 RoPE 自检报错

- 现象：某个 rank 在构图前报 RoPE 表核对失败，日志给出 theta、位置、cos / sin、表中的值与独立核对的值；整个启动失败
  （TP64 下任何一个 rank 拒绝都会让启动失败）。
- 含义：插件用 numpy FP64 算出的 cos / sin 表，与 Python `math` 的独立核对相差超过 1 个 FP32 ulp，且同一进程内重算一次
  后仍不符。这说明本机的数学库或 CPU 给出了错误的三角函数值；继续启动会让 RoPE 位置编码出错、长上下文的输出悄悄变差，
  所以拒绝启动。它不是随机超时，也不是配置错误。
- 处理：
  1. `bash scripts/stop.sh`，再原样 `bash scripts/serve.sh` 重启一次。偶发错误在新进程里通常不再出现（开发中出现过一次
     被拒，原样重跑通过；在本 release 的代码上用构表代码新起 512 个进程构表，拒绝 0 次，[results/validation.md](../results/validation.md) 第 7 节）。
  2. 仍失败时记录报错中的元素与数值，核对镜像是否按 `scripts/build_image.sh` 构建（`$RUN_DIR/image.json`，numpy 与 Python
     版本来自固定 digest 的基础镜像），主机 CPU 是否与验证时相同（trn2.48xlarge）。
  3. 不要关闭或放宽这个自检。

## 2. 启动阶段主机内存耗尽、SSH 卡住、容器被看门狗停掉

- 最常见的原因：没有设 `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT`（用了改过的 serve_args），63 个 rank 打破 NEFF 缓存锁重复
  编译（日志 `FileLock.cpp:182 … breaking stale lock … timeout_seconds=1200`，容器里有几十个 `neuron_compile_service_*`
  进程）。恢复 serve_args.json 原样（设为 14400）后重启（[configuration.md](configuration.md) 第 4 节）。
- 其次：同时运行了其他大内存进程。`scripts/serve.sh` 要求启动前 MemAvailable ≥ 1.5 TB。
- `$LOG_DIR/memwatch-*.log` 里有 `memwatch: … docker kill` 时，说明看门狗停掉了 server，日志里有当时的进程表。
- 已经 OOM、SSH 不通时只能重启实例；实例存储上的数据是否还在取决于是重启还是停止（README "重启与恢复"）。

## 3. `/v1/responses` 返回 404，日志有 "OpenAI Responses API (/v1/responses) disabled"

- 用了基础镜像而不是 `scripts/build_image.sh` 构建的镜像（基础镜像的 openai 是 2.6.1）。`IMAGE_TAG` 指向构建出的镜像
  后重启。

## 4. 请求返回 HTTP 400

- 设备 sampler 不支持的选项按请求拒绝，消息写明原因（例如 `top_k` > 256、带 seed 的 `n > 1`、超过 20 个 top logprobs、
  `token_ids_logprob`）；完整清单与 GPU 的差异见 [limitations.md](limitations.md) 第 3.2 节。
- 结构化输出、penalties、logit_bias、min_new_tokens、受约束的 tool_choice：默认 profile 由 host 兜底服务，返回 200；
  若设了 `SGLANG_NEURON_HOST_FALLBACK=0`，这些请求返回 400，可以由 `8k-host` profile 的实例服务。
- 多模态：单个媒体超过 encoder cache 上限（`8k` 8,192 / `1m` 114,688 个 embedding token），或一个 chunk 窗口内的媒体
  块数之和超过容量（含媒体个数上限：`8k` 每 2048 token 16 个、`1m` 每 8192 token 224 个），返回 400，消息含
  "encoder cache limit"，server 继续服务；在媒体之间加文本、减少媒体或降低分辨率 / 帧数。带音轨的视频返回 400。
- `max_tokens` 加提示长度超过 context：SGLang 自身的 400（"max_completion_tokens is too large"），与 GPU 相同。

## 5. 编译缓存没有命中，启动很慢

- 缓存目录按镜像 tag、插件 tree hash 与 `<profile>-<spec>` 区分（`scripts/serve.sh` 启动时打印 `compile cache:`），任何
  一项变化都会冷编译；改了影响图的参数（用了另一份 serve_args）也会冷编译但仍用同一目录名，这种情况请用新的
  `CACHE_BASE`。
- 核对 `$RUN_DIR/serve.json` 里的 image、plugin_tree 与 compile_cache 与上次相同。
- 第一次启动本来就要编译全部图（`1m` 约 53 分钟）；`scripts/wait_ready.sh` 每 5 分钟打印一次最后一行日志。

## 6. `1m` 启动时 HBM 不足，或服务中出现 ENOMEM / dmem_alloc 失败

- 当前版本 `1m` 服务期每核最小可用约 3.75–3.79 GiB，2.5 GiB 是预警线（上一版约 2.49 GiB，上一版 ready 时每核最小
  3.9224–4.0034 GiB；[limitations.md](limitations.md) 第 1.2 节）。encoder cache
  块数（`SGLANG_NEURON_MIMO_ENC_CACHE_BLOCKS`）、`--max-running-requests`、`--max-total-tokens` 都会吃掉这部分余量；按
  serve_args.json 原样启动。
- 日志 `[mimo_v2] rank N post-warmup avail mem` 给出每个 rank 预热后的余量，但服务期还会下降（上一版实测约 1.4 GiB；首次出现的
  batch / 长度组合装入的程序，实测收敛）。按 neuron-monitor 的服务期读数判断：

  ```bash
  timeout 60 neuron-monitor | head -1 > /tmp/nm.json     # 一个样本；scripts/run_bench.sh 的 snapshots/ 里也有
  ```

- 出现 ENOMEM / dmem_alloc 失败时先恢复 serve_args.json 原样参数。

## 7. 改了 `--swa-full-tokens-ratio` 之后

- 插件启动时检查窗口池（日志 `[neuron] hybrid SWA memory: window pool N tokens, at least the M …`），但 M 不含 MTP 的
  draft 位置。开 MTP 时窗口池至少要等于含 draft token 的 SGLang `compute_swa_request_cap`（`1m` 的 MTP k = 3 加 radix
  检查点为 24,768 token），推荐不低于它的 1.5 倍；serve_args.json 的 `1m` 是 38,912 token（1.57 倍）。不要只凭启动检查
  通过就调小这个比例。

## 8. 容器退出、`sglang_neuron is not imported from /opt/mimo/sglang-neuron`

- 容器启动时用 `pip install -e --no-deps --no-build-isolation` 安装挂载进来的 checkout，再核对 import 路径。失败时看
  `docker logs mimo-sglang` 的前几十行；常见原因是 checkout 不完整或被改过：`bash scripts/setup_source.sh` 会核对 tree hash
  （已存在的 checkout tree 不对时会拒绝，移走后重跑）。

## 9. NeuronCores 被占用

- `scripts/serve.sh` 在 `neuron-ls` 显示有进程占用 NeuronCore 时拒绝启动（一台实例一个 server）。`scripts/stop.sh` 只停
  自己启动的容器；其他进程请由它的所有者停止。

## 10. "Failed to initialize Neuron Runtime"，内核日志有 page allocation failure

- 现象：启动时某个 rank 报 `Failed to initialize Neuron Runtime`，容器退出；同一时刻内核日志（`sudo dmesg -T`）有
  `page allocation failure: order:10`，调用栈含 `dma_direct_alloc` / `dma_alloc_attrs`（Neuron 驱动的 DMA 分配）。
- 含义：主机内存碎片化。Neuron 驱动需要大块连续的物理内存，而长时间运行后大部分内存被页缓存占用（权重、编译缓存的
  文件读写），`free` 显示的可用内存很多，但某个 NUMA 节点上已经没有足够大的连续块。与插件代码和配置无关。
- 处理：先做内存规整，再重启服务：

  ```bash
  cat /proc/buddyinfo                                   # 规整前：各 NUMA 节点每种大小的空闲块数（最右几列是大块）
  sudo sh -c 'echo 1 > /proc/sys/vm/compact_memory'     # 内存规整：整理碎片，不丢页缓存，不改任何数据
  cat /proc/buddyinfo                                   # 规整后：大块应当变多
  bash scripts/stop.sh; bash scripts/serve.sh           # 重启服务
  ```

  不需要也不建议 `drop_caches`：规整不会丢掉页缓存，而丢掉页缓存会让下次装载权重和编译缓存变慢。

## 11. 实例重启后 `/mnt/nvme` 是空的

- 重启（reboot）后 RAID 没有挂载：`sudo mdadm --assemble --scan && sudo mount -o noatime /dev/md0 /mnt/nvme`（设备名可能是
  `/dev/md127`，用 `cat /proc/mdstat` 查）。实例停止再启动、或换了实例，实例存储上的数据已经没有了，从 README 第 1 步重来。

## 12. 根盘被 `/var/log/kern.log` 与 `/var/log/syslog` 写满

- 现象：根盘可用空间在几小时内降到 0，SSH 能认证但命令不返回；`/var/log/kern.log` 与 `/var/log/syslog` 各有上百 GB，
  内容是同一份内核 OOM 报告反复出现（"Out of memory and no killable processes"，报告中进程的 `oom_score_adj` 为 −1000）。
- 原因：某个带内存上限的进程（例如 `systemd-run --user --scope -p MemoryMax=…` 下的工具）超出上限，但它从 SSH 会话继承了
  sshd 的 `oom_score_adj -1000`（[configuration.md](configuration.md) 第 6 节建议的 sshd drop-in），cgroup 内没有可杀的进程，内核每次重试缺页都写一份
  完整报告。内核消息由 rsyslog 直接写入这两个文件，不经过 journald 的限流；默认的 logrotate 每周才轮转一次，也没有大小上限。
- 处理：
  1. 先结束源头：找到 `memory.events` 中 `oom` 计数在增长、`oom_kill` 不增长的 cgroup，写 `cgroup.kill`
     （例如 `/sys/fs/cgroup/user.slice/user-$UID.slice/user@$UID.service/app.slice/run-*.scope/`）。根盘写满后通常只能重启实例。
  2. 需要保留诊断信息时，先把两个文件的头部（第一份 OOM 报告之前的部分加第一份报告）和尾部保存到别的盘，再
     `sudo truncate -s 0 /var/log/kern.log /var/log/syslog`，`sudo systemctl restart rsyslog`。
  3. 预防：自己启动的长时间任务把 `oom_score_adj` 写回 0（`echo 0 > /proc/self/oom_score_adj`），超出上限时进程会被正常
     杀掉；给这两个文件的 logrotate 加 `maxsize`，并让 logrotate 每小时检查一次（`logrotate.timer` 的 drop-in
     `OnCalendar=hourly`）；可以再加一个定期检查根盘可用空间、发现上面这种 cgroup 就结束它的守护进程。
