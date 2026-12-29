# 实测结果

[bench_summary.md](bench_summary.md) 与 `bench/` 在当前版本的代码上测得（测量时的代码与发布的 patch 只差注释和测试结果字段里的
字符串，编译出的设备程序相同）。[validation.md](validation.md) 是上一版的验证读数。

这里放上一版代码与 [docker/Dockerfile](../docker/Dockerfile)
同一指令构建的镜像上的实测结果。测量条件与数字的两类来源（本 release 的验证运行、此前在同一代码与镜像上的运行）写在
[validation.md](validation.md) 第 0 节。

| 文件 | 内容 |
|---|---|
| [bench_summary.md](bench_summary.md) | benchmark：`1m` 与 `8k` 默认 profile（MTP k = 3）上 `scripts/run_bench.sh` 的负载（W1–W8、图像 / 视频 / 音频请求、自然文本），与 vLLM Neuron 部署的同口径数字并列；冷启动与命中缓存的启动时长 |
| [bench/1m-mtp3.summary.json](bench/1m-mtp3.summary.json)、[bench/8k-mtp3.summary.json](bench/8k-mtp3.summary.json) | 同一组 benchmark 的机器可读汇总（每个负载 3 次重复的中位数、最小、最大） |
| [bench/cold_start.json](bench/cold_start.json) | 当前版本 8 个配置的空缓存启动时长（[docs/configuration.md](../docs/configuration.md) 第 5 节的表）：每个配置的起止时刻、读数与口径 |
| [validation.md](validation.md) | 启动时长、每核 HBM（ready 值与服务期最小）、主机内存峰值；`1m` 长时负载的 HBM 余量；精度与功能测试；host 兜底（不含兜底请求时的代价、retract）；FP8 prefill；[docs/limitations.md](../docs/limitations.md) 各项所依据的数字 |

原始输出（benchmark 的 jsonl、server 日志）不随 release 发布。自己复测时用 `scripts/run_bench.sh`（README "第 6 步：
benchmark"），输出在 `$MIMO_ROOT/results/bench/`。
