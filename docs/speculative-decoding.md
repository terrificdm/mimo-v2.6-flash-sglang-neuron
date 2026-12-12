# 投机解码

## 1. 选项

| `--spec` | 算法 | profile | 说明 |
|---|---|---|---|
| `mtp3`（默认） | EAGLE（MTP），checkpoint 的 3 个 MTP 层，k = 3，topk 1，draft tokens 4 | `1m`、`8k` | overlap 调度 |
| `mtp2` / `mtp1` | 同上，k = 2 / 1（draft tokens 3 / 2） | `8k` | |
| `dflash` | DFlash，checkpoint 的 `dflash/` 5 层草稿模型，k = 7（draft tokens 8 = dflash/config.json 的 block size） | `8k` | 可选项，收益小（第 2 节） |
| `off` | 不投机 | 全部 | 需要逐位可复现的 greedy 输出时用 |

MTP 用 SGLang 的 multi-layer EAGLE 语义（与 GPU 上 `--speculative-algorithm EAGLE` 相同的参数）；插件提供自己的
speculative worker，把草稿、verify 与采样放进编译好的图里。DFlash 的草稿与 target 在同一个程序里生成。

## 2. 收益

此前在同一代码与镜像上的实测（[results/validation.md](../results/validation.md) 第 7 节；`8k` 文本配置，32 条自然文本，并发 1，256 输出
token；无投机 30.87 tok/s）：

| 选项 | 输出吞吐 | 相对无投机 | 平均接受长度 |
|---|---|---|---|
| `mtp1` | 35.73 tok/s | 1.16 | — |
| `mtp2` | 40.02 tok/s | 1.30 | — |
| `mtp3` | 41.85 tok/s | 1.36 | 2.64 |
| `dflash` | 35.37 tok/s | 1.15 | 2.46 |

- 验证运行中 `8k` DFlash + 多模态的 c = 1 自然文本输出 34.90 tok/s（[results/validation.md](../results/validation.md) 第 3 节）。
- 随机 token 的 benchmark 提示（`scripts/run_bench.sh` 第 1–3 项）是投机解码最差的情况，草稿几乎不被接受；自然文本的
  效果用 `scripts/run_bench.sh` 第 6 项（`scripts/api_tests/bench_natural.py`）测。
- DFlash 在本移植上的收益明显低于 vLLM 版（2.0–2.3 倍）；接受长度偏低与 verify 8 行的步时间各自的贡献还没有拆开，
  是后续版本的工作。默认用 MTP k = 3。
- 并发达到 17 及以上时暂停起草（与 vLLM 版 `spec_disable_by_batch_size 17` 相同），高并发下不为草稿多花计算。

## 3. 正确性

- 采样请求（temperature > 0）的输出分布与无投机一致（条件分布的总变差检验通过）。
- temperature 0 的输出与无投机不保证逐位一致（与 GPU 上的投机解码一样），只在近似平局与批形状造成的数值差处不同；
  实测与只改并发造成的差异同量级（[limitations.md](limitations.md) 第 4 节）。
- 投机输出的数值精度与普通 decode 同级（与 FP32 参考的误差比：verify 0.93765，decode 0.93783；
  [results/validation.md](../results/validation.md) 第 7 节）。

## 4. 与其他功能的组合

- 结构化输出：MTP 下逐行在 host 上按语法验证草稿（语义与 GPU 的 grammar tree 验证相同），这一步整步同步；同时带 grammar
  和 penalty / min_new_tokens 的请求不起草。DFlash 下结构化输出请求不起草。
- 前缀缓存：开投机时 radix 按 EAGLE bigram key 匹配，命中比不开投机少一页，与 GPU SGLang 相同。
- `sampling_seed`：设备 sampler 下投机与无投机都按 seed 生成噪声；带 seed 且 `n > 1` 返回 400。
