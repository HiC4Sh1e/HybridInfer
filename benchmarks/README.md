# HybridInfer 基准与复现

- [单请求四核、Gather 和 CP8](DS41-CP8.md) · [冷启动及草稿修复](DS41-COLD-REPLAY.md) · [独立原版](DS41-STOCK-1K.md)
- [多批解码与通信](DS41-SCALE.md) · [页池](DS41-POOL.md) · [单请求预填组图](DS41-PREFILL-GRAPH.md)
- [四组对照](DS41-FOUR-WAY.md) · [vLLM-Ascend 缓存一致性](DS41-CACHE-ALIGNMENT.md)
- [历史观测和表格](data/)与各实验脚本分开存放。`ds41-timeline.jsonl.gz`、`ds41-ablation.jsonl.gz` 是 HybridRSI 时间线示例，保留原路径。历史文中的模式名、命令行对照标签和原始日志标记用于复现当时实验，现行服务参数见[后端指南](../docs/BACKENDS.md)。

在仓库根目录执行。默认使用单线程 CPU、PyTorch 及固定种子 41 的两层 LocalDecoder，窗口 32，词表 256。每个提示都经过真实的分块预填与因果解码。长输入主要增加预填工作和主机侧前缀键长度。每一步注意力只访问滑窗内的 KV，因此这里的 512K 结果无法外推到全上下文注意力或 DeepSeek TP8。

## 输出长度约定

每个生成请求至少输出 **1K（1024 个 token，包含首 token）**。批内每个槽位分别满足下限，覆盖独立参考、预热、正式测量、探针和设备采集。已有更长目标（例如 32768）不变。基准中的固定输出请求忽略 EOS，提前结束或容量不足应报告失败。在线服务、模拟接口单测、纯缓存建页操作及没有生成请求的算子回放不受这一长度下限约束。

- 通用基准的 `--decode-tokens` 仅计首 token 之后的数量，默认 1023，更小的正数自动调至 1023。结果中的 `output_tokens` 是单请求总数。
- DS41 的 `max_new_tokens` 和时间线、分页基准的 `DS41_OUTPUT` 均含首 token，后者可传更大的长度。重复序列按完整输出校验，不能拿前 64 个 token 代替。B1 额外预留投机尾部，多批按最慢槽每轮只前进 1 个、最快槽每轮前进 6 个预留。512K 输入加 1K 输出时，多批至少分配 532480 个对齐位置，需支持扩容的算子。服务池可使用 1M 容量。
- 原生连续 KV 的 524288 或 526336 个位置无法同时容纳 512K 用户输入、1024 个系统位置、1024 个输出和投机安全余量。原版脚本覆盖 6K 至 256K，显式请求超限会报错。512K 测试保留在通用基准和支持扩容的 DS41 配置里。
- TPOT 使用首末交付时间差除以实际输出数减一，投机 ITL 使用同一时间差除以首 token 后的验证轮数。历史短输出只在相同口径内分析，分页、混合批和多引擎对照请重新生成相同长度的独立参考。已归档的结果文件和文章保留采集时的长度。

[TPOT41-Stock 原版对照](DS41-STOCK-1K.md)提供八卡基准的完整命令、数据及设备侧分析。可直接运行 `python -m benchmarks.ds41_stock_1k_report` 离线复核已归档的两版 1K 测量。

### CPU 覆盖验证

[纯 CPU 后端与 TPOT41 仿真](../docs/CPU.md)介绍了两条复现路径。`python -m benchmarks.cpu_frontend` 校验 CPU 调度和真实输出，传 `--agentx cases.json` 包含不等长组。`python -m benchmarks.cpu_validate` 使用归档的独立运行、未参与拟合的长度和 32K 输出核对时间估计。[迁移核对](data/cpu-backend.json) · [仿真与实测对照](data/cpu-simulation.json)。

[复核记录](data/cpu-1k.json)包含 55 个组合，共核对 214016 个输出，均与独立参考一致。使用 CPU LocalDecoder，仅验收调度、长度、缓存命中和统计逻辑。前三组均预热一次、正式测量一次。分块预填逐请求比对，未做性能测量。

| 输入 | 批量 | 组合数 | 正式核对 token 数 | 最低批加权命中率 |
| --- | --- | ---: | ---: | ---: |
| 重复序列 6K 至 512K，回传块 8 | 1、2、4、8 | 24 | 92160 | 96.00% |
| 中文短例，旧参数 32 自动补足 | 1、2、4、8 | 4 | 15360 | 97.22% |
| AgentX 不等长批次，旧参数 32 自动补足 | 2、4、8 | 3 | 14336 | 96.56% |
| 每次最多预填 128，未命中 257 个位置 | 1、2、4、8 | 24 | 92160 | 95.82% |

分块检查可用 `python benchmarks/check_chunked.py`（先安装项目或将项目根目录加入 `PYTHONPATH`）。复核其他三组时，将下方命令的 `--reps` 设为 1，重复序列附加 `--decode-block 8`。

## 重复序列与中文短例

```sh
python -m unittest discover -s tests -p "test_bench*.py" -v
python -m hybridinfer.bench --lengths 128 --batches 2 --output runs/smoke.json
python -m hybridinfer.bench --lengths 6K,16K,64K,128K,256K,512K --batches 1,2,4,8 --decode-tokens 1023 --reps 3 --warmup 1 --output runs/cpu-repeat.json
python -m hybridinfer.bench --case chinese --lengths 36 --batches 1,2,4,8 --output runs/cpu-chinese.json
```

- 参考 [tpot41 的重复序列与中文短例](https://github.com/HiC4Sh1e/tpot41/blob/0a3430056ca5e9c3c9a88d3c5df6798c5f154543/bench/megamla.py)。第一条输入采用英文提示和 ` A B C D` 填充，中文例采用“简述投机解码的计算过程。”。使用 UTF-8 字节作为模型 token，K 等于 1024。这里的 token 与大模型分词器不同。批内其他请求修改最后一个 token，保留共用前缀。
- 合成例默认用 `ceil(0.96 × length)` 个 token 提前实际计算前缀，至少留一个 token 给在线预填。长度从小到大运行，增长时复用旧前缀。每个长度的不同批次共用缓存。可指定 `--prefix-hit-rate 0` 做冷启动对照。程序逐请求校验引擎返回的实际命中数。
- `--prefill-chunk` 默认为 1024，可设为 512 等数值做等价实验。输出摘要、命中率和计时范围可供 HybridRSI 对照。参数变化不会自动判定优化生效。

设备性能和计时边界见 [昇腾解码实验](ASCEND.md)。

## AgentX 多批次用例

采用 [RSInfer 在 exp/agentx-opt 分支使用的数据集](https://github.com/open-agent-infra/RSInfer/blob/4d3b5570aa96be18ed9849003192193f96319b24/tests/gpu/ds1017_bench/README_zh.md)。[SemiAnalysis 的 Weka 256K 轨迹](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740) 标记为 Apache-2.0。原始文件放在仓库外，约 569 MB。提取器校验固定版本的 SHA-256，报告仅包含统计值。

```sh
curl -fL --create-dirs -o ../upstream/AgentX/traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
python -m hybridinfer.agentx ../upstream/AgentX/traces.jsonl --output ../upstream/AgentX/cases.json
python -m hybridinfer.bench --case agentx --agentx ../upstream/AgentX/cases.json --batches 2,4,8 --decode-tokens 1023 --reps 3 --warmup 1 --output runs/cpu-agentx.json
```

固定版本 SHA-256 为 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`。每个会话最多选一条请求，按文件顺序交替抽取四条主代理和四条子代理请求。仅在同一请求链的相邻同模型轮次中比较开头连续相等的 64-token 哈希块，遇到首个差异即停止。选择推算前缀命中率在 [95%, 100%)、输出长度至少为 129 的请求。轨迹按输入加输出不超过 256,000 筛选，256K 和 512K 的扩展测试采用上面的合成输入。

以八条统计记录中的前 2、4、8 条构造不等长批次。每条请求独立生成合成 token、独立预热，避免跨会话误复用。报告中的 `input_lengths`、`prefix_hits` 和 `trace_output_lengths` 分别给出各请求的输入长度、实际命中数和轨迹原始输出长度，`length` 取批内最大输入长度。新基准允许将短轨迹的合成输出延长到 1024。轨迹长度只作来源记录。显式要求超过 1024 的窗口时仍需原始数据支持。这个定向样本不能代表整库分布，未重放工具交互、到达时间和动态子任务，也不能与 [AgentX 官方评测](https://inferencex.semianalysis.com/infx/agentx) 的吞吐排名比较。

## 计时和正确性

- 每组预热一次，随后从相同的提示重新预填并测试三次。前缀初始化总耗时单列为 `prime_ms`。首 token 时延 `ttft_ms` 包含输入校验、缓存查找、未命中部分的预填和首 token 回传。网络和分词不计入。
- 默认每个请求在首 token 后再解码 1023 个 token，每轮调用一次 `engine.decode(1)`，等待结果返回并同步设备。TPOT 为全批推进一步的平均毫秒数，等于各行同时输出一个 token 的耗时。p95 为所有计时轮次按最近秩法计算的第 95 百分位。
- `tokens` 为批量 × 1023 × 3，不含首 token、预热和参考解码。`throughput_tps` 为上述所有输出 token 数除以累计解码秒数。根节点按全体采样计算时延和吞吐。命中率按输入 token 总量加权。`engine_stats` 是引擎全程计数，包含单请求参考和预热。
- `accuracy` 为每次输出与同模型、同精度、同缓存下的单请求 eager 参考逐 token 相等的比例，包含首 token。发现差异会写出失败报告并以非零状态退出。它只描述执行路径一致性。单测另行核对从头计算、复用缓存和整块返回时的输出。
- 在已授权并完成预约的昇腾环境给命令添加 `--device npu:0`。添加 `--graph` 捕获解码图，检查 `graph_captures`、`graph_replays` 和 `graph_eager_calls`。`--decode-block 8` 每次回传 8 个 token，此时 TPOT 与 p95 均按每块耗时除以实际块宽统计，最后一块为 7 个 token，分位数按块内 token 数加权，不表示首个或单个 token 的可见时延。对照实验保持块长一致。

## 历史 CPU 样本（首 token 后解码 32 个）

PyTorch 2.6.0+cpu、FP32、单线程，解码块长 1。每格 96 次计时。31 组共 11,424 个计时 token，连同首 token 共校验 11,781 个输出，全部与单请求参考相同。下表是一次本地运行的结果，包含调度抖动，未作跨机器或稳定加速结论。

[重复序列原始报告](data/cpu-repeat.json) 中的 TPOT，单位为毫秒。

| 输入 | B1 | B2 | B4 | B8 |
| --- | ---: | ---: | ---: | ---: |
| 6K | 0.3061 | 0.3785 | 0.3679 | 0.4257 |
| 16K | 0.2998 | 0.3265 | 0.3606 | 0.4567 |
| 64K | 0.3027 | 0.3151 | 0.3787 | 0.4948 |
| 128K | 0.3383 | 0.3280 | 0.4022 | 0.4909 |
| 256K | 0.4186 | 0.4888 | 0.4230 | 0.4566 |
| 512K | 0.4297 | 0.4211 | 0.4203 | 0.5133 |

[AgentX 统计驱动样本](data/cpu-agentx.json) 按批次的时延与总吞吐。另见[中文短例报告](data/cpu-chinese.json)。

| 批量 | 命中率 | 首 token 毫秒 | TPOT 毫秒 | p95 毫秒 | 总 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 96.89% | 7.99 | 0.3747 | 0.5003 | 5,338 |
| 4 | 96.56% | 14.81 | 0.4186 | 0.5547 | 9,557 |
| 8 | 97.25% | 30.93 | 0.4974 | 0.7665 | 16,085 |
