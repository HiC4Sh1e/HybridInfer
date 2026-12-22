# HybridInfer 基准与复现

在仓库根目录执行。默认使用单线程 CPU、PyTorch 及固定种子 41 的两层 LocalDecoder，窗口 32，词表 256。每个提示都经过真实的分块预填与因果解码。长输入主要增加预填工作和主机侧前缀键长度。每一步注意力只访问滑窗内的 KV，因此这里的 512K 结果无法外推到全上下文注意力或 DeepSeek TP8。

## 重复序列与中文短例

```sh
python -m unittest discover -s tests -p "test_bench*.py" -v
python -m hybridinfer.bench --lengths 128 --batches 2 --output runs/smoke.json
python -m hybridinfer.bench --lengths 6K,16K,64K,128K,256K,512K --batches 1,2,4,8 --decode-tokens 32 --reps 3 --warmup 1 --output runs/cpu-repeat.json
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
python -m hybridinfer.bench --case agentx --agentx ../upstream/AgentX/cases.json --batches 2,4,8 --decode-tokens 32 --reps 3 --warmup 1 --output runs/cpu-agentx.json
```

固定版本 SHA-256 为 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`。每个会话最多选一条请求，按文件顺序交替抽取四条主代理和四条子代理请求。仅在同一请求链的相邻同模型轮次中比较开头连续相等的 64-token 哈希块，遇到首个差异即停止。选择推算前缀命中率在 [95%, 100%)、输出长度至少为 129 的请求。轨迹按输入加输出不超过 256,000 筛选，256K 和 512K 的扩展测试采用上面的合成输入。

以八条统计记录中的前 2、4、8 条构造不等长批次。每条请求独立生成合成 token、独立预热，避免跨会话误复用。报告中的 `input_lengths`、`prefix_hits` 和 `trace_output_lengths` 分别给出各请求的输入长度、实际命中数和轨迹原始输出长度，`length` 取批内最大输入长度。固定输出窗口便于比较 TPOT，超出任一轨迹输出预算会拒绝运行。这个定向样本不能代表整库分布，未重放工具交互、到达时间和动态子任务，也不能与 [AgentX 官方评测](https://inferencex.semianalysis.com/infx/agentx) 的吞吐排名比较。

## 计时和正确性

- 每组预热一次，随后从相同的提示重新预填并测试三次。前缀初始化总耗时单列为 `prime_ms`。首 token 时延 `ttft_ms` 包含输入校验、缓存查找、未命中部分的预填和首 token 回传。网络和分词不计入。
- 默认每个请求在首 token 后再解码 32 个 token，每轮调用一次 `engine.decode(1)`，等待结果返回并同步设备。TPOT 为全批推进一步的平均毫秒数，等于各行同时输出一个 token 的耗时。p95 为所有计时轮次按最近秩法计算的第 95 百分位。
- `tokens` 为批量 × 32 × 3，不含首 token、预热和参考解码。`throughput_tps` 为上述所有输出 token 数除以累计解码秒数。根节点按全体采样计算时延和吞吐。命中率按输入 token 总量加权。`engine_stats` 是引擎全程计数，包含单请求参考和预热。
- `accuracy` 为每次输出与同模型、同精度、同缓存下的单请求 eager 参考逐 token 相等的比例，包含首 token。发现差异会写出失败报告并以非零状态退出。它只描述执行路径一致性。单测另行核对从头计算、复用缓存和整块返回时的输出。
- 在已授权并完成预约的昇腾环境给命令添加 `--device npu:0`。添加 `--graph` 捕获解码图，检查 `graph_captures`、`graph_replays` 和 `graph_eager_calls`。`--decode-block 8` 每次回传 8 个 token，此时 TPOT 与 p95 均按整块耗时除以 8 统计，不表示首个或单个 token 的可见时延。对照实验保持块长一致。

## 已测 CPU 样本

PyTorch 2.6.0+cpu、FP32、单线程，解码块长 1。每格 96 次计时。31 组共 11,424 个计时 token，连同首 token 共校验 11,781 个输出，全部与单请求参考相同。下表是一次本地运行的结果，包含调度抖动，未作跨机器或稳定加速结论。

[重复序列原始报告](cpu-repeat.json) 中的 TPOT，单位为毫秒。

| 输入 | B1 | B2 | B4 | B8 |
| --- | ---: | ---: | ---: | ---: |
| 6K | 0.3061 | 0.3785 | 0.3679 | 0.4257 |
| 16K | 0.2998 | 0.3265 | 0.3606 | 0.4567 |
| 64K | 0.3027 | 0.3151 | 0.3787 | 0.4948 |
| 128K | 0.3383 | 0.3280 | 0.4022 | 0.4909 |
| 256K | 0.4186 | 0.4888 | 0.4230 | 0.4566 |
| 512K | 0.4297 | 0.4211 | 0.4203 | 0.5133 |

[AgentX 统计驱动样本](cpu-agentx.json) 按批次的时延与总吞吐。另见[中文短例报告](cpu-chinese.json)。

| 批量 | 命中率 | 首 token 毫秒 | TPOT 毫秒 | p95 毫秒 | 总 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 96.89% | 7.99 | 0.3747 | 0.5003 | 5,338 |
| 4 | 96.56% | 14.81 | 0.4186 | 0.5547 | 9,557 |
| 8 | 97.25% | 30.93 | 0.4974 | 0.7665 | 16,085 |
