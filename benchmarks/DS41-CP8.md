# 四核双图的八路历史分片验证

> 历史实验使用 [0fb8888](https://github.com/HiC4Sh1e/tpot41/tree/0fb8888bcad5bd294aeea3ba1a0138829cc4b93a) 的六行方案。新主干启用原生两行分工，历史分片改为手动开启。当前行为见[迁移复测](DS41-MAIN29.md)。

本实验比较 **P1** 与 **P1 加 CP8**。P1 在 L24 收集 L20 候选键，供 L24、L28、L32、L36 各自重选。CP8 只改变 L2、L8、L14、L20 四个源层的索引打分分工。两组共用修复后的 JE 草稿内核、两套交替输出槽、同一份权重与前缀快照。实验保持 B1、T6、TP8、连续键表，使用 DeepSeek-V4.1-Flash-1017。

## 默认策略与实测依据

[四核分支的固定提交](https://github.com/HiC4Sh1e/tpot41/tree/0fb8888bcad5bd294aeea3ba1a0138829cc4b93a) 默认在 128K 用户位置开启四层 Gather、256K 叠加 CP8。服务门槛由以下历史对照选定。每行使用同组基线，不能跨实验直接相加。每轮 ITL 从首 token 后计算，TPOT 单位为 ms/token，ITL 为 ms/轮。

| 对照 | 用户长度 | TPOT | ITL | TPOT 降幅 | 默认选择 |
|---|---|---|---|---|---|
| 本地 → Gather | 64K | 0.54010 → 0.53812 | 3.2311 → 3.2193 | 0.368% | 本地 |
| 本地 → Gather | 128K | 0.56916 → 0.55339 | 3.4050 → 3.3106 | 2.770% | Gather |
| 本地 → Gather | 256K | 0.63208 → 0.58687 | 3.7814 → 3.5109 | 7.152% | Gather |
| 本地 → Gather | 512K | 0.75838 → 0.64589 | 4.5370 → 3.8640 | 14.833% | Gather |
| Gather → Gather 加 CP8 | 256K | 0.58782 → 0.58088 | 3.5166 → 3.4751 | 1.179% | 叠加 CP8 |
| Gather → Gather 加 CP8 | 512K | 0.64683 → 0.62686 | 3.8696 → 3.7501 | 3.087% | 叠加 CP8 |

第一组使用 JE 修复库，每档 8 对正式请求。第二组长序列来自三次独立启动，配对降幅的 95% 区间分别为 1.158% 至 1.202%、3.065% 至 3.117%。128K 只约 0.12%，未达 1% 筛选门槛。六档重复输入每次生成 1024 个 token，复用 N−128 的前缀。此表衡量解码，不能推导全量预填或通用语料的端到端收益。源码发布后的 CPU 验证不构成新一轮八卡实测。

## 环境和运行

1. 在配套 TPOT41 的干净目录使用 `TPOT41_BUILD_KEYS=1 TPOT41_BUILD_CP8=1 bash csrc/build.sh --backend bisheng`。核对 `libmoe.so`、`libfused_draft_layer.so`、`libfused_target_40l_{keys,probe,cp8,cp8_probe}.so` 都是配套版本。目标硬件为 dav-3510。不要在不同秩混用库或环境变量。
2. 参考 [1K 基准](DS41-STOCK-1K.md) 预备模型与前缀。缓存目录按 N−128 命名，包含 6、16、64、128、256、512K 六档。用户序列之外还有 1024 个系统位置，分配 526848 的物理容量。三种后缀各为 128、119、93 个 token，保留相同的已提交用户前缀。
3. HYBRID、TP、RSI 分别指向本工程、配套 TPOT41 和 HybridRSI 的根目录。WEIGHTS、CACHE、OUT 为权重、前缀与新建输出目录。以下设备命令需在已获授权的八卡窗口内运行。三次启动可分开预约，单次配对在同一进程内完成。

```bash
export PYTHONPATH="$HYBRID:$TP:$RSI"
export TPOT41_ROOT="$TP" TPOT41_BACKEND=bisheng TPOT41_ACC_A5_OPS=
mkdir -p "$OUT/first" "$OUT/layers" "$OUT/repeat"
base=(python3 -u "$HYBRID/benchmarks/ds41_cp8.py" "$WEIGHTS" --tpot41 "$TP" --cache "$CACHE")
"${base[@]}" --output "$OUT/first/results.jsonl"
"${base[@]}" --confirm layers --output "$OUT/layers/results.jsonl"
"${base[@]}" --confirm repeat --output "$OUT/repeat/results.jsonl"
```

CPU 侧在相同的 PYTHONPATH 下执行以下命令。仅有第一轮时省略 `--extra`。每次使用全新的输出路径。缺失、截断、错序或不一致的样本不能补齐成有效配对。

```bash
python3 -B "$HYBRID/benchmarks/ds41_cp8_report.py" "$OUT/first" --extra "$OUT" --output "$OUT/audit.json"
```

## 对照设计

- 主轮先在 512K 比较 P1 的首次请求和重复请求，再做 P1 自比、L2、L20 两个单层试验。通过数值检查后再在六个长度比较 P1 与四源联合。独立复验 `layers` 增加 L8 与 L14 单层、跨阈值和 256K 输入加 32K 输出。复验 `repeat` 直接用主机环境变量启动分片引擎，核对双图和语言探针。32K 只保留一对连续生成，不能用于估计置信区间。
- 探索实验把 P1 门槛设为物理位置 65536，把 CP8 门槛设为 132096。前两档两条路径都未触发，64K 只触发 P1。生产候选的建议门槛为 263168，约等于 256K 用户输入。单次跨阈值诊断把门槛改到 525343，逐轮核对路径，包含跨越前后各至少一轮。
- 诊断和正式请求分开。诊断库保存该轮打分时实际使用的四个源层分数。读回时只检查已定义的行内有效位置，避免用提交或回滚后的键重算。第一轮还核对 L20 块掩码、消费者有效逻辑 ID 和分数。连续 16 轮比较八层有序索引、草稿与验证包。复验额外核对 C2 尾部张量。每秩写出 `cp-长度-模式-组-秩.npz`，含 16 轮 × 8 层 × 64 个 AIV 的时钟。使用同一秩每段最晚完成时刻之差，跨秩取分布。交换段包括打包、发布、等待、拉取、还原与确认。矩阵核并发预取的时间不能再相加。
- 每个常驻组两个模式各 1 次预热、8 次正式请求，正式顺序按 AB、BA、BA、AB 两轮平衡。直接核对参考输出与实际交付。每轮保存游标、投机接受数与末包截断后的交付数。英文与中文的质量检查是同输入跨路径等价检查，没有外部标注答案。
- 首 token 交付至末包的时差除以 1023 得到 TPOT，除以实际轮次得到每轮 ITL。接受率用接受总数除以五倍轮次。逐 token P95 将同包后续 token 的间隔计零。两种指标分开记录。HybridRSI 以命中至少 95%、配对 TPOT 降幅的 95% 区间下界高于 1%、逐 token P95 增长不超过 5% 为初筛条件。跨进程报告先重采样启动，再重采样进程内整对，保留各次启动的结果。
- 超时、单秩报错或任一离散量不一致时停止晋级。离线报告只接受完整运行。回退到 P1 时关闭 TPOT41_INDEX_HISTORY 并重建所有秩的双图。该工作未改动 HybridInfer 线上服务的调度、KV 生命周期或默认模型。
