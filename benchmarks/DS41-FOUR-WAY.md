# DeepSeek-V4.1-Flash-1017 四组 TP8 对照

2026-12-25 · Ascend 950DT × 8 · B1 · 6K 至 256K · 每次输出 64 个 token

**重复输入的五档均值中，直调版有四档低于 TPOT41-Optimized，16K 高 5.95%。非重复输入未通过 vLLM-Ascend-Stock 一致性检查，保持实验开关关闭。** 6K、64K、128K、256K 分别低 1.57%、2.23%、4.89%、4.08%。16K 和 256K 在同进程对照中存在慢轮，配对收益也未通过筛选。

## 怎样解读 ITL

每个正式请求单独记录首 token 和最后一次交付的时间。剔除预热、建前缀、加载、精度探针和设备采样。对每个场景汇总后计算下列数值。

| 指标 | 分子 | 分母 |
|---|---|---|
| ITL，ms/轮 | 所有正式请求从首 token 到最后一个 token 的时间之和 | 这些请求首 token 后的实际解码轮数之和 |
| TPOT，ms/token | 同上 | 各请求输出 token 数减一后求和 |
| 每轮有效输出 | 首 token 后实际交付的 token 总数 | 首 token 后实际解码轮数之和 |
| 原始接受率 | 验收通过的草稿 token 总数，包含末轮裁剪前的候选 | 提出的草稿 token 总数 |

**TPOT = ITL ÷ 每轮有效输出。** 投机模式的一轮解码包含草稿提出、目标验证和结果处理。关闭投机时，一次目标前向生成一个 token，ITL 和 TPOT 数值相同。投机时，草稿提出五个候选，目标一次验证六行。接受前 k 个后，随包输出一枚目标预测，遇到输出上限会裁剪。首 token 由预填产生。每轮交付 1 到 6 枚，单个请求可连续执行多轮。

以[先前的 6K 直调测量](data/ds41-context.jsonl.gz)为例，整轮图和提交图都已开启。首 token 后还有 63 枚，10 轮各交付 6 枚，末轮交付 3 枚。55/55 个草稿通过验收。平均耗时 56.795 ms，**ITL 5.1632 ms/轮，TPOT 0.9015 ms/token**。早期逐步贪心实测 159.2949 ms/token，图覆盖和特化路径不同，不能用两者相除估算投机的独立贡献。

[统计实现](../hybridinfer/core/timing.py)使用原生引擎与直调路径的逐轮记录。完整引擎优先从验证直方图求和，与 `num_spec_steps` 核对。只有计数缺失时才用首包之后的交付次数估算，标记 `itl_estimated`。单 token 请求没有 ITL。历史字段 `itl_p95_ms`、`itl_p99_ms` 和 `itl_mean_ms` 仍对应逐 token 交付间隔，同包其余 token 的间隔为零。当前四组表格以 `itl_ms` 表示每轮均值，`token_gap_p95_ms` 和 `token_gap_p99_ms` 单列交付间隔。多槽场景用每槽自己的结束时刻，剔除已经完成的槽继续留在固定图中的轮次。

## 四组实测

[最近六次提交、代码版本和接口差异](DS41-TP8-COMMITS.md) · [四组结果明细](data/ds41-four-way.json) · [校验器](ds41_four_way.py)

每格依次为 **ITL（ms/轮） / TPOT（ms/token）**。长度按用户 token 数统计，另有 1,024 个相同系统位置。四组正式请求实际命中的用户前缀长度均为输入长度减 128。每档预热 1 次、正式测量 5 次。重复输入每次都生成 64 枚，均为 11 轮，平均 5.7273 token/轮，原始接受率 100%。这组数据的 TPOT 差异来自轮耗时。

| 输入 | 命中率 | TPOT41-Stock | TPOT41-Optimized | vLLM-Ascend-Stock | vLLM-Ascend-Direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6K | 97.92% | 4.121 / 0.7195 | 4.123 / 0.7200 | 4.123 / 0.7199 | 4.059 / 0.7087 |
| 16K | 99.22% | 4.174 / 0.7288 | 4.159 / 0.7262 | 3.983 / 0.6955 | 4.406 / 0.7694 |
| 64K | 99.80% | 4.353 / 0.7600 | 4.308 / 0.7521 | 4.431 / 0.7737 | 4.211 / 0.7353 |
| 128K | 99.90% | 4.604 / 0.8038 | 4.474 / 0.7812 | 4.380 / 0.7647 | 4.255 / 0.7430 |
| 256K | 99.95% | 5.210 / 0.9097 | 4.966 / 0.8670 | 4.445 / 0.7761 | 4.763 / 0.8316 |

- TPOT41-Stock 在独立构建中选 `tp8`。TPOT41-Optimized 用 `auto` 选短序列路径和长序列索引分摊路径。两组通过快照恢复前缀。
- vLLM-Ascend-Stock 使用 vLLM 0.35.0、V1 引擎、worker v2、分支自带的低时延执行路径和自动前缀缓存。插件保留分支头代码。指定算子仓的主干缺少 6 项接口，实际使用作者 `ascendc` 分支及 [C2 和 ui32 兼容修改](../tools/vllm_ascend/ascend950/dsv41-kernels-c2.patch)。本结果不能声称为两个指定仓库零改动运行。
- vLLM-Ascend-Direct 只接入模型执行器。HybridInfer 管理前缀、请求、验证和页表。主表固定使用 `dspark_inline_heads_graph` 五档数据，保持同一构建与开关。模型插件使用 MX 和尾部条件修改。为与完整引擎对齐，直调使用相同的算子包，主表不使用改变路由顺序的 FP4 实验修改。
- 四组是独立进程的实测。完整引擎记录控制器 DELTA 交付时间，其他三组记录 rank 0 交付时间。完整引擎包括进程间传输。不能将组间差额直接归因于单个算子。6K 三组基线首次测量相差不足 0.001 ms/token，低于复测波动。

### 首轮、后续轮次和实际吞吐

下表的第一轮指首 token 交付之后的**第一次解码**。它包含预填转入解码的开销，保留在 ITL 内。后续十轮单列。解码吞吐按 1,000 ÷ TPOT 计算，整请求吞吐为输出 64 枚除以包含预填和收尾的请求秒数。

| 输入 | 后端 | TTFT ms | 首轮 ms | 其余轮均值 ms | 解码 token/s | 整请求 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6K | TPOT41-Stock | 177.60 | 4.655 | 4.068 | 1389.8 | 286.9 |
| 6K | TPOT41-Optimized | 182.93 | 4.780 | 4.058 | 1389.0 | 280.2 |
| 6K | vLLM-Ascend-Stock | 209.63 | 9.887 | 3.547 | 1389.1 | 251.0 |
| 6K | vLLM-Ascend-Direct | 199.39 | 4.340 | 4.031 | 1411.1 | 262.2 |
| 16K | TPOT41-Stock | 192.72 | 4.675 | 4.124 | 1372.1 | 268.0 |
| 16K | TPOT41-Optimized | 195.87 | 4.677 | 4.107 | 1377.0 | 264.7 |
| 16K | vLLM-Ascend-Stock | 206.27 | 7.926 | 3.589 | 1437.9 | 255.9 |
| 16K | vLLM-Ascend-Direct | 203.77 | 7.034 | 4.144 | 1299.7 | 253.7 |
| 64K | TPOT41-Stock | 259.23 | 4.806 | 4.307 | 1315.8 | 208.3 |
| 64K | TPOT41-Optimized | 261.74 | 4.809 | 4.257 | 1329.6 | 206.9 |
| 64K | vLLM-Ascend-Stock | 220.56 | 11.673 | 3.707 | 1292.5 | 237.6 |
| 64K | vLLM-Ascend-Direct | 197.17 | 4.443 | 4.188 | 1359.9 | 262.8 |
| 128K | TPOT41-Stock | 416.85 | 5.117 | 4.552 | 1244.0 | 136.9 |
| 128K | TPOT41-Optimized | 421.81 | 5.037 | 4.418 | 1280.1 | 135.8 |
| 128K | vLLM-Ascend-Stock | 221.66 | 11.051 | 3.713 | 1307.6 | 237.2 |
| 128K | vLLM-Ascend-Direct | 198.22 | 4.509 | 4.230 | 1346.0 | 261.1 |
| 256K | TPOT41-Stock | 458.70 | 5.748 | 5.156 | 1099.2 | 124.0 |
| 256K | TPOT41-Optimized | 460.56 | 5.465 | 4.916 | 1153.4 | 124.2 |
| 256K | vLLM-Ascend-Stock | 242.17 | 11.282 | 3.761 | 1288.5 | 219.9 |
| 256K | vLLM-Ascend-Direct | 208.90 | 7.094 | 4.530 | 1202.5 | 244.8 |

vLLM-Ascend-Stock 的首个解码轮约为 7.93–11.67 ms，后续每轮约为 3.55–3.76 ms。只截取后十轮会低估用户观察到的平均轮耗时。16K 的 TPOT 比 TPOT41-Optimized 低约 4.2%，64K 高约 2.9%，256K 低约 10.5%。不同加载间的差异没有配对置信区间。

冷启动也要分开看。TPOT41-Stock 和 TPOT41-Optimized 的引擎加载计时分别为 271.76 和 271.01 秒。vLLM-Ascend-Stock 为 569.65 秒，包含引擎进程和图捕获。它通过每档的首次请求建立缓存，6K 首次请求的 TTFT 为 18.80 秒。直调将部分编译、前缀安装和捕获留到预热阶段，加载数值不代表完整就绪时间。

[第二次独立启动的完整引擎](data/ds41-stock-replay.jsonl.gz)复用了编译缓存，加载时间为 292.38 秒，五档 TPOT 依次为 0.7750、0.7604、0.7767、0.7832、0.7943 ms/token。两次都用原版引擎、同样的权重与输入，正式测量期间没有逐层观察函数。中英文主探针输出和验收直方图均在独立启动间复现。主表保留第一次独立测量，第二次用于核查命中情况和跨启动波动，不能用不同轮次的最低值拼成一列。

### 输出一致性与接受率

重复样本 4 组 × 5 档 × 5 次，共 100 条正式输出，另有 20 条主表预热输出，均通过 TPOT41-Stock 的 64-token 摘要对照。所有正式值的 ITL 都使用实际轮数。每组另有两条非重复探针，复用相同的 6K 档前缀，分别接上 119 枚英文后缀与 93 枚中文后缀，逐位置比对 32 枚输出的前缀摘要。下表首差列供观察跨框架差异，位置从 1 开始，原始 JSON 索引从 0 开始。**验收基准是 vLLM-Ascend-Stock**。在同一输入上直接比对原版和直调版每个位置的输出摘要。两者与 TPOT41 的英文差异只记录。投机接受数与逐步贪心结果单列诊断。

| 探针 | 后端 | 与 TPOT41-Stock 首个差异 | 接受/提出 | 轮数 | token/轮 | 输出摘要前缀 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 英文 | TPOT41-Stock | 一致 | 22/65 | 13 | 2.385 | `6d5089079b` |
| 英文 | TPOT41-Optimized | 一致 | 22/65 | 13 | 2.385 | `6d5089079b` |
| 英文 | vLLM-Ascend-Stock | 第 10 枚 | 25/55 | 11 | 2.818 | `ae1dce05b2` |
| 英文 | vLLM-Ascend-Direct | 第 10 枚 | 24/55 | 11 | 2.818 | `d086ea581c` |
| 中文 | TPOT41-Stock | 一致 | 20/55 | 11 | 2.818 | `e9ecde011f` |
| 中文 | TPOT41-Optimized | 一致 | 20/55 | 11 | 2.818 | `e9ecde011f` |
| 中文 | vLLM-Ascend-Stock | 一致 | 20/55 | 11 | 2.818 | `e9ecde011f` |
| 中文 | vLLM-Ascend-Direct | 第 5 枚 | 23/40 | 8 | 3.875 | `be8986fcb2` |

[两次独立启动](data/ds41-stock-replay.jsonl.gz)的 vLLM-Ascend-Stock 主探针输出相同。第二次启动记录了实际命中位置。以下是与原版直接对照的结果，TPOT41 结果不进入两条 vLLM 路径之间的比较。

| 主探针 | 原版命中 | 直调命中 | 原版输出摘要 | 直调输出摘要 | 首次不同 | 验收 |
|---|---:|---:|---|---|---:|---|
| 英文 | 7040 | 7040 | `ae1dce05b2` | `d086ea581c` | 第 21 枚 | 失败 |
| 中文 | 7040 | 7040 | `e9ecde011f` | `be8986fcb2` | 第 5 枚 | 失败 |

[原版](data/ds41-stock-replay.boundaries.jsonl.gz)与[直调](data/ds41-heads.boundaries.jsonl.gz)分别按指定长度重建前缀。两组实际命中均与要求相符。严格检查要求两边主探针实际命中 7040 个位置，边界探针逐条命中设定的位置。下表是**直调相对原版的第一个不同 token**。在完全相同的输入 token 下，两组仅 2/10 完全相同。

| 重新建立的前缀长度 | 英文 | 中文 |
|---:|---:|---:|
| 7040 | 21 | 5 |
| 6912 | 10 | 一致 |
| 6784 | 10 | 5 |
| 6144 | 20 | 9 |
| 0 | 16 | 一致 |

即使命中数量相同，构建前缀时执行的计算也可能不同。原版主测试先运行完整 7168 个位置的输入，边界诊断先清空请求缓存，再只预热指定长度。原版英文主探针、单独预热 7040 的边界探针、附加追踪请求的摘要前缀依次为 `ae1dce05b2`、`985a7476ee`、`2406798328`。冷请求的两条诊断摘要也不同。不能挑选不同缓存状态的结果当作通过，不能因此认定差异由某个算子引起。

[原版验证输入](data/ds41-stock-replay.trace.jsonl.gz)与[直调验证输入](data/ds41-heads.trace.jsonl.gz)逐轮记录锚点和五个候选的联合摘要。命中 7040 后，英文第 6 轮、中文第 2 轮首先不同。冷请求对应第 3、2 轮。四条的首轮输入都相同，冷请求中文最终输出相同。原版预填主干加载了编译图，没有获得 Python 逐层观察值，不能据此判断某一层输出是否相等。

### 原版重建缓存也可能改变英文输出

[第三次独立启动](data/ds41-stock-repeat.jsonl.gz)保持相同的最大模型长度 264192，只运行 6K。三次启动后的**首组**原版探针逐前缀摘要全部一致，完整引擎验收基准据此固定。随后在第三次启动的同一个引擎内连续清空并重建三次前缀，每次重新执行相同的六条 7168 位置请求，再按相同顺序测试英文、中文。[重建记录](data/ds41-stock-repeat.rechecks.jsonl.gz)全部命中 7040 个位置，输入摘要完全相同。

| 同一原版引擎 | 英文摘要 | 英文相对初次的首差 | 英文接受/提出 | 中文摘要 | 中文接受/提出 |
|---|---|---:|---:|---|---:|
| 初次 | `ae1dce05b2` | 一致 | 25/55 | `e9ecde011f` | 20/55 |
| 重建 1 | `511c0ad7b5` | 第 12 枚 | 21/70 | `e9ecde011f` | 23/40 |
| 重建 2 | `d4f28d2bb2` | 第 21 枚 | 24/55 | `e9ecde011f` | 23/40 |
| 重建 3 | `56e5caf317` | 第 12 枚 | 24/60 | `e9ecde011f` | 23/40 |

前两次重建未安装观察函数，已经出现英文差异。最后一次才采集送入采样器的批次信息。英文和中文的实际行数与填充后行数分别都是 119 和 93，起点均为 7040。各自的输入 token 摘要也与直调侧一致，排除了这两条样本的额外行填充。中文交付的 32 枚 token 完全相同，验收轮数却从 11 降到 8，每轮实际输出由 2.818 增至 3.875 枚。假设 ITL 不变，TPOT 会随轮数下降约 27.3%。这里没有用附加探针推算真实服务延迟。

这说明前缀重建之后，原版英文输出本身也需要检查。现有证据无法保证任意缓存历史下逐 token 一致。原版自身的变化不能解释或豁免直调的中文差异，也不改变主探针的固定验收标准。要求与原版保持相同执行行为时继续选择 `backend="vllm-ascend", mode="engine"`。

即使交付的 32 枚输出完全相同，各引擎的草稿也可能不同。每轮有效输出等于 31 除以验证轮数。只在每轮耗时不变、忽略末轮裁剪的近似下，每轮输出才可用 `1 + 5 × 接受率` 估计。接受率下降会放大每个 token 分摊的耗时。重复序列的全接受结果不能代表普通业务文本。两条探针也不足以评估模型整体质量。

## 设备侧定位

每档另起一条已预热请求，在首 token 产生后抓取八卡 Level1 时间线。每次校验输出后才保存记录。[聚合脚本](ds41_device.py)剔除采集开始时的同步屏障和 HCCL 重复记录，按卡取算子区间并集，按轮归一，最后对八卡求平均。时间跨度从屏障后首个任务起点到最后任务终点，不含调用者收到结果的全部时间。未覆盖时间指时间线中没有被所采算子覆盖的区间，可能含等待、拷贝、调度和未采集任务，不能等同于 CPU 执行时间。采集会引入额外耗时，报告中的 ITL 均取自未开启采集的正式请求。

**优化前的直调**使用独立草稿 KV 提交图和部分 FP4 修正。单位为 ms/轮，每格依次给出采集跨度、算子区间并集、未覆盖时间。

| 输入 | TPOT41-Optimized | vLLM-Ascend-Direct 独立提交图 |
| --- | ---: | ---: |
| 6K | 4.099 / 4.093 / 0.006 | 5.248 / 4.442 / 0.806 |
| 16K | 4.146 / 4.140 / 0.006 | 5.337 / 4.493 / 0.843 |
| 64K | 4.293 / 4.287 / 0.006 | 5.406 / 4.585 / 0.822 |
| 128K | 4.455 / 4.449 / 0.006 | 5.485 / 4.656 / 0.828 |
| 256K | 4.957 / 4.951 / 0.006 | 5.499 / 4.652 / 0.847 |

- [TPOT41-Optimized](data/ds41-four-optimized-device.json)每轮 94 个设备任务，未覆盖约 0.006 ms。40 个目标 MoE 核累计约 1.91–2.00 ms，`megamla_pair` 从 0.541 增至 1.248 ms。长序列主要增量集中在后者。
- [直调旧路径](data/ds41-rowfix-device.json)每轮八卡平均 231.75 个设备任务。6K 采集跨度多 1.149 ms，其中未覆盖区间多 0.800 ms。16K 多 1.191 ms，其中未覆盖区间多 0.837 ms。256K 的直调算子区间并集已少 0.299 ms，仍被多出的 0.841 ms 空档抵消。
- 直调旧路径 6K 每轮在 `PadV3` 及 `Cast` 前累计未覆盖 0.347、0.286 ms，分别集中在独立提交图之前和下一轮输入准备期间。6K 至 256K，二十层融合核从 1.632 增至 1.734 ms，QLI-CP8 从约 0.037 增至 0.101 ms。仅优化索引无法解释短序列差距。
- 旧路径每轮还有全词表投影、六次选词及广播。6K 的 MatMulV3 共约 0.184 ms，广播约 0.076 ms。算子时间可能重叠，不能直接相加当作可节省的墙钟时间。

## FP4 MoE 与图回放改动

以下第 1、2 项是独立的数值诊断。它们改变了目标算术顺序，不作为 vLLM 原版的一致性基线。

1. **固定每行的六条路由。** 原实现跨行按专家合并，路由排序位置会改变 FP32 分组累加和下投影切分。修改后目标 T6 保持 36 个描述符，行内按专家号、原路由顺序排序。每行固定六个位置，每个描述符只拥有一行。以独立 T1 为参考，[八卡合成权重测试](data/ds41-fp4-rows.jsonl.gz)在交错、完全共享、四行周期三种模式下，原最大绝对误差为 0.000977、0.001709、0.000977，按行修正均为 0。T6 本地核三组平均耗时由 242.96、238.05、237.47 微秒变为 242.93、237.15、237.64 微秒。另一次共享优化只完成交错组，不纳入结论。
2. **覆盖真实发射的内核。** 仅修正 3 个本地与 6 个单层内核时，真实 L1 的 T2 至 T6 共 15 组局部误差为 0，但[英文后缀](data/ds41-rowfix.probes.jsonl.gz)在第 10 枚输出处分叉。同一历史下，T1 与 T6 对两枚候选的分差从 +0.875 变为 −0.375。只改动未来候选，分差变成 +1.3125。[预编译修正](../tools/vllm_ascend/ascend950/ds41_row_fp4.py)继续覆盖 7 个多层融合变体，处理独立 UB 和合并 UB 的 0、320 个 int32 偏移。[运行时编译修正](../tools/vllm_ascend/ascend950/ds41_row_dsl.py)同步目标验证的向量表达式，保留草稿与独立预填分支。预填若调用相同本地 T6 内核也可能改变数值，所以每次都重新生成同构建的贪心参照。
3. **将草稿 KV 写入整轮图。** 目标验证保留 L37、L38、L39 辅助状态。在当前请求已保留的六行私有区写入草稿 KV。图外只返回五个候选和六个预测。主机处理验收、EOS 和末轮截断，再检查草稿与目标的已提交位置。未接受部分留在可见长度之外，后续轮从实际提交点覆盖。共享前缀的最后一个非完整页与环形状态会先复制。受控回退按 0 到 5 枚接受数循环三次，每个长度核对 18 轮位置和最终输出。
4. **分片输出头。** 草稿使用本地 16,160 列词表分片和五步 Markov 链。验证侧按卡、行和块保留 FP32 最大分数及局部词号，跨卡只传每卡 96 个 FP32 值，在八卡的 64 个候选对中选出每行词号。相同分数取较小索引。保留主机验收和 KV 所有权。

5. **在验证图中复用原版的联合 Engram 投影。** 第 1、14 层（从 0 计）共享原版的两表查询入口，历史窗口由 HybridInfer 根据已交付 token 更新。分片模式仍由 HybridInfer 组装锚点和五个候选。不依赖上游调度器。
6. **减少主机交互。** 图内提交时复用固定页主机缓冲区，直接写图输入、读 11 个整数，每轮在当前流同步一次。独立的 Triton 开关合并六行位置、槽地址、历史与草稿输入的构造，并以另一核执行分片选词，保留从低到高的词表顺序。CPU 解释器覆盖跨页、回绕、同分和不同分片。两项开关都保留普通路径。

[五档交替配对](data/ds41-heads-screen.json)只改变同一进程中的提交和输入输出路径。两组都启用分片输出头与两层 Engram 投影。控制组独立提交草稿 KV，候选组把提交放入整轮图并启用固定主机缓冲区、融合寻址及选词。每档保留五次顺序交替测量。HybridRSI 要求最小收益为 1%，逐 token 交付间隔 P95 的最大增幅为 5%。下表正收益表示 TPOT 下降。

| 长度 | 独立提交 | 图内提交与融合 | 配对收益 | 95% 配对区间 | 候选请求 TPOT 中位数 | 最慢一轮，ms |
|---|---:|---:|---:|---:|---:|---:|
| 6K | 0.7964 | 0.7087 | 11.01% | 10.70% 至 11.33% | 0.7083 | 4.357 |
| 16K | 0.8125 | 0.7694 | 5.31% | −5.39% 至 11.39% | 0.7179 | 17.728 |
| 64K | 0.8271 | 0.7353 | 11.10% | 10.65% 至 11.55% | 0.7350 | 4.473 |
| 128K | 0.8316 | 0.7430 | 10.66% | 10.39% 至 10.91% | 0.7438 | 4.559 |
| 256K | 0.8398 | 0.8316 | 0.97% | −18.87% 至 11.06% | 0.7513 | 17.442 |

16K 的第 2 条正式请求首轮 17.728 ms，第 4 条第 6 轮 6.309 ms。256K 第 5 条请求的前两轮分别为 17.264 和 17.442 ms。表中均值完整保留慢轮。16K、256K 的收益区间均包含零，未通过配对性能筛选。采集请求与慢轮是分开的，不能依据另一条请求的时间线断定慢轮根因。逐包和逐轮记录可在[主日志](data/ds41-heads.jsonl.gz)和[分段记录](data/ds41-heads.stages.jsonl.gz)复查。

### 设备上的变化

下表均为单轮八卡平均，单位 ms。三个构建之间同时有算子、图内提交和输出头改动，跨进程的变化只用于定位，不给单一改动分摊收益。

| 长度与路径 | 任务数 | 任务跨度 | 算子区间并集 | 未覆盖时间 |
|---|---:|---:|---:|---:|
| 6K [旧路径](data/ds41-rowfix-device.json) | 231.75 | 5.248 | 4.442 | 0.806 |
| 6K [图内提交](data/ds41-inline-device.json) | 229.84 | 4.776 | 4.335 | 0.441 |
| 6K [分片与融合](data/ds41-heads-device.json) | 165.09 | 4.167 | 3.908 | 0.259 |
| 256K 旧路径 | 231.75 | 5.499 | 4.652 | 0.847 |
| 256K 图内提交 | 229.84 | 4.962 | 4.535 | 0.427 |
| 256K 分片与融合 | 165.09 | 4.366 | 4.092 | 0.275 |

6K 旧路径到分片与融合路径的跨度缩短 1.082 ms，其中算子区间并集减少 0.534 ms，未覆盖区间减少 0.547 ms。6K 的 `_prepare`、`_select` 分别为 4.084、2.820 微秒，原先的全词表 MatMulV3 与逐次广播不再出现在该时间线。剩余空档中 0.225 ms 位于下轮 `_prepare` 前。与 TPOT41-Optimized 相比，6K 的采集跨度仍多约 0.068 ms，未采集请求的均值则少约 0.064 ms。短序列不宜据此声称稳定领先。256K 的采集跨度比 TPOT41-Optimized 少 0.591 ms。

[前一版图内提交](data/ds41-inline.jsonl.gz)未启用分片头、联合 Engram 和 Triton 帮助核，五档 TPOT 分别为 0.8110、0.8152、0.8401、0.8446、0.8514 ms/token。[6K 单档验证](data/ds41-heads-smoke.jsonl.gz)只跑三对，开启分片头、联合 Engram 和固定主机缓冲区，未启用两处 Triton 融合，图内提交均值为 0.7194 ms/token。三次独立运行的中英文主探针及 10 个边界探针在直调路径内部完全一致。

### 缓存建立方式与短序列补测

[整页预热实验](data/ds41-warm-pages.jsonl.gz)在同一次加载中每档交替测量九对。该次只配置 6K 和 16K，最大模型长度由 264192 减至 18432，使用 `--full-warmup`。先预填含最后 128 个位置的完整请求，只保留完整的前缀页映射。后续请求为 C2 环形状态分配私有块并清零。对照 [vLLM 环形块管理](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/single_type_kv_cache_manager.py) 和 [Ascend 清零逻辑](https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/core/single_type_kv_cache_manager.py)，实现见 [Pages](../hybridinfer/backends/vllm_ascend/ascend950/pages.py)。保留原五档结果，两次加载的测量不合并。

| 长度 | ITL ms/轮 | TPOT ms/token | 请求 TPOT 中位数 | 最慢一轮 ms | TTFT ms |
|---|---:|---:|---:|---:|---:|
| 6K | 4.0928 | 0.7146 | 0.7136 | 4.489 | 207.91 |
| 16K | 4.1855 | 0.7308 | 0.7201 | 10.257 | 201.10 |

主探针与 vLLM-Ascend-Stock 的英文首差变成第 12 枚，中文为第 9 枚，仍未通过。将装入长度限定到切点且仅改变环形状态的处理时，[十个边界输出](data/ds41-warm-pages.boundaries.jsonl.gz)都和前一版直调相同。[额外追踪](data/ds41-warm-pages.trace.jsonl.gz)的四条请求与前一版直调的各层首尾行和逐轮输入摘要也一致。不能把主探针变化归结为环形清零。

### 编译预填对照

在相同解码实现上增加 `--compiled-prefill --compare-prefills`。[五档原始请求](data/ds41-compiled.jsonl.gz)中，模型加载为 92.70 秒，6K 首次安装前缀为 68.48 秒。运行日志记录 1 至 2048 行的编译范围，rank 0 的目标主干编译约 27.29 秒，包含在首次安装时间内。下表 TTFT 均来自命中前缀的正式请求。

| 输入 | TTFT ms | ITL ms/轮 | TPOT ms/token | 相对 TPOT41-Optimized 降幅 | 相对本进程独立提交图降幅 |
|---|---:|---:|---:|---:|---:|
| 6K | 214.11 | 4.085 | 0.7132 | 0.93% | 11.19% |
| 16K | 193.22 | 4.131 | 0.7213 | 0.67% | 12.50% |
| 64K | 192.46 | 4.321 | 0.7544 | −0.31% | 8.94% |
| 128K | 194.59 | 4.347 | 0.7590 | 2.85% | 11.89% |
| 256K | 195.27 | 4.299 | 0.7506 | 13.42% | 10.28% |

[本次交替配对](data/ds41-compiled-screen.json)五档均通过性能筛选。64K 有一轮 9.783 ms，128K 有一轮 9.562 ms。与未编译主表相比，16K、256K 的慢轮没有重现，但短样本无法证明编译预填消除了长尾。两次直调均有一档未超越 TPOT41-Optimized，不能跨进程逐档选择最优值来宣称全面领先。

[同一进程内的四组预填](data/ds41-compiled.prefills.jsonl.gz)固定权重、输入、解码图、缓存池以及后续请求顺序。每次重新装入前缀后，先连续执行六个重复请求，再执行中英文两条探针。以下为最终输出摘要前 10 位。

| 预填 | 建缓存时实际计算的位置数 | 英文 | 中文 | 与原版完全相同 |
|---|---:|---|---|---:|
| 常规 | 7040 | `d086ea581c` | `be8986fcb2` | 0/2 |
| 编译 | 7040 | `d086ea581c` | `be8986fcb2` | 0/2 |
| 常规 | 7168 | `be5359d522` | `9bea9bb864` | 0/2 |
| 编译 | 7168 | `be5359d522` | `9bea9bb864` | 0/2 |

四组实际复用 7040 个位置。相同预热内容下，单独改变编译开关未改变探针输出。仅凭此实验不能确定预填的具体哪一层导致了差异。即使交替配对性能通过，主探针失败仍会阻止启用。

[编译预填后的设备采集](data/ds41-compiled-device.json)仍为每轮平均 165.09 个设备任务。6K、256K 跨度分别为 4.174 和 4.355 ms，未覆盖约 0.271、0.270 ms。与前一轮同长度设备采样接近。

## 复测与回退

完整引擎与模型直调请使用不同的工作树。在已安装匹配的 vLLM、插件二进制与厂商算子环境下，按[插件安装说明](../docs/VLLM-ASCEND.md)和[模型直调说明](../docs/VLLM-ASCEND-MODEL.md)分别配置对应环境。下列变量均为自己的本地路径。完整引擎的 `VA_STOCK` 和 `DK_STOCK` 仅准备一次，直调使用另一对新目录。按模型检查点的本地信任设置决定是否添加 `--trust-remote-code`。

```bash
python -m benchmarks.prepare_vllm_ds41 "$VA_SRC" "$DK_SRC" "$VA_STOCK" \
    --profile qli_cp8 --kernel-dest "$DK_STOCK"
python -m benchmarks.prepare_vllm_ds41 "$VA_SRC" "$DK_SRC" "$VA_DIRECT" \
    --profile qli_cp8 --kernel-dest "$DK_DIRECT" --mx --direct-graphs
make -C "$DK_STOCK/ascendc" check install
make -C "$DK_DIRECT/ascendc" check install
```

运行前把对应的插件目录和算子包的 `src` 放到各自 Python 环境，避免混用预编译库和运行时缓存。按模型、权重、算子版本单独准备前缀快照。各次运行必须使用独立输出目录。两个 TPOT41 构建分别以 `tp8` 和 `ascend950` 运行 [ds41_compare.py](ds41_compare.py)，传入各自的 `--tpot41` 和 `--cache`。模型直调采用八个进程，完整引擎从一个控制器启动。

```bash
export PYTHONPATH="$PWD:$PWD/benchmarks:$PYTHONPATH"
lengths="6144 16384 65536 131072 262144"
python -m benchmarks.ds41_vllm_stock "$MODEL" --tpot41 "$STOCK" \
    --lengths $lengths --repeats 5 --check-boundaries --trace-parity --output "$OUT_ENGINE/results.jsonl"
torchrun --standalone --nproc-per-node=8 benchmarks/ds41_compare.py direct "$MODEL" \
    --tpot41 "$STOCK" --kv-gib 4 --dspark --graphs --repeats 5 \
    --lengths $lengths --profile-lengths 6144 262144 --check-rollback --probe-outputs \
    --trace-rounds --check-alternate --check-boundaries --trace-parity --pair-inline-heads --paired-engram --pinned-round --fused-round-io \
    --output "$OUT_DIRECT/results.jsonl"
```

`--pair-inline` 对照独立提交与图内写入，`--pair-inline-heads` 在分片输出头下对照同一项。每次配对交替执行顺序。复现整页补测时选择 `--lengths 6144 16384 --repeats 9` 并加入 `--full-warmup`，去掉 `--profile-lengths` 及其参数、`--trace-rounds` 和 `--check-alternate`。复现五档编译对照时，在原五档命令后追加 `--compiled-prefill --compare-prefills`。复现原版缓存重建时，在完整引擎命令中只保留 `--lengths 6144`，去掉 `--check-boundaries --trace-parity`，追加 `--capacity 264192 --repeat-probes 3`。每档正式请求之外的单独性能采样必须复现相同输出。先用配套的 msprof 导出每个采集目录的 `op_summary*.csv`，再执行 `python -m benchmarks.ds41_device "$OUT_DIRECT"`。复现九内核中间版需从干净副本开始，在 make 之前单独执行 `python tools/vllm_ascend/ascend950/ds41_row_fp4.py "$DK_DIRECT/ascendc" --skip-track`，使用 `--pair-context --isolate-target`。如需离线构建完整实验版本，去掉 `--skip-track`，并对单独的运行时副本执行 `python tools/vllm_ascend/ascend950/ds41_row_dsl.py "$DK_DIRECT/src/dsv41_kernels/moe/fp4_moe.py"`。中间版使用 C2 参数修正，未用到额外的 ui32 枚举映射。

离线复算用同级目录的 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI/tree/7ed52c6)。运行时无需导入优化框架。下列复算命令可分别运行。前缀或输出不满足验收条件时，校验程序打印报告并返回非零状态。`--trace` 只用于定位观察到的首次分叉。`--stock-rechecks` 只校验原版自身的重复性。

```bash
export PYTHONPATH="../HybridRSI:$PWD:$PYTHONPATH"
python -m benchmarks.ds41_four_way \
    --tp8 benchmarks/data/ds41-four-stock.jsonl.gz \
    --ascend950 benchmarks/data/ds41-four-optimized.jsonl.gz \
    --vllm benchmarks/data/ds41-stock-vllm.jsonl.gz \
    --direct benchmarks/data/ds41-heads.jsonl.gz --mode dspark_inline_heads_graph
python -m benchmarks.ds41_step_screen benchmarks/data/ds41-heads.jsonl.gz \
    --lengths 6144 16384 65536 131072 262144 --repeats 5 --diagnostics \
    --stock benchmarks/data/ds41-stock-replay.jsonl.gz --check-boundaries
python -m benchmarks.ds41_stock_parity benchmarks/data/ds41-stock-replay.boundaries.jsonl.gz \
    benchmarks/data/ds41-heads.boundaries.jsonl.gz --boundaries
python -m benchmarks.ds41_stock_parity benchmarks/data/ds41-stock-replay.trace.jsonl.gz \
    benchmarks/data/ds41-heads.trace.jsonl.gz --trace
python -m benchmarks.ds41_stock_parity benchmarks/data/ds41-stock-repeat.jsonl.gz --stock-rechecks
python -m hybridrsi cycle benchmarks/data/ds41-gates.json --waiting
python benchmarks/check_scale.py
```

原始请求记录见 [TPOT41-Stock](data/ds41-four-stock.jsonl.gz)、[TPOT41-Optimized](data/ds41-four-optimized.jsonl.gz)、[vLLM-Ascend-Stock](data/ds41-stock-vllm.jsonl.gz)、[vLLM-Ascend-Direct](data/ds41-heads.jsonl.gz)。历史多批的 [814 条请求时间线](data/ds41-scale-timeline.csv)、[逐组 ITL](data/ds41-scale-itl.csv) 和 [B1 结果](data/ds41-scale-b1.csv)均使用相同定义重算。旧日志中 `itl_mean_ms` 的含义保留，当前 `itl_ratio` 比较轮耗时，`tpot_ratio` 比较平均 token 耗时。

回退时将 `inline_context`、`sharded_heads`、`paired_engram`、`fused_round_io`、`pinned_round` 和 `compiled_prefill` 关闭，恢复 `round_graph=True, context_graph=True` 可回到独立提交图。要关闭投机，去掉请求的 `dspark`。要撤销 FP4 改动，需要切回未修改的算子包、动态库和独立编译缓存。所有候选仅对 B1、固定 TP8、匹配的 DS41 模型适用，不修改多槽服务默认行为。
