# DS41 TP8 的四组对照与最近六次提交

2026-12-25 核对 [feat/dsv41-low-latency-tp8](https://github.com/linfeng-yuan/vllm-ascend/tree/feat/dsv41-low-latency-tp8) 的 GitHub 提交列表，分支头为 `2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1`。以下为该版本的一阶父提交链和逐次 diff。每行说明代码提供的能力，实际执行还取决于设备、图捕获时的状态和页面布局。

## 四组如何区分

| 统一名称 | 调度及 KV 归属 | 测量入口与区别 |
|---|---|---|
| TPOT41-Stock | HybridInfer 的 TPOT41 适配器 | 固定原版构建，显式 `plan=tp8`，不装载优化变体 |
| TPOT41-Optimized | 同一个适配器 | 单独的优化构建，`plan=auto`。本矩阵 6K、16K 走短序列策略，64K、128K、256K 走索引分摊策略，细节见[基准](DS41-REPLAY.md) |
| vLLM-Ascend-Stock | vLLM 0.35.0 V1 引擎、worker v2、调度器及自动前缀缓存 | 一个进程调用 `LLMEngine.from_engine_args`，由引擎启动八个工作进程，按 DELTA 结果交付。启用本分支自带的 `latency_specialized`。保留引擎自己的 DSpark 和图策略 |
| vLLM-Ascend-Direct | HybridInfer 单请求调度器和页表 | 八个 rank 直接调用模型，自己负责图回放、逐轮验收、回滚与提交。不实例化 vLLM 的 LLMEngine、ModelRunner 和调度器 |

“Stock”用于区分引擎执行方式。涉及兼容补丁时必须另外写明版本和改动，不能把兼容运行称为两个上游仓库原样运行。四组都使用单请求、八路张量并行。一次验证中的六行是一个锚点和五个候选，不能解读为六个并发请求。

## 按时间从早到晚分析

| 提交 | 文件数及增删 | 改动和对照意义 |
|---|---:|---|
| [`5e0f0d9f4`](https://github.com/linfeng-yuan/vllm-ascend/commit/5e0f0d9f4b73e1fd7d7b65e42fab76e99480cf0b) | 9，+478 / −11 | 统一入口 `decode_backend=latency_specialized`，解析 `monokernel` 并应用 NZ 权重模式。初始化 TP8 UbMem 通信、FP4 权重分片和本地 MoE。上游校验 950DT、DS41、八路 TP、五个 DSpark 候选和完整解码图，并限制其他并行方式。只打开开关不足以证明融合层已命中。 |
| [`cd7e6d757`](https://github.com/linfeng-yuan/vllm-ascend/commit/cd7e6d75786c66f4c3e1d6054f5ae2d3e30b779a) | 10，+1623 / −46 | 将 40 层目标模型的 T6 执行与三层草稿模型的 T5 执行分开组织。增加多层描述符、Attention 前端、源层和消费层衔接、设备 Engram 及独立执行器。两条 vLLM-Ascend 路径都可复用模型层。 |
| [`bfbb08575`](https://github.com/linfeng-yuan/vllm-ascend/commit/bfbb08575e75e717da179ca889144da49bbbb918) | 12，+1184 / −62 | 接入 worker v2、图捕获、元数据回放和 DSpark 控制器。提供 MIX LMHead、分片采样、草稿与目标状态暂存。这些调用位于模型执行器之外。直调时需要显式接入，尤其要避免只取得延迟计算的占位输出。 |
| [`5e9a6a207`](https://github.com/linfeng-yuan/vllm-ascend/commit/5e9a6a20775a10c5858bdcad9312d2ffc6e18ede) | 7，+266 / −39 | 调整 Track F 分组与 C1 消费者描述符，引入 128K QLI-CP8，修正较大预填行数和 Engram 预热的条件。TP8 下动态 token 轴保留 BF16 路径。提交标题中的 41 个内核不代表每个长度实测都发射 41 个内核。 |
| [`70b512864`](https://github.com/linfeng-yuan/vllm-ascend/commit/70b51286416065a037168eebc28e8ff229a5991c) | 2，+3 / −3 | 只修改三处块表上限。QLI-CP8 上界从 1,056 列提高到 8,208 列，消费者投影与 C1 内联上界从 256 列提高到 8,208 列。该 diff 没有新增算子实现，需要外部包已有对应接口。 |
| [`2fc94e5c3`](https://github.com/linfeng-yuan/vllm-ascend/commit/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1) | 1，+14 / −2 | 允许短图中从候选源开始合并 L20–L39，并在非捕获阶段准备备用描述符。短图选择依赖实际 replay 上界位于 6 到 512。6K 至 256K 的解码不能据此宣称使用了二十层短图。 |

### 长上下文实际选择条件

[源层发布](https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/attention.py#L226)同时检查长图、`256 < block_table.shape[1] <= 8208`、压缩率为 2 或候选源，以及未选用 DeepSelect。相关源层为 L2、L8、L14 和 L20，后续 L24、L28、L32、L36 可消费候选。C1 的多层内联另有头层角色、压缩率和描述符要求。表宽受容量预分配影响，不能把 256 列机械换算成每次触发时的实际输入 token 数。这里的 CP8 属于索引算子内部分工。

## 算子配套实查

- [指定仓库 main](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/ebcaa045d20c26459905b32e46478d03c4ae1f91)搭配上述分支头，静态审计发现六项缺失。涉及 `long_consumer.project_indexed`、`qli_cp8.run_qli_cp8_for_layer`、`bind_c1_consumer_context`、描述符的两个参数 `consumer_weights` 和 `stage1_kinds`，以及发射函数的 `consumer_context`。相同 ABI 版本号不足以保证接口齐备。
- [作者的 ascendc 分支](https://github.com/linfeng-yuan/ascend-dsv41-kernels/tree/208b2fce96e35efc4bd0bccdf56547b6b6b9607a)通过 75 个静态导入检查。无设备容器复现两处失败。原始库枚举签名时遇到 `KeyError: ui32`。补上映射后，C2 内联重排收到多余的位置参数。应用[两处兼容补丁](../tools/vllm_ascend/ascend950/dsv41-kernels-c2.patch)后，156 个 AscendC 签名和 26 个源层配置通过。该检查不发射 NPU 内核。
- 容器未安装 `tile_kernels`。若实际调用六行 MX 转换，可用[限定形状的 MX 兼容实现](../tools/vllm_ascend/ascend950/vllm-ascend-ds41-mx.patch)。[尾部占位处理](../tools/vllm_ascend/ascend950/vllm-ascend-ds41-tail.patch)供直调图使用。完整引擎的对照需分别说明是否使用这些补丁。

## 贪心规则、投机与交付

逐步贪心与贪心投机都选择目标模型的最高分 token。前者每轮调用一次目标模型产生一个 token。后者先由草稿网络提出 5 个候选，目标一次验证 6 行。若接受前 k 个，在首个不一致处采用目标的选择。全中时再发一个目标 token。每轮交付 1 到 6 个，末轮按输出上限截断。对比精度时逐位置检查完整答案，草稿被拒本身不构成精度失败。

历史 [6K 回放](data/ds41-context.jsonl.gz) 使用投机、整轮图和已提交上下文图。首 token 后 63 个输出分 11 轮交付，ITL 为 5.1632 ms/轮，平均 5.7273 token/轮，TPOT 为 0.9015 ms/token。五次正式请求每次都接受了 55/55 个草稿候选。初期[逐步贪心对照](data/ds41-direct.jsonl.gz)为 159.2949 ms/token，未享受同样的整轮图和特化执行路径。两次试验的差异包含图覆盖与执行方式，不能直接用作投机的独立加速比。

## 复测约定

[完整引擎驱动](ds41_vllm_stock.py)从单个控制器启动。[其余三组驱动](ds41_compare.py)遵循各自的进程入口。两套驱动从同一个 [comparison_input](vllm_ds41.py) 构造 1,024 个系统位置与用户输入。按 6,144、16,384、65,536、131,072、262,144 分别统计。每档预热 1 次，正式 5 次，输出 64 个 token。两条 6K 非重复探针各生成 32 个 token，单独记录逐前缀摘要，不纳入耗时。

用[四组校验程序](ds41_four_way.py)复算首末 token 间隔除以 63 得到 TPOT。ITL 按首 token 之后实际每轮的平均耗时计算。先汇总五次请求的首末交付时间差，再除以总解码轮数。直调及两个 TPOT41 适配器使用逐轮记录。完整引擎使用验证直方图中各桶计数之和，缺失时才用交付次数减一估算，单独标记。另列逐 token 交付间隔 P95/P99，同包其余 token 间隔计零。历史日志中的 `itl_p95_ms`、`itl_p99_ms` 属于后者。按真实接受数与提出数之和计算投机接受率，缺少计数时保留空值。完整引擎的自动缓存命中数扣除系统前缀，其他三组核对固定 128 个未命中 token。若命中率低于 95%，单列该档，禁止输出相对加速。即便都超过 95%，命中数不同也会影响 TTFT。vLLM-Ascend-Stock 的时间包含引擎进程间传输，其余三组以 rank 0 的交付时间计量。两组差值不能全部归因于某个算子。

重放图的同进程开关使用[HybridRSI 配对筛选](ds41_step_screen.py)。不同构建的四组运行只能作为跨进程观测，不能合成同进程配对置信区间。
