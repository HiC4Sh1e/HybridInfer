# HybridInfer 直接调用 vLLM-Ascend 的 DS41 模型

**可行，推荐接入点为每个 TP rank 的 DS41 模型前向。** HybridInfer 决定哪些 token 在本轮参与计算，持有 KV 页号和请求进度。vLLM-Ascend 负责把张量变成模型所需的格式并运行网络。当前 `ds41 / vllm_ascend_model` 是单请求实验后端。已在无设备环境核对控制流，八卡权重加载、精度与时延尚待验证。

## 为什么用模型前向

| 接入位置 | 上游承担的工作 | 判断 |
|---|---|---|
| `LLMEngine.add_request/step` | 请求队列、调度、KV 管理、采样、进程间传输和模型执行 | [已有对照后端](VLLM-ASCEND.md)继续可选，独立于模型直调路径 |
| `NPUModelRunner.execute_model` | 解读调度结果、同步请求状态和块表，维护输入批次、投机状态和图 | 仍需生成上游调度协议，容易同时维护两份进度 |
| `AscendDeepseekV41ForCausalLM.forward` 和 `compute_logits` | 处理已排定的 token、位置、注意力元数据和 Engram 历史 | **本次选择**。同一入口覆盖预填、普通解码和满足条件的目标验证 |
| 只调用 `TargetSpecializedDecoder.try_forward` | 6 行单请求目标验证，返回隐状态，条件不符返回 `None` | 缺预填、一般解码和输出投影。需要保留外层模型的正常分支 |
| 只抽取 dsv41_kernels | 算子及部分跨层融合 | 还需维护权重布局、图、通信、草稿验证和所有回退分支，可按瓶颈选择性移植 |

检查依据包括 [Worker V2](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/worker/v2/model_runner.py)、[模型包装层](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/vl_model.py)、[语言模型](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/model.py)和[目标及草稿执行器](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/executor.py)。

## 分工和生命周期

```text
调用方启动八个 HCCL rank，每个进程各创建一个 worker
  HybridInfer.create → DS41Single.infer
    准入 → 预留 KV 页号 → 分块预填 → T=1 贪心循环 → 回收页号
    每次前向
      token、position、Engram 回看、KV 表、slot_mapping
        → RankTarget.forward → build_attn_metadata → set_forward_context
        → prepare_engram_inputs → model.forward → compute_logits
        → rank 0 选 token，TP 广播，HybridInfer 推进请求
```

- [DS41 请求循环](../hybridinfer/models/ds41_single.py)持有生成上限、EOS、分块边界、历史和提交位置。支持 B1，拒绝并发和嵌套多行。预填中间块不计算 logits，最后一块只对最后一行投影。每次提交一枚生成 token，回传 TTFT、TPOT、ITL。此路径没有自动前缀命中，投机指标留空。
- [每卡适配](../hybridinfer/backends/vllm_ascend/rank.py)调用权重加载器 `get_model`、静态布局工具、注意力 builder 和模型前向。输入位置为 int64，token、查询边界及序列长度为 int32。历史从最近的 token 向前排列，不足用 -1 填充。传入 `query_start_loc=[0,T]` 并在前向后等待 Engram 查表完成。缺少查询边界可能让上游按空历史处理。
- [启动示例](../benchmarks/vllm_ds41_rank.py)使用 `EngineArgs` 创建一次配置，注册昇腾算子和 TP 通信组。运行期间没有 `LLMEngine`、`EngineCore`、vLLM Scheduler、KVCacheManager 或 ModelRunner 实例。仍依赖 vLLM 0.35.0 的 Python 模块、算子库及设备环境。轻量化指执行路径与状态归属，暂未量化安装体积、内存或时延收益。
- 现有 [tpot41 对照](../hybridinfer/backends/tpot41.py)也由外部启动八个 rank，但将整次生成交给 `TPOTEngine.generate_stream`。本次直调交给外部模型的是一次前向。现有 [ascend950](../hybridinfer/backends/ascend950/ds41_runtime.py) 深度复用 tpot41 的权重和算子，仍是多槽、前缀共享、图重放和多批解码的主路径。这三个后端之间不能直接交换 KV 指针。

## KV 如何由 HybridInfer 管理

1. **启动时确定物理布局。** 从每层读取规格，按支持的布局确定组、张量形状和内核块宽。每卡 `kv_bytes` 由调用者提供，所有 rank 一致。使用上游低层分配和绑定函数创建模型需要的 packed cache 视图，预算之外还需给权重、临时区和通信留显存。HybridInfer 维护[页表与占用状态](../hybridinfer/backends/vllm_ascend/pages.py)。
2. **请求开始前一次准入。** 0 号块保留。普通组和 SWA 组按各自的逻辑块宽 `B` 预留 `ceil((输入 + 最大输出) / B)` 块，环形状态组各占一块。组间物理 ID 互斥，因为不同视图可以共用底层存储。表宽或容量不足时在前向前拒绝，不截断输入。
3. **每轮定位。** B1 内每组独占连续 ID，若首块为 `s`，位置 `p` 的槽为 `s × B + p`，等价于 `table[p // B] × B + p % B`。一次张量运算覆盖各组。环形组通过块表定位，槽填 -1。每轮预填或解码先提交原始 token 的槽，再由上游生成压缩槽、SWA、C2 状态和 RoPE 元数据。避免重复压缩。后续若允许离散页，需要按表逐页索引。
4. **回收。** 新请求清零保留块与环形状态页，前向失败也会归还页号、清空表并停用失败的 worker。底层 KV 张量随模型持有，归还页号不会立即释放其设备存储。关闭后由启动进程清理通信与工作区。

此实现以连续页换取最小调度复杂度。它没有复用原生后端的 16 MiB 虚拟内存页。16 MiB 是字节映射粒度，插件的表项按缓存组的逻辑 token 块编号，压缩和环形组的写入规则各异。当前没有 SWA 提前回收、跨请求前缀命中、COW、多槽或在线抢占。长输入可能因保守预留而被拒绝。

## 投机验证的界限

常规 `infer` 走逐 token 贪心基线。单独的 `verify(prompt, drafts)` 预填后把首个预测和外部提供的 5 枚候选组成 6 行，取得目标模型的 6 个预测，计算连续接受长度和首个纠正 token 或奖励 token。即使所有候选都被接受，也在验证结束后归还整个请求的 KV。

专用解码由模型内部决定。目标 6 行必须是单请求、因果、无预填、无额外填充。草稿模型为 5 行非因果。只看形状会把恰好 6 行的预填尾块识别错。配置中的 DSpark 5 和 FULL 解码图选项用于满足插件的模型构造要求，当前前向使用 eager，尚未捕获图，也没有运行草稿模型。手工候选的通过率不能计为真实投机接受率。

后续接入 `DraftSpecializedDecoder` 还需串接 L37–39 辅助隐状态、草稿的上下文 KV、采样结果及未接受候选的回退。目标的已算位置、已交付 token 和下一枚尚未写入 KV 的 token 必须分开记账。尤其要核对跨页、C2 未完成压缩组、环形缓存和 Engram 历史。先用连续多轮拒绝 0 至 5 枚的用例逐步对照贪心输出，再启用图重放。

## 如何验证

按[依赖配对与构建](VLLM-ASCEND.md)准备 `track_f` 或 `qli_cp8`，使用独立环境。以下从 HybridInfer 根目录执行。环境中需包含插件和配套算子源码路径。

```bash
export PYTHONPATH="$PWD:$VA:$DK/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_ds41_direct.py'
python benchmarks/check_vllm_ds41_direct.py
```

[无设备集成检查](../benchmarks/check_vllm_ds41_direct.py)调用真实的模型包装层、语言模型入口、注意力元数据构造、请求分类、C2 槽转换、KV 组和目标执行器。输入为合成序列。设备探测、前向上下文、具体层计算、权重、通信、RoPE 和 Engram 算术被替换。两种组合的选择结果如下。

| 阶段 | 输入行数 | 进入专用目标分支 |
|---|---|---|
| 逐 token 基线 | 预填 8、预填 6、解码 1、解码 1 | 否、否、否、否 |
| 独立验证 | 预填 8、预填 6、验证 6 | 否、否、是 |

在已分配八卡环境中使用下列单机命令。8 GiB 为每卡 KV 预算示例。按实际内存调整。各 rank 运行相同的输入，进程内初始化一次。仅在已审查的检查点需要时增加 `--trust-remote-code`。

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
torchrun --standalone --nproc-per-node=8 benchmarks/vllm_ds41_rank.py "$DS41_MODEL" \
  --tpot41 ../tpot41 --kv-gib 8
```

脚本先对比 6K 用户输入、1,024 个系统位置、64 个输出的 TP8 摘要，再把贪心结果的 5 个后续 token 当作候选，比较 6 行验证预测与逐 token 结果。只用 tpot41 的输入模板和存档摘要。尚无这条直调路径的八卡运行结果。单次冷测也不能用于比较性能，后续需在相同前缀状态下预热和多轮计时。
