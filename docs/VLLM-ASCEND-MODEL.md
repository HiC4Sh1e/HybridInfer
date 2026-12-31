# HybridInfer 直接调用 vLLM-Ascend 的 DS41 模型

**可行，推荐接入点为每个 TP rank 的 DS41 模型前向。** HybridInfer 决定哪些 token 在本轮参与计算，持有 KV 页号和请求进度。vLLM-Ascend 负责把张量变成模型所需的格式并运行网络。当前 `backend="vllm-ascend", mode="direct"` 支持单请求。已验证八卡加载目标和草稿模型，精度、时间及限制见[分阶段验证](../benchmarks/DS41-DIRECT.md)。

**选择精度参照**　[四组对照](../benchmarks/DS41-FOUR-WAY.md)以 vLLM-Ascend-Stock 的相同输入、相同采样参数及实际输出作为直调实验的验收依据。两种 vLLM-Ascend 模式与 TPOT41 的英文差异只记录。未通过完整引擎对照的候选保留为实验选项。依赖原版输出语义时使用 [vLLM-Ascend-Stock](VLLM-ASCEND.md)。

**早期结果**　[六档对照和变体探针](../benchmarks/DS41-REPLAY.md)显示，开启整轮图和草稿提交图后，512K 的重复序列快于既有纯 TP8。另一个非重复提示上，普通 DSpark 与图重放都不同于逐 token 贪心。精确复现逐 token 输出时保留默认请求参数 `dspark=False`。不得把重复序列的性能推广到一般提示或多槽服务。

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
    准入 → 预留 KV 页号 → 分块预填 → T=1 贪心或 T=5 草稿与 T=6 目标循环 → 回收临时页号
    每次前向
      token、position、Engram 回看、KV 表、slot_mapping
        → RankTarget.forward → build_attn_metadata → set_forward_context
        → prepare_engram_inputs → model.forward → compute_logits
        → rank 0 选 token，TP 广播，HybridInfer 推进请求
```

- [DS41 请求循环](../hybridinfer/models/ds41_single.py)持有生成上限、EOS、分块边界、历史和提交位置。支持 B1，拒绝并发和嵌套多行。预填中间块不计算 logits，最后一块只对最后一行投影。请求返回前缀命中量、TTFT、TPOT、ITL、交付时间及可选投机统计。
- [每卡适配](../hybridinfer/backends/vllm_ascend/ascend950/rank.py)调用权重加载器 `get_model`、静态布局工具、注意力 builder 和模型前向。输入位置为 int64，token、查询边界及序列长度为 int32。历史从最近的 token 向前排列，不足用 -1 填充。传入 `query_start_loc=[0,T]` 并在前向后等待 Engram 查表完成。缺少查询边界可能让上游按空历史处理。
- [启动示例](../benchmarks/vllm_ds41_rank.py)使用 `EngineArgs` 创建一次配置，注册昇腾算子和 TP 通信组。运行期间没有 `LLMEngine`、`EngineCore`、vLLM Scheduler、KVCacheManager 或 ModelRunner 实例。仍依赖 vLLM 0.35.0 的 Python 模块、算子库及设备环境。轻量化指执行路径与状态归属，暂未量化安装体积、内存或时延收益。
- 现有 [tpot41 对照](../hybridinfer/backends/tpot41/ascend950/single.py)也由外部启动八个 rank，但将整次生成交给 `TPOTEngine.generate_stream`。本次直调交给外部模型的是一次前向。现有 [ascend950](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py) 深度复用 tpot41 的权重和算子，仍是多槽、前缀共享、图重放和多批解码的主路径。这三个后端之间不能直接交换 KV 指针。

## KV 如何由 HybridInfer 管理

1. **启动时确定物理布局。** 从每层读取规格，按支持的布局确定组、张量形状和内核块宽。每卡 `kv_bytes` 由调用者提供，所有 rank 一致。使用上游低层分配和绑定函数创建模型需要的 packed cache 视图，预算之外还需给权重、临时区和通信留显存。HybridInfer 维护[页表与占用状态](../hybridinfer/backends/vllm_ascend/ascend950/pages.py)。
2. **按请求准入。** 0 号块保留，各组从同一个 ID 空间分配。逻辑表要能覆盖所有位置，还要为一次验证可能多算的 5 行留空间。普通组按块宽分配，环形状态独占一块。滑窗组根据可见窗口、最大单次前向行数、5 行回退余量和块边界预留，历史页按逻辑块号轮转。内存不足时在执行前拒绝请求。
3. **前缀复用。** `worker.pin(ids)` 分块预填并固定一份不可变前缀，返回内容摘要。后续请求须提供 `prefix_ids=[key]` 和非空 `suffix_ids`。完整页直接共享，末尾未写满的页和环形状态复制到请求独占块。请求完成时清空活动表，固定前缀保留到 `unpin()`。句柄只在本实例有效，调用者负责所有 rank 的输入一致。这里的页是各组以 token 为单位的逻辑块，与原生后端 16 MiB 的虚拟映射页不同。
4. **顺序提交。** `committed` 始终指向首个未提交位置。预填只提交本块，贪心每步提交一行。异常退出释放临时页，前向失败的 worker 会拒绝后续请求，以免沿用设备侧不完整状态。

## 三层 DSpark 与回退

构造时指定 `dspark=True` 加载[草稿模型](../hybridinfer/backends/vllm_ascend/ascend950/dspark.py)。请求级 `dspark` 默认关闭，因此可在相同进程比较逐 token 解码和多轮投机。配置文件中的 5 表示每轮候选数，三层草稿权重和目标网络的辅助层号是两个独立概念。

- 预填由目标模型产生第一个 token。拼接第 37、38、39 层的辅助隐状态，生成三层草稿所需的上下文 KV。
- 以最后交付、尚未写入 KV 的 token 为锚点，再填 4 个噪声 token。T=5 草稿按非因果注意力生成隐状态，结合前一个 token 的 Markov 偏置逐步选出 5 枚候选。
- T=6 目标前向因果验证锚点和 5 枚候选。从左到右接受与目标预测一致的连续候选，在首个分歧处输出纠正 token。全部通过时追加奖励 token。
- 假设本轮接受 2 枚，交付 3 枚，新提交的 KV 是旧锚点和这 2 枚候选。纠正 token 留作下一轮锚点。目标页表的有效长度、Engram 历史和草稿上下文按相同边界推进。拒绝的后缀留在无效区域，后续写入会覆盖。遇到 EOS 或输出上限则按实际交付数提交。
- 原始接受率分母为每轮 5 枚，分子取验证成功数。尾轮被截断时，另看 `rounds` 每轮的起始位置、原始接受数和实际交付数。单独的 `verify` 仍支持外部提供候选做目标网络一致性检查。

## 图重放边界

`graphs=True` 启用输出阶段的固定形状图，目标输出头分 T=1 和 T=6 两个入口，T=5 草稿输出头包含 Markov 采样链。图按设备、流和输入形状及类型缓存，重放前复制新输入，返回结果独立保存。前向主体、动态注意力元数据、页表更新和回退保留在图外。`graph_stats()` 分别返回捕获次数、重放次数和超出容量后的普通执行次数。启用与否都必须逐个请求验证输出。

## 如何验证

按[依赖配对与构建](VLLM-ASCEND.md)准备默认 `pinned` 组合，使用独立环境。它提供完整的 `qli_cp8` 接口。以下从 HybridInfer 根目录执行。环境中需包含插件和配套算子源码路径。

```bash
export PYTHONPATH="$PWD:$VA:$DK/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p 'test_ds41_direct.py'
python -m unittest discover -s tests -p 'test_ds41_speculation.py'
python benchmarks/check_vllm_ds41_direct.py
python benchmarks/check_vllm_ds41_pages.py "$DS41_MODEL"
```

[无设备集成检查](../benchmarks/check_vllm_ds41_direct.py)调用真实的模型包装层、语言模型入口、注意力元数据构造、请求分类、C2 槽转换、KV 组和目标执行器。输入为合成序列。设备探测、前向上下文、具体层计算、权重、通信、RoPE 和 Engram 算术被替换。下表列出三组测试进入的分支。

| 阶段 | 输入行数 | 进入专用执行器 |
|---|---|---|
| 逐 token 基线 | 预填 8、预填 6、解码 1、解码 1 | 否、否、否、否 |
| 独立验证 | 预填 8、预填 6、验证 6 | 否、否、是 |
| 多轮投机 | 预填 8、预填 6、两组草稿 5 和验证 6 | 两轮均进入草稿和目标专用入口 |

在已分配八卡环境中使用下列单机命令。8 GiB 为每卡 KV 预算示例。按实际内存调整。各 rank 运行相同的输入，进程内初始化一次。仅在已审查的检查点需要时增加 `--trust-remote-code`。

```bash
# 先加载匹配的 CANN 环境，再加载插件已安装的算子包
source "$VA/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
torchrun --standalone --nproc-per-node=8 benchmarks/vllm_ds41_rank.py "$DS41_MODEL" \
  --tpot41 ../tpot41 --kv-gib 8
```

在设备初始化前确认插件能找到 `vllm_ascend_C` 和 `_cann_ops_custom/vendors/custom_transformer`。源码树里的占位目录无法提供算子。如果使用容器里的预编译扩展，检查实际的 `vendors` 目录是否存在。注册了 PyTorch 入口仍可能缺少 ACLNN 实现。

脚本先对比 6K 用户输入、1,024 个系统位置、64 个输出的 TP8 摘要，再把贪心结果的 5 个后续 token 当作候选，比较 6 行验证预测与逐 token 结果。只用 tpot41 的输入模板和存档摘要。

## 对齐单请求测试

在空输出目录运行，各日志只写一轮实验，脚本会追加记录。启动路径需允许插件写入 `runtime`。原生两组各用与快照相符的独立 tpot41 构建，`CACHE` 只指向自己生成并验证过的离线前缀。直连路径读取系统前缀模板，不加载 tpot41 权重实现。

```bash
python benchmarks/ds41_compare.py tp8 "$DS41_MODEL" --tpot41 "$STOCK" \
    --cache "$CACHE" --output stock.jsonl
python benchmarks/ds41_compare.py ascend950 "$DS41_MODEL" --tpot41 "$TUNED" \
    --cache "$CACHE" --output tuned.jsonl
torchrun --standalone --nproc-per-node=8 benchmarks/ds41_compare.py direct "$DS41_MODEL" \
    --tpot41 "$STOCK" --output direct.jsonl --dspark --graphs --lengths 6144
python benchmarks/ds41_compare_report.py stock.jsonl tuned.jsonl direct.jsonl
```

直连建议先运行 6K，验证后去掉 `--lengths 6144` 覆盖六档，并按实际规划提高 `--kv-gib`。默认每组预热一次、正式三次。固定最后 128 个用户 token 为未命中部分，生成 64 个 token。直连路径通过模型预填安装前缀，原生路径从快照恢复。安装耗时和启动耗时单列。TPOT 为第一枚到最后一枚交付时间差除以 63。ITL 为正式请求首末 token 时间差之和除以活跃解码轮数之和，单位为 ms/轮。三次请求的 189 个相邻 token 间隔用于交付间隔分位数，同一包内间隔记为零。吞吐同时给出解码和包含 TTFT 的口径。内存统计分别为各卡分配器已分配峰值、保留峰值和请求结束时设备占用量的最大值，后者包括外部分配。

## 直调主干图的开关和约束

主干图只用于 **DS41、TP8、B1、设备端 Engram、T=5/6**。下列开关在构造时指定，默认都关闭。每次请求仍需要 `dspark=True` 才会进入投机循环。

| 选项 | 运行范围 |
|---|---|
| `graphs=True` | 预填输出头、普通前向的目标输出头和草稿采样。可与下列任一选项组合。 |
| `step_graphs=True` | 草稿、目标各自捕获主干和输出。候选回到 Python 一次，便于单独验证两个阶段。 |
| `round_graph=True` | 一次图提交执行 T=5 草稿、Markov 采样、T=6 验证和目标选词。候选和目标预测合并为 11 个整数回读。 |
| `context_graph=True` | 仅在已启用整轮图且本轮已提交完整六行时，重放草稿上下文写入。其余行数按实际提交量处理。 |
| `inline_context=True` | 需要整轮图，与 `context_graph` 互斥。将辅助状态合并与草稿 KV 写入移入同一张图。只写请求已独占的六行。图外按验收数和截断规则推进有效长度，后续轮覆盖被拒行。 |
| `sharded_heads=True` | 需要整轮图。用 TP8 局部词表、Markov 采样和目标分片选词。需要匹配的 UB 通信窗口和无额外变换的 BF16 输出头。 |
| `paired_engram=True` | 构造时绑定原版 L1 和 L14 的联合查表、映射和投影。仅作用于六行验证图。请求数固定为一，传入真实的三个历史 token。形状或设备能力不匹配时报错。 |
| `pinned_round=True` | 只在 `inline_context` 生效。每轮将位置、锚点、历史和覆盖标记直接从固定页主机缓冲区拷入图，回读五个草稿和六个预测。当前流同步后主机再读取，下一轮可安全复用。 |
| `fused_round_io=True` | 只在图内提交且使用分片输出头时生效。用 [两个 Triton 内核](../hybridinfer/backends/vllm_ascend/ascend950/triton_round.py)分别生成位置、地址和历史，以及执行分片候选归约。 |
| `compiled_prefill=True` | 超过六行的预填块走完整引擎使用的可变长目标主干编译入口。模型无法编译时拒绝该配置。草稿与验证保持独立的固定形状图。 |

`worker.pin_pages(ids, cache_tokens)` 允许从一条完整预热提示构建缓存。首个参数含额外的 0 到 128 个预热位置。第二个参数只计要共享的整页部分，需要是 128 的正整数倍、满足每组块大小对齐，并且尾长不超过预填块长。仅保留共享页的映射和前缀 token。物理分配仍保留本次预热的整段，直到 `unpin()`。压缩环形缓存按请求重新分配并清零。默认 `pin(ids)` 继续支持非整页切分和环形状态复制。

`step_graphs` 与 `round_graph` 互斥，且创建时需要同时加载 DSpark。前向起点在 512 以前时走原路径，避免复用 L20 的短上下文分支。图模式不改变预填、EOS、上限截断和受控回退。图捕获或设备运行失败应销毁该 worker 并从新配置重启，不在已部分写入的 KV 上重试。关闭主干图即可回到输出头模式。请从 NPU 默认流调用，图的首次预热会在该流执行一次，确保 UbMem 和 Engram 使用与图捕获相同的分支。

```python
from hybridinfer import create

# cfg 是本 TP rank 已初始化且尚未绑定模型的 vLLM 配置。
worker = create(dict(model="ds41", backend="vllm-ascend", mode="direct", vllm_config=cfg,
                     kv_bytes=4 << 30, dspark=True, graphs=True,
                     round_graph=True, context_graph=True))
try:
    key = worker.pin(prefix)
    out = worker.infer(dict(prefix_ids=[key], suffix_ids=suffix, max_new_tokens=64,
                            ignore_eos=True, dspark=True))
finally:
    worker.close()
```

[整轮图](../hybridinfer/backends/vllm_ascend/ascend950/steps.py)的输入是当前位置、锚点和 Engram 历史。额外五个位置用于受控回退探针，普通请求固定填 -1。每轮从设备上的位置计算真实长度，CPU 上限仅用于布局。按当前块表索引物理槽，即使第一次捕获时物理页连续也不固化首块地址。草稿 T=5 只读取前五行，目标 T=6 覆盖整段。独立提交模式的图输出带回三层辅助状态，HybridInfer 在图外决定接受数，仅对实际交付的行写入草稿上下文。末尾只交付三枚时也只提交三行。

### 配套软件与复测

从 HybridInfer 根目录准备子模块和独立工作树，`VA`、`DK` 使用尚不存在的输出路径。示例适用于没有 `tile_kernels.quant` 的六行验证环境。按[插件构建说明](VLLM-ASCEND.md)安装编译产物并加载厂商算子环境。

```bash
git submodule update --init third_party/vllm-ascend third_party/ascend-dsv41-kernels
export VA="$PWD/../va-direct" DK="$PWD/../dk-direct"
python -m benchmarks.prepare_vllm_ds41 "$VA" --kernel-dest "$DK" --mx --direct-graphs
```

新增的[末层条件修正](../tools/vllm_ascend/ascend950/vllm-ascend-ds41-tail.patch)仅作用于指定的插件副本。捕获期间输出头可延迟到目标网络尾部处理，但仅实际末层可触发尾部折叠。同步 Engram 查询在捕获流内完成，不再对预填使用的辅助流插入等待。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/ds41_compare.py direct "$DS41_MODEL" \
    --tpot41 "$STOCK" --output rounds.jsonl --kv-gib 4 --dspark --graphs \
    --pair-rounds --repeats 5 --check-rollback --lengths 6144 16384
PYTHONPATH="../HybridRSI:$PYTHONPATH" python -m benchmarks.ds41_step_screen \
    rounds.jsonl --lengths 6144 16384
```

替换为 `--pair-steps` 可单独对照两张主干图。`--pair-context` 对照整轮图与增加提交图的组合。去掉两处 `--lengths` 使用六档矩阵。只在已审核的本地检查点确实需要时添加 `--trust-remote-code`。可另加 `--trace-rounds` 采集计时外的两次请求，或加 `--check-alternate` 检查 6K 两个不同后缀。额外数据写在同目录的 `.stages.jsonl`、`.probes.jsonl`，不混入正式请求。

诊断单独开启 `--check-alternate --isolate-target`。它会在分叉位置之后仍有候选时复建相同历史，比较普通与专用 T=6，记录路由、专家与归约的最大差值。额外的逐行 MoE 参考只作用于本次检查。使用 `--trace-rounds` 和 `--check-alternate` 保存两种附加记录后，向汇总脚本传入 `--diagnostics`，可同时查看 `repeat_screen_passed` 和 `greedy_parity`。


### 按完整引擎核对模型直调

[四组对照](../benchmarks/DS41-FOUR-WAY.md)以 vLLM-Ascend-Stock 为直调非重复探针的参照。比较输入摘要及 32 个逐前缀输出摘要。与 TPOT41、逐步贪心和未优化直调的差异另外报告。TPOT41 的英文输出不参与这项判定。比较程序在首个差异处报告从零开始的位置，发现不一致以非零状态退出。所有验证使用原始模型输出，参考摘要只在离线校验阶段读取。

```bash
python -m benchmarks.ds41_stock_parity "$ENGINE/results.jsonl" "$DIRECT/results.jsonl"
python -m benchmarks.ds41_stock_parity "$ENGINE/results.boundaries.jsonl" \
    "$DIRECT/results.boundaries.jsonl" --boundaries
```

直调复测开启 `--probe-outputs` 和 `--check-boundaries`，完整引擎复测开启 `--check-boundaries`。前者可选 `--pair-inline` 或 `--pair-inline-heads`。后缀探针使用当次实验的候选图，控制组只用于同进程计时对照。边界探针逐一改变缓存命中长度，另存 `.boundaries.jsonl`。严格验收要求两条主探针均实际命中 7040 个位置，每条边界探针实际命中指定的前缀长度。缺失实测命中数的历史主探针只用于比对输出。未命中和低命中场景只诊断数值一致性，不纳入高命中性能统计。

### 对照预填和候选输入

在两条命令的 `--check-boundaries` 后加 `--trace-parity`。在完整引擎上通过 vLLM 的 `worker_extension_cls` 暴露两个诊断入口。工作进程与控制器都需要能导入 `ds41_parity_trace`，用脚本路径启动时将该仓的 `benchmarks` 目录加入 `PYTHONPATH`。它只在常规测试与边界测试之后注册观察函数，额外复测命中 7040 和完全未命中的请求。直调调用同一记录器。完成后移除观察函数。

```bash
python -m benchmarks.ds41_stock_parity "$ENGINE/results.trace.jsonl" \
    "$DIRECT/results.trace.jsonl" --trace
```

记录包含预填块起点和大小、rank 0 各层输出第一行与末行的摘要、每轮进入验证的锚点与五个草稿的联合摘要。它不能证明中间所有行相等。预填块或有效命中不同须先查缓存和调度。输入相同而预填行有差异时从首次观察到差异的层检查。若仅验证输入先出现差异，核对草稿状态和选词。候选不同并不必然改变最终输出。验收仍以两条主探针及对应边界探针的实际输出为准。

若要在一份权重上隔离预热内容和编译影响，在直调命令中一起加入 `--compiled-prefill --compare-prefills --check-boundaries`。程序在正式测试后重新建前缀，比较常规或编译预填、直接装入 7040 个位置或计算 7168 个位置后仅发布前 7040 个位置这四种组合。原版可用 `--lengths 6144 --capacity 264192 --repeat-probes 3` 复测同一流程，末轮附加诊断。两种模式都用真实前向产生答案。

使用 `ds41_step_screen` 检查直调方案时同时传 `--stock` 与 `--check-boundaries`。`repeat_screen_passed` 只代表性能。`eligible_with_boundaries` 要求性能、两条主探针和十条边界探针全部通过。缺少原版或边界证据时该值为假。即使通过，也只覆盖这批输入和固定运行配置。

## 独立首请求和常驻缓存

对齐原版与直调输出时，先使用刚启动的独立引擎。完整引擎打开 `enable_prefix_caching=True`。直调用 `prime`，在一个空闲、尚未固定前缀的 rank 上下文中执行。八个 rank 运行相同的请求。示例中的 `ids` 为 7,168 个实际输入 token，其中包含共同的 1,024 个系统位置。两组程序各自在自己的进程内运行。

```python
# 完整引擎。每个测试域在其所有请求中传递相同的 cache_salt。
# 首次进程基准可以不传 cache_salt。
def stock_case(worker, ids, suffixes, domain):
    def infer(tokens, n):
        return worker.infer(dict(token_ids=tokens, max_new_tokens=n, ignore_eos=True,
                                 cache_salt=domain))
    for expected in (0, *([7040]*5)):
        result = infer(ids, 64)
        if result["cache_hits"] != [expected]:
            raise RuntimeError("意外的 APC 命中")
    answers = [infer(ids[:7040] + suffix, 32) for suffix in suffixes]
    if any(r["cache_hits"] != [7040] for r in answers):
        raise RuntimeError("探针前缀不一致")
    return answers
```

```python
# 直调版，保留 HybridInfer 的调度和块表。
def direct_case(worker, ids, suffixes):
    cold, handle = worker.prime(dict(token_ids=ids, max_new_tokens=64, ignore_eos=True,
                                     dspark=True), cache_tokens=7040)
    if cold["cache_hits"] != [0]:
        raise RuntimeError("冷请求非零命中")
    def infer(suffix, n):
        return worker.infer(dict(prefix_ids=[handle], suffix_ids=suffix, max_new_tokens=n,
                                 ignore_eos=True, dspark=True))
    for _ in range(5):
        if infer(ids[7040:], 64)["cache_hits"] != [7040]:
            raise RuntimeError("热请求前缀不一致")
    answers = [infer(suffix, 32) for suffix in suffixes]
    if any(r["cache_hits"] != [7040] for r in answers):
        raise RuntimeError("探针前缀不一致")
    return answers
```

检查两侧后缀命中数和完整答案，不要以相同的接受率代替 token 对照。新 `cache_salt` 隔离索引。为了复现首次进程的相同起点，仍需在新进程内独立建立缓存。正常精度测试不清空原有 APC。只在私有诊断引擎显式选择重建测试。

`prime` 要求切点为 128 的正整数倍且对所有非环形组均闭合，剩余输入为 1 至 128 个位置。切点后的输入、输出预算和投机额外预留共计不能超过一个预填分块，防止滑窗覆盖切点附近的 KV。例如输入 7,168、输出 64、DSpark 预留 4 时，共 196 个位置。保持原有长输出服务路径不变。完整冷请求结束后才公开句柄，不含生成的 token。未完成预填或生成异常时不发布。要另外载入前缀，先在请求结束后调用 `unpin()`。

`target_metadata=True` 在六行验证图接入原版元数据生产器。只在该图内提交和汇合，草稿与预填不借用目标的事件。`full_decode_context=True` 将手动捕获的草稿、目标前向标记为 FULL。两者默认关闭，需要 DSpark。

可单独开启 `prefill_metadata=True`。它只为未捕获、超过六行的预填使用另一套生产流和事件，默认关闭。

`stable_metadata=True` 默认关闭，要求开启 `target_metadata`、`round_graph`、`inline_context`、`sharded_heads` 和 `fused_round_io`。该选项让一张图在预热和捕获时使用同一套六行位置、槽位及序列长度缓冲区，Triton 每轮刷新内容。请分别建图验证，切换开关后不能沿用旧图。详细条件和诊断记录见[缓存与组图对照](../benchmarks/DS41-CACHE-ALIGNMENT.md)。
