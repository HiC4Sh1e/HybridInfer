# 后端配置、构建和回退

[仓库目录与执行结构](STRUCTURE.md)列出各模块的职责和原生算子链接。以下命令从 HybridInfer 根目录执行。完整模型使用 DeepSeek-V4.1-Flash-1017 和 Ascend 950DT 八卡。`model="ds41"` 目前仅支持 `hardware="ascend950"`。[本地模型](CPU.md)使用 `model="local", backend="cpu"`，硬件默认为 `cpu`。两者没有自动回退。

## 1. 选择执行方式

```python
from hybridinfer import available_backends, available_hardware

for model, backend in available_backends():
    print(model, backend, available_hardware(model, backend))
```

| `backend` | `mode` | 启动进程 | 输入和缓存 |
|---|---|---|---|
| `cpu` | `local` | 单个 CPU 进程，无分布式依赖 | 一维或分槽二维 token 列表，滑窗 KV、前缀复用、分块调度与恢复。见 [CPU.md](CPU.md) |
| `tpot41` | `single` | 调用者预先初始化八个 HCCL rank | 一维 token 列表。TPOT41 管理连续缓存和双图，默认 526848 个物理位置 |
| `tpot41` | `batch` | 同上 | 一维或分槽二维 token 列表，也可使用同槽 `prefix_ids` 和 `suffix_ids`。默认 8 槽、1M 虚拟位置、16 MiB 页 |
| `vllm-ascend` | `direct` | 调用者初始化八个 TP rank 与 vLLM 配置 | 一条请求，HybridInfer 维护页号和提交游标，支持逐 token 和可选 DSpark |
| `vllm-ascend` | `engine` | 单个控制进程，无父进程组 | 完整 vLLM V1 作为独立参照，自主管理 KV 和调度 |

未传 `mode` 时，`tpot41` 选择 `single`。传入 `batch_sizes`、`max_slots`、`kv_mode`、`prefill_graph` 等多批配置会选择 `batch`，即便只捕获 B1。显式 `single` 加多批配置会报错。`vllm-ascend` 默认选择 `direct`。显式指定模式便于保持对照条件不变。后端在启动时选定，不在请求之间切换。

旧配置 `ascend950` 对应 `tpot41 / batch`，`vllm_ascend_model` 对应 `vllm-ascend / direct`，`vllm_ascend` 对应 `vllm-ascend / engine`。旧名称只做输入兼容。归档脚本的 `tp8`、`ascend950`、`direct` 等参数是实验组名。`model="local", backend="torch"` 和 `hybridinfer.adapter:create` 保留旧单请求协议。新代码可使用 `create(dict(model="local", backend="cpu"))` 获得批量输入和 CPU 实测统计。

## 2. 找到 TPOT41 源码

[.gitmodules](../.gitmodules) 记录 URL 和分支。主仓保存的 gitlink 固定精确版本。用 `git submodule update --init` 复现，不加 `--remote`。两套 TPOT41 都导出 `engine` 包，图的输出槽、游标语义和索引元数据布局不同，必须分开编译并使用不同进程。

| 模式 | 目录 | 远端分支 | 固定版本 | 基础版本 |
|---|---|---|---|---|
| `single` | `third_party/tpot41` | [release/hybridinfer-4op](https://github.com/HiC4Sh1e/tpot41/tree/release/hybridinfer-4op) | [aeb877d](https://github.com/HiC4Sh1e/tpot41/tree/aeb877d25baa3c81a566b370575fb8c9cb900557) | `fa1531f` |
| `batch` | `third_party/tpot41-batch` | [release/hybridinfer-batch](https://github.com/HiC4Sh1e/tpot41/tree/release/hybridinfer-batch) | [4a14513](https://github.com/HiC4Sh1e/tpot41/tree/4a145135e314c6e5d6e3f7791c70eb47380f2179) | `ace7c32` |

使用 Python 3.10 以上和兼容的 PyTorch。已部署的昇腾环境需要驱动、CANN、bisheng、torch_npu 和权重。不要在两个分支之间复用构建目录。

```bash
git submodule update --init third_party/tpot41 third_party/tpot41-batch
python -m pip install -e '.[tpot41]'
unset TPOT41_ROOT
python tools/check_tpot41.py single
python tools/check_tpot41.py batch

# 在配套的昇腾构建环境中按需选择
(cd third_party/tpot41 && bash csrc/build.sh --backend bisheng)
(cd third_party/tpot41-batch && bash csrc/build.sh)
python tools/check_tpot41.py single --built
python tools/check_tpot41.py batch --built
```

[检查工具](../tools/check_tpot41.py)校验当前提交、受版本控制的修改、导入来源及可选的关键库文件。它不会分配 NPU，不能代替硬件上的 ABI 和精度验证。包以非编辑方式安装或使用独立工作树时，给每组进程设置 `TPOT41_ROOT` 为该模式的外部源码根目录。此变量优先于子模块，切换前先清理旧值。生产构建无需手工应用 1M、flow、wire、select 补丁。设备打点另见[独立构建流程](../benchmarks/DS41-SCALE-DESIGN.md)。

## 3. 单请求和默认门槛

在导入 `torch_npu` 前设置 `TASK_QUEUE_ENABLE=0`。例如使用 `TASK_QUEUE_ENABLE=0 torchrun --standalone --nproc-per-node=8 worker.py` 启动。每个进程先按 `LOCAL_RANK` 设置设备并调用 `torch.distributed.init_process_group("hccl")`，退出前调用 `torch.distributed.destroy_process_group()`。以下代码在每个已完成设备绑定及 HCCL 初始化的 rank 上执行。`model_path` 指向权重，`ids` 是相同的非空 token 列表。调用者负责广播输入和关闭进程组。

```python
from hybridinfer import create

worker = create(dict(model="ds41", backend="tpot41", hardware="ascend950",
                     mode="single", model_dir=model_path))
try:
    result = worker.infer(dict(token_ids=ids, max_new_tokens=1024))
    print(result["stats"])
finally:
    worker.close()
```

[启动参数](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/engine/index_options.py)在纯 bisheng、四核双图、TP8、B1、T6 的兼容配置生效。设备每轮检查解码位置，含固定的 1024 个系统 token。跨过阈值时无需重捕图。未达到阈值不会执行该轮压紧或跨卡交换，预留容量足够时工作区仍在启动时分配。

| 物理游标 | 对应用户上下文 | 本轮索引策略 |
|---|---|---|
| 小于 132096 | 小于 128K | 本地打分，不共享候选键 |
| 132096 起 | 128K 起 | L24 收集本卡两行的 L20 候选键，L24、L28、L32、L36 各用自己的 Q 和 gain 重选 |

[新主干的六档实测](../benchmarks/DS41-MAIN29.md)显示，64K 的 Gather 降幅为 0.72%，没有达到 1% 门槛。主干已有原生两行分工，L2、L8、L14、L20 的组内历史分片在 128K 至 512K 均没有额外收益，默认关闭。候选预填、诊断时钟也保持关闭。旧版六行 CP8 的数据保留在[历史报告](../benchmarks/DS41-CP8.md)。JE 草稿库通过版本查询决定是否恢复工作区。

正式候选键工作区每卡 11 MiB，诊断图仍需独立的时钟和分数快照。要同时试用 B1、128 token 的候选预填与上述解码策略，在每个 rank 启动前设置 `TPOT41_INDEX_PREFILL=1 TPOT41_INDEX_KEYS=shared TPOT41_INDEX_MIN_POS=132096`。单独指定 `TPOT41_INDEX_PREFILL=1` 会退出自动解码配置。预填在物理宽度至少 65536 且对齐 8 个位置时生效，按候选宽度最多 16 行一组打分。详见[验证报告](../benchmarks/DS41-KEYS30.md)。恢复默认时同时取消这三个变量并重启。

**回退方式**　在全部 rank 传 `optimized=False` 或设置 `TPOT41_INDEX_KEYS=off TPOT41_INDEX_HISTORY=off TPOT41_INDEX_PREFILL=0`，重启进程组以使用同版四核本地打分。`TPOT41_INDEX_MIN_POS` 按物理位置设置压紧门槛。实验性历史分片需同时指定 `TPOT41_INDEX_HISTORY=all` 和需要的 `TPOT41_HISTORY_MIN_POS`。发生通信错误时丢弃该请求并重建进程组。

**原版对照与复测**　`optimized=False` 仍使用优化分支的 JE 和容量修正。比较原始主干须在独立进程中显式指定 `TPOT41_ROOT`、`tpot41_source="upstream"` 和相应容量。请用[对照生成工具](../tools/prepare_tpot41_control.py)和[复测入口](../benchmarks/ds41_main29.py)。固定输出模式先 `worker.load_prefix(directory, ids)`，再在 `worker.infer` 中传入后缀 token 和 `fixed_replay=True`。这个测量模式会忽略 EOS。普通请求继续按 `generate_stream` 的终止条件输出，切换回普通请求后需重新安装前缀。

## 4. 多批页池

```python
from hybridinfer import create

mixed = [6144, 524288, 16384, 262144, 65536, 131072, 524288, 6144]
worker = create(dict(model="ds41", backend="tpot41", hardware="ascend950",
                     mode="batch", model_dir=model_path, max_slots=8,
                     max_seq_len=1 << 20, prefix_hit_rate=0.95,
                     prefill_graph=True, prefill_chunk=128,
                     mixed_profiles=[mixed[:b] for b in (2, 4, 8)]))
try:
    result = worker.infer(dict(token_ids=prompts, max_new_tokens=1024))
    print(worker.kv_stats())
finally:
    worker.close()
```

`prompts` 是按槽排列的 1、2、4 或 8 条 token 列表。始终逐条预填。启用预填图时只支持 128 宽度。`prefix_hit_rate` 只决定启动时的物理页预算，命中需要真实共享前缀或[已安装的前缀快照](../benchmarks/DS41-POOL.md)。预算不足会报错。公共页、写时复制、槽位映射、混合输入和长输出见[页池实验](../benchmarks/DS41-POOL-RESULTS.md)。

- [捕图前检查](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py)在配套库且启用自适应融合时，为多批选择 `flow_wire`。B1 保留独立单槽图。V19 要求对应的索引选择与行分摊符号。旧库缺少能力时保留原计划。
- B1 按用户输入长度 65536 至 524288 选择 V19。多批按每槽输入判断。混合场景用 `mixed_profiles` 预捕获对应的组合图，缺失图时沿用 V11 或 TP8。大于 512K 的槽位不套用 V19。多批的判定在准备请求时完成，区别于四核图的逐轮物理游标判断。
- 复现先前的融合基线时指定 `variants=("v11", "v14"), batch_kernel="stock", batch_long_index="v11"`。关闭自适应融合可传 `optimized=False`，精确对照请求再指定 `plan="tp8"`。[历史 21 组多批回放](../benchmarks/DS41-SCALE.md)的吞吐增幅中位数为 9.50%，仅限该测试配置。

## 5. vLLM-Ascend

`direct` 和 `engine` 共用一对源码。使用 `git submodule update --init third_party/vllm-ascend third_party/ascend-dsv41-kernels` 取回[插件](https://github.com/HiC4Sh1e/vllm-ascend/tree/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1)和[算子](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/6c293e996687e56f7deac5209aae749a43646106)，按[构建说明](VLLM-ASCEND.md)配置 vLLM 0.35.0。主仓记录源码版本，Python 仍从当前环境加载包。若切换分支，请重新编译并启动新进程。

```python
from hybridinfer import create

worker = create(dict(model="ds41", backend="vllm-ascend", hardware="ascend950",
                     mode="direct", vllm_config=cfg, kv_bytes=4 << 30))
try:
    result = worker.infer(dict(token_ids=ids, max_new_tokens=1024))
finally:
    worker.close()
```

`cfg` 由[每卡启动器](../benchmarks/vllm_ds41_rank.py)准备，KV 字节数按实际模型长度和内存调整。默认逐 token。按[直调指南](VLLM-ASCEND-MODEL.md)配置 DSpark 和整轮图。完整引擎对照使用独立控制进程和 `mode="engine", model_dir=model_path`。两种模式需要配套的插件和算子，详见[版本及构建步骤](VLLM-ASCEND.md)。缓存、前缀句柄和进程组不能跨模式复用。

## 等待设备时继续迭代

把 HybridInfer 与 HybridRSI 并排放置，从 HybridRSI 根目录运行下列命令。初始化目标需要是新目录。第一次 `optimize` 在 CPU 小模型上建立可比记录。

```console
python -m hybridrsi init work/port --engine ../HybridInfer
python -m hybridrsi smoke work/port
python -m hybridrsi optimize work/port/optimization.json
python -m hybridrsi cycle work/port/optimization.json --waiting
```

按[外环手册](https://github.com/HiC4Sh1e/HybridRSI/blob/main/hybridrsi/skills/outer-loop/SKILL.md)复现失败，核对知识引用，准备每个硬件的独立实验。运行中和待执行的副本保持冻结。将新改动、验证状态、回退方式、数据位置写入 [EVOLUTION.md](../EVOLUTION.md)。短输出验证可使用 `DS41_STAGE=batch_check`，完整验证使用 `batch_scale`。两者分别保存，不能混报。

安装配套的 HybridRSI 后，在 HybridInfer 根目录执行 `python benchmarks/scale_cycle.py`。它从已归档的 MoE 反例重新检查逐包结果，向外环传入受影响的场景与原始观测摘要。预期 `dual`、`flow_dual` 各有 9 个场景需要复核。数据只用于追踪错误，两个失败候选均已从可选内核移除。
