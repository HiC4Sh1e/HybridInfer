# 让同一个模型在不同硬件上演进

## 先跑通最小例子

从仓库根目录使用 Python 3.10 及以上，安装与硬件匹配的 PyTorch。CPU 示例不需要模型权重或昇腾驱动。

```console
python -m pip install -e .
python -m unittest discover -s tests -p test_composition.py
python -c "from hybridinfer import available_backends; print(available_backends())"
```

```python
from hybridinfer import create

worker = create(dict(model="local", backend="torch", device="cpu"))
try:
    print(worker.infer(dict(token_ids=[3, 4], max_new_tokens=2)))
finally:
    worker.close()
```

`available_backends()` 列出已定义的组合。它不探测设备、检查驱动或加载完整权重。CPU 小模型使用随机初始化参数，可检验生命周期、前缀和调度。真实模型精度要用真实模型和相同的权重验证。

## 选用组件

| model / backend | 工厂 | 使用条件 | 能力边界 |
|---|---|---|---|
| local / torch | [adapter](../hybridinfer/adapter.py) | CPU 或适配的 torch 设备 | 小模型、单请求 JSON 接口。连续批处理用 `ContinuousBatcher` |
| ds41 / ascend950 | [ds41_runtime](../hybridinfer/backends/ascend950/ds41_runtime.py) | 匹配的 tpot41 及原生算子、8 个已初始化的 HCCL 进程、真实权重 | 单槽预填、1/2/4/8 批解码、独立前缀、固定页池 |
| ds41 / tpot41 | [tpot41](../hybridinfer/backends/tpot41.py) | 已初始化的 tpot41 八卡进程 | 原引擎的单请求桥接，用作对照 |
| ds41 / vllm_ascend_model | [模型直调](VLLM-ASCEND-MODEL.md) | 八个已初始化 TP rank、各自独立的模型配置和 KV 预算 | HybridInfer 调度与 KV 管理。B1 贪心、三层 DSpark、固定前缀、整轮图及上下文提交图。使用投机前检查[精度边界](../benchmarks/DS41-REPLAY.md) |
| ds41 / vllm_ascend | [整引擎对照](VLLM-ASCEND.md) | 单控制进程，vLLM 0.35.0、配套插件和 dsv41_kernels、八卡及真实权重 | 单请求分块预填与 DSpark 解码，使用 vLLM 管理 KV |

[工厂](../hybridinfer/core/factory.py)在创建时选择一次后端，直接返回原生 worker。业务请求直接调用实例，不在每个 token 的热路径上做查表、代理或复制。未知组合直接报错。老的 `hybridinfer.adapter:create`、`hybridinfer.ds41_runtime:create`、`hybridinfer.tpot41_backend:create` 继续可用。旧 Python 模块名指向相同模块对象，避免两份缓存和全局状态。

## 目录与职责

- `hybridinfer/core/` 放工厂、请求接口、调度、前缀缓存及快照。小模型参考引擎使用这里的滑窗 KV 和连续调度。DS41 使用独立的固定图、批次和虚拟内存，复用统一工厂及生命周期接口。
- `hybridinfer/models/local.py` 为小模型，`models/ds41.py` 保存 DS41 的系统前缀、投机轮宽、token 校验和摘要约定。`ascend950` 和 `tpot41` 通过外部 tpot41 加载网络和权重。`vllm_ascend` 通过 vLLM 插件加载模型，校验算子契约和启动参数，返回每次请求的生成结果与计时。
- `hybridinfer/backends/ascend950/` 放图捕获、预填、分页、张量布局、Attention、MoE 和通信绑定。`backends/ascend_graph.py` 为小模型图路径，`backends/tpot41.py` 为基线桥接。
- 包根目录保留历史导入入口及实验驱动。新增算子放进硬件子目录。实验原始观测、报告和重算脚本在 `benchmarks/`。独立后端补丁在 `patches/`。
- [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI)负责进程管理、知识检索和对照实验。HybridInfer 的稳态推理不依赖 HybridRSI，离线评估和热重启演示需要在 Python 路径中安装它。

## 完整 DS41 和上游引擎

下列部署步骤适用于 `ascend950` 后端。模型直调使用[独立 TP8 启动器](VLLM-ASCEND-MODEL.md)，整引擎对照使用[单控制进程](VLLM-ASCEND.md)。各后端独立分配和管理 KV，不能直接交换前缀句柄。

使用[固定提交的 tpot41](https://github.com/HiC4Sh1e/tpot41/tree/ace7c32d8d1e7c7d2a262bc83f5e4ce5f8297bad)的独立副本，先核对[构建和数据准备](../benchmarks/DS41.md)、[1M 页池](../benchmarks/DS41-POOL.md)及[算子构建顺序](../benchmarks/DS41-SCALE-DESIGN.md)。本仓不内置权重、tpot41 源码或共享库。不要让基线与候选复用被替换过的二进制。上游更新时检查 ABI、缓存布局、索引模式、图捕获和逐包对照。

下例只用于设置好环境的每个 HCCL worker。各进程需要相同的请求顺序和配置。启动器与模型路径示例见[测试入口](../hybridinfer/ds41_bench.py)。`model_path`、`prompts` 由调用者提供。

```python
from hybridinfer import create

worker = create(dict(model="ds41", backend="ascend950", model_dir=model_path,
                     prefill_graph=True, batch_prefill="serial"))
try:
    outputs = worker.infer(dict(token_ids=prompts, max_new_tokens=64))
finally:
    worker.close()
```

这段代码沿用稳定默认配置。评估候选时显式指定 `batch_kernel="flow_wire", batch_long_index="v19"`，并使用相应构建。需要命中前缀时先调用 `load_prefixes`，按槽传入 `prefix_ids` 和 `suffix_ids`。启动参数 `prefix_hit_rate` 只影响物理页预算。硬件形式、KV 布局或权重不兼容时先拒绝状态恢复。不能由 CPU 重启示例推断八卡支持跨代迁移。

### 开启 DS41 解码优化

在具备对应库的八卡进程上，用以下代码替换上例中的 worker 创建步骤。多批使用 `flow_wire` 与长序列 V19。单批通过 `variants` 单独启用 V19，输入在 65,536 至 524,288 token 时生效。两者在[独立实验](../benchmarks/DS41-SCALE.md)中验证。恢复原图可使用上例的默认配置重建 worker。

```python
options = dict(model="ds41", backend="ascend950", model_dir=model_path,
               prefill_graph=True, batch_prefill="serial",
               batch_kernel="flow_wire", batch_long_index="v19",
               batch_index_min_tokens=65536, variants=("v11", "v14", "v19"))
worker = create(options)
```

## 为同一个 DS41 增加硬件后端

1. 新建 `hybridinfer/backends/<目标硬件>/`。复用 `models.ds41` 的 token 约定。新后端自行实现初始化、权重与算子、同步、KV、图、进程组约束及回收。不同设备的页大小和通信次序保留在各自实现内。
2. 提供 `create(config)`，返回实现 `health()`、`infer(request)` 和 `close()` 的对象。具备跨代迁移语义后再成对提供状态导出和导入。用项目内已审查的工厂做显式注入，验证成功后可在 `core/factory.py` 的固定映射中注册。注入仅在本次构造有效。

```python
from hybridinfer import create
from my_backend import create as make_worker  # 替换为实际后端

worker = create(dict(model="ds41", backend="target", model_dir=model_path),
                extensions={("ds41","target"): make_worker})
```

3. 用[组合测试](../tests/test_composition.py)检查选择、关闭和旧入口。先做单卡权重与 logits，再做多卡通信、图回放、冷热前缀、混合长度、批内结束与容量耗尽。以相同输入对比摘要、控制字段和尾延迟。每个硬件使用独立基线，避免跨设备继承推荐。仓内尚无第二种完整模型硬件实现。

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
