# HybridInfer 目录与执行结构

想运行推理时先看[后端使用指南](BACKENDS.md)。想定位实现时，先确定后端、硬件和运行模式。例如，单请求索引分片属于 `tpot41 / ascend950 / single`，页池物理映射属于 `tpot41 / ascend950 / batch`。

## 仓库地图

```text
HybridInfer/
├── README.md                         项目入口和默认策略
├── EVOLUTION.md                      历史演进、验证与已知限制
├── .gitmodules                       外部算子分支，主仓另记录固定提交
├── pyproject.toml                    Python 包和可选依赖
├── hybridinfer/
│   ├── __init__.py                   create、后端和硬件枚举
│   ├── core/                         统一工厂、计时，以及参考引擎的调度与缓存
│   ├── models/                       DS41 token 约定、单请求循环、本地参考模型
│   ├── hardware/ascend950.py          共享的昇腾图捕获工具
│   ├── backends/
│   │   ├── cpu/                      本地执行引擎、CPU worker、TP8 校准表与仿真
│   │   ├── tpot41/
│   │   │   ├── sources.py            确定外部 engine 包，防止跨实现混载
│   │   │   └── ascend950/            四核单请求、多批图、KV、Attention、MoE
│   │   └── vllm_ascend/
│   │       └── ascend950/            模型执行器、页表、草稿、整引擎对照
│   ├── experiments/                  DS41 基准、图验证、性能采样、离线报告
│   ├── adapter.py                    HybridRSI 本地示例工厂
│   ├── bench.py、agentx.py           轻量基准与 AgentX 回放
│   └── ds41*.py、tpot41_backend.py   四个兼容入口，指向同一份实现
├── third_party/
│   ├── tpot41/                       四核双图子模块
│   ├── tpot41-batch/                 1M 页池与多批算子子模块
│   ├── vllm-ascend/                  DS41 执行器和 Worker V2 插件
│   └── ascend-dsv41-kernels/          QLI-CP8、Track F、DSpark 和 AscendC 源码
├── tools/
│   ├── check_tpot41.py               检查子模块、导入路径和重点库文件
│   ├── tpot41/ascend950/             独立打点版本使用的补丁
│   └── vllm_ascend/ascend950/        插件、内核兼容和 FP4 实验工具
├── benchmarks/                       对照脚本、报告和两个公开时间线样例
│   └── data/                         归档请求、计时、设备计数、汇总表
├── tests/                            CPU 单元测试、归档核对与可选设备测试
└── docs/                             架构、后端使用和依赖说明
```

## 一次请求由谁负责

[统一工厂](../hybridinfer/core/factory.py)复制输入配置，按 `model → backend → hardware` 选择已注册模块，再由对应硬件入口按 `mode` 选择 worker。选择只发生一次。使用者直接调用 `worker.infer(request)`，结束时调用 `worker.close()`。`health()` 用于检查实例状态。外部初始化的分布式进程组由启动器关闭。

| 后端和模式 | 调度、KV 与模型边界 | 主要入口 |
|---|---|---|
| `cpu / local` | CPUWorker 调用本地滑窗模型，复用通用队列和前缀缓存。虚拟时钟只读取工作负载和校准表 | [local.py](../hybridinfer/backends/cpu/local.py) · [计时仿真](CPU.md) |
| `tpot41 / single` | 适配器检查单条输入、词表、最大输出和容量。外部 TPOT41 负责预填、连续 KV、草稿、验证及双槽图回放。HybridInfer 汇总 token 和统计 | [single.py](../hybridinfer/backends/tpot41/ascend950/single.py) → [TPOTEngine.generate_stream](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/engine/backbone.py) |
| `tpot41 / batch` | HybridInfer 维护槽位、前缀、批计划、捕图和输出边界。外部模型和算子执行每层计算 | [ds41_runtime.py](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py) → [ds41_batch.py](../hybridinfer/backends/tpot41/ascend950/ds41_batch.py) |
| `vllm-ascend / direct` | HybridInfer 推进单请求、分配页号和提交投机结果。每个 TP rank 执行 vLLM-Ascend 模型前向 | [ds41_single.py](../hybridinfer/models/ds41_single.py) → [rank.py](../hybridinfer/backends/vllm_ascend/ascend950/rank.py) → [steps.py](../hybridinfer/backends/vllm_ascend/ascend950/steps.py) |
| `vllm-ascend / engine` | 独立控制进程创建完整 vLLM V1，引擎管理 worker、调度、缓存和输出。用于直调精度对照 | [engine.py](../hybridinfer/backends/vllm_ascend/ascend950/engine.py) · [options.py](../hybridinfer/backends/vllm_ascend/ascend950/options.py) |

完整模型共用 [DS41 的前缀长度、T6、校验及摘要规则](../hybridinfer/models/ds41.py)。各模式的图与 KV 结构不同，前缀句柄、页号和图对象仅能在产生它们的 worker 内使用。`backends/cpu/engine.py` 与 `core/` 下的 `scheduler.py`、`cache.py` 和 `snapshot.py` 组成轻量参考路径。`core/engine.py` 保留兼容导入，用于连续调度和热重启回归。它的快照不能恢复八卡 DS41 的设备状态。

## 从瓶颈定位到源码

| 问题 | 在 HybridInfer 查什么 | 算子或具体执行位置 |
|---|---|---|
| 单请求 128K 以上的 Gather | [子模块选择](../hybridinfer/backends/tpot41/sources.py)、[实测与门槛](../benchmarks/DS41-MAIN29.md) | [启动条件](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/engine/index_options.py) · [候选键压紧](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/csrc/candidate_keys.h) |
| 组内历史打分与交换（默认关闭） | [交替对照](../benchmarks/ds41_main29.py) | [40 层内的按轮分派](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/csrc/fused_target_40l.asc) · [16 位分数交换](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/csrc/index_cp8.h) |
| 草稿跨请求差异 | [前序与冷启动自比](../benchmarks/ds41_cold_replay.py) | [JE 路由和 FFN 独立事件](https://github.com/HiC4Sh1e/tpot41/blob/aeb877d25baa3c81a566b370575fb8c9cb900557/csrc/fused_draft_layer.asc) |
| 页池预算、物理页映射或槽位复用 | [ds41_pages.py](../hybridinfer/backends/tpot41/ascend950/ds41_pages.py) · [ds41_slots.py](../hybridinfer/backends/tpot41/ascend950/ds41_slots.py) | [ds41_vmm.py](../hybridinfer/backends/tpot41/ascend950/ds41_vmm.py) · [1M 元数据布局](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/attn_indexed.asc) |
| 单请求分块预填及组图 | [前缀与分块](../hybridinfer/backends/tpot41/ascend950/ds41.py) | [图捕获](../hybridinfer/backends/tpot41/ascend950/ds41_prefill_graph.py) · [预填计算](../hybridinfer/backends/tpot41/ascend950/ds41_prefill.py) |
| 多批 Attention、MoE 和长序列索引 | [批量融合](../hybridinfer/backends/tpot41/ascend950/ds41_fused.py) · [MoE 工作区](../hybridinfer/backends/tpot41/ascend950/ds41_moe.py) | [归约重叠](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/normal_batch.h) · [双槽通信](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/moe_batch.h) · [V19](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/megamla.h) |
| 直调页表、投机或输出不一致 | [页表](../hybridinfer/backends/vllm_ascend/ascend950/pages.py) · [草稿](../hybridinfer/backends/vllm_ascend/ascend950/dspark.py) | [输出头](../hybridinfer/backends/vllm_ascend/ascend950/heads.py) · [Triton 整轮计算](../hybridinfer/backends/vllm_ascend/ascend950/triton_round.py) · [依赖检查](../hybridinfer/backends/vllm_ascend/ascend950/compat.py) |

## 演进和维护

1. 新硬件在对应 `backends/<后端>/<硬件>/` 下提供 `create(config)`。在工厂为该后端注册硬件名，扩展[路由测试](../tests/test_backend_routes.py)。保持驱动、设备分配和算子加载延迟到构造阶段。
2. TPOT41 的模型、C++ 和 Ascend C 优化在相应外部仓库分支提交。先推送子仓，再更新本仓的 Git 子模块提交和本页链接。直接更新远程分支不会修改已固定的版本。
3. vLLM-Ascend 插件与算子同时固定在主仓。更新时核对[兼容性记录](../benchmarks/DS41-DEPENDENCIES.md)和两处子模块提交，在独立副本上准备环境。[准备脚本](../benchmarks/prepare_vllm_ds41.py)按版本选择补丁。FP4 行布局工具只用于实验，默认不修改路由求和顺序。
4. 新实验放在 `hybridinfer/experiments/` 或 `benchmarks/`。对照要显式选择原始开关，记录版本、设备、命中率、输出长度、逐轮投机和冷启动。用 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI) 做外环迭代，稳定结果记入 [EVOLUTION.md](../EVOLUTION.md)。
