# 单请求分块预填（Chunked Prefill）

本文介绍默认的原生分块路径。开启 `prefill_graph=True` 后，完整模型服务只允许 128-token 图，并保留不足 128 的原生尾块。具体策略、测试和小块失败用例见[分段预填组图报告](DS41-PREFILL-GRAPH.md)。

长输入可以在块边界交还控制权。每次模型预填都只有一条序列，命中的前缀跳过计算，最后一块完成后才能生成首个输出 token。解码继续支持多请求。

| 入口 | 预算 | 何时交还控制权 | 解码时机 |
|---|---|---|---|
| 完整模型 `DeepSeekBatch.prepare_chunks` | 每块最多 `prefill_chunk` 个新 token，默认 4096，须为 128 的正整数倍 | 一次 `next()` 推进一个请求的一块，完整命中且有首 token 时返回 `chunk_tokens=0` | 整批准备完毕后按 B1、B2、B4、B8 重放 |
| 轻量引擎 `ContinuousBatcher(..., chunked_prefill=True)` | 每轮所有请求合计最多 `EngineConfig.prefill_chunk` 个新 token，默认 1024，任意正整数 | 一次 `tick()` 结束 | 同一轮已准入请求各输出一个 token，未完成预填的请求等待 |

## 与 DeepInfer 的关系

参考 [DeepInfer 调度器](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L505-L589)中扣除缓存命中后按剩余 token 预算截断的方法，以及[未完成请求重新入队](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp#L1103-L1119)的处理。HybridInfer 使用自己的 KV、调度和图重放接口。DeepInfer 仅供源码参考，运行时无需安装。

## 完整模型

在已初始化 HCCL 的八个进程中用相同配置、输入和顺序调用。普通服务直接使用同步接口，单条输入也可传入一维 token 列表。

```python
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create

worker = create({"model_dir": model_path, "prefill_chunk": 128})
try:
    worker.pin(shared_prefix)  # 可选，固定前缀的长度须为偶数
    result = worker.infer({"token_ids": prompts, "max_new_tokens": 32})
finally:
    worker.close()
```

上层需要查看进度、在块边界暂停或取消时，用下面的低层接口代替上例中的 `infer`。此例以固定轮数重放，返回原始预测包，调用方需预留推测解码空间。

```python
for p in worker.prepare_chunks(prompts):
    print(p.slot, p.cache_hits, p.chunk_tokens, p.processed, p.remaining, p.batch_ready)
packets, elapsed_ms, latencies_ms = worker.replay(len(prompts), steps=12)
```

- [PrefixKV](../hybridinfer/backends/tpot41/ascend950/ds41.py) 在开始时恢复一次命中状态。命中 6016、输入 6273、预算 128 时，三次进度的 `processed` 为 6144、6272、6273，`remaining` 为 129、1、0。计数不含常驻的 1024 个系统 token。完整命中且保存了首 token 时，直接复用。缺少首 token 的旧快照在完整命中时仍需重算。
- [DeepSeekBatch](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py) 以槽位 0 为预填工作区，逆序准备请求，每条完成后保存其独立状态，最后准备槽位 0。返回顺序按提交顺序。未就绪时拒绝解码。每次进度代表主机已下发的工作，不增加逐块设备同步。
- 暂停时保留迭代器并保持原捕获流。所有 rank 同步决定继续或调用迭代器的 `close()` 放弃本批。重新准备或重新固定前缀会使旧迭代器失效。这个后端不支持在同一工作区交错运行两批请求，也不支持将半块状态迁移到另一进程。
- [TPOT41 固定版本](https://github.com/HiC4Sh1e/tpot41/tree/ace7c32d8d1e7c7d2a262bc83f5e4ce5f8297bad) 内部仍按原有计算块运行。128 对齐约束用于保持原计算边界，末块可以短于 128 或为奇数。原生调用仍会计算每块的候选首 token，HybridInfer 只保留最后一块的候选。较小的块会增加调用开销。

## 轻量连续调度

```python
from hybridinfer import ContinuousBatcher, Engine, EngineConfig

engine = Engine(EngineConfig(prefill_chunk=128, max_batch_size=2))
try:
    queue = ContinuousBatcher(engine, chunked_prefill=True)
    queue.submit("short", [1, 2], 6)
    queue.submit("long", [3] * 257, 3)
    while queue.busy:
        for event in queue.tick():
            print(event.request_id, event.token_id)
finally:
    engine.close()
```

[调度器](../hybridinfer/core/scheduler.py)按 FIFO 顺序逐条预填，第一轮短请求耗费 2 个 token，余下 126 个给长请求。第二轮长请求再处理 128 个，第三轮处理最后 3 个并开始输出。只有长请求在等待时，`tick()` 可能返回空列表，循环条件应使用 `queue.busy`。

队首只保留一份未完成请求的私有滑窗 KV。取消请求即可丢弃这份状态。开启分块时在轮次之间用 `queue.export_state()` 保存版本 2 的队列快照，新队列以相同配置调用 `import_state()` 可接续未完成的请求。快照包含输入和 KV，只在受信任的环境中传递。未开启时保持原有阻塞式准入和版本 1 快照。

## 2026-12-23 正确性核对

**八卡完整模型。** 采用真实权重、BF16、torch 2.10.0 和 torch_npu 2.10.0.post7。每档前缀构造八条不同请求，每条追加 257 个 token。参照路径逐请求一次调用原生预填，测试路径按 128、128、1 分三次调用。下表为实际用户输入长度，复用原快照使其比原解码矩阵的标称长度多 129 个 token。

| 前缀 token | 输入 token | 命中率 | 状态异常 rank 数 | 解码异常包数 |
|---:|---:|---:|---:|---:|
| 6,016 | 6,273 | 95.903% | 0 | 0 |
| 16,256 | 16,513 | 98.444% | 0 | 0 |
| 65,408 | 65,665 | 99.609% | 0 | 0 |
| 130,944 | 131,201 | 99.804% | 0 | 0 |
| 262,016 | 262,273 | 99.902% | 0 | 0 |
| 524,160 | 524,417 | 99.951% | 0 | 0 |

[校验程序](../hybridinfer/experiments/ds41_chunk_check.py)逐项比较尾块结束后的新增压缩 KV 和索引键、奇数尾部、滑窗、哈希历史、草稿状态和首 token。每档准备八个槽位，分别使用前 1、2、4、8 个槽位做 TP8 解码。每组重放 12 轮，每轮每请求核对全部 6 个预测位置，以及提交数、接受数和游标。共核对 6480 个预测位置，含被拒候选，按批量重复使用的槽位也计入，未按卡数重复计数。[24 组结果](data/ds41-chunked.csv)全部通过。本轮没有测量 TTFT、TPOT 或吞吐变化。

在已预约的八卡环境中按[算子准备步骤](DS41-OPTIMIZED.md)设置 `TPOT41_ROOT`、`DS41_MODEL`、`DS41_CACHE` 和 `PYTHONPATH`。需要已有相同模型的前缀快照，目录名等于 `LENGTHS` 各项减 128。可按[快照构建说明](DS41.md)先运行 `single` 阶段。选择新的结果目录。

```bash
LENGTHS=6144,16384,65536,131072,262144,524288 \
DS41_STAGE=chunked DS41_PREFILL_CHUNK=128 DS41_SUFFIX=257 \
STEPS=12 REPS=3 RESULTS="$PWD/results/chunked" python -m hybridinfer.experiments.ds41_bench
```

**轻量引擎 CPU。** 在仓库根目录安装 `python -m pip install -e .` 后运行 `python benchmarks/check_chunked.py`。输入精确为 6K、16K、64K、128K、256K、512K，每条未命中 257 个 token，预算为每轮 128 个。独立参考引擎一次处理全部 257 个未命中 token。B1、B2、B4、B8 均达到目标并发，每条生成 24 个 token，合计 2160 个输出与独立单请求一致。
