# 纯 CPU 推理与 TPOT41 性能仿真

在没有昇腾设备时，先用 **local/cpu** 检查前端改动能否保持输出、调度顺序和缓存状态，再用 **simulate** 估计哪些优化值得排进下一次八卡实验。两条路径均可离线使用，无需 CANN、torch_npu、外部引擎子模块、分布式进程组或 DS41 权重。

| 要回答的问题 | 建议入口 | 结果依据 |
|---|---|---|
| 换调度、分块、缓存、打包或恢复策略会不会改输出 | [CPUWorker](../hybridinfer/backends/cpu/local.py) 和 [前端复核](../benchmarks/cpu_frontend.py) | PyTorch 在 CPU 上执行小模型，逐 token 对照 |
| 给定投机接受数和历史计划，首 token 后到底需要几轮 | [simulate](../hybridinfer/backends/cpu/simulate.py) | 根据实际承诺的输出数推进每槽游标，以虚拟时钟回放 |
| 缩短某层、某个融合核或一段等待，理论上能省多少时间 | [Costs](../hybridinfer/backends/cpu/cost.py) 与 `--scale` | 历史设备分段乘以指定系数，其余成本保持不变 |
| 新内核是否正确，真实上线会快多少 | 对应版本的八卡复测 | 需要实际权重、通信、设备图和同输入配对结果 |

## 1. 先在 CPU 上跑通

使用 Python 3.10 及以上和支持 CPU 的 PyTorch。源码检出后可在根目录执行 `python -m pip install -e .`。计时仿真运行时只依赖标准库、NumPy、项目代码和包内校准表。项目安装仍声明 PyTorch 依赖，纯计时也可直接在有 NumPy 的源码目录运行。

```python
import torch
from hybridinfer import create
from hybridinfer.backends.cpu.simulate import simulate_result

torch.set_num_threads(1)
worker = create(dict(model="local", backend="cpu", hardware="cpu",
                     packed_decode=True, prefill_chunk=128))
try:
    prompts = [[1] * 6144, [2] * 524288]
    for prompt in prompts:
        worker.prime(prompt[:-128])
    result = worker.infer(dict(token_ids=prompts, max_new_tokens=1024))
    assert result["cache_hits"] == [6016, 524160]
    assert [len(row) for row in result["token_ids"]] == [1024, 1024]
    print(result["stats"])  # CPU 实测
    estimate = simulate_result(result, plan="stock", accepted=[5, 3])
    print(estimate["kind"], estimate["tpot_ms"], estimate["itl_ms"])
finally:
    worker.close()
```

`simulate_result` 只取输入长度、实际命中数和完整输出长度。CPU 的 token 值、运行时和贪心步数都不进入 TP8 拟合。上例手动假设两槽每轮分别接受 5、3 个草稿。再次提交同一输入时可能全命中，仿真会将没有校准依据的 TTFT 和端到端吞吐留空。

**输入与兼容性**

- `model="local", backend="cpu"` 默认选择 `hardware="cpu", mode="local"`。只允许 CPU 设备，拒绝图捕获以及把 DS41 配置静默切到 CPU。旧 `Engine`、`hybridinfer.core.engine`、`local/torch` 和 `hybridinfer.adapter:create` 保留原有导入路径与单请求接口。
- 一维 `token_ids` 收到一维结果和整数 `prefix_hits`。二维列表允许不同输入长度，各行使用相同的 `max_new_tokens`，结果仍为二维。`cache_hits` 始终逐槽给出。调用前检查整批 token 和容量，坏请求不会替换已缓存前缀。进程应串行调用同一 worker。
- [LocalDecoder](../hybridinfer/models/local.py) 默认用种子 41、词表 256、两层双头、宽度 32、滑窗 32 和 ALiBi。支持匹配结构的本地 checkpoint。默认最多 8 个请求，单槽上限 1M。CPU 会真实处理输入，但注意力只看滑窗。其结果可检查框架语义，不能检验 DS41 语义、长上下文注意力或 NPU 实际耗时。
- [引擎](../hybridinfer/backends/cpu/engine.py) 使用前缀 LRU、共享页和写时复制。`prime` 负责预装前缀。`infer` 完成后释放活动行并保留缓存。`packed_decode=True` 可在多次解码间保留批量 KV。这里的滑窗页和设备上 16 MiB 的物理页各自独立。
- `stats.source="cpu_wall"`。TTFT 从进入批量接纳到首 token 返回，排除事先 `prime`。余下部分一次调用 `decode`，每个贪心步产生一枚 token，因此 TPOT 与平均 ITL 相等。只返回首 token 时两者均为空。通用请求接口支持短响应，生成类基准统一至少 1K。

**连续调度和热重启**

```python
from hybridinfer import ContinuousBatcher, create

cfg = dict(model="local", backend="cpu", prefill_chunk=128, packed_decode=True)
a, b = create(cfg), create(cfg)
try:
    q = ContinuousBatcher(a, chunked_prefill=True)
    q.submit("A", [3] * 256, 1024)
    q.submit("B", [4] * 257, 1024)
    q.tick()  # A 仍有一段待预填
    state = q.export_state()
    resumed = ContinuousBatcher(b, chunked_prefill=True)
    resumed.import_state(state)
    while q.busy:
        assert q.tick() == resumed.tick()
    assert not resumed.busy
finally:
    a.close()
    b.close()
```

[ContinuousBatcher](../hybridinfer/core/scheduler.py) 每次推进队首一个请求的预填块，已就绪行可同时参与这一轮解码。使用 `cancel(request_id)` 撤销请求。队列快照包含未完成的预填进度，恢复时应匹配模型、配置和分块模式。仅恢复 CPU 路径的逻辑状态，不能恢复八卡设备图。队列接管 worker 后通过队列驱动，避免与阻塞 `infer` 混用。

### 迁移验证

```bash
python -m hybridinfer.bench --lengths 6K,16K,64K,128K,256K,512K --batches 1,2,4,8 --reps 1 --warmup 1 --decode-block 8 --output results/repeat.json
python -m benchmarks.cpu_frontend --output results/cpu.json
python -m benchmarks.cpu_frontend --agentx cases.json --output results/cpu-all.json
```

未传 AgentX 文件时会明确跳过该组。传入与[旧基准](../benchmarks/data/cpu-1k.json)相同的[形状统计文件](../benchmarks/README.md)可核对全量，原始用户文本不会进入基准。使用其他形状集时用 `hybridinfer.bench --case agentx --agentx ...` 单独测量，不能与固定摘要直接比较。

[本次结果](../benchmarks/data/cpu-backend.json)使用 PyTorch 2.6.0+cpu 单线程。前三组每个组合各预热一次、正式运行一次，对逐请求参考解码、旧输入摘要和旧输出摘要逐项核对。分块组检查每轮预算、峰值并发、步数和参考输出。共 **55 组，214,016 个正式输出 token 全部一致**。

| 请求形状 | 组合 | 核对 token 数 | 最低批加权命中率 |
|---|---:|---:|---:|
| 重复序列，6K 至 512K，B1/2/4/8 | 24 | 92,160 | 96.00% |
| 中文短提示，B1/2/4/8 | 4 | 15,360 | 97.22% |
| AgentX 不等长，B2/4/8 | 3 | 14,336 | 96.56% |
| 257 个未命中位置，单次预算 128，B1/2/4/8 | 24 | 92,160 | 95.82% |

## 2. 用虚拟时钟检查性能假设

以下命令直接在项目根目录执行。`--lengths` 每个值对应一个槽。`K` 等于 1024，输出长度含首 token。低于 1K 的正值自动补足到 1024。超出容量或证据范围时程序报错，不裁剪输入。

```bash
python -m hybridinfer.backends.cpu.simulate --lengths 256K --plan local --output results/local.json
python -m hybridinfer.backends.cpu.simulate --lengths 256K --plan default --output results/default.json
python -m hybridinfer.backends.cpu.simulate --profile four --lengths 6K --lookahead 2 --dispatch-us 100 --copy-us 50 --host-us 50 --trace --output results/packets.json
python -m hybridinfer.backends.cpu.simulate --profile batch --lengths 6K 512K --accepted 5 3 --output-tokens 32K --plan tuned --output results/mixed.json
python -m hybridinfer.backends.cpu.simulate --profile batch --lengths 512K 512K 512K 512K 512K 512K 512K 512K --scale L20.indexed=0.5 --output results/l20.json
```

### 选用同一版本的对照

| `--profile` | 可用场景 | `--plan` 和成本来源 |
|---|---|---|
| `single`，默认 | B1，6K 至 512K | [TPOT41 94dc242](../benchmarks/DS41-MAIN29.md) 的独立筛选进程。`local`、`shared`、`group` 分别校准首个验证包与后续包。`default` 模拟发布策略。只有整轮计时 |
| `four` 与 `five` | B1，6K 至 256K | [历史原版 241bc55、66e099a](../benchmarks/DS41-STOCK-1K.md) 的四核与五核设备采样。支持融合核成本变更，均用 `default` |
| `batch` | B2/4/8，每槽 6K 至 512K | [多批历史实验](../benchmarks/DS41-SCALE.md)。默认 `stock` 用原图逐层数据。`tuned` 用普通 Attention 重叠、MoE 两路通信与长输入 V19 的整图配对比值 |

- **单请求计划**在每个包检查物理游标，起点等于 1024 个系统位置加用户输入长度。`default` 达到 132096 后启用共享候选键，L24 收集一次，供 L24、28、32、36 分别重选。筛选策略 `shared` 从 65536 起开启，`group` 额外在 132096 起使用组内历史分片。成本按相邻长度线性插值，每推进 1K 重新选取成本窗口。不要将当前单请求的整轮耗时按旧版融合核占比拆分。
- **多请求**的已测混合顺序为 6K、512K、16K、256K、64K、128K、512K、6K，B2、B4 取前两路或前四路。其他不等长组合按平均长度在同批量端点间插值，并写入 `unvalidated_mix_mean_length`。`stock` 和 `tuned` 对应历史实验的两组配置。后者只在同批量、同形状下校准总耗时比例，未测中间长度采用插值，无法分辨 V19 启动阈值附近的跳变。
- **容量**按各自的 526848、524288、1048576 个物理位置检查系统前缀、输出和投机余量。多批按最快槽每轮前进 6、最慢槽每轮前进 1 保守预留。`four`、`five` 和 `batch` 采用初始形状的每轮成本，长输出会标记 `long_output_projection`。512K 输入叠加 32K 输出请使用已覆盖的多批模式。

### 计算与交付

1. 每槽默认已命中除末尾 128 token 以外的前缀，允许显式提供 `--prefix-hits`。依照批量执行器倒序、单槽预填，全部就绪后交付各路首 token。仅当每槽未命中长度都是 128 才估计 TTFT。其他输入返回 `uncalibrated_prefill`，`ttft_ms` 和 `e2e_tps` 为 `null`，仍计算解码指标。`prefill` 的分槽时间为串行估计。
2. 每轮验证 5 个草稿和 1 个目标位置。`--accepted` 指定每轮接受的草稿数，范围 0 至 5，默认 5。可传一项或每槽一项。`--accepted-steps file.json` 接收二维整数数组 `[槽][轮]`，使用原始接受数，包含末轮被输出上限裁掉的草稿。固定批各槽轨迹等长，轮数不够或有多余包均拒绝。禁止同时指定两种接受输入。
3. 主机提交、设备计算和回传分别排队，主机还负责消费完成包。以主机已确认进度决定能否再提交一轮，默认为两槽预提交。`--lookahead 1` 关闭预提交。`--dispatch-us`、`--copy-us`、`--host-us` 都是已有基线之外假设新增的微秒数，默认零。把既有传输再加一次会高估开销。
4. `--trace` 输出每轮的槽号、物理游标、计划、原始接受与有效交付数，以及提交、计算、回传和消费的时间边界。解码时间以首 token 已交付为零点，单位微秒。预填使用请求起点和毫秒。末包只交付剩余 token，提前结束的槽仍占用固定批图，批次在最慢槽结束时完成。
5. 单槽 TPOT 为首末交付时间差除以实际输出数减一。ITL 为相同时间差除以首 token 后的有效验证轮数。全批 TPOT 取槽均值，ITL 按有效轮数加权。接受率只统计各槽有效轮中的原始接受草稿。`decode_tps` 用全批有效输出减去每槽首 token，除以最慢槽解码耗时。`e2e_tps` 包含全部输出和串行预填耗时。

### 定位值得实测的改动

```python
from hybridinfer.backends.cpu.simulate import simulate

for factors in ({}, {"moe": 0.9}, {"L20.indexed": 0.5}, {"moe.poll": 0}):
    r = simulate([524288] * 8, profile="batch", plan="stock", factors=factors)
    print(factors, r["tpot_ms"], r["itl_ms"], r["decode_tps"])
```

假设历史多批原图、512K 等长 B8、每槽输出 1K 且每轮接受 5 个草稿。以下是**敏感性分析**，只改变表中给定的耗时，未实现或实测这些新方案。

| 假设 | TPOT，ms | ITL，ms | 解码 tok/s |
|---|---:|---:|---:|
| 维持原图 | 7.729 | 46.237 | 1035.1 |
| 各层 MoE 时间缩短 10% | 7.500 | 44.870 | 1066.6 |
| L20 索引 Attention 时间减半 | 7.362 | 44.042 | 1086.7 |
| MoE 轮询时间全部隐藏，理想上界 | 7.488 | 44.795 | 1068.4 |

在这些假设下，L20 减半可省约 0.367 ms/token，超过 MoE 全段缩短 10% 的 0.229 ms/token。可以先验证 L20 的可压缩比例和新增通信。如果只能缩短 10%，该层仅省约 0.073 ms/token，优先级就应反过来。尚未计入算子改动对其他阶段、图捕获或接受率的影响。

- `four/five` 支持 `draft`、`target`、`tail`、`verify`、`gap`，`five` 另有 `journal`。一次性初始化单列为 `seed`。按设备忙碌并集归一化重叠核，空闲段单独计入。
- `batch/stock` 支持 `draft`、`verify`、`normal`、`engram`、`indexed`、`moe`。可限定到某层，如 `L20.indexed`，或限定到普通 Attention、MoE 内部的 `wait_local`、`poll`、`body`。例如 `moe.poll`、`L7.moe.wait_local`。L1 独立列为 Engram，L2、8、14、20、24、28、32、36 为索引层。局部等待还含投影、早期拉取等，不能全部视为网络开销。
- `operator_us` 是全程互斥成本。`layers` 和 `subsets_us` 给出其中的明细，不能再次累加。总解码时间等于各项之和加 `exposed_us`。拒绝未知、负数、非有限数、重叠缩放和整轮计划上的逐层缩放。
- 接受数会改变瓶颈判断。以历史 `four` 的 6K 输入为例，1K 输出每轮接受 5 个降至 2 个，验证轮数由 171 增至 341，平均 ITL 仍约 3.079 ms，TPOT 从 0.515 增至 1.026 ms。同样按 5 个接受，若额外提交、回传和消费分别为 100、50 和 50 微秒，单槽和双槽预提交的 ITL 估计为 3.279 和 3.080 ms。这里考察主机延迟能否被覆盖。

## 3. 历史八卡对照与误差

本轮只在 CPU 上验证。下表的实测端来自仓库已有的 Ascend 950DT × 8 记录。所有验证请求都使用观测到的逐轮接受数，未读取待预测请求的耗时来决定其成本。**这些误差衡量在已知接受轨迹、同类硬件和相近版本下回放所需时间的能力，无法说明对新提示的接受率预测能力。**

### 校准和留出方式

| 模型 | 用于拟合 | 保留给验证 |
|---|---|---|
| 单请求 | `main29/screen` 三种计划、六档长度，各 8 次正式运行 | `capacity`、`optimized` 两个独立进程，同长度各 6 次和 4 次，合计 60 条请求 |
| 四核、五核 | 各版本 6K、256K 设备计时和对应预填 | 两版各自 16K、64K、128K，每组 5 次，合计 30 条请求 |
| 多批原图 | 6K、512K 和固定混合输入，B2/4/8 共九个形状。360 条逐层记录的占比归一到未打点整轮时长 | 16K、64K、128K、256K 的 12 组定长回放，每组 7 次、每次 24 轮。另有 4 组真实 32K 输出 |
| 多批优化图 | 仅在上述九个形状用同输入 24 轮原图与优化图配对比值 | 同样留出 12 组中间长度回放和 4 组 32K 输出 |

[校准脚本](../benchmarks/cpu_calibrate.py)检查来源、摘要、输出、命中和归档提供的卡间一致性信息，剔除预热。多批预填只取历史 64-token 请求中尾部 128 个未命中位置的首 token 时间，未用短输出解码时长代替 1K 或 32K 的解码。多批各槽的首 token 交付时间近似为同一时刻。长输出和定长回放来自同一历史归档的不同记录，属于留出工作负载，不能视为独立的设备环境。

### 结果

[完整 JSON](../benchmarks/data/cpu-simulation.json)含每组实测均值、范围、P50/P90/P99、估计值和误差。先求每组均值，再对各组绝对百分比误差等权平均。TPOT 与 ITL 共享同一时间差和已知轮数，各组相对误差一致。长输出每种形状只有一批，各槽样本有相关性，分位数只作描述。

| 验证集 | 组数 | TPOT / ITL 平均绝对百分比误差 | TPOT 最大绝对百分比误差 | TTFT 平均 / 最大 | 解码 / 端到端吞吐平均误差 |
|---|---:|---:|---:|---:|---:|
| 当前单请求 1K | 12 | 0.15% | 0.27% | 1.80% / 8.29% | 0.15% / 0.98% |
| 历史四核、五核 1K | 6 | 0.34% | 0.49% | 7.64% / 17.20% | 0.34% / 3.72% |
| 多批原图 32K | 4 | 0.81% | 0.91% | 2.85% / 5.02% | 0.81% / 0.80% |
| 多批优化图 32K | 4 | 0.56% | 0.91% | 2.63% / 5.12% | 0.56% / 0.56% |

中间长度的 24 轮纯回放不生成完整请求，原图和优化图每轮耗时的平均绝对百分比误差为 1.25% 和 1.19%，最大值为 3.71% 和 4.16%。两臂的 12 组降幅方向均与历史记录一致，最大差约 0.71 个百分点。不能将定长回放当成服务吞吐。

### 是否能筛选优化

比较同输入、相同接受轨迹下 TPOT 的降幅。单请求统一采用扩容到 526848 位置的 `capacity` 对照，前五档也用这一版本，因此与[按长度选择原版的汇总](../benchmarks/DS41-MAIN29.md)有小幅差别。32K 输出每臂含 22 路请求，逐轮保留数与输出摘要一致。

| 对照 | 仿真降幅 | 实测降幅 |
|---|---:|---:|
| 单请求 6K / 16K / 64K，默认策略未开共享 | 0 / 0 / 0 | 0.36% / 0.40% / 0.42% |
| 单请求 128K，共享候选键 | 2.95% | 3.04% |
| 单请求 256K，共享候选键 | 7.03% | 7.10% |
| 单请求 512K，共享候选键 | 14.05% | 14.11% |
| 32K 输出，混合 B2 | 8.67% | 7.59% |
| 32K 输出，混合 B4 | 9.49% | 9.64% |
| 32K 输出，混合 B8 | 10.39% | 10.19% |
| 32K 输出，等长 512K B8 | 12.63% | 12.66% |

单请求短输入的图未改变，仿真不能分辨约 0.4% 的跨进程差异。长输出四组的降幅与实测最多相差 1.08 个百分点。**收益与历史误差同量级时，应保留两个方案待设备配对验证。** 更换版本、精度、硬件、通信拓扑、命中尾长或调度方式时需先补校准。当前没有对冷启动、排队、动态换槽、分离式预填、物理页映射、网络抖动或新算子正确性进行预测。缺少适用的峰值计算量与能耗记录，MFU 和能效不作推断。

## 4. 复现和维护

```bash
python -m unittest discover -s tests -p "test_cpu*.py" -v
python -m benchmarks.cpu_calibrate
python -m benchmarks.cpu_validate --output results/checked.json
```

[校准表](../hybridinfer/backends/cpu/calibration.json)随 wheel 安装，记录八份拟合输入的 SHA-256。上述两条基准维护命令从源码仓根目录执行。第一条核对包内表与原始数据。第二条核对来源后重新计算留出误差。更新同格式记录时先用 `python -m benchmarks.cpu_calibrate --data benchmarks/data --write results/candidate.json` 生成候选，复核对应的版本和场景后再更新包内表。新版本需要同步修改来源检查和留出集合，避免将验证请求放入拟合数据。

**运行仿真本身花多久**

在本次 Windows、Python 3.10 环境，同一解释器预热后计时，不写文件、不开逐轮跟踪。以下示例的三组单次仿真中位耗时约为 0.49、0.83、21.25 ms。它们衡量 CPU 计算估计值的时间，不含启动、设备推理或模型实际运行。

```python
from timeit import repeat
from statistics import median
from hybridinfer.backends.cpu.simulate import simulate

mixed = [6144, 524288, 16384, 262144, 65536, 131072, 524288, 6144]
for args, n in [
    (dict(lengths=262144), 100),
    (dict(lengths=mixed, profile="batch", plan="stock"), 100),
    (dict(lengths=mixed, profile="batch", plan="stock", output_tokens=32768), 5),
]:
    estimate = simulate(**args)
    samples = repeat(lambda: simulate(**args), number=n, repeat=7)
    print(estimate["rounds"], round(1000 * median(samples) / n, 3))
```
