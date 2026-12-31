# HybridInfer

HybridInfer 为 DeepSeek-V4.1-Flash-1017 提供两个推理后端。`backend` 选执行框架，`hardware` 选硬件实现，`mode` 决定本次启动使用的执行方式。两者均支持 `ascend950`。没有加速卡时，可使用[纯 CPU 后端与 TPOT41 性能仿真](docs/CPU.md)验证调度和缓存，预估部分优化的收益。模型测试和性能迭代可配合 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI) 运行。

**[仓库目录与调用关系](docs/STRUCTURE.md) · [配置、构建和回退](docs/BACKENDS.md) · [实验与数据](benchmarks/README.md) · [演进记录](EVOLUTION.md)**

| 后端 | 模式 | 适用场景 | 从哪里读实现 |
|---|---|---|---|
| `cpu` | `local` | 小模型真实推理、分块预填、连续调度和热重启。另提供独立的 TP8 计时仿真 | [CPU 后端](hybridinfer/backends/cpu/) · [校准与误差](docs/CPU.md) |
| `tpot41` | `single`，默认 | 单请求，TP8 四核双图，T6 投机解码 | [单请求适配](hybridinfer/backends/tpot41/ascend950/single.py) · [四核优化分支](https://github.com/HiC4Sh1e/tpot41/tree/release/hybridinfer-4op) |
| `tpot41` | `batch` | HybridInfer 管理页池、分块预填和 B1/B2/B4/B8 解码 | [多批执行](hybridinfer/backends/tpot41/ascend950/ds41_runtime.py) · [批量算子分支](https://github.com/HiC4Sh1e/tpot41/tree/release/hybridinfer-batch) |
| `vllm-ascend` | `direct`，默认 | HybridInfer 管理单请求进度和 KV 页，直接调用模型执行器 | [每卡执行器](hybridinfer/backends/vllm_ascend/ascend950/rank.py) · [直调指南](docs/VLLM-ASCEND-MODEL.md) |
| `vllm-ascend` | `engine` | 整引擎精度和性能对照，由 vLLM 管理调度和 KV | [控制器](hybridinfer/backends/vllm_ascend/ascend950/engine.py) · [环境准备](docs/VLLM-ASCEND.md) |

## 获取优化源码

```bash
git clone https://github.com/HiC4Sh1e/HybridInfer.git
cd HybridInfer
git submodule update --init third_party/tpot41 third_party/tpot41-batch
python -m pip install -e '.[tpot41]'
python tools/check_tpot41.py single
python tools/check_tpot41.py batch
```

检查脚本在两个独立进程内核对提交和 Python 加载位置，无需权重和 NPU。已有检出在更新主仓后重新执行 `git submodule update --init`。仅运行 CPU 后端或 vLLM-Ascend 时可以跳过两个 TPOT41 子模块。八卡运行需另行编译对应分支和准备权重，见[后端指南](docs/BACKENDS.md)。

使用 vLLM-Ascend 时，按主仓记录的提交取回插件和算子。以下检查只读 Python 源码，无需挂载 NPU。

```bash
git submodule update --init third_party/vllm-ascend third_party/ascend-dsv41-kernels
python -m hybridinfer.backends.vllm_ascend.ascend950.compat third_party/vllm-ascend third_party/ascend-dsv41-kernels
```

[准备独立工作树和编译算子](docs/VLLM-ASCEND.md) · [版本选择与兼容性复测](benchmarks/DS41-DEPENDENCIES.md)。当前使用 vLLM 0.35.0、插件 `2fc94e5` 和算子 `6c293e9`。新版 Resident BS1 单独保留用于移植。

## 默认性能策略

- **单请求**使用 TPOT41 [fa1531f 的迁移版](https://github.com/HiC4Sh1e/tpot41/tree/aeb877d25baa3c81a566b370575fb8c9cb900557)。保留原生两行分工。每轮解码检查物理游标，达到 132096（用户上下文 128K）后，L24 收集一次本卡两行的候选键，供 L24、L28、L32、L36 分别重选。组内历史分片默认关闭。正式候选键工作区为每卡 11 MiB。[候选预填开关、回滚验证与实测](benchmarks/DS41-KEYS30.md)。[六档精度、TPOT、ITL、接受率和复现命令](benchmarks/DS41-MAIN29.md)。
- **页池模式**保持单请求预填，默认 8 槽、每槽 1M 位置、16 MiB 页和 95% 前缀预算。配套库上多批自适应解码启用 Attention 归约重叠与 MoE 双槽通信。64K 至 512K 的长输入启用 V19。[多批与混合长度](benchmarks/DS41-SCALE.md) · [页池和 32K 输出](benchmarks/DS41-POOL-RESULTS.md)。
- **模型直调**保留逐 token 默认，投机解码与其他实验图需显式开启。精度以同版本完整 vLLM-Ascend 对照为准。[四组对照](benchmarks/DS41-FOUR-WAY.md) · [缓存一致性](benchmarks/DS41-CACHE-ALIGNMENT.md)。

TPOT 按首 token 后的输出 token 数计算。ITL 按首 token 后的实际解码轮数计算。投机解码一轮可交付多枚 token。历史实验沿用采集时的参数，原始输出与配置标签保持不变。

## 纯 CPU 后端

在仓库根目录安装项目后，可用 `bench` 在 CPU 上实际生成 token，用 `simulate` 根据历史八卡记录估计 256K 输入、1K 输出的耗时。

```bash
python -m hybridinfer.bench --lengths 6K --batches 1,2,4,8 --reps 1 --output results/cpu.json
python -m hybridinfer.backends.cpu.simulate --lengths 256K --output results/tp8-estimate.json
```

[上手指南](docs/CPU.md)包含多批调用、按层修改成本、接受轨迹回放、32K 长输出与独立验证。

以下使用随机权重的小型滑窗 Transformer，供 CPU 调度、缓存和热重启验证。其结果不能用于推断完整模型精度或八卡延迟。

### 快速验证

在 Python 3.10 以上、已有兼容 PyTorch 的环境运行。使用昇腾时还需匹配的驱动、CANN 和 torch_npu。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m hybridinfer.bench --lengths 6K --batches 1,2,4,8 --output results/smoke.json
```

```python
from hybridinfer import create, ContinuousBatcher

engine = create(dict(model="local", backend="cpu", max_batch_size=2))
try:
    engine.prime([1, 2, 3])
    queue = ContinuousBatcher(engine)
    for rid, length in enumerate([2, 4, 3]):
        queue.submit(rid, [1, 2, 3, 10 + rid], max_new_tokens=length)
    while queue.busy:
        for event in queue.tick():
            print(event.request_id, event.token_id, event.finish_reason)
    print(engine.stats())
finally:
    engine.close()
```

- 每个引擎由一个调度器串行操作。每次 `tick()` 将已准入请求组成一个批次，生成一个 token，遇到 EOS、取消或达到预算就回收空位。下一次会吸收新请求。
- `prime` 真正计算前缀并保存窗口 KV 和首个候选 token。后续按完整 token 字节匹配最长前缀，共享只读页并在首次分叉写入时分配新页。即使后缀等长，也逐请求分块预填。前缀键仍占用主机内存。
- `Engine.export_state()` 保存活跃序列、共享页、前缀与模型指纹。使用连续批处理时调用 `queue.export_state()`，一并保留队列、剩余输出预算和 EOS。用新实例的 `import_state` 在解码边界恢复。快照包含输入与 KV，只能在受信任的本地进程之间传递。不要上传快照或真实用户数据。

## 昇腾对照

以下命令均在完成设备分配后执行。将 `npu:0` 改为分配到的逻辑编号。设置 `HYBRIDINFER_TEST_NPU=npu:0` 可额外执行图重放和快照对照单测。

```bash
python -m hybridinfer.bench --device npu:0 --output results/eager.json
python -m hybridinfer.bench --device npu:0 --graph --output results/graph.json
python -m hybridinfer.bench --device npu:0 --decode-block 8 --output results/eager-8.json
python -m hybridinfer.bench --device npu:0 --graph --decode-block 8 --output results/graph-8.json
```

`enable_graph(engine)` 位于 [ascend950.py](hybridinfer/hardware/ascend950.py)。它按流、张量形状、类型和解码步数缓存 NPUGraph，默认最多 16 个，超限走普通执行并计数。图外负责缓存页归属和结果回传。每次返回前复制图输出以隔离后续重放。流式模式每个 token 回传一次，固定步长 8 的模式在设备内串行生成后一次回传，只能比较同等回传粒度。需要逐 token 处理 EOS 或取消时使用单步。

默认重复输入覆盖 6K、16K、64K、128K、256K、512K 与批量 1、2、4、8。预热前缀目标 96%，报告实际命中数与建缓存开销。先单独计首 token，稳态 TPOT 包含同步和主机取回结果。每条请求对照同模型同精度的独立即时执行。详见 [测试及 AgentX 回放](benchmarks/README.md)。

### 保留同一批次的 KV

设置 `Engine(config, packed_decode=True)` 或添加 `--packed` 后，引擎可把按批拼接的 KV、长度和 token 保留到下次解码，避免每一步重建张量与逐请求写回。仅当请求对象和顺序都相同时复用。旧批次在换批、释放或导出状态时写回私有页，重置时直接丢弃。多保留一批设备状态会增加峰值内存。新后端需保证返回的状态在下次执行前有效，且不会被原地覆盖。

```bash
python -m hybridinfer.bench --device npu:0 --graph --packed --output results/packed.json
```

对照时使用相同的 `--decode-block`、输入、数据类型和输出数量。报告的 `engine_stats.packed_reuses` 和 `packed_flushes` 分别统计复用和写回次数。默认保持关闭。对应的两阶段实验计划可从 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI/tree/main/examples) 生成。

## 通过 HybridRSI 建立可迭代工程

将两个仓库放在同一父目录，从 HybridRSI 生成独立实验副本。只在信任其内容时运行实验计划。

```bash
cd ../HybridRSI
python -m hybridrsi init ../trial --engine ../HybridInfer
python -m hybridrsi smoke ../trial
python -m hybridrsi optimize ../trial/optimization.json
```

[适配器](hybridinfer/adapter.py) 支持本地请求、健康检查和状态交接。可在实验副本中改变实现并按相同输入和精度复测。不要将热更新控制通道暴露到公网。

在已分配的 NPU 上，可将实验副本 `service.json` 中的 `config` 设为 `{"device":"npu:0","graph":true,"packed_decode":true}`，再执行 `smoke`。重启传递模型兼容的 KV 与游标，新进程自行捕获设备图。
