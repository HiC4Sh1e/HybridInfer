# HybridInfer

**[TPOT41 八路历史分片](benchmarks/DS41-CP8.md)**　在原四层共享索引键的基础上，按层验证 L2、L8、L14 和 L20 的分片打分、跨卡交换、逐轮结果及长输入收益。

**[TPOT41 首次请求与跨请求自比](benchmarks/DS41-COLD-REPLAY.md)**　验证 6K 到 512K 的独立启动、不同前序与四层共享索引键。对齐 1024 个输出、投机轮次和有序索引后，再比较 TPOT、每轮 ITL 与投机接受率。

**[TPOT41-Stock 两个原版的八卡 1K 输出对照](benchmarks/DS41-STOCK-1K.md)**　对比 `241bc55` 和 `66e099a`。6K 至 256K 重复序列中，新版 TPOT 降低 5.40% 至 6.19%，TTFT 增加 2.67 至 28.84 ms。附原生完整预填、非重复探针的差异和逐卡设备计数。

**[测试统一为每请求至少 1K 输出](benchmarks/README.md#输出长度约定)**　首 token 计入 1024，预热、正式请求和精度探针执行相同下限，多批按每个请求计算。保留 32K 长输出。此约定只适用于测试，在线服务的生成上限仍由请求指定。历史短输出报告保留当时的计时口径。

**[TPOT41 五核更新、每轮 ITL 与分摊复测](benchmarks/DS41-TPOT41-UPDATE.md)**　单请求使用 `tpot41_profile="five"` 选择本地五核图。长序列实验用 `five_rows`。附 6K 至 256K 独立对照、至 512K 的同进程交替测试和默认配置的输出限制。

**[缓存重建诊断、算子和组图对齐](benchmarks/DS41-CACHE-ALIGNMENT.md)**　固定独立进程首组答案，逐枚比较非重复中英文探针。附带原版与直调的页表、分层摘要和八卡采样方法。

**[DeepSeek-V4.1 四组对照、每轮 ITL 与精度边界](benchmarks/DS41-FOUR-WAY.md)**　对比 TPOT41-Stock、TPOT41-Optimized、vLLM-Ascend-Stock 和 vLLM-Ascend-Direct。包含[插件最近六次提交及配套算子](benchmarks/DS41-TP8-COMMITS.md)。

**[vLLM-Ascend 模型直调实验](docs/VLLM-ASCEND-MODEL.md)**　使用 `model="ds41", backend="vllm_ascend_model"`。HybridInfer 负责单请求分块预填、生成循环和 KV 页号，八个进程各自执行一次模型前向。单请求支持固定前缀、逐 token 和三层 DSpark 两种请求模式。[六档八卡对照与非重复提示上的精度限制](benchmarks/DS41-REPLAY.md)。[完整 vLLM 引擎](docs/VLLM-ASCEND.md)保留为独立对照。多批解码仍选择 `ascend950`。

**[从 CPU 示例到新硬件接入](docs/BACKENDS.md)**　按模型与硬件选择 `hybridinfer.create`，了解公共组件、DS41 和 tpot41 的边界。已有入口继续可用。等待设备时可按[外环复盘](https://github.com/HiC4Sh1e/HybridRSI/blob/main/hybridrsi/skills/outer-loop/SKILL.md)完成 CPU 回归、历史失败定位与知识核验。

**[八卡多批吞吐、ITL 与投机接受率](benchmarks/DS41-SCALE.md)**　[实现设计与复测方法](benchmarks/DS41-SCALE-DESIGN.md)覆盖 6K 至 512K、混合批和 32K 输出。多批通信重叠和单批 V19 可分别开启，默认关闭。

面向昇腾的推理引擎实验项目，配套 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI)。可以在普通 CPU 上做算子、缓存与调度的正确性回归，再在已分配的 NPU 上测试流式解码和图重放。首 token 后，ITL 衡量平均每轮耗时，TPOT 衡量平均每个输出 token 的耗时。另用逐 token 交付间隔分位数观察停顿。

完整模型请看 [DeepSeek-V4.1-Flash-1017 八卡后端](benchmarks/DS41.md)、[设备侧剖析](benchmarks/DS41-PROFILE.md)和[原生批量算子复测](benchmarks/DS41-OPTIMIZED.md)。该路径加载真实检查点和配套的 [TPOT41 昇腾算子](https://github.com/HiC4Sh1e/tpot41/tree/ace7c32d8d1e7c7d2a262bc83f5e4ce5f8297bad)，提供逐请求独立 KV、前缀复用和固定批量解码。

**[1M 启动页池与多请求解码](benchmarks/DS41-POOL.md)**。DS41 工厂默认 `kv_mode="pool"`、8 槽、每槽 1,048,576 个总位置、16 MiB 页，`prefix_hit_rate=0.95` 时每卡预申请 4,768 MiB。请先应用[配套索引补丁](patches/tpot41-1m.patch)并重编 TPOT41。初始化显存不足会报错。用 `worker.kv_stats()` 分开查看已预留和已映射的物理内存。详见[混合批次与 32K 输出实测](benchmarks/DS41-POOL-RESULTS.md)。

旧布局可显式选择 `kv_mode="contiguous"` 或 `kv_mode="paged"`。参见[分页 KV 管理](benchmarks/PAGED-KV.md)与[前一轮 27 个场景的精度、显存、TPOT 与 TTFT 报告](benchmarks/DS41-PAGED.md)。三种模式均支持完整 `token_ids` 和 `load_prefixes` 返回的同槽位句柄配合 `suffix_ids`。

从仓库根目录将同级 HybridRSI 加入 Python 路径后，可离线执行 `python -m hybridrsi timeline benchmarks/ds41-pages.jsonl.gz --baseline contiguous --out results/pages-report` 重建交互时间线。综合图只对正式轮次求平均，逐批明细保留参考和预热。

在按解码计划预热的第二轮对照中，512K B1 的 16 MiB 共享页比同样调优的连续 KV 降低了 3.73% 的请求 TPOT。512K B2、B4、B8 的纯回放仍由连续 KV 领先。详见[分组复测](benchmarks/DS41-PAGED.md)和[补测平均时间线](benchmarks/ds41-pages-sweep.svg)。16 MiB 仅补测了 6K、64K、512K，没有覆盖全部长度及混合批次。

**Prefill 固定为 B1。** 两种后端仍可一次提交多条请求。引擎逐条预填未命中的部分，完整命中可直接复用。准备好各自的 KV 后，完整模型仍可按 B1、B2、B4、B8 解码。无需把解码批量改为 1。旧版 DS41 的 `batch_prefill` 或 `prefill_mode` 指定 `paired`、`strict` 时会告警并按 `serial` 执行。

**[Chunked Prefill 配置与对照结果](benchmarks/CHUNKED-PREFILL.md)**。完整模型的原生模式默认每块最多 4096 个新 token，`prefill_chunk` 可改为 128 的正整数倍。`prepare_chunks()` 可逐块推进，`infer()` 自动跑完。轻量引擎用 `ContinuousBatcher(engine, chunked_prefill=True)` 开启按轮预算，长请求分块期间已准入请求仍可解码。两条路径均保持单请求预填。

**[完整模型分段组图与请求时间线](benchmarks/DS41-PREFILL-GRAPH.md)**。在已初始化的八卡 HCCL 进程中用 `create({"model_dir": path, "prefill_graph": True, "prefill_chunk": 128})` 开启。每个完整块按 40 层重放 MoE 和相邻的静态计算，Attention 和短尾块保留原生计算。首次遇到完整块会捕获图，建议在接收请求前预热。不同长度混批可先用 `worker.load_prefixes([(directory, ids), ...])` 在各槽位安装各自的可信前缀。32、64 的小块实验出现过输出不一致，服务工厂拒绝这两种设置。

[6K–512K 的 24 组重复序列](benchmarks/ds41-optimized.csv)在本次八卡回放中全部匹配独立 TP8。B1 图解码 TPOT 比同场纯 TP8 降低 0.128%–5.020%，B8 吞吐比同批量分块图增加 5.90%–10.26%。6K 和 16K 的差距很小，短序列候选 V14 只在一次加载内做了 20 对交替回放。下文的轻量模型数据只适用于 CPU 回归和小模型实验。

默认模型是可复现的随机权重 Transformer，2 层、2 个头、隐藏维度 32、滑窗 32、词表 256。可通过 `EngineConfig(checkpoint=...)` 加载相同架构的可信权重。测试中的 512K 表示处理了 524,288 个输入 token，每个位置只关注局部窗口。生成的 token 用于对照执行结果，不能用来评估语言能力或预测大模型延迟。

[昇腾实测与复现](benchmarks/ASCEND.md) 覆盖六档长度、四档批量、中文和 AgentX 统计回放。在 512K、批量 8 时，保持每 token 回传，保留批次 KV 将图解码的 TPOT 从 0.5712 降至 0.3153 ms。

## 快速验证

在 Python 3.10 以上、已有兼容 PyTorch 的环境运行。使用昇腾时还需匹配的驱动、CANN 和 torch_npu。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m hybridinfer.bench --lengths 6K --batches 1,2,4,8 --output results/smoke.json
```

```python
from hybridinfer import Engine, EngineConfig, ContinuousBatcher

engine = Engine(EngineConfig(max_batch_size=2))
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

`enable_graph(engine)` 位于 [ascend_graph.py](hybridinfer/ascend_graph.py)。它按流、张量形状、类型和解码步数缓存 NPUGraph，默认最多 16 个，超限走普通执行并计数。图外负责缓存页归属和结果回传。每次返回前复制图输出以隔离后续重放。流式模式每个 token 回传一次，固定步长 8 的模式在设备内串行生成后一次回传，只能比较同等回传粒度。需要逐 token 处理 EOS 或取消时使用单步。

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

## 旧版 TPOT41 单请求适配器

[可选适配器](hybridinfer/tpot41_backend.py) 对接独立安装的 [TPOT41](https://github.com/HiC4Sh1e/tpot41/tree/0a3430056ca5e9c3c9a88d3c5df6798c5f154543)。在其原生环境完成算子编译、设备设置与八进程 HCCL 初始化，将其根目录放入模块搜索路径，各 rank 调用 `create({"model_dir": ...})`，再以相同顺序向每个 rank 传递同一请求。调用者负责分词、广播和销毁进程组。适配器拒绝会被截断的输入。

该路径保留原引擎的单请求限制，只做接口桥接。它不具备上述小模型的批处理、快照和 512K 输入加输出的能力。本仓库不分发外部算子、权重或原始数据。参见 [演进记录](EVOLUTION.md)。
