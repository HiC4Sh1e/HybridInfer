# HybridInfer 启动页池与多请求解码

适用于 DeepSeek-V4.1-Flash-1017 的八卡 HCCL 服务工厂 [ds41_runtime.create](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py)。轻量 CPU 引擎和旧单请求适配器保持原有配置。性能和实测覆盖范围见[八卡实验报告](DS41-POOL-RESULTS.md)。

## 安装与启用

使用已集成 [1M 索引和批量算子的 TPOT41](https://github.com/HiC4Sh1e/tpot41/tree/4a145135e314c6e5d6e3f7791c70eb47380f2179)。在 HybridInfer 根目录拉取固定版本，在配套工具链中重编。每个查询头部占 448 个 int32，后续每 8 个位置需要一个元数据项，行跨度从 66,560 扩大为 132,096。加载端拒绝对旧二进制使用 1M 容量。

```bash
git submodule update --init third_party/tpot41-batch
export TPOT41_ROOT="$PWD/third_party/tpot41-batch"
(cd "$TPOT41_ROOT" && bash csrc/build.sh)
```

按[八卡运行说明](DS41.md#引擎接口)完成设备预约、模型路径、Python 搜索路径和进程组设置。所有 rank 在同一捕获流中按完全相同的顺序调用。示例省略分词及广播。

```python
from hybridinfer import create

mixed = [6144, 524288, 16384, 262144, 65536, 131072, 524288, 6144]
worker = create({
    "model": "ds41", "backend": "tpot41", "hardware": "ascend950", "mode": "batch",
    "model_dir": model_dir,
    "kv_mode": "pool",
    "max_slots": 8,
    "max_seq_len": 1 << 20,
    "prefix_hit_rate": 0.95,
    "page_mib": 16,
    "prefill_graph": True,
    "prefill_chunk": 128,
    "mixed_profiles": [mixed[:b] for b in (2, 4, 8)],
})
try:
    # entries 逐槽提供 (可信快照目录, 已缓存的完整 token 列表)
    handles = worker.load_prefixes(entries)
    result = worker.infer(dict(prefix_ids=handles, suffix_ids=suffixes,
                               max_new_tokens=32768))
    print(worker.kv_stats())
    worker.unpin()
finally:
    worker.close()
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `kv_mode` | `pool` | 启动预申请物理页。`paged` 保留按需申请，`contiguous` 保留连续布局。后两者未指定容量时仍为 526,336。 |
| `max_slots` | 8 | 支持 1、2、4、8，默认捕获不超过该上限的所有批量。`batch_sizes` 可缩减捕获集合。 |
| `max_seq_len` | 1,048,576 | 沿用 TPOT41 的位置总数，含系统前缀 1,024 和末端保护 8。不是可再追加输出的纯用户输入长度。 |
| `prefix_hit_rate` | 0.95 | [0,1] 的数值，按最大长度下各槽可共享的公共前缀比例预算。不能传 95。只影响启动时的页池大小。 |
| `page_mib` | 16 | 可选 2、4、8、16。旧 `paged` 模式默认 2。 |
| `share_pages` | `True` | 关闭或设备不支持别名时，按所有槽全私有预算。 |
| `private_keys` | `False` | 开启后只共享完整 KV 页，各槽单独保存索引 keys，增加物理页预算。 |
| `mixed_profiles` | 空 | 可选。启动按预期长度组合额外捕获逐槽索引图，需要 `fusion="adaptive"`。 |
| `prefill_graph` | `False` | 开启时仅支持 128 宽度的服务图，预填始终为 B1，解码可以多路。 |

## 预算与启动事务

每个 rank 各有一个独立页池，以下数字均为**每卡**。L2、L8、L14 的压缩比为 2，L20 为 1。每行包含 512 个 BF16 KV 元素和 128 个 BF16 索引元素，摊到源位置共 3,200 字节。每槽总大小为 3,200 MiB，8 槽的完整虚拟地址共 25 GiB。物理页由 ACL 分配，虚拟页由固定地址加页偏移定位。NPUGraph 不持有随请求变化的物理句柄。

预算按各字段独立取整。令 `C` 为位置容量，`N` 为槽数，`P` 为页字节数，`D = ceil(3200 × C / P)`。命中比例为 `h` 时，假定公共区间结束于 `1024 + 2 × floor((C − 1024 − 8) × h / 2)`，零命中使用空区间。对每个字段计算起始地址向上对齐、结束地址向下对齐后的完整页集合，取并集得到 `S` 个可共享页。边界页保持私有。总物理页数为 `S + N × (D − S)`。公共前缀本身也占用设备内存。

| 1M、16 MiB、95% | 每槽总页数 | 每槽完整共享页 | 每槽私有页 |
|---|---:|---:|---:|
| L2、L8、L14 的 KV 合计 | 96 | 90 | 6 |
| 三层的索引 keys 合计 | 24 | 21 | 3 |
| L20 的 KV | 64 | 60 | 4 |
| L20 的索引 keys | 16 | 15 | 1 |
| 合计 | 200 | 186 | 14 |

默认 8 槽需要 `186 + 8 × 14 = 298` 页，即 4,768 MiB。`private_keys=True` 后需要 550 页，即 8,800 MiB。零共享时需要 1,600 页，即 25 GiB。预填命中率与跨槽共享率应分开看。八条请求可以分别命中各自的历史记录，但这些历史之间没有一页可以共用。此时需要降低配置的比例，按真实工作集增大预留，或缩小槽数与序列长度。

1. 引擎加载权重、建立原生上下文和初始系统前缀。启动期间还会短暂持有 TPOT41 创建的连续 bank。页池预算不包含权重、图、环形缓冲、草稿和其他工作区。
2. 探测设备最小粒度、别名与重映射。逐卡对照当前可用 HBM 和预算，先为每个槽保留完整虚拟地址，再逐页调用 `aclrtMallocPhysical` 获得真实句柄。物理页先放入空闲列表。
3. 任一 rank 的容量不足、地址保留或申请失败，释放部分结果。HCCL 汇总失败状态，其他 rank 也撤销预约并抛出 `MemoryError`。禁止启动后临时增加页池、自动缩小配置或自动切换模式。剩余图捕获或工作区初始化失败同样不会返回就绪服务。
4. 初始拷入 1,024 个系统位置，绑定 bank、KV 和 keys 视图并捕获各批量图。捕获完毕回收次槽临时映射，只保留第 0 槽的系统前缀映射。指针地址不随换页改变。

## 运行时分配与回收

- 使用 `worker.pin(shared_ids)` 可预填一次偶数长度的公共前缀。传入完整 `token_ids` 时逐条比对 token，公共部分全部命中才向次槽复制固定状态。使用 `load_prefixes` 时先规划所有槽所需的完整页与边界页，超出池容量先拒绝。按前缀从长到短安装，返回的句柄和请求仍按调用方原序排列。同长相同前缀复用第一份，异长前缀必须与已加载长前缀的头部逐 token 相符。仍校验短快照并恢复其独立的窗口、历史、草稿和 anchor。
- `Slot.share_from` 给完整页建立别名并增加物理引用计数。边界字节复制到独占页。TPOT41 原生 Attention、索引、投机回滚直接访问固定地址。未命中写入、回退和置换会先检查共享范围，必要时写时复制。
- `Slot.ensure` 覆盖实际所需位置，向上对齐 2,048 后多留一组 2,048，受容量封顶。批量映射前汇总每槽需求。已常驻批次出现压力时先回收上轮留下的可丢弃尾页。池中剩余句柄不足时给出错误，调用方可缩小批次或解除前缀固定。
- 请求长度校验仍按最坏的投机推进。输出上限为 `G > 1` 时，B1 检查 `G + 4`，多路检查 `6 × (G − 1)`，因为先完成的槽位也会参加整批图。**实际物理映射**先覆盖至多 `G + 4` 个新位置。按已映射边界及每轮最多 6 个位置计算安全的图提交轮数。双缓冲计入已提交尚未读回的图。当不同请求接受率分化时，用已读回游标重新核算，必要时在下一轮提交前扩展映射。若耗尽，先排空设备再报错。固定池路径只调用映射接口，不在这里申请新的物理页。
- 同一批次可以保留热映射。`worker.unpin()` 在请求边界使句柄失效并回收除第 0 槽系统前缀外的映射。引用归零时句柄回到池中。`worker.close()` 同步设备，解除全部映射、释放虚拟区间并归还物理内存。

## 指标与索引选择

`worker.kv_stats()` 中 `virtual_bytes` 是预留地址，`reserved_bytes` 是持有的物理句柄总字节，`physical_bytes` 仅统计已绑定且按物理句柄去重的部分。`mapped_pages` 计入别名，`aliases` 是额外映射数，`free_pages` 是空闲句柄数。正常运行应满足 `physical_pages + free_pages = pool_pages`。`alloc_calls`、`free_calls` 和 `maps`、`unmaps` 分开计数。`alloc_ms` 和 `map_ms` 是本 rank 的主机 API 累计耗时，不包含设备排空、解映射或前缀复制。

`mixed_profiles` 只按长度类别选择已捕获的图。6K 至 16K 使用 V13，64K 起使用 V11，中间长度及小于 6K 的位置使用本地 TP8。若未捕获对应的逐槽图，且混合批次全部落在 6K–16K 与 64K–512K 两个区间并同时包含短路和长路，则自动复用已有的 `both_v11` 融合图。其他未覆盖的混合组合保留 `both`。同质批次继续使用原自适应策略。图一旦选定，整条请求解码期间保持不变。若需要回退到原混合索引方案，请在请求中明确指定 `plan="both"`。
