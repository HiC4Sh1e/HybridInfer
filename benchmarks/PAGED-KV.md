# DS41 的分页 KV 管理和调用方式

## 接入位置

本功能用于 `hybridinfer.backends.tpot41.ascend950.ds41_runtime.DeepSeekBatch` 的 DeepSeek-V4.1-Flash-1017 全模型路径。目前默认配置见[1M 启动页池](DS41-POOL.md)。本文的 526,336 容量和 2 MiB 规格用于显式选择的旧版按需分页对照。为轻量引擎实现的 token 块调度器与此处的显存页管理各自独立。

[DeepInfer 的 BlockManager](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/block_manager.hpp#L91-L136)按引用次数管理物理块。[其 V4 输入元数据](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L49-L99)先根据压缩比确定实际新增行，再用块表计算存放位置。这里沿用压缩行、共享引用和按需分配方法。具体寻址使用昇腾 ACL 虚拟内存，Attention 内核仍接收稳定的虚拟地址。

这样做有两个约束来源。

1. [TPOT41 的 Journal](https://github.com/HiC4Sh1e/tpot41/blob/ace7c32d8d1e7c7d2a262bc83f5e4ce5f8297bad/engine/backbone.py#L624-L640)将四个源层的八个字段按固定偏移排列。推测解码的备份、回滚和提交只接收一个平坦 bank 指针。改变偏移会同时影响索引和回滚。
2. NPUGraph 重放要求捕获时使用的输入地址继续有效。因此每个槽位保留完整的虚拟地址范围，按页将物理 HBM 映射到所需位置。图捕获前重建所有 KV 和 keys 视图，换页时无需修改图或将整个前缀搬回连续临时区。

这里实现了 PagedAttention 所需的 KV 分页、共享和回收。页表查找由设备地址转换完成。没有在 TPOT41 的 Attention 算子内增加接收软件 block table 的新接口。也未实现跨进程换入换出、任意前缀树匹配或运行中扩展已捕获的最大批量。

## 一条请求如何占用显存

- [布局与引用计数](../hybridinfer/backends/tpot41/ascend950/ds41_pages.py)从实际张量的指针、元素大小、行数和压缩比建立字段布局。对包含系统前缀的逻辑位置 `p`，每个字段使用 `floor(p / ratio)` 行。L2、L8、L14 各压缩两行到一行，L20 每个位置一行。每个源层的 KV 和索引键分别宽 512、128，采用 BF16。奇数位置的半行尾部单独保存。
- 容量为 526336 的连续 bank 每槽占 `526336 × 3200 = 1684275200` 字节。分页模式默认 2 MiB 一页，映射按占用的字节区间向两侧取整。覆盖请求末尾时按 2048 位置向上取整并额外保留一组 2048 位置，最大值受 bank 容量限制，供索引扫描和投机预留使用。
- [前缀安装](../hybridinfer/backends/tpot41/ascend950/ds41_runtime.py)先验证可信磁盘快照的模型、rank、输入摘要和张量。相同输入只加载一次，后续槽位共享完全落在不可变区间内的页。页首、页尾、跨字段的边缘字节按范围复制。环、历史、草稿、游标、未压缩尾行等状态分别保有。
- [槽位分叉](../hybridinfer/backends/tpot41/ascend950/ds41_slots.py)只有显式固定前缀才可共享。追加写入从首个未命中位置开始。回退后若要改写共享页，先复制原值到私有页。替换完整快照时解绑共享页和多余页，引用归零后归还固定池，旧按需模式释放物理页。相同前缀的下一条短请求可复用已有的私有预留。当前实现按槽位保留高水位，直到换快照或关闭。
- 批量解码按最坏提交数校验虚拟容量，物理映射按输出长度预覆盖。若接受率差距大，安全轮数耗尽前会扩展覆盖区。旧版按需模式可能新增物理页，启动页池只从固定预算中映射。
- [ACL 适配器](../hybridinfer/backends/tpot41/ascend950/ds41_vmm.py)使用 CANN 虚拟内存和 torch_npu 外部存储视图。启动探测覆盖分配粒度、同页别名及换页后图重放。如果同页别名不可用则复制已初始化范围，其他关键能力缺失会拒绝启动分页模式。外部视图不拥有物理内存，关闭时等待设备完成并回收所有映射。

## 显式启用和回退

先按[完整模型准备说明](DS41.md)初始化八个 HCCL rank、当前设备、匹配的 TPOT41 代码和原生算子。每个 rank 在相同的捕获流中、按相同顺序运行以下代码。模型仅在设备资源获准后启动。

```python
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create

worker = create(dict(model_dir=model_dir, kv_mode="paged", page_mib=2,
                     prefill_graph=True, prefill_chunk=128, fusion="both",
                     batch_sizes=[1, 2, 4, 8]))
try:
    # Optional mixed input with 6K and 512K. Capture before installing prefixes.
    plan = worker.capture_index_plan(("v13", "v11"))
    handles = worker.load_prefixes([(snapshot_a, prefix_a), (snapshot_b, prefix_b)])
    result = worker.infer(dict(prefix_ids=handles,
                               suffix_ids=[suffix_a, suffix_b],
                               max_new_tokens=64, plan=plan))
    usage = worker.kv_stats()
finally:
    worker.close()
```

- `load_prefixes` 返回当前槽位顺序的 token 摘要。使用句柄时仅传未命中且非空的后缀。引擎验证同槽位仍持有相应的不可变前缀，跳过再次遍历长 token 列表。摘要只标识内容，不能用于权限校验。调度器负责租户隔离，重新安装后应使用新返回的句柄。
- 需要完整输入校验或完整命中时使用 `token_ids=[prefix_a + suffix_a, prefix_b + suffix_b]`，省略 `prefix_ids` 和 `suffix_ids`。该路径兼容已安装快照，未命中时可重新预填。预填始终为单请求。所有请求准备完成后统一启动固定批量解码。
- `kv_mode="contiguous"` 恢复连续分配，重新创建 worker 和图后生效。分页规格接受 2、4、8、16 MiB，且须满足设备粒度。`share_pages=False` 禁用物理页共享，改为复制已命中前缀，仍然按需映射。关共享需要按各槽独占物理页估算容量。实验只对实际测过的规格给结论。切换前排空请求，重建后重新安装前缀。任一 rank 在分配或映射时失败，应停止该组并重新创建，避免半组切换。
- `plan="tp8"` 使用原生索引与未融合批量图。启用 `fusion="both"` 时多请求的 `plan="both"` 保留批量普通 Attention 和 MoE，使用原 TP8 索引。默认优化工厂使用自适应选图，混合批量若需要逐槽位指定索引策略，可按上例预捕获并显式传入返回的计划名。需要关闭预填图时传 `prefill_graph=False`。
- `kv_stats()` 只统计本 rank 压缩 bank 的逻辑页、物理页、别名和累计映射次数。模型初次创建仍会分配原生单槽 bank，之后才替换。权重、图、环、分配器保留的 HBM 和初次加载峰值须另行测量。各卡维持 TP8 所需的副本。

## 预热与定位

首次访问某张解码图可能增大首包间隔。按实际使用的批量和计划预热，记录为预热请求。只预热 B8 的通用图不会覆盖 B1 或逐槽位计划。已经准备好同一组代表性输入时，可以在接入业务前调用现有的回放接口。

```python
worker.prepare([prefix_a + suffix_a, prefix_b + suffix_b])
for mode in ("both", plan):
    packets, elapsed_ms, intervals_ms = worker.replay(2, 8, mode)
```

上述预热需要使用与正式请求相同的权重、前缀、批量、流和计划。每次 `replay` 从已保存的预填结束状态复位，下一次 `infer` 会重新准备请求。在固定物理布局下比较两种计划可以观察索引策略变化。在固定索引策略下比较连续和分页两种布局可以观察地址转换和内存局部性的综合变化。不同布局间切换需要重捕获，不能在已有图的 bank 地址上直接替换指针。
