# TP8 多请求解码内核与复现实验

适用版本为 DeepSeek-V4.1-Flash-1017 的 8 卡原生后端。实验沿用 [1M 虚拟页和启动物理页池](DS41-POOL.md)。运行结果、适用范围与风险见[实测报告](DS41-SCALE.md)。

## 选择与回退

`hybridinfer.backends.tpot41.ascend950.ds41_runtime.create` 在启动时读 `batch_kernel`，多请求使用 `fusion="adaptive"`。每张图在装入用户前缀前捕获，设备侧按图执行。切换原生库或改变捕获配置需要重建 worker。

| 配置 | 普通 Attention | 路由专家 | MoE 输出通信 |
|---|---|---|---|
| `stock` | 分槽，槽间同步 | 每槽 6 行 | 每槽一次 |
| `wire` | 同 stock | 每槽 6 行 | 两槽一次 |
| `flow` | 归约与下一槽前段重叠 | 每槽 6 行 | 每槽一次 |
| `flow_wire` | 重叠 | 每槽 6 行 | 两槽一次 |

- 单请求仍沿用原图。B2、B4、B8 使用静态桶。Prefill 逐请求执行，图分块宽度 128。草稿、输入嵌入、最终验证和 KV 提交遵循原有协议。
- `batch_kernel` 只管普通 Attention 和 MoE，`batch_long_index` 独立控制长序列索引。默认沿用 V11。6K–16K 等长批用 V13，64K 及以上用 V11。预先配置的混合图按槽选 V13、V11 或 TP8。索引层为 L2、8、14、20、24、28、32、36，其中 L14 带 Engram。L1 单列。其余 31 层使用普通融合 Attention。
- `fusion="none"` 或 `batch_mode` 手动控制的旧版路径保留。缺少对应导出符号时显式选用新内核会报错。

## 一次投机轮次的数据流

每槽最多验证 6 个位置。原多请求图能减少启动次数，普通 Attention 内仍按指针表遍历 B 个槽。40 层目标 MoE 的 gate 和共享专家矩阵乘已经两槽合并，路由专家按槽各做一遍。每层仍需 B 次路由专家计划、W13、激活量化、W2 及通信。

### 普通 Attention

[实现](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/normal_batch.h)新增 `ag_run_normal_overlap`。保留每槽 6 行计算、两波输出投影和 16 条归约条带。将归约从原有子核移到块 20–27 的两个子核，使用 14/30、15/31 对应两组投影就绪信号。下一槽前段 mHC 使用 AIV 0–39，上一槽的 40–55 可以继续归约。每条带的发布、轮询和本地收尾始终由同一个工作单元按槽顺序执行，沿用两份交替使用的窗口。该路径省去槽间全员会合，投影和 KV 读取仍逐槽进行。

[NormalBatch](../hybridinfer/backends/tpot41/ascend950/ds41_fused.py) 在建表时检查游标和可写地址，拒绝跨槽复用 ring、输出、工作区、残差、tap 或下层 mHC 状态的相同起始地址。真正的独立存储由 `fork_lane` 分配，地址检查不覆盖任意偏移重叠的外部指针。

### MoE 与通信

[实现](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/moe_batch.h)新增 `project_ffn_tp8_dual`。Python 通过原 39 个表项、每个额外槽的 5 个输入地址、流和变体编号启动。mHC、共享分支、门控、每位置取六个专家及原 384 专家空间保持不变。

`wire` 将第一路 W2 本地和写到该路独立输出区。第二路 W2 完成时，64 个 AIV 各处理 80 列，在本地加上共享分支后合并两路传输。每条带 12 × 80 × 2 = 1,920 字节，落在原 2,048 字节的单槽载荷空间里。UB 中不同 rank 的间距改为 960 个 BF16。按 rank 0–7 的原顺序做 FP32 累加。每层每对槽由两轮通知和轮询减为一轮，传输的有效数据字节数不变。

首轮试过让 W13 和 W2 共用 12 个有效 M 行。两路 72 次路由去重后若不超过 36 个专家，就把第二路 MXFP8 A 和比例因子写入第一路 M=16 面板的第 6–11 行，并把激活按两个六行小块写回。超过 36 个专家则各自计算，再合并归约。两版都未通过数值检查，交付的原生库和工厂均排除这条路径。库保留 `project_ffn_tp8_dual` 的名称，唯一支持的变体编号 1 表示两路通信合并。

### 长序列索引

[索引实现](https://github.com/HiC4Sh1e/tpot41/blob/4a145135e314c6e5d6e3f7791c70eb47380f2179/csrc/megamla.h)提供三种长序列候选。按用户输入长度选择，只影响多请求解码。`batch_index_min_tokens` 可取 65,536、131,072、262,144、524,288。下限与 524,288 都包含在启用区间内，超过本轮验证上限沿用 V11。短槽和长槽混合时，用 `mixed_profiles` 注册实际组合。未捕获的混合计划沿用原 V11 或 TP8 兜底。

| `batch_long_index` | L2、8、14、24、28、32、36 的选择 | L20 |
|---|---|---|
| `v11` | 每行 10 个工作单元 | 各卡计算全六行 |
| `v17` | 每行 30 个工作单元 | 各卡计算全六行 |
| `v18` | 每行 10 个工作单元 | 每卡两行 |
| `v19` | 每行 30 个工作单元 | 每卡两行 |

**选择并行度。** V11 按查询行分摊后，每卡只负责两行。原有 60 个选择工作单元中只有 20 个有任务。V17 将它们重新分为两组，每组 30 个，使用连续不重叠的区段。在 512K 输入开始解码时，压缩比为 1 的每行约 8,209 个 64-token 向量。原方案每个单元最多约 821 个，超过单块 448 个向量的片上缓存，多个直方图轮次需要再读。新方案每单元约 274 个向量，首次装入后可以反复使用。保留分块回退以处理超长输出。每行每次统计的计数器从 160 增到 480 个，扩展后的双缓冲只用在不产生块掩码的层。末轮按连续区段的严格大于及相等计数计算输出偏移，保持相同分数按位置稳定选择。恢复六行布局后再做 RoPE 和滑窗。

**L20 掩码局部化。** 每个四卡组中编号 0、1 各负责行 0–1、2–3，编号 2、3 都负责行 4–5，分担发送。L20 建立的可见块掩码供 L24、28、32、36 读取。V18 和 V19 要求五层处于同一张图，保持相同的查询行归属。只交换每行选中的 512 个位置，各卡保留自己两行的掩码。未持有的四行不具有全局有效性。不得在同一轮只切换 L20，或让后续层退回读取六行的算法。实验对照会预先填充无效掩码，比较负责的两行和全部八层最终索引。

## 构建

服务构建直接使用 [多批分支的固定提交](https://github.com/HiC4Sh1e/tpot41/tree/4a145135e314c6e5d6e3f7791c70eb47380f2179)，包含 1M、wire、flow 和 select。从 HybridInfer 根目录执行。仅设备打点使用独立工作树，该版本是已包含 1M 扩容、尚未合入通信实验的父提交。

```bash
git submodule update --init third_party/tpot41-batch
HI="$PWD"
TP="$HI/third_party/tpot41-batch"
(cd "$TP" && bash csrc/build.sh)
# 单独的打点版本
git -C "$TP" worktree add --detach "$HI/../tp41-clocks" c2e3b3f65e6cc77a0c30334d1fbf5977aa2abe98
cd "$HI/../tp41-clocks"
git apply "$HI/tools/tpot41/ascend950/tp8-clocks.patch"
sed 's/^build_one comm /build_one comm -DMEGAMLA_DEVICE_CLOCK=1 /' csrc/build.sh > csrc/build_clock.sh
bash csrc/build_clock.sh
```

两种构建分别使用。打点补丁改写同一批函数，不能与生产构建叠加。保留旧符号便于使用同一进程及一套权重交替比较。

## 测量

按[页池准备流程](DS41-POOL.md)提供本地模型和六组可信前缀，申请八卡并检查运行环境。各阶段切到匹配的 `TPOT41_ROOT`，提供 `DS41_MODEL`、`DS41_CACHE`、`RESULTS` 和包含 HybridInfer 的 `PYTHONPATH`。各次测试使用独立的结果目录。

```bash
export LENGTHS=6144,16384,65536,131072,262144,524288 DS41_PREFILL_CHUNK=128
DS41_STAGE=batch_clock STEPS=24 python -m hybridinfer.experiments.ds41_bench
# 换到无打点构建
DS41_STAGE=batch_screen DS41_OPTIONS=full STEPS=16 REPS=3 python -m hybridinfer.experiments.ds41_bench
```

[设备时钟](../hybridinfer/experiments/ds41_batch_clock.py)逐轮记录同流 85 个标记。开头连续 3 个用于估计相邻标记固定开销，之后为草稿及输入、40 层各两个边界和最终验证。使用整段时钟跨度与同步墙钟时间估算每微秒计数。分段先扣除标记间距中位数。每个 rank 先独立求差，最后对各卡取均值，不能把八卡时间相加。

[核内采样](../tools/tpot41/ascend950/tp8-clocks.patch)选普通 Attention 的块 2 子核 0 和 MoE 的块 0 子核 0，读取 `asc_get_system_cycle`。每条记录 7 个时间戳，加一个 MoE 专家数。普通层前段覆盖 mHC、输入与 Q/KV 准备，计算段覆盖混合及局部投影，等待段包含输出投影依赖。MoE 采样从构造路由计划开始，覆盖 W13、激活、W2 及归约，前面的 mHC、gate、共享上投影不在这组内层区间。两类内核的发布、轮询及收尾都可能与其他核重叠。采样代表一个工作单元看到的等待和计算，无法单独测得链路带宽或可消除的端到端时间。核内时间已经包含在图分段内。

[消融](../hybridinfer/experiments/ds41_batch_screen.py)和[全矩阵](../hybridinfer/experiments/ds41_scale.py)均用无打点版本记录正式时延。固定轮数包含首包，比较三项控制计数器和六个预测位置。真实请求从调用到返回，首 token 为所有槽预填结束后交给主机的锚点。每槽 TPOT 取该槽最后一个有效包减首 token 时刻，除以输出长度减一。端到端吞吐包括预填及完成开销，纯解码吞吐只计首 token 后的输出。为稳定测试长度，长输出强制生成 32,768 个 token，并单列 EOS 计数。

## 启动和验收

在各 HCCL worker 内使用同一份参数，保持图捕获流和槽位顺序不变。

```python
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create

mix = [6144, 524288, 16384, 262144, 65536, 131072, 524288, 6144]
worker = create(dict(
    model_dir=model_path, prefill_graph=True, prefill_chunk=128,
    max_slots=8, max_seq_len=1048576, prefix_hit_rate=0.95,
    fusion="adaptive", batch_kernel="flow_wire",
    batch_long_index="v19", batch_index_min_tokens=65536,
    mixed_profiles=[mix[:b] for b in (2,4,8)],
))
try:
    result = worker.infer(dict(token_ids=prompts, max_new_tokens=64))
finally:
    worker.close()
```

`model_path` 和 `prompts` 是调用者的本地模型目录与分词后请求列表。上例仅展示开关。重现前缀命中需先按槽位安装前缀，使用 `prefix_ids` 与 `suffix_ids`，详见[复测脚本](../hybridinfer/experiments/ds41_scale.py)。启动参数 `prefix_hit_rate` 只控制物理页预算，实际命中率取决于前缀内容。退回原融合图使用 `batch_kernel="stock", batch_long_index="v11"`，这也是工厂未显式指定开关时的行为。

以下命令沿用前面的环境设置，结果目录各自独立。初筛失败的实验内核已移除，重跑只包含保留的候选。原版 B1 组使用只集成 1M 扩容的 `c2e3b3f`，其他各组使用无打点的候选库 `4a14513`。

```bash
DS41_STAGE=batch_screen DS41_OPTIONS=select STEPS=24 REPS=5 python -m hybridinfer.experiments.ds41_bench
DS41_STAGE=batch_screen DS41_OPTIONS=rows STEPS=16 REPS=3 python -m hybridinfer.experiments.ds41_bench
DS41_STAGE=batch_scale DS41_OPTIONS=reference STEPS=24 REPS=7 python -m hybridinfer.experiments.ds41_bench
DS41_STAGE=batch_scale DS41_OPTIONS=flow_wire,v19,65536 STEPS=24 REPS=7 python -m hybridinfer.experiments.ds41_bench
DS41_STAGE=batch_check DS41_OPTIONS=flow_wire,v19,65536 STEPS=24 REPS=3 python -m hybridinfer.experiments.ds41_bench
DS41_STAGE=batch_single DS41_OPTIONS=flow_wire,v19,65536 STEPS=24 REPS=7 python -m hybridinfer.experiments.ds41_bench
```

在 HybridInfer 根目录使用已安装 HybridRSI 的环境，或设置 `PYTHONPATH` 指向 HybridRSI 根目录。下列离线命令读取已脱敏的原始观测，不使用设备，可复算 CSV 和交互时间线。

```bash
python benchmarks/check_scale.py
python benchmarks/scale_layers.py
python benchmarks/scale_timeline.py ./scale-report
python benchmarks/scale_cycle.py
```

`batch_check` 通过统一工厂在独立进程执行 27 组短场景，包括预热、三对实测回放、每臂三次 64-token 请求和 40 层合成探针。它跳过 32K 输出。与完整运行交叉核对时使用相同的模型、库、输入、校验步数和逐包摘要，分开保存两次测量。最后一条离线命令用已淘汰的实验内核验证外环能否正确定位反例。

`batch_single` 在上述构建中额外捕获单批 V19。单批 `variants=("v11","v14","v19")` 时按请求开始时的输入长度选择。6K 和 16K 仍用 V14，65,536 至 524,288 个输入 token 使用 V19，更长输入回落 V11。未显式指定 variants 时仅捕获原 V11、V14。这个开关与多批 `batch_long_index` 相互独立。V19 的单批与多批共享同一套索引实现，单批不启用跨槽归约或通信合并。独立复测覆盖六档输入以及 256K、512K 的 32K 长输出。其余连续长度尚未逐点验证。

本轮使用 [HybridRSI](https://github.com/HiC4Sh1e/HybridRSI) 的常驻回放评估与时间线模板。每组 7 对，每对交换执行顺序，配对重采样 2,000 次。TPOT 降幅的 95% 区间下界须大于 0，P95 包间隔的中位数增长不超过 5%，逐槽命中率至少 95%，工作负载和实际接受数必须相同。B1 的同图重复仅用于观察噪声。独立进程、单次 32K 长输出和三次真实请求使用单独的统计口径。
