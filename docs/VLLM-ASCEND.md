# DeepSeek-V4.1 的 vLLM-Ascend TP8 整引擎对照

如需 HybridInfer 管理请求和 KV，请使用[模型直调后端](VLLM-ASCEND-MODEL.md)。两条路径共用本页的依赖准备步骤，启动方式不同。

HybridInfer 通过 `model="ds41", backend="vllm-ascend", mode="engine"` 启动一个 vLLM V1 引擎。一个控制进程拥有八卡 worker。它直接接收已编码的 token，支持单请求分块预填、DSpark 贪心解码、增量输出计时和前缀缓存重置。不需要运行 HTTP 服务，也不需要安装 tpot41。只有复用已有精度基准的脚本需要读取 tpot41 的输入模板。

**适用模型**为 DeepSeek-V4.1-Flash，目标模型 40 层，草稿 3 层，隐藏维度 5,120，词表 129,280，候选源层 L20，检查点标注 FP8。以 1017 版为核对基准。**一次只接受一个请求**。B2、B4、B8、按槽管理 1M 虚拟空间、手工安装历史前缀的请求请使用[tpot41 多批模式](BACKENDS.md)。

## 1. 版本选择

当前用 [vLLM-Ascend `2fc94e5`](https://github.com/HiC4Sh1e/vllm-ascend/tree/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1) 配合 [ascend-dsv41-kernels `6c293e9`](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/6c293e996687e56f7deac5209aae749a43646106)。直调和整引擎对照共用这两个 Git 子模块。vLLM 本体仍由运行环境提供。上游专用解码已切换到 Resident BS1，单独同步在 [upstream/dsv41-low-latency-tp8](https://github.com/HiC4Sh1e/vllm-ascend/tree/upstream/dsv41-low-latency-tp8)。[版本复测](../benchmarks/DS41-DEPENDENCIES.md)说明了保留旧插件和长上下文能力的原因。

| 组合 | 引擎实现 | 算子版本 | 可用范围 |
|---|---|---|---|
| 默认 `pinned` | 完整 `2fc94e5` | `6c293e9`，基于 `91ca706` | 75 个导入通过，接口为 `qli_cp8`。C2 参数修复和 `ui32` 类型映射已在源码中，算子无需补丁 |
| 历史 `track_f` | `2fc94e5c3` 保留执行器、预填、Engram 修正，只将 `low_latency/attention.py`、`fused_layer.py` 对齐到 [bfbb08575](https://github.com/HiC4Sh1e/vllm-ascend/commit/bfbb08575e75e717da179ca889144da49bbbb918) | [旧版 ebcaa045](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/commit/ebcaa045d20c26459905b32e46478d03c4ae1f91) | 72 个静态导入通过。34 列组描述符。适合先验证 6K、16K。算子要求 32 个 Cube 核和 64 个 Vector 核 |
| 历史 `qli_cp8` | 完整 `2fc94e5c3` | [原作者 ascendc 的 208b2fce](https://github.com/linfeng-yuan/ascend-dsv41-kernels/commit/208b2fce96e35efc4bd0bccdf56547b6b6b9607a) | 75 个静态导入通过。需在独立副本应用历史补丁。增加 38 列 C1 消费者描述符、长上下文 QLI-CP8 和可选 AscendC AOT。设备探测允许 32/64 或 36/72 |
| 不兼容 | 完整 `2fc94e5c3` | `ebcaa045` | 缺 3 个入口及 3 个关键字参数，工厂在权重加载前报错 |

这些版本均声明 `0.2.0` 和 ABI `1.0`。完整引擎额外调用 `attention.qli_cp8.run_qli_cp8_for_layer`、`attention.long_consumer.project_indexed`、`fused_layer.bind_c1_consumer_context`。组描述符构造还传 `stage1_kinds`、`consumer_weights`，组发射传 `consumer_context`。仅把新模块复制进旧包仍会失败。[静态检查器](../hybridinfer/backends/vllm_ascend/ascend950/compat.py)读取插件实际用到的导入、算子延迟导出表和两处调用的关键字。检查不加载驱动，无法证明二进制、数值和设备时序正确。

## 2. 引擎和算子的分工

| 层次 | 入口 | 负责的状态和工作 |
|---|---|---|
| HybridInfer | [统一工厂](../hybridinfer/core/factory.py)、[控制器](../hybridinfer/backends/vllm_ascend/ascend950/engine.py) | 校验模型、容量、请求、版本，创建和释放引擎，将引擎返回包转换成 token、缓存命中数和时延 |
| vLLM 0.35.0 | [LLMEngine](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/llm_engine.py) | 处理输入和采样参数、调度、KV 页、前缀复用、进程通信及请求取消 |
| vLLM-Ascend | [Worker V2](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/worker/v2/decode_specialization.py)、[模型执行器](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/executor.py) | 权重加载与打包、图捕获、元数据更新、目标与草稿模型、跨层融合、DSpark 验证 |
| dsv41_kernels | [六组算子](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/6c293e996687e56f7deac5209aae749a43646106/src/dsv41_kernels) | Attention、MoE、Engram、跨层融合、投机解码、UbMem 通信。调用方拥有权重、临时区、通信窗口和图的生命周期 |

### 一次请求如何经过两条计算路径

1. `tokens_input` 交给 `LLMEngine.add_request`。预填由 vLLM 的调度器分块，批次上限 1，`max_num_batched_tokens` 给出单轮预算。即使最后一个预填块只有 6 个 token，模型仍需检查 `num_prefills`、因果标记和真实行数，避免误入解码图。
2. Worker V2 在单请求、5 个草稿、6 个有效目标行、FULL 解码图、无预填、无结构化输出等条件满足时进入专用路径。目标执行器使用 40 层，草稿执行器在 5 行上计算 3 层。模型内部仍会根据形状、布局、算子支持和图状态选择普通路径。启动配置通过不能证明每层命中融合。
3. L1、L14 的 Engram 处理哈希、查表和投影。可用的设备表、回看深度及权重布局决定是否能用专用路径。MoE 维持纯 TP8，专家中间维度 2,304，每卡 288 个有效通道，填充到 320。张量打包和 UbMem 通信受同一模型实例管理。
4. [Track F 策略](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py)逐层检查权重、共享 KV、RoPE、压缩率、辅助输出和边界 MoE。L0、L13、L39 是独立 MoE 边界。它可以将多个相邻层放进一次发射，草稿最多合成 3 层。完整分支的短图可将 L20 至 L39 合在一起，实际组合由运行条件决定。
5. [短图选择](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/runtime.py)使用真实序列长度的 CPU 上界 6 至 512。6K 即使 95% 前缀命中也不因此进入短图。长图元数据复用要求 KV 配置和位置、页表、槽映射等张量的地址、形状、步长及类型匹配。
6. 完整分支的 [QLI 路径](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/attention.py)检查真实块表列数。当列数大于 256 且不超过 8,208、非短图、非 DeepSelect，且源层为 C2 或候选源时可选 CP8。涉及 L2、L8、L14 的 C2 和 L20 的 C1。L24、L28、L32、L36 消费候选。块表宽度可能随配置预分配，不能直接把这个条件解释为实际 prompt 长度。此处 CP8 是索引算子内部的数据分工，启动参数仍为 DCP=PCP=1。
7. DSpark 验证结果通过 `RequestOutputKind.DELTA` 返回。控制器校验请求 ID、完成原因和长度。异常会取消当前请求，取消不完整则标记不健康。关闭时释放引擎拥有的子进程。没有使用 `torchrun`、TPOT41 回调、外部 HTTP 服务或第二套 KV 池。

## 3. 准备可复现的依赖

以下从 HybridInfer 根目录执行。先在本地取回源码并检查导入、Track F 关键字、C2 参数和 `ui32` 绑定。使用 `git submodule update --init` 读取主仓记录的提交，避免使用 `--remote` 跟随浮动分支。

```bash
git submodule update --init third_party/vllm-ascend third_party/ascend-dsv41-kernels
python -m hybridinfer.backends.vllm_ascend.ascend950.compat third_party/vllm-ascend third_party/ascend-dsv41-kernels
export VA="$PWD/../va-run" DK="$PWD/../dk-run"
python -m benchmarks.prepare_vllm_ds41 "$VA" --kernel-dest "$DK"
```

[准备脚本](../benchmarks/prepare_vllm_ds41.py)在新路径创建独立 Git 工作树，子模块保持干净。预期输出为 `source=pinned`、`profile=qli_cp8`、`compatible=true`、`imports=75` 和 `c2_patch=false`。以下选项在准备时选定，重跑请更换输出路径。

- 已安装原生 `tile_kernels.quant` 时可直接使用上面的命令。缺少它时追加 `--mx`，仅对缺少打包输入的 6 行目标 QKV 使用 [torch_npu 动态 MX 量化](../tools/vllm_ascend/ascend950/vllm-ascend-ds41-mx.patch)。该回退需要独立核对输出。
- [直调图](VLLM-ASCEND-MODEL.md)追加 `--direct-graphs`，限制尾部折叠只在实际末层发生。整引擎原版对照省略此项。记录两组各自开启的选项。
- 复现旧环境时，`--profile track_f` 使用 `ebcaa045`，并应用[边界 MoE 补丁](../tools/vllm_ascend/ascend950/dsv41-kernels-track-f.patch)。`--profile qli_cp8` 使用 `208b2fce`，需配合 `--kernel-dest` 在副本应用[历史 C2 和 ui32 补丁](../tools/vllm_ascend/ascend950/dsv41-kernels-c2.patch)。这两个模式都需要完整 Git 历史。旧的三路径调用 `PLUGIN KERNELS DEST` 仍默认 `track_f`，显式指定 `--profile pinned` 可检查两个传入的提交。

在独立的 Ascend 950DT 构建环境中准备 Python 3.12、CANN 9.3、配套的 torch 与 torch-npu、Triton Ascend、CannBotDSL 和 vLLM 0.35.0。以下构建以默认组合为例。编译插件时还要访问它[自身声明的 CATLASS 子模块](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/.gitmodules)，请在新插件工作树内初始化。按实际芯片选择 `SOC_VERSION`，保留 CANN 设置的 Python 搜索路径。`--require-aot` 在动态库缺失或签名数量不符时直接失败。

```bash
export SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=1
make -C "$DK/ascendc" -j8 install
git -C "$VA" submodule update --init csrc/third_party/catlass
python -m pip install --no-deps -e "$VA"
export PYTHONPATH="$PWD:$VA:$DK/src${PYTHONPATH:+:$PYTHONPATH}"
python -m hybridinfer.backends.vllm_ascend.ascend950.compat "$VA" "$DK"
python benchmarks/check_vllm_ds41_kernels.py --require-aot
```

最后一条命令读取已编译的 156 个 AscendC 签名并编译 26 组 C1/C2 参数组合，不发射 NPU 内核。旧 `track_f` 无此 AOT 库，不执行 `make` 和 AOT 检查。更新子模块后需重新准备工作树、编译并确认当前进程加载的 `vllm_ascend` 和 `dsv41_kernels` 路径。已经运行的进程不会自动切换依赖。

## 4. 使用

在已分配八卡的工作进程中调用。用 `DS41_MODEL` 指定本地模型目录。设置 `VLLM_WORKER_MULTIPROC_METHOD=spawn`。使用 UbMem 时需在导入 torch 前核对 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`，防止 IPC 窗口无法注册。通信网络和可见设备按实际拓扑配置。

```python
import os
from hybridinfer import create

if __name__ == "__main__":
    worker = create(dict(model="ds41", backend="vllm-ascend", mode="engine",
                         model_dir=os.environ["DS41_MODEL"], max_seq_len=16384,
                         prefill_chunk=2048, enable_prefix_caching=False))
    try:
        result = worker.infer(dict(token_ids=[12, 24, 36], max_new_tokens=64))
        print(result["token_ids"], result["stats"], result["cache_hits"])
    finally:
        worker.close()
```

以上用短数字序列演示接口。业务输入需自行应用对应 tokenizer 和会话模板。引擎不会自动添加 tpot41 的 1,024 个系统前缀位置。`[ids]` 保留嵌套形状，`ids` 返回一维结果。默认贪心生成，遇到 EOS 停止。固定长度对照可显式传入 `ignore_eos=True`。上限检查计入实际输入和最大输出，超长直接拒绝。

| 配置 | 默认值 | 作用 |
|---|---|---|
| `max_seq_len` | 16384 | 总位置上限，受检查点和 1M 限制。非全长度性能承诺 |
| `prefill_chunk` | 8192 或更小的对齐值 | vLLM 单轮 token 预算，为 128 的倍数。实际分块由调度器决定 |
| `max_slots` / `batch_prefill` | 1 / serial | 并发请求直接拒绝，不把 B8 分成八个 B1 计吞吐 |
| `enable_prefix_caching` | false | 可选 vLLM 自动前缀缓存，`reset_prefix_cache()` 清空。命中以实测数据为准 |
| `gpu_memory_utilization` | 0.90 | vLLM 的设备内存预算参数。原生后端的页池参数不适用 |
| `trust_remote_code` | false | 只对已审查、确实需要执行自定义代码的检查点开启 |

控制器强制 TP8，关闭 EP，使用 DSpark 5、`FULL_DECODE_ONLY`、`deepseek_v4_fp8` 和 128-token KV 块。解码图只捕获请求数 1。显式设置 `engram_config.cpu_offload=False`，将表保留在设备内存。[核心库的默认配置](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/engram.py)启用主机卸载，而[专用 Engram 路径](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/engram.py)拒绝带卸载池或 UVA 的表。LoRA、睡眠模式、微批和自适应验证均非此配置的一部分。不能在已有 HCCL 进程中再次启动。运行前端不要并发调用同一实例。

HybridRSI 可通过 `hybridinfer:create` 启动工作进程。控制流示例如下，假设 HybridRSI 已安装。

```bash
python -m hybridrsi serve --root . --factory hybridinfer:create --timeout 1200 \
  --config "$(python -c 'import json,os; print(json.dumps(dict(model="ds41",backend="vllm-ascend", mode="engine",model_dir=os.environ["DS41_MODEL"])))')"
```

向标准输入逐行写入 `{"op":"infer","request":{"token_ids":[12,24,36],"max_new_tokens":16}}` 和 `{"op":"exit"}`。策略切换可沿用 `apply` 和 `undo`。该后端没有导出或导入设备 KV 的接口，不能无损热迁移。跨进程重启需评估两份权重的峰值，资源不足时先关闭旧实例再新建。重新选择 `ascend950` 或 `tpot41` 时须使用各自的分布式启动方式。

## 5. 验证和指标

在无设备容器中可以运行第一组检查。第一行使用真实的 vLLM 输入、采样、返回值和投机计数类型，模拟引擎产生的两个返回包。第二行按历史模板生成输入，对照仓内独立 TP8 的输入摘要，无需导入 TPOT41 运行时。

```bash
python benchmarks/check_vllm_ds41.py "$DS41_MODEL"
python benchmarks/vllm_ds41.py "$DS41_MODEL" --tpot41 ../tpot41 --input-only
```

在八卡环境中执行下列命令。基准匹配 [tpot41 的固定版本](https://github.com/HiC4Sh1e/tpot41/tree/ace7c32d8d1e7c7d2a262bc83f5e4ce5f8297bad)。只读本地模型配置和 tokenizer。运行时会加载权重。

```bash
python benchmarks/vllm_ds41.py "$DS41_MODEL" --tpot41 ../tpot41 --length 6144 --repeats 2 --output smoke.jsonl
```

该脚本对齐第 0 槽的重复序列。加载后先预热一次，再复测。首 token 时间从提交开始。TPOT 用首末 token 间隔除以输出数减一。ITL 用首末 token 时间差除以首 token 后的实际验证轮数。完整引擎优先读取验证直方图。仅有增量包时按首包之后的交付次数估算，标记为 `itl_estimated`。逐 token 交付间隔另算，同包后续间隔为零。只有一枚 token 时，TPOT、ITL 和间隔分位数均为空。投机接受率来自 vLLM 的每请求计数，缺失保留空值。包数不等于验证轮数。计时包含 vLLM 调度及进程间传输，与先前 rank 0 直接读预测包的基准不同。

设备运行前的验证结果见[实验记录](../benchmarks/DS41-VLLM.md)。输入摘要通过、设备编译通过、最终输出一致、专用内核实际命中和端到端提速需要分别核实。
