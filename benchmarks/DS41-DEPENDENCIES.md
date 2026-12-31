# vLLM-Ascend 的算子版本与兼容性复测

2026-12-31 · DeepSeek-V4.1-Flash-1017 · Ascend 950DT

**使用主仓锁定的插件 `2fc94e5` 和算子 `6c293e9`。** 这对版本保留 HybridInfer 现有的 Worker V2、Track F 和 QLI-CP8 路径。启动时无需给算子打 C2 补丁。单独跟随任一上游分支都会改变接口。[安装和构建](../docs/VLLM-ASCEND.md) · [直调图准备](../docs/VLLM-ASCEND-MODEL.md)

## 依赖来源与选择

| 位置 | 仓库和分支 | 记录的版本 |
|---|---|---|
| `third_party/vllm-ascend` | [feat/dsv41-low-latency-tp8](https://github.com/HiC4Sh1e/vllm-ascend/tree/feat/dsv41-low-latency-tp8) | [2fc94e5](https://github.com/HiC4Sh1e/vllm-ascend/commit/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1) |
| `third_party/ascend-dsv41-kernels` | [release/hybridinfer-ds41](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/release/hybridinfer-ds41) | [6c293e9](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/commit/6c293e996687e56f7deac5209aae749a43646106) |
| 算子上游镜像 | [main](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54) · [ascendc](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/tree/a2ab42dd74899063b78b139add2d51b6a69c8df5) | `a9875f5` · `a2ab42d` |
| 新插件镜像 | [upstream/dsv41-low-latency-tp8](https://github.com/HiC4Sh1e/vllm-ascend/tree/upstream/dsv41-low-latency-tp8) | [ef78785](https://github.com/HiC4Sh1e/vllm-ascend/commit/ef78785e977c919234f3c7024c8cb66ea537b9fa) |

[上游插件分支](https://github.com/linfeng-yuan/vllm-ascend/tree/feat/dsv41-low-latency-tp8)与已验证插件的共同祖先是 `96e218c8`，两侧分别独有 620 和 6 个提交。新分支在另一版主干上集中引入专用解码。两个分支分别保留，避免重写旧实验依赖的历史。子模块跟随 HybridInfer 中的固定提交，更新流程见[目录说明](../docs/STRUCTURE.md)。

## 兼容性判定

| 插件 | 算子 | 核对结果 |
|---|---|---|
| 完整 `2fc94e5` | 旧主干 `ebcaa04` | 72/75 个入口，另缺 3 个调用关键字 |
| 完整 `2fc94e5` | 新主干 `a9875f5` | 70/75 个入口，仍缺 3 个关键字。C2 已修复，缺失的 QLI-CP8 和 C1 调用仍阻止整套使用 |
| 完整 `2fc94e5` | 原始 `208b2fc` | 75 个导入可解析，C2 多传一项且加载器缺 `ui32`。历史补丁保留用于复现 |
| 完整 `2fc94e5` | [91ca706](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/commit/91ca706616d5821f5e687f65ed3c41473d396600) | C2 已修复。回放源码中的 156 份签名，有 8 份因 `ui32` 绑定失败 |
| 完整 `2fc94e5` | **`6c293e9`** | **75/75 导入、156/156 动态库签名、26/26 编译配置通过** |
| 完整 `2fc94e5` | 新 `ascendc` 头 `a2ab42d` | 74/75 个导入，旧 Markov 启动接口已移除 |
| 新 `ef78785` | 新 `a2ab42d` | 插件算子表 57/57 可解析，另检查 `verify_runtime_contract` 和 `ResidentRuntime` 入口存在。当前 HybridInfer 执行器没有适配 Resident BS1 |

**缺失的导入。** 旧主干缺少 `project_indexed`、`run_qli_cp8_for_layer`、`bind_c1_consumer_context`，新主干在现有导出位置还缺 `R21FrontBundle` 和 `bind_w4a_inputs`。两者的 Track F 调用都缺 `consumer_weights`、`stage1_kinds` 和 `consumer_context`。新 `ascendc` 提供 [prepare_markov](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/blob/a2ab42dd74899063b78b139add2d51b6a69c8df5/src/dsv41_kernels/spec_decode/markov.py)，旧插件使用 [`_prepare[(40,)]`](https://github.com/HiC4Sh1e/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/spec_decode.py#L216) 的 Triton 发射方式。直接替换函数名会留下调用约定差异。

**C2 和类型绑定。** C1 与 C2 共享前三个查询参数，末尾的 Gather 工作区只供 C1 使用。`91ca706` 的 [`c2_reindex_specs`](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/blob/91ca706616d5821f5e687f65ed3c41473d396600/src/dsv41_kernels/attention/source_cache.py#L616)从 15 项中取 `[3:-1]`，向 C2 传 11 项。原来的 67 参数入口收到 68 项的问题在此解决。`ui32` 映射在更晚的 [1371188](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/commit/1371188d9bc094b52576d098fb183c0356f67502) 出现。发布分支[只回移该映射并增加签名测试](https://github.com/HiC4Sh1e/ascend-dsv41-kernels/commit/82e5a8e939343e98441845eb4b78b83e9fe7765c)，覆盖 C1 folded、C2 plain、C2 reindex 和 L20 short 各自的 stride 6、32。`ascendc/generated` 与 `208b2fc` 的 Git 目录对象相同，未改动该组设备源码。

**其余补丁。** `91ca706` 已包含 Track F 的同步标志和边界 MoE 逻辑。原插件仍保留六行 QKV 的 `tile_kernels.quant` 依赖和延迟输出头的旧判断。使用 `--mx` 或 `--direct-graphs` 时，准备脚本仅修改插件副本。新插件[尾层条件](https://github.com/HiC4Sh1e/vllm-ascend/blob/ef78785e977c919234f3c7024c8cb66ea537b9fa/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py#L293)已经只检查 `fuse_tail_post_collapse`，QKV 准备路径也改为草稿行，不能据此删除旧插件补丁。

**为何暂不切换执行器。** 新版通过 [ops.py](https://github.com/HiC4Sh1e/vllm-ascend/blob/ef78785e977c919234f3c7024c8cb66ea537b9fa/vllm_ascend/models/deepseek_v41/low_latency/ops.py) 延迟加载，专用验证路径使用 ResidentRuntime 和新的 ModelState。它允许 5 或 7 个候选，但[专用路径](https://github.com/HiC4Sh1e/vllm-ascend/blob/ef78785e977c919234f3c7024c8cb66ea537b9fa/vllm_ascend/models/deepseek_v41/low_latency/README.md)要求单请求、40 层目标、无哈希层，`max_model_len` 不超过 131072。按本仓基准，128K 用户输入加 1024 个系统位置已达 132096，尚未计入输出。这个上限只适用于该专用路径。旧插件和新插件的接口计数来自不同的导入机制，不能按数量比较性能。

## 复测与边界

在隔离的 Linux aarch64 容器中使用 Python 3.12、CANN 9.3 和 Bisheng，未挂载 NPU。对构建和测试输入核对 332 份文件摘要。发布分支的 `make -C ascendc -j8 install` 成功，[严格 AOT 检查](check_vllm_ds41_kernels.py)读取真实动态库导出并编译 26 组参数。CPU 在插件旧路径实际加载 75 个名称，在新路径逐个解析 `ops.__all__` 的 57 个名称。没有调用需要设备的 `verify_runtime_contract()`。

| 算子源码 | Linux CPU 测试 | 备注 |
|---|---|---|
| `6c293e9` | GCC 11 和 Clang 各 235 项通过 | 初次 GCC 编译有 3 项 `-Werror=sign-compare`。按 `position_stride` 的 `int` 返回值修正测试常量类型后两套编译器均通过 |
| `a9875f5` | Clang 94 项通过 | 原始主干在 GCC 11 仍有上述 3 项告警失败 |
| `a2ab42d` | Clang 381 项通过 | GCC 11 还会把加速器的 `#pragma unroll` 当成未知指令并按错误处理。未改动镜像分支 |

Windows 本机的 PyTorch 2.6 CPU 缺少 `UInt16` 索引实现，且未安装测试要求的 `c++` 命令。完整算子测试采用上表的 Linux 结果。可在指定的算子工作树运行以下命令。先按[构建步骤](../docs/VLLM-ASCEND.md)设置 `VA`、`DK` 和 `PYTHONPATH`。

```bash
python -m hybridinfer.backends.vllm_ascend.ascend950.compat "$VA" "$DK"
python benchmarks/check_vllm_ds41_kernels.py --require-aot
(cd "$DK" && CXX=clang++ PYTHONPATH="$PWD/src:$PWD:$PYTHONPATH" python -m pytest -q tests --ignore=tests/npu)
```

以上证据仅覆盖依赖、源码、编译和二进制绑定。本轮未加载模型做八卡前向，没有新增精度或 TPOT 数据。[缓存重建和非重复提示分叉](DS41-CACHE-ALIGNMENT.md)仍需独立进程、新建缓存和同版本完整引擎逐 token 复测。
