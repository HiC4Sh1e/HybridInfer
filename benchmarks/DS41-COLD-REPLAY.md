# DS41 首次请求与跨请求自比

适用于 TPOT41 四核双图实验分支、DeepSeek-V4.1-Flash-1017、TP8、B1、T6。CPU 单测可用模拟张量覆盖边界。真实对照需要昇腾八卡、已校验的私有模型目录和每档长度减去 128 个用户 token 的按卡快照。模型与快照由使用者自行提供。只加载可信快照。

## 自比顺序

1. 无补丁的 241bc55 使用 `--task stock`，默认测 6K 和 128K。原版的容量不够容纳 512K 用户输入与额外系统前缀。
2. 扩容版 `--task baseline` 从 512K 开始，关闭 Gather 做本地对照并记录最早状态分歧。若只想观察原生双图在进程首条请求上的结果，追加 `--oracle zh --lengths 524288`。也可以把 `zh` 换成 `en` 或 `repeat`，每次另起一个进程。九次请求前后对已提交压缩 KV 和索引键作全量校验。
3. `--task isolate` 在独立诊断引擎内按组恢复工作区，`--candidates draft_ffn:ids draft_ffn:down draft_ffn:shared draft_ffn` 可指定分组。测试脚本的恢复仅用于归因。切回正式验证时使用 `--policy none` 和已修复的引擎。
4. `--task confirm` 使用第一套独立进程。第二个进程 `--task matrix` 先重新通过六档本地自比，再逐档核对共享 Gather 的输出和逐轮接受轨迹。64K 及以上另核对两次本地与两次共享的有序索引和首轮分数编码。6K、16K 走相同的本地计算路径。
5. 使用 `ds41_cold_report.py --confirmation` 联合检查两个进程。输出 `metrics.csv`、`paired.json` 和 `starts.json`。后者列出跨进程的工作区字节摘要差异，应结合输出与轮次判断。摘要只表示字节变化，暂存区可能包含未使用的填充数据。

## 直接运行

以下命令使用带独立路由事件与库版本标记的四核实验分支，已构建键复用和计时库。令 TP、HI、RSI、MODEL、CACHE、OUT 分别指向 TPOT41、HybridInfer、HybridRSI、模型、前缀快照和新输出目录。两次执行使用同一输入及引擎二进制，输出文件不得复用。保存提交号、工作树补丁与文件摘要。

```bash
set -eu
export PYTHONPATH="$HI/benchmarks:$HI:$TP:$RSI"
export TPOT41_DRAFT_REQUEST_RESET=auto
mkdir -p "$OUT/confirm" "$OUT/matrix"
replay() {
    task=$1
    shift
    python3 "$HI/benchmarks/ds41_cold_replay.py" "$MODEL" \
        --tpot41 "$TP" --cache "$CACHE" --output "$OUT/$task/results.jsonl" \
        --task "$task" --policy none --kernel-audit "$@"
    python3 -c 'import sys,json; r=json.loads(open(sys.argv[1]).readlines()[-1]); assert r["event"]=="finished" and r["ok"]' \
        "$OUT/$task/results.jsonl"
}
replay confirm --verify-state --lengths 524288 6144 16384 65536 131072 262144
replay matrix
python3 "$HI/benchmarks/ds41_cold_report.py" "$OUT/matrix/results.jsonl" "$OUT/summary" \
    --confirmation "$OUT/confirm/results.jsonl"
```

新库的 `starts.json` 包含库与引擎源码摘要、恢复字节数和 18 组跨进程检查。旧版本的复现需要保留匹配的旧内核，设置 `TPOT41_DRAFT_REQUEST_RESET=1` 并将 `--kernel-audit` 换成 `--audit-seed`。禁止混用两个口径。带修复标记的新库即使开启工作区恢复，也不会重新引入旧库的同步行为。

## 内核归因

诊断库会在当前进程中执行原生代码，只能从自己审核构建的目录加载。每次换一个空输出目录，保留进程首条请求和失败日志。以 `--lib-dir` 指向库目录，候选名称不含扩展名，如 `split` 对应 `split.so`。

- 在独立进程加 `--task isolate --kernel-probe --candidates self --lengths 6144 131072 524288`。固定中文输入，以英文和中文作为前序，逐层替换图绑定的暂存数据，再做常量填充和重复回放。每个 rank 生成一个 `probe-*.jsonl`。首个候选也是跨版本数值参照，单独统计 `vs_first_library`。重点看五个有效输出以及 GM 与归约的复算差异，忽略未消费的填充。若加 `--microbench`，仅在 6K 计时 JE 子图，不能代替完整模型。
- 使用专用插桩库时，`obs` 前缀约定 descriptor 的 69 号槽指向额外缓冲区。记录 32 个 AIC 和 64 个 AIV 的专家计划、归约前的五行 shared 和二十五行 down。额外以 `obsup` 开头的版本记录四个 AIV 读取的 W13 子片段。普通内核无需这个槽位。插桩版本不能用来计时。
- 以旧库带快照的引擎启动，追加 `--task isolate --kernel-pair --candidates split --reference-kernel fences`。另备一份经审核的加强同步参考库。两条计时路径共用权重、前缀、Gather 阈值和设备，每臂分别捕图。控制组开启 63 个张量恢复，候选禁用。参考仅核对三个探针的 1024 个 token 和逐轮接受轨迹，不进入计时配对。另行测量 64 次请求入口，每次以主机同步完成为准。
- 如果要在正式测试末尾复用模型进程，矩阵命令可加 `--post-probe --lib-dir "$LIB" --candidates fences self obsup obsupfinal`。所有性能数据落盘后才运行，额外核查 `witness.jsonl` 的结束标记和各 rank 的证据。诊断和端到端结果独立判定。

## 口径

单次生成固定 1024 个 token，包含首 token。测试遇到 EOS 也继续，首个 EOS 单独记录。英文与中文问题只做一致性比较。重复序列比较完整参考输出。首次不同轮次与首次不同 token 从 1 计数。主机 TPOT 为首末包时间差除以 1023，ITL 为同一时间差除以实际解码轮数。接受率按接受总数除以 5 倍轮数，有效接受率另外扣除末轮截断。每臂 8 次正式配对，1 次预热保留但不计时。尾延迟门槛使用 token 送达间隔 P95。所有测试均为常驻单请求，不反映并发吞吐或排队时延。
