# 四核双图的候选索引键实验

同一进程、同一权重、同一已提交前缀，交替回放本地四核、行分摊二版、单层 L24 和四层共享。原版参照见 [DS41-STOCK-1K](DS41-STOCK-1K.md)。只支持单请求、T6 验证和 8 个 TP 秩。

## 准备

- 在 TPOT41 原作者提交 241bc55 上应用与本脚本配套的索引键分支。按该分支 bench/INDEX-KEYS.md 重编全套库。切换到四核配置时关闭其他实验变量。
- 选定同一个模型目录和已校验前缀库。每档用户输入为 N 枚，前缀快照放在以 N−128 命名的子目录中。PrefixKV 校验模型标识、token 摘要、完整长度和实际命中。系统前缀另计 1024。
- 以下命令在已授权的八卡环境运行。脚本会从公开接口启动八个 rank。环境变量 HYBRID、TP、WEIGHTS、CACHE、RSI 和 OUT 分别表示本仓、配套 TPOT41、模型、前缀、HybridRSI 与空结果目录。

```bash
export PYTHONPATH="$HYBRID:$TP:$RSI"
export TPOT41_ROOT="$TP" TPOT41_BACKEND=bisheng TPOT41_ACC_A5_OPS=
unset TPOT41_INDEX_KEYS TPOT41_INDEX_MIN_POS TPOT41_INDEX_PREFILL TPOT41_FUSE_TARGET_ROWS
mkdir -p "$OUT/paired" "$OUT/history"
python3 -u "$HYBRID/benchmarks/ds41_four_keys.py" "$WEIGHTS" \
  --tpot41 "$TP" --cache "$CACHE" --output "$OUT/paired/results.jsonl" \
  --tokens 1024 --repeats 8 --prefill --profile-lengths 6144 262144 524288

python3 -u "$HYBRID/benchmarks/ds41_four_keys.py" "$WEIGHTS" \
  --tpot41 "$TP" --cache "$CACHE" --output "$OUT/history/results.jsonl" \
  --history --check-cold --lengths 262144 524288 131072 65536
```

启动一次由 40 层主干组成的模型，捕获两套输出槽。先在 256K 通过 L24 验证，再为四层共享和行分摊捕获图。每次新捕获后显式记录一条本地图预热。每个插桩对照都重新预填相同的后缀，分别执行两次本地和两次候选，每次 16 轮。对照位置、草稿、目标、首轮 L20 掩码及四层有效分数码，并逐轮比较八层 ID。单独检查 1024 枚端到端输出与逐轮接受记录。预热、插桩、探针、Profiling 和正式请求分别落盘。

## 离线复核

先对每个 rank 独立导出原始采集。检查每秩每轮四个内核各一次，从一次验证开始到下一次验证开始算一个稳态周期。rank 时长不能直接相加。

```bash
find "$OUT/paired" -type d -name 'PROF_*' -print0 | \
  while IFS= read -r -d '' dir; do msprof --export=on --output="$dir"; done
python3 "$HYBRID/benchmarks/ds41_four_keys_profile.py" "$OUT/paired" > "$OUT/paired/device.json"
python3 "$HYBRID/benchmarks/ds41_four_keys_report.py" "$OUT/paired/results.jsonl" \
  --output "$OUT/paired/report.json"
```

- TPOT 采用首末交付时差除以 1023。ITL 采用同一时差除以验证轮数。接受率等于已接受的草稿枚数除以每轮五枚的总提案数，最后一轮截断前计数。逐 token 间隔 P95 独立检查。
- 严格交替对照使用 HybridRSI 的 evaluate_replays。四臂轮换保留真实顺序，使用 evaluate 的配对置信区间，只作驻留进程初筛。关注完整性、两次重放、分数和 ID、自比、不同输出探针及接受轨迹，不能将时间一项的通过当作发布批准。
- 历史分片审计在提交后重读键。若当轮接收不足六枚，未提交尾部可能已被回滚。记录首次差异位置和实际提交数。此时不能把整张键表视为验证前的快照，须保留失败证据并单独复验。

## 交叉复验

如果非重复问题在切换后端时分歧，先控制上一个请求。以下复验对每个长度依次选择本地、行分摊、L24、共享、本地。每个模式都从本地重复序列开始，然后按英文、中文、相同中文的顺序执行。比较同一前序时的后端差异，同时独立记录中文跟在不同请求之后的差异。保留完整 1024 枚输出的摘要和逐轮验收，固定长度运行，即使中途生成 EOS 也不提前截断。

在同一四核构建中先复验 512K。两次本地插桩热身和后续 A/A、B/B、A/B 检查分开记录。复验保留诊断失败时的计时，发现任何差异时不能据此启用优化。检查 audit_gate、shadow_pair、diagnostic_warmup、probe_order，并与首轮失败记录合并判断。不同进程的样本不能拼成同一组配对。

```bash
mkdir -p "$OUT/transition"
python3 -u "$HYBRID/benchmarks/ds41_four_keys_audit.py" "$WEIGHTS" \
  --tpot41 "$TP" --cache "$CACHE" --output "$OUT/transition/results.jsonl" \
  --profile four --lengths 524288 6144 131072 65536 16384 262144
python3 "$HYBRID/benchmarks/ds41_four_keys_report.py" "$OUT/transition/results.jsonl" \
  --output "$OUT/transition/report.json"
```

旧五核本地对照另开独立进程，保留其单图和旧游标语义，在同一套模型和前缀库上运行。将 TP 和 PYTHONPATH 改为支持 526848 位置、66560 元数据行宽的五核构建，选择 --profile five 并写入新目录。原始 66e099a 未扩容，禁止直接套用 512K 用户输入加 1K 输出。五核结果只作独立参照，不纳入新四核的配对置信区间。
