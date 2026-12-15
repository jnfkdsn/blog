# Shared 分配：活跃范围、对齐与放置策略

使用 Triton 3.8.0 的原生 `triton-opt`，从 blog 根目录运行：

```bash
python3 examples/triton/shared_allocation/observe.py \
  --out examples/triton/runs/shared_allocation
```

输入分为三组：

- `input.mlir`：A/C 各 4096 字节、B 为 2048 字节。比较原顺序、将 C 提前、增加 B 的对齐要求。
- `scratch.mlir`：比较布局转换临时区与显式存储同时使用、先后使用。
- `control_flow.mlir`：四个独立 module，比较分支内分配与外提空分配，以及循环外保留与每轮重建。分支条件按 CTA 一致解释。

脚本将它们展开为九组实验。`results/shared_allocation/` 保存选定参考结果，练习结果放在 `runs/`。

每组保存完整 `before.mlir`、原生分配 `after.mlir`、独立同步分析 `with_barriers.mlir` 和结构报告。`allocation.txt` 是工具stderr；release工具通常为空。脚本未改写分配算法，未提供内部debug状态。函数用于分析观察，未启动GPU。

工具默认位于工作区 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`，可通过 `--opt` 指定。若直接观察控制流输入，在 blog 根目录运行：

```bash
../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/shared_allocation/control_flow.mlir \
  --split-input-file \
  --allocate-shared-memory-nv='compute-capability=89 ptx-version=88'
```

`--split-input-file` 分开处理 `// -----` 之间的四个 module，输出中分别查看函数名、`allocation.offset` 和 `ttg.shared`。脚本另外独立运行 `--test-print-membar`，观察同步分析；两份产物对应两次工具调用。

做局部修改时，复制三个输入，保持原始案例可用：

```bash
mkdir -p examples/triton/runs/shared_allocation_edit
cp examples/triton/shared_allocation/*.mlir examples/triton/runs/shared_allocation_edit/
```

修改副本后，运行：

```bash
python3 examples/triton/shared_allocation/observe.py \
  --input-dir examples/triton/runs/shared_allocation_edit \
  --out examples/triton/runs/shared_allocation_edit/results
```

`--alignment 4096` 可改变 `aligned` 对照的对齐条件；`scratch.mlir` 中 `regB` 的 `sizePerThread` 可改变转换的通信需求。正文第 5 节的 6144 字节比较方案是按约束构造并核对的地址安排，原生 `aligned/after.mlir` 保留当前 Pass 实际产生的 10240 字节结果。
