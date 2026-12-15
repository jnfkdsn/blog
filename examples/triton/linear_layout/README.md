# Linear Layout 原生观察

对应[正文](../../../docs/notes/compile/triton/layouts/linear.md)。实验使用 Triton 3.8.0，无需 GPU。

从 blog 根目录、已激活的课程环境运行：

```bash
python examples/triton/linear_layout/observe.py
```

`observe.py` 通过 Gluon 的原生 builder 调用 `ttg::toLinearLayout`，从 Blocked encoding 取得基向量；通过 `triton.tools.LinearLayout` 调用 C++ 的映射应用、组合、逆向组合和伪逆。输出包括两种类型表示、基向量、位矩阵、shape 扩缩、完整来源表、shared 地址及副本选择。

| 文件 | 用途 |
|---|---|
| `observations.txt` | 本次实际打印，可边读边对照 |
| `tensor_types.txt` | 原生打印的 Blocked/Linear 类型 |
| `positions.json` | 主例每个目标位置、逻辑元素与源位置 |
| `report.json` | 配置、原生库哈希、各映射和穷举检查范围 |

默认结果写入被忽略的 `examples/triton/runs/linear_layout/`；正文引用的参考结果位于 [`results/linear_layout`](../results/linear_layout/)。脚本运行时验证转换两端的元素对应、映射组合和往返性质。

正文的两道修改题分别使用：

```bash
python examples/triton/linear_layout/observe.py \
  --source-order 0 1 --output examples/triton/runs/linear_order
python examples/triton/linear_layout/observe.py \
  --target-threads 8 4 --target-warps 1 2 \
  --output examples/triton/runs/linear_warp
```

`convert.mlir` 是两份 Blocked 布局间转换的完整 IR 函数。若已按课程构建 `triton-opt`，可从 blog 根目录解析和验证它：

```bash
../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/linear_layout/convert.mlir --verify-each
```

参考 `verified.mlir` 是这条命令的打印结果，未运行布局优化或 GPU 执行。本文使用基向量和映射代数来解释表示，通信指令生成由后续布局转换章节展开。
