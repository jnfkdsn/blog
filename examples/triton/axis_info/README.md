# AxisInfo 原生观察

配套正文：[AxisInfo：从索引表达式推导地址事实](../../../docs/notes/compile/triton/analysis/axis_info.md)。

`copy.mlir` 用一个 warp 处理 128 个 f32；`propagation.mlir` 包含算术、二维广播、标量选择、分支和循环。`observe.py` 调用原生 `--test-print-alignment`，将诊断按输入中的变量名整理为 `facts.txt` / `facts.json`。拷贝程序还运行 Coalesce 和布局转换清理，`--lower` 继续生成 sm_89 PTX。

使用课程固定的 Triton 3.8.0（`c01b6774b1865984607d89d89d3a10833de92037`）和已构建的 `triton-opt`；工具准备见[版本基线](../../../docs/notes/compile/triton/guides/version_baseline.md)。以下命令从 blog 根目录执行，离线编译使用 GPU Python 环境，不访问 GPU。

```bash
python examples/triton/axis_info/observe.py --lower

python examples/triton/axis_info/observe.py --shift 1 --lower \
  --output examples/triton/runs/axis_shift1

python examples/triton/axis_info/observe.py --limit-multiple 1 --lower \
  --output examples/triton/runs/axis_limit1

python examples/triton/axis_info/observe.py \
  --input examples/triton/axis_info/propagation.mlir \
  --output examples/triton/runs/axis_propagation
```

参考结果在 [results/axis_info](../results/axis_info/)。每组 `report.json` 记录工具与输入摘要、命令、目标和生成指令。先对照 `facts.txt` 中指针的 C/D 与 mask 的 K，再看 `after_coalesce.mlir` 的访存编码、`kernel.ptx.txt` 的指令宽度。

输入契约写在 `copy.mlir` 与生成的 `input.mlir` 中：基指针 16 字节对齐；N 为指定的倍数；移位 s 后数组各容纳至少 N+s 个元素；索引计算在 i32 范围内。修改提示时同时检查允许的输入范围。

`runs/` 和隐藏缓存不进入博客发布。参考结果为静态分析及离线编译证据，未测量 GPU 数值或性能。
