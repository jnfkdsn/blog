# Blocked / Slice 实际映射

观察脚本调用 `libtriton` 的 `to_linear_layout`，再用原生 `LinearLayout.apply` 输出坐标。枚举器没有自行实现教材公式；作者另用独立公式与它比较。

在 blog 根目录、Triton 3.8.0 环境运行：

```bash
python examples/triton/blocked_slice/observe.py
python examples/triton/blocked_slice/observe.py --threads 8 4 --output examples/triton/runs/blocked_slice_8x4
```

输出五份 CSV、类型与副本计数 `report.json`、归约→expand_dims→broadcast 的 `verified.mlir`。默认结果在 `examples/triton/runs/blocked_slice/`，选定参考在 `../results/blocked_slice/`。无需 GPU。
