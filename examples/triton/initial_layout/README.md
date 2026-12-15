# 初始 TTGIR

`input.mlir` 包含三个类型转换函数；`observe.py` 仅执行入口转换，避免后续 Coalesce 和布局清理掩盖初始结果。

在 blog 根目录、Triton 3.8.0 环境中运行：

```bash
python examples/triton/initial_layout/observe.py
python examples/triton/initial_layout/observe.py --input /path/to/variant.mlir --warps 4
```

查看 `warps4.mlir`、`warps1.mlir` 和记录真实 Pass 字符串的 `report.json`。参考结果在 `../results/initial_layout/`。无 GPU 要求；这些 tensor 参数函数用于观察 IR，不是可直接启动的设备 kernel。
