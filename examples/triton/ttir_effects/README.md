# TTIR 访存效果

`load_cse.mlir` 对比重复读取、中间写入、可能别名、volatile 和死值；`masked_select.mlir` 对比同源条件与不同条件的 masked-load 合并。`copy8.mlir` 对应块值与类型篇的完整输入。

在 blog 根目录运行：

```bash
python examples/triton/ttir_effects/observe.py
```

需要已构建的 Triton 3.8.0 `triton-opt`。默认使用工作区 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`，也可用 `--triton-opt /path/to/triton-opt` 指定。脚本分别运行 CSE 和 Triton Combine，将原生工具规范化后的输入、实际输出和逐函数操作计数写入 `examples/triton/runs/ttir_effects/`。

练习副本的入口为：

```bash
python examples/triton/ttir_effects/observe.py --input /path/to/changed.mlir --pass-name cse --output /path/to/results
```

Combine 练习将 `--pass-name` 改成 `triton-combine`。这些实验只执行编译器变换，不启动 GPU。参考产物在 `../results/ttir_effects/`。
