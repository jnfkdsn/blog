# Gluon 显式布局

在 blog 根目录、Triton 3.8.0 环境运行：

```bash
python examples/triton/explicit_layouts/observe.py
python examples/triton/explicit_layouts/observe.py --check
python examples/triton/explicit_layouts/observe.py --output-spt 2 --output examples/triton/runs/explicit_layouts_spt2
```

比较 A/A、B/B、A/B 的复制；第四个程序故意让转换后的值配旧布局地址，保存预期诊断，不启动设备。前端IR、规范打印后的kernel.mlir、原始TTGIR、LLVM IR与PTX逐案保存。`--check`需要CUDA设备；目标固定sm_89，验证五种长度与输出尾部保护区。

默认输出为 `examples/triton/runs/explicit_layouts/`，缓存位于 `examples/triton/.cache/explicit_layouts/`；选定参考在 `../results/explicit_layouts/`。没有性能测试。
