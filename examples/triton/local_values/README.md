# 线程局部 lowering

对应正文：`docs/notes/compile/triton/codegen/local_values.md`。

固定环境为 Triton 3.8.0，源码 commit `c01b6774b1865984607d89d89d3a10833de92037`。在 blog 根目录、激活课程 Python 环境后运行：

```bash
python examples/triton/local_values/observe.py
python examples/triton/local_values/observe.py contiguous
python examples/triton/local_values/observe.py --input /path/to/variant.mlir --output examples/triton/runs/local_values/variant
```

`--triton-opt` 可以指定原生工具路径，默认使用工作区已构建的版本。

三个输入各包含一个设备函数，计算 `x * scale + bias`。观察脚本保存：

- `input.mlir`、`lowered.mlir`、`cleaned.mlir`：原始 TTGIR、原生 lowering、canonicalize/CSE 清理。
- `mapping.json`、`layout.txt`：原生 Linear Layout 的线程/槽位到元素映射。
- `kernel.mlir`：将同一计算接上实际的指针、load/store；每组输入/输出至少有 shape 指定的元素数，基址满足声明的 16 字节对齐。
- `kernel.llir.txt`、`kernel.ptx.txt`：直接从固定 TTGIR 进入 LLVM/目标生成，关闭浮点乘加收缩。
- `report.json`：命令、版本、输入与工具哈希，以及实际操作计数。

本实验离线编译，不调用 GPU。选定参考产物位于 `examples/triton/results/local_values/`；自己的修改保存在 `runs/`。正文的两道题均支持 `--input`，不需要改观察脚本。
