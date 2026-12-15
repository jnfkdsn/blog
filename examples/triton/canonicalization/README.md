# 基础整理与 Combine

在 blog 根目录运行：

```bash
python examples/triton/canonicalization/observe.py
```

默认使用工作区固定 `artifacts/builds/triton-3.8.0-opt/bin/triton-opt`，可用 `--triton-opt` 指定。三个输入各自保存规范打印的原 IR 和变换后 IR：

- `cleanup.mlir`：canonicalize 后再 CSE，区分折叠、局部规则与重复地址合并。
- `offsets.mlir`：七种指针偏移，分别覆盖常量、溢出、类型、动态值和共享中间值。
- `broadcast_reduce.mlir`：广播乘归约恢复 dot 的正例，以及额外广播、错轴和尺寸门槛。前三个函数取自固定 Triton `test/Triton/combine.mlir`；源项目 MIT 许可保存在 `UPSTREAM_LICENSE.txt`。

默认输出 `examples/triton/runs/canonicalization/`；`--output` 指定其他目录。练习可使用 `--input /path/to/changed.mlir`，此时对指定输入执行 Combine。全部实验只处理编译器 IR，不执行其中的指针访问。正文另有 T1 的真实 C++ 任务入口。
