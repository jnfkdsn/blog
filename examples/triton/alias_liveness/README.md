# 别名、区域与生命周期观察

固定 Triton 3.8.0，使用启用了测试 Pass 的 `triton-opt`。工具构建见课程 `guides/source_build.md`。
从 blog 根目录运行：

```bash
python3 examples/triton/alias_liveness/observe.py
```

可用 `--opt` 指定工具，`--inputs` 指定修改后的三个 MLIR 文件所在目录，`--out` 保存独立结果。

- `origins.mlir` → `origins.txt`：分配、转置视图、select 的底层来源。
- `lifetime.mlir` → `lifetime.txt`：early/late 两个函数的实际分配偏移与总量。
- `regions.mlir` → `regions_alias.txt`、`regions.txt`、`regions_barriers.mlir`：相同来源、不同切片；字节区域与屏障决定。

`.txt` 从原生工具的 remark 原样提取；完整诊断另存 `.log`，打印的 IR 存 `.mlir`。这组函数用于分析观察，没有 host 启动或 GPU 性能测量。两次 store 使用不同线程布局，以观察区域重叠时的跨线程 WAW 保护。
