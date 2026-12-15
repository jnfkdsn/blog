# 循环优化观察

正文：[分块、循环变换与计算位置](../../../docs/notes/compile/triton/scheduling/loops.md)。固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`，目标 sm_89。Python 使用课程 GPU 环境，原生 triton-opt 的构建见[构建指南](../../../docs/notes/compile/triton/guides/source_build.md)。

从 blog 根目录运行：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/loop_optimizations/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --out examples/triton/loop_optimizations/runs/main --check
```

去掉 `--check` 可只生成前后 IR 与目标代码，不执行 GPU。`--cases` 选择一组或多组：

| 名称 | 目标 Pass | 对照 |
|---|---|---|
| cse_equal / cse_initial / cse_update | triton-loop-aware-cse | 相同递推 / 不同初值 / 不同更新 |
| licm_read / licm_write | triton-licm | 只读循环 / 每轮修改读取位置 |
| unroll | triton-loop-unroll | 默认展开因子 2 |
| flatten | tritongpu-fuse-nested-loops，随后 canonicalize/cse | 两层循环、外层准备与收尾 |

每个案例保存 `before.ttir`、`after.ttir`、Pass 日志，以及 `before/`、`after/` 的完整编译产物。`report.json` 列出执行参数和期望结果；数值和输出哨兵在脚本中断言检查。两个阶段的数值测试都会经过完整后端编译，单个 Pass 的直接变换查看两个 `.ttir` 文件。

正文两道修改题共用本脚本：修改第一题输入后运行 `--cases cse_equal`；展开题使用：

```bash
../artifacts/venvs/inductor-gpu/bin/python examples/triton/loop_optimizations/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --cases unroll --unroll-factor 3 \
  --out examples/triton/loop_optimizations/runs/unroll3 --check
```

输入采用非负小整数边界，避免整数溢出；LICM 的 x 和 out 是不同存储。七组主例共 168 组输出检查，因子 3 的展开变体另有 12 组。选定参考结果在 [results/loop_optimizations](../results/loop_optimizations/report.json)，个人修改的结果放入 `runs/`。
