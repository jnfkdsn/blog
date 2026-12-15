# MMA v2 片段映射

Triton 3.8.0 / c01b6774b1865984607d89d89d3a10833de92037，目标 sm_89。`mapping()` 调用原生 `to_linear_layout`/`LinearLayout.apply`，枚举 A/B/C 的 register、lane、warp 所有者。

- instruction：16×8×16，1个warp；FP16 A/B、FP32 C。
- program：32×32×32，默认2×2 warp；同类型。
- 真实输入形状按这两种物理块分配，m/n/k 参数表示各自有效范围；所有输入有限，padding用零，输出mask保护尾部。

从 blog 根目录：

```bash
python examples/triton/matrix_fragments/observe.py --check --out examples/triton/runs/matrix-fragments
python examples/triton/matrix_fragments/observe.py --check --warp-grid 1 4 --out examples/triton/runs/matrix-fragments-1x4
```

离线时省略 `--check`，可附加 `--triton-opt /绝对路径/triton-opt`。每份输入的 maps.json 为原生位置枚举，kernel.ttgir/llir/ptx为真实产物，input.mlir去调试位置便于阅读；原生LLVM lowering使用同版本构建。

主例和网格练习共40组GPU小整数矩阵，尾部及零维有效范围通过。没有性能测量。此Gluon显式convert_layout路径使用通用shared交换；针对矩阵访存的优化路径另见矩阵指令章节。
