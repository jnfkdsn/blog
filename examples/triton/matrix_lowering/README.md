# 矩阵指令选择与操作数准备

固定 Triton 3.8.0、sm_89。以下命令从 blog 根目录运行：

```bash
python examples/triton/matrix_lowering/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --check --out examples/triton/runs/matrix-lowering
```

去掉 `--check` 可仅离线编译。五组配置分别为32×32×32主例、N=64、B按[N,K]存储、后处理relu(2*C+bias)、FP32 ieee。kernel只处理一个tile，m/n/k在其范围内表示有效区间。

- `before.mlir`：按真实后端前缀运行到AccelerateMatmul之前。
- `mma.mlir`：只执行AccelerateMatmul，观察新结果和输入布局。
- `operands.mlir`：布局清理与OptimizeDotOperands之后。
- `shared.mlir`：在上一检查点执行ReduceDataDuplication与canonicalize。
- `ttgir.mlir`：完整编译器pipeline输出，包含其间其他变换。
- `allocated.mlir`、`lowered.mlir`：从完整TTGIR执行shared分配和LLVM lowering。
- `kernel.llir`、`kernel.ptx`：完整编译器的目标产物。

GPU检查每种配置五个有效形状、两组小整数输入，与FP64参考逐元素精确比较；无效输出和尾部哨兵也检查。中间Pass快照通过原生verifier；设备运行的是完整编译产物。没有性能计时。

练习改为 `--num-warps 2` 并使用新的 `--out examples/triton/runs/matrix-lowering-warps2`。第二题直接对照main与epilogue的TTGIR及PTX，无需改代码。

[四warp参考结果](../results/matrix_lowering/report.json)。正文示例省去统一实验函数中仅供各配置选择的constexpr分支；矩阵、掩码和存储语义相同。
