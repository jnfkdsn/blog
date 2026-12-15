# Softmax 的归约、局部状态与中间数组

Triton 3.8.0，固定源码 c01b6774b1865984607d89d89d3a10833de92037；CUDA sm_89，RTX 4060 Laptop。`STAGE=0` 合并行计算；1/2/3 分别为 max、exp+sum、normalize。输入连续 FP32、有效值有限，lengths 为 i32 且在 [0,N]；空行和行尾输出零。

从 blog 根目录、GPU Python 环境：

```bash
python examples/triton/softmax/observe.py --check --bench --out examples/triton/runs/softmax
```

离线编译无需 `--check/--bench`。可选 `--triton-opt /绝对路径/triton-opt` 额外执行原生 shared 分配及 LLVM lowering。生成 `input.mlir`/`allocated.mlir`/`lowered.mlir` 与原始 TTIR、TTGIR、LLVM IR、PTX。无效 vectorization 的 remark 存在 `lowering.log.txt`，可用于追索标量访存宽度。

参考结果在 `../results/softmax/`。主例8个编译配置、60组GPU矩阵；六轮正反序计时，缓存清理由 do_bench 实施，时间包含完整kernel序列。报告流量是逻辑数组字节数，不是硬件计数器。代码不修改上游源码。

局部变体：

```bash
python examples/triton/softmax/observe.py --cols 33 --warps 2 --check --out examples/triton/runs/softmax-33
```

有限输入以外的NaN/Inf不在此数值契约中；无原子、无跨program归约。未把任一warp配置设为通用最优。
