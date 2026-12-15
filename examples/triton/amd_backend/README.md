# AMD 后端离线对照

Triton 3.8.0 / c01b6774b1865984607d89d89d3a10833de92037。gfx942 与 gfx950，wave64，四个 wave，单阶段。程序为256元素加法、256元素求和、64×32乘32×64 FP16→FP32矩阵。

从工作区根目录、课程环境运行，无需 AMD GPU：

```bash
python blog/examples/triton/amd_backend/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --out blog/examples/triton/amd_backend/runs/default
python blog/examples/triton/amd_backend/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --nonk 16 --out blog/examples/triton/amd_backend/runs/nonk16
```

`before.mlir` 是矩阵选择前，`mfma.mlir` 是单独矩阵 Pass 后，`ttgir.mlir` 是完整后端优化结果，`allocated.mlir` 标注 LDS 偏移。`kernel.llir` 与 `kernel.amdgcn.txt` 分别为 LLVM 和目标汇编。编译器完成 HSACO 汇编与链接，报告记录二进制长度。参考产物位于 `../results/amd_backend/`。

修改归约长度练习在 `row_sum` 中把 `tl.arange(0,256)` 改为 `tl.arange(0,128)`，仍用默认命令，结果写入另一个 `runs/` 子目录。

脚本不执行 kernel，也不测量 AMD 性能。真实设备验证应在相应 ROCm 环境调用同一函数，分别核对数值、边界和资源，再做计时。
