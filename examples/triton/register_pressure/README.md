# 寄存器压力实验

Triton 3.8.0 / c01b6774b1865984607d89d89d3a10833de92037，完整 GEMM 目标为 sm_89。

从工作区根目录、已激活 GPU Python 环境运行：

```bash
python blog/examples/triton/register_pressure/observe_reorder.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt
python blog/examples/triton/register_pressure/observe.py --check
```

- `inputs/` 的六个基础测试从固定上游 `test/TritonGPU/reorder-instructions.mlir` 改编，保留 LLVM 许可标记；`sink_fragment/shared_fragment` 为本教材新增。八组原生函数用于 IR 改写，未作为 GPU kernel 执行。
- `observe_reorder.py` 单独运行 ReorderInstructions。`--cases` 可选指定文件名（去扩展名）；`--out` 指定输出目录。
- `observe.py` 使用完整 NVIDIA 后端编译同一64×128、BK32矩阵循环，改变maxnreg。默认/64/32各检查20组GPU输入，含K0及各尾块，FP64整数参考精确相等、输出哨兵保持。
- 每份结果保存 TTIR、TTGIR、LLVM、PTX、cubin反汇编SASS与资源文本。二进制在忽略的`runs/`，发布参考只有文本。
- `report.json` 的local字节来自驱动LOCAL_SIZE_BYTES；n_spills为该字节数除4。LDL/STL为SASS静态条目数；最大CTA数来自CUDA驱动occupancy API，使用真实动态shared参数。
- `--limits 96`、`--bn 64 --limits 0`对应练习；两组作者各验证20个GPU输入。默认`--out`会覆盖参考结果，练习建议写入`blog/examples/triton/register_pressure/runs/自定义名称`。
- 不带`--check`可离线编译和反汇编；设备属性和驻留量查询随`--check`执行。本实验没有计时。

来源：[固定 ReorderInstructions](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/ReorderInstructions.cpp)、[上游测试](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/test/TritonGPU/reorder-instructions.mlir)。
