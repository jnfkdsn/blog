# 二维归约的协作范围

Triton3.8.0，commit c01b6774b1865984607d89d89d3a10833de92037，sm_89。
从 blog 根目录、已激活课程GPU Python环境运行：

```bash
python examples/triton/reduction/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --check --out runs/reduction
```

去掉 `--check` 可离线编译；`--triton-opt` 用于额外导出原生LLVM dialect。
七组配置统一输入4×32：行归约的整warp/分组/线程四元素/非连续lane位，列归约，整数整warp/分组。
GPU检查每组10种输入：完整/尾部/单元素/空维度，递增和随机小整数，并检查16元素输出保护区。

结果：每组`input.mlir`是去除调试位置的实际TTGIR；`lowered.mlir`由指定原生工具生成；kernel.ttgir/llir/ptx来自完整Python编译器。`report.json`保存指令距离、shared与数值。
选定结果在`examples/triton/results/reduction/`。

T3：从工作区根目录使用prepare_t3.py生成隔离源码，按正文构建。check_t3.py只调用显式传入的二进制，检验7份真实输入，不会偷偷调用原Python扩展代替修改版。
