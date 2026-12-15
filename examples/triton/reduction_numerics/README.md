# 归约分组与累加精度

固定 Triton 3.8.0（源码 c01b6774b1865984607d89d89d3a10833de92037）、CUDA sm_89。
在 blog 根目录、已激活课程 GPU Python 环境后运行：

```bash
python examples/triton/reduction_numerics/observe.py --check --out runs/reduction-numerics
```

不带 `--check` 时离线编译六种配置；带上它在 GPU 检查数值和特殊值。
四个求和 kernel 都读取 FP32，输出 FP64。分别改变每线程连续元素数 1/4、累加类型 FP32/FP64。
两种最大值 kernel 比较填充 -inf/0。
`--large` 改变抵消输入与小增量输入中的大数，默认 1e8；练习用 1048576。

## 结果文件

每个配置目录：
- `clean.mlir`：由原生 parser/printer 去除调试位置的 TTGIR。
- `kernel.ttgir`、`kernel.llir`、`kernel.ptx`：真实编译产物。
- `tests.json`：七类输入的结果、参考值、绝对误差和 20 次运行的位模式数量（求和 GPU 检查）。

`report.json` 集中记录配置、shared 字节数、设备与检查结果。参考值由读回的 FP32 输入用 `math.fsum` 计算，特殊值单独按分类检查。
选定参考结果位于 `examples/triton/results/reduction_numerics/`；重跑写入 `runs/`，保持参考结果可对照。

正文：`docs/notes/compile/triton/semantics/reduction_numerics.md`。
