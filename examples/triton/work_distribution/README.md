# Work distribution

固定 Triton 3.8.0，CUDA 设备。工作区根目录运行：

```bash
python blog/examples/triton/work_distribution/observe.py --bench
```

- `report.json`：18 组 GPU 映射表、20 组 GEMM 数值/尾部检查，七配置六轮交替计时。
- `main_*`：同一任务循环的 TTIR/TTGIR/PTX，`ttir.mlir`/`ttgir.mlir` 去掉调试位置便于阅读。
- `many_tiles/`：普通/grouped/P=SM/P=2SM；`few_tiles/`：split-K=1/4/16。split-K 时间包含 merge。
- `--group 3 --out blog/examples/triton/runs/work-distribution-group3`：局部练习，不覆盖参考结果。

普通和 persistent 使用同一内核，只改变网格。4 warp、3 stage、BM32/BN64。已有测量 RTX 4060 Laptop/sm89，24 SM。小整数输入用于精确核对覆盖与合并；一般浮点数应使用任务要求的误差阈值。
