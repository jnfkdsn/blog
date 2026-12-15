# 现代矩阵路径观察

固定 Triton 3.8.0；同一 descriptor GEMM 编译到 sm89、sm90a、sm100a、sm120a。需要原生 triton-opt；离线编译使用课程 ptxas，`--check`只执行sm89，不探测或启动其他目标。

从工作区根目录：

```bash
python blog/examples/triton/modern_matrix/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

主例 BM=BN=64、K=128、FP16输入/FP32累加，目标90/100各比较stages1/3。输出到`../results/modern_matrix/`；自行试验可用`--out blog/examples/triton/runs/modern_matrix`。

- `ttir.mlir`：完整基本图。
- `before_mma.mlir / mma.mlir`：原生AccelerateMatmul输入输出。
- `prepared.mlir / init.mlir / hoisted.mlir`：SM100的shared编码、初值与TMEM往返优化。
- `ttgir.mlir / kernel.llir / kernel.ptx`：完整pipeline的最终表示；cubin由编译器缓存保管。
- `report.json`：shared字节、TMEM列、隐藏scratch、目标指令和sm89数值检查。

`--bm 32`观察M维约束触发的v2候选；`--scale`在每轮dot后乘0.5，观察循环内TMEM读写保留。使用独立`--out`避免覆盖主例。已选定两项变体的报告和关键IR到`scaled/`、`bm32/`；其他中间产物可重新生成。

设备检查以小整数FP16输入、FP64逐块参考核对四个K长度和两个随机种子，另检查输出保护区。没有跨架构性能数据。
