# 混合精度与分组缩放

从 blog 根目录运行，Python 环境固定 Triton 3.8.0；CUDA 数值检查使用 sm_89。脚本不计时。

```bash
python examples/triton/mixed_precision/observe.py \
  --triton-opt ../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  --check --out examples/triton/runs/mixed_precision
```

去掉 `--check` 可仅离线编译。每组目录保留 TTIR、TTGIR、LLVM IR、PTX；传入原生工具时，另生成 `before.mlir`（刚引入布局）与 `after.mlir`（执行 F32DotTC），用来观察一个 dot 如何展开成三项或六项。

`report.json` 的随机输入同时对照原始 FP32 数据和已经量化的数据，两份参考都用 FP64 计算。不同模式的误差会不同，脚本记录实际误差、检查有限结果和写入哨兵；较宽容的 sanity bound 仅用于发现实验损坏，应用的误差要求需另定。

第一项练习添加 `--delta 0.00390625`，将输出目录改为 `examples/triton/runs/mixed_precision-delta2p8`。第二项练习对应 scaled 的第三个输入，手算后核对 `scale_a_bits`、`scale_b_bits` 与 `vary_quantized_values`。

[参考结果](../results/mixed_precision/report.json)包含九种普通 dot 配置、每种三组输入，以及三组 scaled dot。FP8 输入由主机显式量化，scale 字节按 E8M0 解释；输出缓冲区 dtype 必须与编译的指针元素类型一致。
