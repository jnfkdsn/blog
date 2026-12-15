# 在线矩阵 Attention 编译观察

Triton 3.8.0，commit c01b6774b1865984607d89d89d3a10833de92037，sm_89。

从工作区根目录、已激活的 GPU Python 环境运行：

```bash
python blog/examples/triton/attention_pipeline/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check --bench
```

- `--check`：三配置各42个输入，FP64参考，常规测试带输出哨兵；覆盖因果、尾部、D32/64以及放大的Q/K。省略该选项只做离线编译。
- `--bench`：S1024/D64、非因果。三个在线配置与显式物化的三kernel方案，数值核对、预热后进行六轮交替顺序CUDA Graph计时，复用输入；编译和分配在计时之外。每轮rep40ms。
- 默认结果保存在 `../results/attention_pipeline/`。练习加 `--out blog/examples/triton/attention_pipeline/runs/名字`，保留参考结果。`--configs q16_k32` 可单独核对一个配置。
- `q16_k32/` 等目录的IR固定S128/D32。阶段快照由原生工具按后端相关前缀产生；`ttgir.mlir`、LLVM/PTX来自完整后端。`allocated.mlir`以完整TTGIR执行shared分配。
- `bench/`为S1024/D64的完整产物，资源随此形状记录。FP16输入、FP32输出；在线版本在未归一化p处转FP16，三kernel版本在归一化P处转FP16。
- 实验复用 `../gemm_pipeline/observe.py` 的阶段快照工具，其依赖 `../software_pipeline/observe.py` 和 `../register_pressure/observe.py`；这些文件均在blog中。

`report.json`包含实际版本、设备、输入、数值误差、资源和每轮耗时。因果上界和缺失acc缩放的作者变体保存在站点外，不代替正文练习。
