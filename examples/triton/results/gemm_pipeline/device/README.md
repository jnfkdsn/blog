# 完整 GEMM 的设备对照（2026-12-03）

采集使用 [device_study.py](https://github.com/jnfkdsn/blog/blob/631140065d8382cd59f2be007b1b3a2cd666931d/examples/triton/gemm_pipeline/device_study.py) 和 [collect_counters.py](https://github.com/jnfkdsn/blog/blob/631140065d8382cd59f2be007b1b3a2cd666931d/examples/triton/gemm_pipeline/collect_counters.py)。固定 Triton 3.8.0，commit `c01b6774b1865984607d89d89d3a10833de92037`；RTX 4060 Laptop / sm_89，24 SM，driver 566.26，PyTorch 2.14.1+cu126，Nsight Compute 2024.1.1。

`compile.json` 中的 `source_sha256` 对应[采集时的 observe.py](https://github.com/jnfkdsn/blog/blob/631140065d8382cd59f2be007b1b3a2cd666931d/examples/triton/gemm_pipeline/observe.py)。新版保留了同一内核，改动了命令行、报告字段与默认输出位置，整份脚本的哈希因此不同。

与旧 `../report.json` 分开保存。复现命令见[实验 README](../../../gemm_pipeline/README.md)，新运行默认进入忽略的 `runs/` 目录。

## 输入与编译

固定 M=N=1024、K=512、BK=32，四个 warp；FP16 输入取 [-2,2] 小整数，FP32 输出，无后处理。数值参考为 FP64 矩阵乘；seed=11/37，每个配置检查完整输出和前后各16个哨兵。计时与 profiler 使用 seed=37，输入反复使用。

- `compile.json` 保存源 kernel 哈希、配置与驱动实际资源；四组各两种子共8项检查。
- 四个目录保存 TTGIR、LLVM IR、PTX、SASS 和资源；`ptxas.txt` 是同参数重汇编的实际 -v 输出，重汇编 SASS/资源已与原 cubin 比对。
- 两个 64×128 配置的 PTX 去掉 `.maxnreg 64` 后逐字相同；限制版产生182条LDL类、206条STL类指令，容量688B/线程。按照指令宽度求和为812B/892B，与ptxas静态spill报告一致。

## 计数与计时

`counters.json` 保存8次计数及命令；`ncu-*.csv` 为未改写原始输出。application replay，每次 ProfilerStart 后10次预热，再采一个launch；cache-control=none、clock-control=none。local sector 为L1TEX线程局部访问口径，乘32得到该层访问字节；occupancy、就绪warp和等待按各自计数器口径。

计数完成后才启动计时进程。每次有半秒交替预热、每项计时前3次graph重放，7轮轮换顺序。CUDA events包住一次graph再除以launch数；编译、分配和capture在计时外。

- `measure.json`、`measure-repeat.json`：每图32次launch，各28个样本。
- `measure-long.json`、`measure-long-repeat.json`：短窗口出现波动后，追加每图256次launch，各28个样本。
- 共112个样本均保留，未过滤较慢轮次；每份计时报告还包含8项数值/边界检查。
- `observations.csv` 将两轮计数与四次计时中位数并列。计数与计时来自独立执行，行内并列表示相同配置。

稳定结果是限制寄存器带来额外local访问、就绪warp下降和显著慢化。前三种配置的细小耗时差异随窗口与轮次变化，正文保留四列；旧六轮结果仍在原报告中。该笔记本同时用于桌面，未锁频或排除所有系统活动；没有把等待百分比当成执行时间分摊，也没有从local sector推算DRAM流量。
