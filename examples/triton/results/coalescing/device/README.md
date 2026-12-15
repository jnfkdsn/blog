# Coalesce 设备对照参考结果

日期：2026-12-03。Triton 3.8.0，源码 `c01b6774b1865984607d89d89d3a10833de92037`，RTX 4060 Laptop GPU / sm_89，驱动 566.26，torch 2.14.1+cu126，L2 查询结果 33554432 B。

输入为 [batched_transpose.mlir](../../../coalescing/batched_transpose.mlir)，每 CTA 独立转置一个 32×32 FP32 tile。三个方案及复现命令见 [实验 README](../../../coalescing/README.md)。

- [compile.json](compile.json)：固定目标和三种方案；各子目录包含选定 TTGIR、PTX、实际 cubin 的 SASS/resource dump、ptxas 资源报告。
- [measure.json](measure.json)：45 组边界数值与哨兵检查；2/128 MiB 两种输入规模的完整输出核对与第一组七轮交替计时。
- [measure-repeat.json](measure-repeat.json)：相同协议的第二组独立七轮计时。两组共 84 个时间样本。
- [counters.json](counters.json)：两轮 × 三方案 × 两容量，共 12 次被采样的 kernel；完整命令与七项指标。
- [observations.csv](observations.csv)：计数与两次计时中位数的并排表。性能时间来自独立进程，未采用 profiler 的 duration。

计时：固定复用同一对输入输出；每个规模先交替预热 0.5 秒，每次记录前再重放三次。CUDA events 包住含32次kernel调用的图重放，除以32；每组七轮，方案次序轮换。计时中的有用数据为输入读取+输出写入，分别4/256 MiB。工作集是批量独立tile，不是整张大矩阵转置。

采样：Nsight Compute 2024.1.1，application replay，cache-control none，clock-control none，profile-from-start off。程序在ProfilerStart后预热十次，NCU通过launch-skip10/launch-count1只采下一次；每次应用重放重复该过程。原始CSV：

| 输入 | 方案 | 第一轮 | 第二轮 |
|---|---|---|---|
| 2 MiB | initial | [r0](ncu-initial-2-r0.csv) | [r1](ncu-initial-2-r1.csv) |
| 2 MiB | coalesced | [r0](ncu-coalesced-2-r0.csv) | [r1](ncu-coalesced-2-r1.csv) |
| 2 MiB | weak_alignment | [r0](ncu-weak_alignment-2-r0.csv) | [r1](ncu-weak_alignment-2-r1.csv) |
| 128 MiB | initial | [r0](ncu-initial-128-r0.csv) | [r1](ncu-initial-128-r1.csv) |
| 128 MiB | coalesced | [r0](ncu-coalesced-128-r0.csv) | [r1](ncu-coalesced-128-r1.csv) |
| 128 MiB | weak_alignment | [r0](ncu-weak_alignment-128-r0.csv) | [r1](ncu-weak_alignment-128-r1.csv) |

L1读写请求/sector的全部12组计数与CPU地址枚举一致。L2/DRAM保留两轮观测值；DRAM计数可能包含显示等其他引擎的访问。寄存器数量为28/27/26，无spill；动态shared需求分别为0/4096/4096 B（initial/coalesced/weak_alignment），由Triton元数据传给启动器，cubin资源表的静态shared字段为0。

旧的单tile离线结果在上一层目录保留。初始计时的升频过渡和调整预热位置前的采样留在工作区作者记录 `artifacts/triton-memory-attribution-20261203/`，未混入此参考集。此结果属于作者设备验证，学习者练习状态另记。
