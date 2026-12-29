---
description: 从机器指令预测扇区与请求数，读懂 Nsight Compute 报告的统计范围，解释多轮采集为何出现不同的显存读数。
keywords: Nsight Compute、cuobjdump、L1TEX、DRAM、kernel replay、profiling
updated: 2026-12-26
pageClass: compact-tables
---

<script setup>
import Nsight from './Nsight.vue'
</script>

# 用 Nsight Compute 核对全局加载、L2 读取和显存流量

时间线能找到值得研究的一次启动。要知道这次启动执行时向存储系统请求了什么，可以用 Nsight Compute（NCU）读取硬件计数器。计数器记录特定位置发生了多少次某类事件。选择的事件和计数的位置决定了我们能检验哪一步推导。

第 3 章算过一笔账。输入错开 4 字节，读一行的扇区需求从 32 增加到 40。计时中却没有稳定的 25% 差距。哪一步推断可以先独立核对？

## 分清三个可检验的判断

先固定[单独一次启动](../../../../../examples/inference-kernels/one.py)。一行一个 warp，行距 256，八行全部有效。换成第一份变长测试数据会改变活跃线程数，不能再照搬下面的预测。

1. **指令侧。** 若每轮同一束按连续列发出一条 FP32 标量加载，每行八轮，八行合计需要 $8\times32=256$ 或 $8\times40=320$ 个输入扇区。
2. **地址范围。** 各行首尾相接。八行共有 2048 个数，完全对齐时占 256 个扇区。整体错开一个数后，最后只多占一个，去重为 257。逐行去重再相加得到的 $8\times33$ 仍多算了七个相邻行共用的扇区。
3. **显存侧。** 如果全部输入已在缓存里，即使前两步都成立，也不一定产生相应的显存读取。若每次重复都换到一份从未访问过的大输入，结果又可能不同。

三种判断的单位都能换算为字节，所处的边界却不同。

## 先读实际运行的二进制

第 3 章对照的是 Triton 生成的机器指令。这里要测的是 `rows.cu` 编出的共享库。从[实验目录](../../../../../examples/labs/index.md#inference-kernels)运行

```bash
cuobjdump -res-usage runs/rows.so
cuobjdump -sass runs/rows.so > runs/rows.sass
```

在 `row_sum` 的两个实例里选模板参数为 1 的那一个。本次符号包含 `row_sumILi1E`。沿着取出行长、比较线程号、加载输入、累加、交换的顺序看。`LDG` 还包含读取行长的指令。编译器为不同的循环次数生成了多组展开代码，在文件里数出所有 `LDG` 会把并未走到的分支也算进去。核对每个分支的条件和每个地址的增量，才能把它们换算成一行的实际工作量。

在[本次一束版的完整反汇编](../../../../../examples/inference-kernels/results/cuda-w1.sass.txt)中，`0050` 处读入的是长度。满行时，线程号 $t$ 在 0 到 31 之间，剩余跨度 $256-t$ 介于 225 和 256 之间，每线程恰好有 8 项。沿 `0580` 处比较和 `0590` 的条件跳转向下，能看到这一组展开的读取。

```text
/*05a0*/   LDG.E R11, [R6.64]
/*05b0*/   LDG.E R4,  [R6.64+0x80]
/*05c0*/   LDG.E R13, [R6.64+0x100]
...
/*0610*/   LDG.E R23, [R6.64+0x380]
```

相邻两条相差 `0x80` 即 128 字节，同一个线程正好前进 32 列。八条中每一条，邻近 lane 的地址仍只差一个 FP32。与[第 3 章 Triton 的默认一束版](./layout.md)对读，两份代码都出现八条加载，沿着单个线程看地址增量却不同，因而跨线程的扇区估算也不同。

若改了循环展开方式，还要比较寄存器数、局部内存读写和实际启动的块大小。多出来的局部访问可能来自寄存器溢出。把这些变化一并归于行首错位就找错了对象。

## 让 Nsight Compute 只测需要的那一次启动

从整个进程收集所有指标，很可能先得到一大堆分配、初始化、检查输出的记录。这次要测的实例名为 `row_sum<1>`，网格是 8 个块、每块 32 个线程。`one.py` 只启动一次符合名字的内核。先打开一束版，确认网格和块，再看报告中的数。

```bash
ncu --query-metrics | grep -E 't_(requests|sectors)_pipe_lsu_mem_global_op_ld'
m=l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
m=$m,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
m=$m,lts__t_sectors_srcunit_tex_op_read.sum
m=$m,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum
m=$m,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,dram__bytes_read.sum
for o in 0 1; do
    ncu --kernel-name regex:row_sum --launch-count 1 \
        --cache-control all --clock-control none --replay-mode kernel \
        --metrics "$m" --export "runs/offset$o" python3 one.py "$o"
done
ncu --import runs/offset1.ncu-rep --print-units base
```

`--kernel-name` 过滤候选，`--launch-count 1` 取第一个匹配项。若同名函数还被预热或多处调用，先用时间线找到目标出现的位置，再用 [`--launch-skip`](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) 跳过之前匹配的启动。改了负载要重新确认序号。图形界面打开保存的报告，也可以查启动配置和这些指标的明细。没有 CUDA 设备或遇到 `ERR_NVGPUCTRPERM` 时，运行 `python3 read_counters.py` 就能读[同一批采集的数值](../../../../../examples/inference-kernels/results/ncu.json)。

指标很长，但每一段都有用。例如 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` 的统计位置在 L1TEX，`sectors` 表示扇区，`pipe_lsu` 限定加载存储通路，`mem_global_op_ld` 只看全局内存加载，末尾 `.sum` 把硬件单元的计数加总。它不包括最后写回行和的存储。将 `sectors` 换成 `requests`，计数单位就换成了请求。

下面是第一次错位采集的实际报告。在 [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) 打开 `.ncu-rep`，从 Summary 双击目标，进入 Details。用 `--metrics` 点名采集的六项在 Command line profiler metrics 里。可以先找到加载请求和加载扇区，再找 L2 的三项做一次加法核对。

<Nsight tool="compute" />

## 平均每次请求不到四个扇区，为什么仍是完整读取

| 本次采集的计数 | 对齐 | 错开 4 B | 相差 |
|---|---:|---:|---:|
| 送到 L1TEX 的全局加载请求 | 72 | 72 | 0 |
| 这些请求涉及的扇区 | 264 | 328 | 64 |
| L2 接到的 TEX 来源读扇区 | 264 | 272 | 8 |
| 其中查找命中 | 7 | 14 | 7 |
| 其中查找未命中 | 257 | 258 | 1 |

先只读前两行。一行有八条读输入的加载指令，八行就是 64 条线程束加载。此外，每个 warp 都要读一次本行长度。32 个线程要同一个数，每束一次请求、一个扇区。尽管八个长度可以放在同一扇区，八个 warp 仍然各自请求一次。于是两种布局都有 72 次请求，扇区总数则各多了 8。

报告给出的平均扇区数（Sectors/Req）若按整组全局加载计算，对齐时为 $264/72\approx3.67$。只想核对第 3 章的输入读取，需要同时从分子和分母扣除长度读取。

$$
\frac{264-8}{72-8}=4,\qquad
\frac{328-8}{72-8}=5.
$$

现在每次都读出 32 个不同的 FP32，有效数据 128 字节。按这一级的请求扇区算，对齐时正好 128 字节，错位后是 160 字节，有效部分占 80%。这说明同样的输入在这一级多占了资源。对广播、部分活跃的尾束或每个线程读取 16 字节的向量，期望的比值都要重新计算。

## 多出的 64 个扇区，在 L2 为什么只多了 8 个

`lts__t_sectors_srcunit_tex_op_read.sum` 记录 L2 收到的指定来源的读扇区。命中和未命中两项都进一步限定在这一类查找上，二者相加分别是 264 和 272。用全部来源、连写入也包含在内的 L2 总体命中率来解释这批读取，分母会变。

错位后，一行内有七处相邻加载共用边界扇区。若这七次重复都能在 L2 之前得到满足，每行只多一个到 L2 的请求扇区。八行一共少传下去 $7\times8=56$ 个，正好与 $328-272$ 相符。再看错位时的 14 次 L2 命中。相邻行共有七处边界重合，另有七次重复查询同一行长数组扇区，数量也吻合。

这种解释同时符合地址和计数。但计数里没有地址标签，不能从 14 这个数字逐个认定哪些地址命中了哪一级缓存。能直接确认的结论已经很有用。**错位使这里的全局加载多请求了 64 个扇区，到 L2 的这类读取只多了 8 个，其中未命中的只多了 1 个。**

## 为什么两次 DRAM 读数相差十倍

下表是相同六个指标的两轮采集。第二轮颠倒运行顺序。两轮的上述五项计数完全相同，`dram__bytes_read.sum` 却给出以下结果。

| 显存侧读取字节 | 对齐 | 错开 4 B |
|---|---:|---:|
| 第一轮 | 13312 | 145024 |
| 第二轮 | 12928 | 12928 |

八行输入只有 8192 字节。把错位那一列的 258 个 L2 未命中扇区乘以 32，得到 8256 字节。它只描述指定来源、指定操作的一组未命中。DRAM 计数的位置在更外面，范围也更大。[NVIDIA 的采集说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)提到显示和拷贝等其他引擎也可能访问共享资源。这里的内核极短，一小段额外流量就足以淹没待测差值。单凭这四个读数无法确定异常值来自谁。

还有一个容易忽略的细节。终端为每份报告打印了 `3 passes`。硬件一次能同时计数的事件有限。采用内核复放时，NCU 可以保存、恢复被修改的内存，再次执行目标内核，最后把不同轮次取得的指标放进一份报告。本次显式要求每轮开始前清理缓存。不能假设表中所有数都是同一时刻的一次快照，也不能用采集时的耗时替代正常计时。

回到最初的判断。地址错位使读输入的扇区需求增加了四分之一，实测支持这一步。接下来若想推断显存流量和整体耗时也增加四分之一，既要证明额外需求抵达显存，又要证明显存传输处在决定时间的路径上。前一个条件在这组观察中就缺少支持。第 7 章会用更大的数据量和[连续运行的采集区间](./cache.md)继续检验。

如果连线程分工也改了，同一行数据还可能需要更多指令。接下来比较[一束与四束合作归约](./occupancy.md)各自的实际工作量。
