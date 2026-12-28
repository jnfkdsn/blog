---
description: 追踪同一个残差相加在捕获图、分解图和调度节点中的表示，读出哪一层决定了重算。
keywords: TorchInductor、FX、AOTAutograd、SchedulerNode、循环 IR、MemoryDep
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import LoopIndex from './LoopIndex.vue'
</script>

# 从 FX 的张量表达式到 Inductor 的循环与依赖

在 Python 里，`r = x.float() + skip.float()` 只写了一次。在编译器生成的归一化内核里，加法却出现了两次。最容易想到的解释是融合两个内核时复制了加法。其实在这次编译的**融合前**记录里，就已经能找到两处。

定位这种变化需要同时看计算的含义和它的实现。一次编译里，编译器先处理整张张量，再安排每个输出元素由哪些输入元素计算。张量表达式可以在多个循环体内各用一次，也可以真的得到一份存储，两者的费用相差很大。

## 找到同一次编译的三个观察点

对[上一章的整图版本](./boundaries.md)运行 `python3 partition/report.py 9 --code`。先只看 `whole`。[采集器](../../../../../examples/inference-optimization/partition/probe.py)在接收 Dynamo 图时保存 `gm.code`，再在 [compile_fx_inner 的入口](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/compile_fx.py#L743-L789) 保存本次推理经过 AOT 处理后的图。最后用 `TORCH_LOGS=ir_pre_fusion,ir_post_fusion` 记录 Inductor 调度器的输入和输出。为了能观察新代码生成，这组实验关闭了 FX 图磁盘缓存和自动图重放。

| 计算 | 后端收到的 FX | 进入内部编译的图 |
|---|---|---|
| 升精度 | `x.float()` | `prims.convert_element_type` |
| 残差 | `r = x32 + skip32` | `aten.add.Tensor` |
| 行均方 | `r.square().mean(-1, keepdim=True)` | `aten.pow.Tensor_Scalar` 后接 `aten.mean.dim` |
| 归一化并缩放 | `r * inv * gain` | 两个 `aten.mul.Tensor` |

[两张图](../../../../../examples/inference-optimization/results/partition/cuts.json)都只计算一次加法的结果，分别把它交给平方和第一次乘法。第二张图用较小的一组基础操作表达前向，保留行这个维度的大小 32，把归约过的最后一维保留为 1。此时知道 `r` 有两个使用者，却还不能从图上数出需要几次设备读取。

## 先写出两个输出位置各自需要什么

设 $H=2048$，行、列坐标为 $i,j$。从内存看，`x` 和 `skip` 的同一元素在各自基址后第 $Hi+j$ 项。记 $a(i,j)$ 为读取这两项、转成 FP32 再相加的表达式。若把一行的统计量选为中间结果，整个程序可写成

$$
s(i)=\sum_{k=0}^{H-1}a(i,k)^2,
\qquad
y(i,j)=B\left(a(i,j)\frac{g(j)}{\sqrt{s(i)/H+\epsilon}}\right).
$$

$B$ 表示最终存入 BF16，$\epsilon=10^{-6}$。式子说明元素之间的依赖，实际浮点乘法顺序下节按生成代码核对。计算 $s$ 时有一个要累加的坐标 $k$，每行只输出一个数。计算 $y$ 时每个位置独立，用行号查 $s$，用列号查 $g$。

[调度日志](../../../../../examples/inference-optimization/results/partition/ir.txt)中的两个循环体正对应这两个域。`op0` 的普通轴是 32，归约轴是 2048，`ops.reduction(..., 'sum', mul)` 写出每行的平方和。`op1` 有 $32\times2048$ 个输出位置，没有归约轴。均值里的除法被放到了这里。若只按源程序中 `mean` 的名字猜 `buf0` 里存着什么，就会把除数多算一次。

<LoopIndex />

## 一个没有独立缓冲的张量仍然参与计算

[PyTorch 2 论文第 4.3 节](https://pytorch.org/assets/pytorch2-2.pdf)用一段计算单个元素的函数来解释这种循环表示。给函数传入下标，得到这个位置的计算。若加载一个逐点结果时，可以直接拿到产生它的函数，消费者就能把函数体组合进自己的计算，而不必先生成一整张矩阵再用下标读取。固定版本的 [Pointwise.make_loader](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/ir.py#L1069-L1078) 对非空计算直接返回 `inner_fn`，体现了这层区别。

两个循环体里都有 `load` 两个原输入、升精度、`ops.add` 这几步。计算 `r` 的表达式已分别内联到消费者。融合前有 `buf0` 表示 32 个平方和，有 `buf1` 表示最终输出，却没有专门给 `r` 的缓冲。

关注 `op1.unmet_dependencies` 中的 `MemoryDep('buf0', c0, {c0: 32})`。它描述对缓冲里哪些地址的依赖。行号只有 32 种取值，虽然有 65536 个输出位置会用到行统计量，依赖的地址只有 32 个。原输入在进入程序时就已可用，`buf0` 还需要 `op0` 产生。

融合后这条边到了 `op0_op1` 内部。外部未满足依赖为空，内部的先后次序仍须保留。下一步要判断，这条边能不能在一组协作的线程内完成，以及 `buf0` 最后有没有得到全局存储。
