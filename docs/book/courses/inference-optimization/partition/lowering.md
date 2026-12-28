---
description: 追踪同一个残差相加在捕获图、分解图和调度节点中的表示，辨认最早在哪一层可以看到重算。
keywords: TorchInductor、FX、AOTAutograd、SchedulerNode、循环 IR、MemoryDep、ATen、Prims
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import ResidualTrace from './ResidualTrace.vue'
import LoopIndex from './LoopIndex.vue'
</script>

# 从 FX 的张量表达式到 Inductor 的循环与依赖

一份归一化程序里，残差 `r` 有两个用途。先把它的每个元素平方，求出这一行的均方。等行统计量算好，还要用每个元素本身去计算输出。

```python
r = x.float() + skip.float()
inv = torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
return (r * inv * gain).bfloat16()
```

想象只计算一行。第一次相加后，如果保留整行的 2048 个数，稍后可以直接用它们乘 `inv`。如果手里只剩一个平方和，就得另想办法找回这 2048 个数。上一章的整图版本选择再读一次 `x` 和 `skip`，重新相加。

这个选择发生在什么时候？若从最终内核往回找，很容易以为是把两个内核融合时复制了加法。我们沿着同一次编译，找出**最早能观察到两个加法表达式**的地方。

## Dynamo 和 AOT 交出的两张 FX 图

运行 `python3 partition/report.py 9 --code`，只看[整图版](./boundaries.md) `whole`。第 4 章见过的 FX 图记录一次操作的结果交给了谁。Dynamo 把第一张图交给后端时，[采集器](../../../../../examples/inference-optimization/partition/probe.py)保存了它的 `gm.code`。报告中 `whole` 的 `captured` 就是这张图。整图版只有一个分区，因此它和[原记录](../../../../../examples/inference-optimization/results/partition/cuts.json)里的 `data.whole.input` 相同。先找到 `r = float_1 + float_2`，再向下找 `square = r.square()` 和 `mul = r * inv`。两处的 `r` 来自同一个节点。

Inductor 取得这张图后，还要把张量操作整理成它能逐个处理的形式。在 PyTorch 2.9.0 这条路径上，[compile_fx](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/compile_fx.py#L2390-L2398)会调用 AOTAutograd。它在实际执行前追踪张量运算，可以把复合操作拆成更基础的操作，也能处理第 7 章见过的原位更新。虽然名字里有自动微分，这次[走的是推理分支](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/compile_fx.py#L2681-L2694)，只需要前向。

接着在同一个分区里找 `lowered` 列表的第一项。它是在内部编译入口 `inner_compile` 截到的第二张图，仍用 FX 表示。两次记录之间还会执行[追踪前的图变换](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/compile_fx.py#L2523-L2527)和[推理图上的处理](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/compile_fx.py#L2198-L2211)。只比较两个端点，可以确认表达式变成了什么。要把某一处改写归给具体的变换，还得在那次变换两侧取图。

现在节点直接指向 PyTorch 的张量算子。这里的 `aten` 和 `prims` 是两组操作的名字空间。例如 `aten.add.Tensor` 表示张量相加，`prims.convert_element_type` 显式写出了类型转换。沿第二张图找第一次加法的两个用处，可以把它和 Python 程序逐项对齐。

| 计算 | 后端收到的 FX | 进入内部编译的图 |
|---|---|---|
| 升精度 | `x.float()` | `prims.convert_element_type` |
| 残差 | `r = x32 + skip32` | `aten.add.Tensor` |
| 行均方 | `r.square().mean(-1, keepdim=True)` | `aten.pow.Tensor_Scalar` 后接 `aten.mean.dim` |
| 归一化并缩放 | `r * inv * gain` | 两个 `aten.mul.Tensor` |

在[第二张图](../../../../../examples/inference-optimization/results/partition/cuts.json)的 `data.whole.parts[0].lowered[0]` 里，`add` 送给 `pow_1` 和 `mul`。紧随均值的 `add_1` 加的是稳定项 $10^{-6}$。光数 `aten.add.Tensor` 这个名字就会数出两次加法，但其中只有一次在算残差。

<ResidualTrace />

到这里，两张图都只描述了一个残差值。它是一个形状为 $32\times2048$ 的 FP32 张量。接下来 Inductor 要决定算一个输出元素时该访问哪些位置。换成这个观察角度，刚才那条分给两个使用者的边就有了两种实现办法。可以按下标读取已经存好的值，也可以按下标**重新执行产生这个值的表达式**。

## 先写出两个输出位置各自需要什么

设 $H=2048$，行、列坐标为 $i,j$。从内存看，`x` 和 `skip` 的同一元素在各自基址后第 $Hi+j$ 项。记 $a(i,j)$ 为读取这两项、转成 FP32 再相加的表达式。若把一行的统计量选为中间结果，整个程序可写成

$$
s(i)=\sum_{k=0}^{H-1}a(i,k)^2,
\qquad
y(i,j)=B\left(a(i,j)\frac{g(j)}{\sqrt{s(i)/H+\epsilon}}\right).
$$

$B$ 表示最终存入 BF16，$\epsilon=10^{-6}$。式子说明元素之间的依赖，实际浮点乘法顺序下节按生成代码核对。计算 $s$ 时有一个要累加的坐标 $k$，每行只输出一个数。计算 $y$ 时每个位置独立，用行号查 $s$，用列号查 $g$。

编译器内部用来描述这些循环和读写的结构称为中间表示（IR）。Inductor 的调度器把要安排执行的工作组织成调度节点（`SchedulerNode`），再从读写关系中找出先后次序。本次采集关闭 FX 图缓存与自动设备图重放，打开 `TORCH_LOGS=ir_pre_fusion,ir_post_fusion`，以便同时看到调度器融合前后的记录。

[调度日志](../../../../../examples/inference-optimization/results/partition/ir.txt)中的两个循环体正对应这两个域。`op0` 的普通轴是 32，归约轴是 2048，`ops.reduction(..., 'sum', mul)` 写出每行的平方和。`op1` 有 $32\times2048$ 个输出位置，没有归约轴。均值里的除法被放到了这里。若只按源程序中 `mean` 的名字猜 `buf0` 里存着什么，就会把除数多算一次。

<LoopIndex />

## 一个没有独立缓冲的张量仍然参与计算

[PyTorch 2 论文第 4.3 节](https://pytorch.org/assets/pytorch2-2.pdf)用一段计算单个元素的函数来解释这种循环表示。给函数传入下标，得到这个位置的计算。若加载一个逐点结果时，可以直接拿到产生它的函数，消费者就能把函数体组合进自己的计算，而不必先生成一整张矩阵再用下标读取。固定版本的 [Pointwise.make_loader](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/ir.py#L1069-L1078) 对非空计算直接返回 `inner_fn`，体现了这层区别。

在 `[whole]` 的 `BEFORE FUSION` 部分，分别找第 29 和 67 行。两个循环体里都有 `load` 两个原输入、升精度、`ops.add` 这几步。计算 `r` 的表达式已分别内联到消费者。融合前有 `buf0` 表示 32 个平方和，有 `buf1` 表示最终输出，却没有专门给 `r` 的缓冲。

关注 `op1.unmet_dependencies` 中的 `MemoryDep('buf0', c0, {c0: 32})`。它描述对缓冲里哪些地址的依赖。行号只有 32 种取值，虽然有 65536 个输出位置会用到行统计量，依赖的地址只有 32 个。原输入在进入程序时就已可用，`buf0` 还需要 `op0` 产生。

从第 84 行开始，这两个节点已经合成 `op0_op1`，平方和的生产和消费都到了组内。到这一步才发生调度融合。外部未满足依赖为空，内部的先后次序仍须保留。下一步要判断，这条边能不能在一组协作的线程内完成，以及 `buf0` 最后有没有得到全局存储。
