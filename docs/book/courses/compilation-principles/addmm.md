---
title: 从 torch.addmm 看矩阵布局与输入复制
description: 数值相同的三份矩阵都能传给 addmm。沿 CPU 源码和调用事件区分偏置写入、输入复制与库内部工作。
keywords: addmm、matmul、BLAS、GEMM、步长、转置、布局、输入复制、工作区、PyTorch、ATen、cuBLASLt
---

# 从 torch.addmm 看矩阵布局与输入复制

<span id="矩阵库的接口与输入复制"></span>

先读这行调用。`A` 和 `W` 分别是 $3\times7$ 和 $7\times17$，`b` 有 17 个数，`t` 是一张事先分配好的独立输出表。

```python
torch.addmm(b, A, W, out=t)
```

有人把 `A` 换成一张更宽的表里的偶数列。每个位置取到的特征完全一样。代码能运行，结果也对。让库直接接受这种输入，是否就省去了整理数据的工作？

## 调用记录里的两种复制 {#从一条调用到两种复制}

[实验](../../../../examples/compilation-principles/schedules/addmm.py)在 PyTorch 2.7.1+cpu、x86-64 上只记录这条调用期间的操作。矩阵都是普通的稠密 FP32 张量，无梯度。`W` 与 `t` 按行连续。三次只改变 `A` 的存放方式。

用一对**步长**说明差别。行号加一、列号加一时，分别要在存储中前进多少个元素？把 21 个数逐行排好，答案是 $(7,1)$。逐列排好，答案是 $(1,3)$。若底层每行有 14 格，只取第 0、2、…、12 格，答案就变为 $(14,2)$。

下面摘自[操作记录](../../../../examples/compilation-principles/schedules/results/addmm.txt)。`copy_` 后面给出目的张量的形状，`clone` 后面给出要复制的输入形状。`inside` 标出事件的直接上层。

| `A` 的步长 | 三次都有 | 仅这次多出 |
|---|---|---|
| $(7,1)$ | `copy_ [3,17]` | 无 |
| $(1,3)$ | `copy_ [3,17]` | 无 |
| $(14,2)$ | `copy_ [3,17]` | `clone [3,7]` 内有 `copy_ [3,7]` |

新增的两个事件属于同一次输入复制。它们的形状正好能放下 `A`。但每次还有一次更大的写入，连第一份规整的输入也没能避开。要确定它从哪里来，得进到调用内部。

## 偏置为何要先写入输出缓冲区 {#先把偏置写到目的地}

[`torch.addmm` 的接口](https://docs.pytorch.org/docs/2.7/generated/torch.addmm.html)可以表达

$$
t=\beta\,D+\alpha\,AW.
$$

这里 $\alpha=\beta=1$。传入的 `b` 可广播到 $(3,17)$，提供 $D_{ij}=b_j$。沿 [`addmm_out_cpu`](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/LinearAlgebra.cpp#L1487-L1493) 往里读，`expand_size` 先让这个向量能按三行十七列取值。三行可以看同一段存储。

接下来 [`addmm_impl_cpu_`](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/LinearAlgebra.cpp#L1307-L1329) 发现 $\beta$ 非零，且输入和输出是不同的对象，执行 `result.copy_(self)`。这才把三行偏置写入实际的 `t`。随后传给[底层矩阵乘加](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/LinearAlgebra.cpp#L1412-L1434)的是一个已经有内容的目的地。底层可以把乘积和目的地原有的值合并。

这解释了共有的 `copy_ [3,17]`。**用一次调用表达“矩阵乘加偏置”，并不保证偏置在点积结束时才被读进来，更不保证结果表只写一次。**

这段实现也单独处理[两种空域](./reduction.md)。输出没有格子时直接返回。若只是 $K=0$，输出仍有 51 格，在这里的系数下，每一格应是相应的偏置。手册中的 `K=0` 记录验证了两种输入矩阵都没有元素时的结果。

## 转置可以换一个参数，隔列取数却要搬动数据

底层通用矩阵乘加常写作 GEMM。这里调用的接口用一个起点、一个主维间距和一个是否转置的选择来描述一张矩阵。先沿一个方向连续排数，允许两条相邻的长行或长列之间留空。用转置标志可以调换这两个方向。对本例这样的非退化矩阵，至少有一个方向要能逐格前进。

为什么在源码里找到 `A` 时，变量名却可能是 `m2`？这次输出按行连续，底层按列看同一块输出。[代码交换了两个输入](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/LinearAlgebra.cpp#L1331-L1352)，因为

$$
(AW)^\mathsf{T}=W^\mathsf{T}A^\mathsf{T}.
$$

把输出的同一串数看成十七行三列，就可以算右边的乘法。交换后，`transpose_c` 为真，`m2` 是原来的 `A`。代入 [`m2` 的判断](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/LinearAlgebra.cpp#L1369-L1384)，两个可直接表示的条件分别是

- 列步长为 1，行步长至少为 7。$(7,1)$ 满足，行尾留空的 $(14,1)$ 也满足。
- 行步长为 1，列步长至少为 3。$(1,3)$ 满足。

$(14,2)$ 两边都不满足。于是先复制成连续矩阵，正是那次 `clone [3,7]`。如果有一段循环自己按 `A[i,r]` 的步长取数，也可以在取每个乘数时完成选择。这样可以省去这份显式复制，换来不同的访问次序与间隔。

这里只跟到了框架调用底层例程的位置。事件中没有 `clone`，仍不能排除更低层为矩阵分块另做打包。

## 选择库调用时能预见哪些复制 {#把调用放回实现选择}

如果一层编译器只掌握 `addmm` 的公开接口，知道三份输入都能算出要求的值，就可以把它们交给这个入口。若它负责在几种底层算法间选择，还要问目标是否支持这些类型与步长，额外存储从哪里来。

例如，**工作区**是某种算法执行期间借用的临时空间。假设一个候选要 8 MiB、另一个只要 2 MiB，扣掉必须保留的输入和输出后只剩 4 MiB。只要调用期间还要同时放下 3 MiB 的格式转换副本，第二个候选也放不下了。若原输入可以直接表示，第二个又回到可选范围。实际系统可以把这类预算传给库，例如 [cuBLASLt 的算法偏好](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulpreferenceattributes-t)中有 `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`。这里是另一个接口的例子，上面的 CPU 记录没有使用它。

这也给了我们一种具体的选择办法。假设只能调用上面那种以一个主维间距描述输入的底层入口，预算又只够存放输入和输出。对 $(14,1)$ 可以直接传行距。对 $(14,2)$，若禁止额外的整表副本，刚才观察到的复制路径便不可用。可以尝试分小块整理数据，或者让一段循环在计算乘积时直接按间隔取值。接口的限制排除了一种实现，模型要求本身仍然可以满足。

[下一节](./reduction-loop.md)回到计算公式，先从每次乘加需要的两个坐标构造循环。
