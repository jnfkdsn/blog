---
description: 从一个可运行的 Triton 行和开始，区分张量元素、程序实例、线程块与编译布局。
keywords: Triton、program_id、num_warps、tl.load、边界谓词、TTGIR
updated: 2026-12-26
pageClass: compact-tables
---

# Triton 怎样把一行元素交给一组线程

在 CUDA 版本里，源码逐个写出线程索引、循环步长和线程间的协作。换一种写法，先说明整行需要算什么，把线程之间如何分工暂时留给编译器。

```python
@triton.jit
def row_sum(x, lengths, stride, result):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    width = tl.load(lengths + row)
    values = tl.load(x + row * stride + col, col < width, other=0.)
    tl.store(result + row, tl.sum(values, axis=0))

row_sum[(rows,)](x, n, stride, y, num_warps=4)
```

## 一个程序实例能看到多大的张量

方括号里的 `(rows,)` 定义一维网格。每个程序实例执行一次函数体，`tl.program_id(0)` 给出它在第 0 维上的编号。这里实例 5 负责行 5。和 CUDA 一样，行号乘以行距就是相对输入起点的元素偏移。

`col` 是从 0 到 255 的一维整数张量。基址加上这个张量，得到 256 个指针。若 `width=97`，掩码 `col < width` 只有前 97 项为真。`tl.load` 对这些地址发起读取，其余位置直接取 `other` 提供的零。最后，`tl.sum` 沿唯一的维度把 256 项归约成一个标量，存入该行的输出。

这里有两个独立的要求。掩码限制哪些地址可以读，填充值保证归约的数学结果。若求的是最大值，填 0 会把全负数行的结果改成 0，此时通常应填负无穷。空行最终应当返回什么，还要由算子定义。

在 Python 看来，`tl.arange` 每次都生成 256 项，甚至第 0 行也一样。编译器因此预先知道张量形状。它不知道每一行实际的有效长度，判断要留到运行时。若某行有 257 项，这段程序会漏掉最后一项。入口必须限制长度，或者改写程序让一个实例分多轮处理。

## 从元素数到线程数

在本例的 NVIDIA 目标上，一个程序实例编成一个 CTA。`num_warps=4` 给每块 128 个线程。若这 256 项恰好均匀分布且每项只存一份，平均每个线程持有 2 项。改成一个 warp，线程数降到 32，每个线程就得持有 8 项。两次启动的**网格都只有八个块**，因为实验输入有八行。

平均数没有指定线程 0 的八项是第 0 至 7 列，还是第 0、32、64 等列。这对访存极为重要。可以让[配套程序](../../../../../examples/inference-kernels/blocked.py)导出编译结果。

```bash
python3 blocked.py --dump
head -1 runs/o0_s256_w1_default/row.ttgir
```

[这次的一束版](../../../../../examples/inference-kernels/results/o0_s256_w1_default.ttgir)首行给出一种布局。

```text
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32],
                         warpsPerCTA = [1], order = [0]}>
```

`sizePerThread = [4]` 表示这套一维分配先给每个线程连续四项。32 个线程分完了 128 项，剩下的 128 项沿相同的模式再分一遍。因此线程 0 持有 0 至 3 和 128 至 131。这里的 4 描述一次分组，和每线程总共持有 8 项相容。

## 归约需要哪些跨线程操作

用 CUDA 写时，我们留下了一个待解决的问题，多个线程手里的部分和应该如何合并。Triton 源码把合并写成了一个整体操作。这个操作同样需要具体实现。改成四个 warp 以后，哪些中间值要跨 warp 传递，最终哪个线程有权写入，编译器都必须安排好。第 4 章将把两种代码[放在一起读](./shared.md)。

接下来先沿着加载指令找地址。判断一次访问是否高效，需要横着看同一条指令上所有线程的地址。**一个线程手里的四个元素相邻，和 32 个线程这一次各自读取的元素相邻，是两种不同的连续性。**

想换一个带有指数和除法的算子试读，可参考 [Triton 的逐行 Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。先找程序实例的工作范围，再根据行宽检查掩码和填充值。
