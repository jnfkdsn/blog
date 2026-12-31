---
title: Triton 的地址计算与线程布局
description: 从一项转置读推回 TTIR 下标，手算读写两套布局中同一元素的持有线程。
keywords: Triton、TTIR、TTGIR、Blocked Layout、线程布局、掩码、convert_layout、warp、lane
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Owners from './Owners.vue'
</script>

# Triton 的地址计算与线程布局

在第 55 章，我们给[分块转置](../device/transpose.md)选定了读写线程。Triton 可以把这个决定推迟到程序已经进入编译器以后。同样叫作“转置”，在 IR 里可能找到两个看似很像的动作。一个改变某个结果应取的值，另一个只改变这个值归谁持有。把它们分开，才能回答删除哪一条会算错。

## 从输出下标 34 反查读地址和掩码

[完整内核](../../../../../examples/mlir/research/tiles.py)用一个程序实例处理一块 $32\times32$ 的 `f32`。输入和输出各有 1024 项，相互独立，首地址按 16 字节对齐。先看转置读的分支。

```python
i = tl.arange(0, 32)[:, None]
j = tl.arange(0, 32)[None, :]
offset = i + 32 * j
value = tl.load(src + offset, mask=j < valid_cols, other=0.)
tl.store(dst + 32 * i + j, value)
```

从零编号，输出下标 34 对应 $(i,j)=(1,2)$。有效列数为 3 时，它取输入第 $1+32\times2=65$ 项。有效列数为 2 时，仍然写第 34 项，但写的是 0。若改为顺序读，开着掩码时它取输入第 34 项。

在[优化后的 TTIR](../../../../../examples/mlir/research/results/transpose.ttir) 里找 `tt.load`。沿第一个操作数回溯，`tt.addptr` 给一块基址加上偏移，`tt.broadcast` 把一行和一列的坐标扩展到同一形状，`arith.muli` 乘以 32 的是列坐标。再沿掩码回溯，`arith.cmpi` 比较的也是列坐标。写端则先沿行移动基址，再加列偏移。到这里，结果的定义已经完整，程序还没有指定哪一个 lane 持有第 34 项。

按 [`tl.load` 的约定](https://triton-lang.org/main/python-api/generated/triton.language.load.html)，掩码为假时不读取该地址，由这里的 `other` 提供 0。若改成先无条件读取再挑出 0，就得另外证明多读的地址都可读，读取没有可观察的副作用，也不会引入数据竞争。一般的尾块可能连对应的存储都没有。

这次即使只有两列有效，输入仍有完整的 1024 项，调用期间也没有其他线程写它。只观察结果和输入是否被改动，可能分不出这两种实现。核对第 34 项可以抓住填充值错误，无法证明某条加载指令没有执行。

## 从线程布局推导读写两端的 warp 与 lane 编号 {#从分布参数推导读写两端的线程编号}

在 [TTGIR](../../../../../examples/mlir/research/results/normal.ttgir) 里，沿 `tt.load` 的结果走向 `tt.store`，中间出现了 `ttg.convert_layout`。两端的张量形状和元素类型完全一样，变化集中在下面四项。

| 分布参数，轴序为 $(i,j)$ | 读取 | 写入 |
|---|---|---|
| 每线程在一个基本块内的形状 | $4\times1$ | $1\times4$ |
| 每个 warp 的线程排列 | $8\times4$ | $4\times8$ |
| 每个线程块的 warp 排列 | $1\times4$ | $4\times1$ |
| 编号先变化的轴 | $i$ | $j$ |

读取时，一个 lane 在行方向负责连续四项。八组覆盖 32 行，四列要用掉 $8\times4=32$ 个 lane。一个 warp 因而先覆盖 $32\times4$。四个 warp 覆盖 16 列，余下 16 列复用相同的线程，另占寄存器位置。故每线程总计八项。写出时把这套推理的两个轴交换。

$$
\begin{aligned}
L_r &=\lfloor i/4\rfloor + 8(j\bmod 4),&
W_r &=\lfloor j/4\rfloor\bmod 4,\\
L_w &=\lfloor j/4\rfloor + 8(i\bmod 4),&
W_w &=\lfloor i/4\rfloor\bmod 4.
\end{aligned}
$$

<Owners />

在 $(1,2)$，读者是 warp 0 的 lane 16，写者是同一 warp 的 lane 8。若只查这一项，可能会设计一组 warp 内交换。换到 $(0,4)$，读者是 warp 1 的 lane 0，写者却是 warp 0 的 lane 1。同一 warp 内重排无法把值送到另一个 warp。[实际 PTX](../../../../../examples/mlir/research/results/normal.ptx) 里能看到共享内存写入、`bar.sync` 和共享内存读取。

`convert_layout` 前后，每个 $(i,j)$ 的值都保持不变。把这个操作直接擦掉，两端类型都接不上。若让读写从一开始就采用同一分布，则有可能产生一个无需交换也能正确转置的程序。[第 68 章](./experiment.md)会在同一个设备上运行这两种选择。
