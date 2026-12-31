---
title: 分块循环如何把一处复制放大为四次 memrefCopy 调用
description: 沿分块前后的初值和局部累加器，逐块核对 memrefCopy 的来源、次数与元素数。
keywords: memrefCopy、静态与动态计数、拷贝、缓冲化、融合代价、证据边界
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import CopySites from './CopySites.vue'
</script>

# 分块循环如何把一处复制放大为四次 memrefCopy 调用

<span id="从一次静态复制到四次运行时调用"></span>

再看 [`@product` 的分块融合版本](../../../../../examples/mlir/tensor-compiler/scheduling/results/product.mlir)。四块输出已经证明能拼回正确答案。若问这份调度有没有消除中间矩阵，得先说明在找哪一份矩阵。

## 完整乘积消失，完整初值还在

在[输入](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir)里，`linalg.fill` 产生全 5 的初值矩阵，`linalg.matmul` 从它出发累加，乘二再读取乘积。原始版本可以将初值放进一块可写存储，让整矩阵乘法在那里直接累加。

融合后，乘法已经移到块内，`fill` 仍留在循环外。到[缓冲化结果](../../../../../examples/mlir/tensor-compiler/scheduling/results/product-buf.mlir)中，沿乘法的 `outs` 反查。以简化的名字表示这一段。

```mlir
%initial = memref.subview %full[%r,%c] [%h,%w] [1,1] ...
%local = memref.alloc(%h, %w) ...
memref.copy %initial, %local ...
linalg.matmul ... outs(%local ...)
```

这一次分配给了乘法一块局部可写的存储。它要做的第一件事是累加，不能从未初始化的数开始。于是从全 5 的表上切出对应视图，先把值复制过来。该选择在这份输出上很清楚。数学上也可以在每个块内直接填入 5，不能把这次复制说成实现这一公式的必要开销。

## 沿循环计算偏移

整张表每行五项，块的起点 $(r,c)$ 在表中的元素偏移为 $5r+c$。一次经过这条 `memref.copy` 的程序位置，究竟会搬哪一块？

<CopySites />

[实验的包装函数](../../../../../examples/mlir/tensor-compiler/scheduling/trace.c)拦截这个目标文件对 `memrefCopy` 的调用，读取源、目标描述符，记录源偏移与尺寸，按源步长检查每项是不是 5，再转调真实运行库。它只在指定的单线程调用期间记录。三组不同输入都得到[同一条序列](../../../../../examples/mlir/tensor-compiler/scheduling/results/copies.txt)。

| 块起点 | 源偏移 | 形状 |
|---|---:|---|
| $(0,0)$ | 0 | 2×3 |
| $(0,3)$ | 3 | 2×2 |
| $(2,0)$ | 10 | 1×3 |
| $(2,3)$ | 13 | 1×2 |

第一块的六项是偏移 0、1、2、5、6、7，不能从起点连续读六个数。局部矩阵与来源的行距不同，这也解释了为什么运行库需要描述符。

## 计数能支持多大的结论

这一条针对初值的静态复制，运行了四次，共传递 $6+4+3+2=15$ 个 i32 元素。原版每次调用函数观察到零次 `memrefCopy`。不能把 15 乘以 4 字节当成 CPU 与主存之间的总流量。这里没有测缓存行填充、回写，也没有覆盖循环里其他读写，甚至别的复制还有可能走 `llvm.memcpy`。

现在可以提出一个可检验的改动。若把初值的产生也移到局部，哪些调用会消失？仍有多少次分配？若改由调用者提供一张任意初值矩阵 D，直接在当地填入常量的想法就不成立了。下一节回到真正带 D 的两个函数，保持调用者不变，拆开比较每一步的影响。
