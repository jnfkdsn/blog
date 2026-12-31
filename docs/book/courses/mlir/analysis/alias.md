---
title: 两次加载之间的别名与地址重叠
description: 让同一个函数接收两个不同缓冲区或同一缓冲区，观察复用旧值会改变哪次返回。
keywords: AliasAnalysis、MustAlias、MayAlias、NoAlias、PartialAlias、memref.load、内存依赖
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import AliasCall from './AliasCall.vue'
</script>

# 两次加载之间的别名与地址重叠

一项改写准备把第二次读取的 `%b` 换成第一次读出的 `%a`。两个值都是 i32，第一条读取也严格支配第二条。先看它们中间做了什么。

```mlir
func.func @args(%p: memref<2xi32>, %q: memref<2xi32>, %v: i32) -> i32 {
  %i = arith.constant 0 : index
  %a = memref.load %p[%i] : memref<2xi32>
  memref.store %v, %q[%i] : memref<2xi32>
  %b = memref.load %p[%i] : memref<2xi32>
  %s = arith.addi %a, %b : i32
  return %s : i32
}
```

假定缓冲区有效，初始 `p[0] = 3`，写入值为 9。下面两次调用只改变一个实参，函数体完全一样。

<AliasCall />

[调用代码](../../../../../examples/mlir/scalar-compiler/analysis/check.py)在 `queries` 中分配两块存储，第一次传 `p,q`，第二次传 `p,p`。[CPU 分别返回 6 和 12](../../../../../examples/mlir/scalar-compiler/analysis/results/execution.txt)。两次读取的地址一直相同。发生变化的是，中间那次写入有没有碰到这个地址。

## SSA 值、访问位置与内存内容分别怎样判等 {#把三种相同分开}

**同一个 SSA 值**。两条 load 的基址都来自 `%p`，下标都来自 `%i`。那次 store 不会把 `%p` 的定义换掉。

**同一个访问位置**。一次动态执行中，取缓冲区的起点、偏移、步长和下标才能确定元素位置。本例是连续的两个 i32，设第一个元素的字节地址为 $P$，下标 $i$ 的访问覆盖 $[P+4i,P+4i+4)$。将中间写入改成 `p[1]`，就算基址完全相同，两个字节区间也不再重叠。

**同一个内容**。即使写入重叠，也可能写回原值。例如写入 3，两个加数还是 3。可是输入允许 9，一次偶然相等不足以替整个函数证明改写。

## AliasAnalysis 的四种回答

[查询接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/AliasAnalysis.h)接收两个 `Value`。`NoAlias` 排除别名，`MayAlias` 保留相交的可能，`PartialAlias` 表达已知的部分重叠，`MustAlias` 表达必然别名。一次查询的范围取决于交进去的对象。这里交的是两条操作的 memref 操作数，没有把两个下标连同元素大小也传进去。

让 [`--course-memory`](../../../../../examples/mlir/scalar-compiler/analysis/Queries.cpp) 查询[四个版本](../../../../../examples/mlir/scalar-compiler/analysis/inputs/loads.mlir)。表中前两列结论来自[工具输出](../../../../../examples/mlir/scalar-compiler/analysis/results/memory.txt)，最后一列额外用了程序中的下标和分配信息。

| 中间的写 | 两次读的 memref | 读和写的 memref | 写能改变读到的元素吗 |
| --- | --- | --- | --- |
| `same` 写 `p[0]` | MustAlias | MustAlias | 能 |
| `other_index` 写 `p[1]` | MustAlias | MustAlias | 不能 |
| `args` 写 `q[0]` | MustAlias | MayAlias | 取决于调用 |
| `fresh` 写另一块独立分配 | MustAlias | NoAlias | 不能 |

`same` 与 `other_index` 得到了完全相同的别名回答。分辨这两行，必须把问题从“这两个 memref 是否别名”推进到“这两次访问的范围是否相交”。再往前一步，若读取之间还夹着调用或条件区域，甚至未必能直接指出哪条 store 是候选。
