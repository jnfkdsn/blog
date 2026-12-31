---
title: bufferization.dealloc 怎样保留仍在使用的分配
description: 推导候选缓冲、所有权条件和保留列表如何共同决定释放与责任交接。
keywords: retain、bufferization.dealloc、运行时别名检查、活跃性、内存释放
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Retain from './Retain.vue'
</script>

# bufferization.dealloc 怎样保留仍在使用的分配

考虑一个块的出口。局部名字 `a` 和 `b` 的最后使用都已经过去。后继块还需要 `r`。如果 `r` 是 `a` 的某个子视图，`a` 就算再也没人按这个名字访问，也不能在这里释放。

```mlir
%next = bufferization.dealloc
    (%a, %b : memref<i32>, memref<i32>)
    if (%ownA, %ownB)
    retain (%r : memref<4xi32>)
```

按[操作定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Bufferization/IR/BufferizationOps.td#L567-L600)，`a` 和 `b` 是候选的基底，两个 `i1` 条件分别表示当前块是否负责它们。`retain` 列出仍要保留的视图。返回值 `next` 也是 `i1`，告诉后续代码本次操作为 `r` 传出了怎样的责任。

## 后继块保留的视图怎样影响释放责任 {#交给后继什么责任}

先让 a 与 b 来自两次不同的分配。若 r 是 a 的子视图，a 所在的分配不能释放。若 `ownA` 为真，当前块的责任要沿着 r 继续传递。若 `ownA` 为假，r 仍可访问，但这里没有释放责任需要转交。

| 对候选 a 的判断 | 现在处理 a | 给 r 的贡献 |
|---|---|---|
| `ownA` 为假 | 不释放 | 假 |
| `ownA` 为真，r 依赖 a 的分配 | 保留 | 真 |
| `ownA` 为真，r 来自别处 | 释放 | 假 |

<Retain />

让 b 也参与判断。r 的新责任值是每项贡献的逻辑或。换言之，只收集与 r 同源的候选条件，再将它们取或。没有匹配项就传出假。若同时保留多个视图，每个保留项都有自己的返回位。即使其中两项都为真，也不能据此断言有两块不同的分配。

## 究竟执行哪一次释放

[生成的辅助函数](../../../../../examples/mlir/tensor-compiler/buffers/results/owned.mlir)还要为每个候选产生一个就地释放的条件。把第 i 项的基底记成 $B_i$，责任条件记成 $c_i$，保留项的基底记成 $R_j$。看里面的两层比较。

1. 逐个比较 $B_i$ 和 $R_j$。相等时用 `arith.ori` 更新保留项的责任。同时用 `arith.andi` 累计是否与所有保留项都不同。
2. 再将 $B_i$ 与排在前面的候选逐个比较。只要前面出现过同一基底，就不再从这一项发出释放。最后还要与本项的 $c_i$ 取逻辑与。

因此，这段实现发出的第 i 个释放条件是

$$
c_i\ \land\
\bigwedge_j (B_i\ne R_j)\ \land\
\bigwedge_{k<i}(B_i\ne B_k).
$$

在 `@probe` 中两个返回值的候选条件都为真，保留列表为空。若两次基底相同，只有第一项会触发释放。实际的 C 和 Z 各有自己的分配，两项都要释放。

这里不能把传给保留项的逻辑或直接当作本地的释放条件。纸上设两项同址，条件按顺序为假、真，且没有保留项。代入公式，第一项条件为假，第二项被前项挡住。仅凭这个辅助函数无法推出任意条件排列都会释放一次。分析实际程序还须核对生成方送来了哪些候选与条件。

n 个候选与 m 个保留项最多比较 $nm+n(n-1)/2$ 对。许多检查可以消掉。例如只有一个新分配，它自身就是唯一的保留项。无需在运行时比较地址，也无需先释放再复制。把真传到下一块就行。这正是下一节分支中出现的情形。
