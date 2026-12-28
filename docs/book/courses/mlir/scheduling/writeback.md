---
title: 从并行张量结果追到缓冲区写回
description: 对照两份 One-Shot 输出，解释整表复制、同址回写、私有数据与同步的不同职责。
keywords: 并行缓冲化、One-Shot Bufferize、私有化、shared_outs、memref.subview、同步
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 从并行张量结果追到缓冲区写回

既然每个执行者独占一块，为什么 [`@both` 的缓冲化结果](../../../../../examples/mlir/tensor-compiler/scheduling/results/workers-buf.mlir)在 `scf.forall` 之前还要复制整张矩阵？

先看分配之间的数据流。以下沿用这份记录里的名字，删掉尺寸计算。

```mlir
memref.copy %arg2, %alloc ...
linalg.matmul ... outs(%alloc ...)
memref.copy %alloc, %alloc_14 ...
scf.forall ... {
  // 取 %alloc_14 的一部分，加偏置
}
return %alloc, %alloc_14 ...
```

## 两份同时可见的值需要两份存储

第一次复制给乘法准备初值。`%arg2` 是入口 D，不能由这次调用改写。乘法完成后，`%alloc` 里的 C 是第一个返回值。若所有人都在 `%alloc` 上原地加偏置，确实没有两人同时写同一格，却会把调用者需要的 C 改成 Z。

第二次复制给 Z 准备可写的初始内容。`%alloc_14` 在所有执行者之间共享，每个人只更新属于自己的区域。再向下看 `@last`。调用者只要 Z，在本次生成的程序里，`%alloc` 计算完 C 就继续作为 Z 的存储。这里去掉了整表复制，执行者的分工并没有改变。

## 一条回写是否真的移动了数据

沿 `@both` 的一位执行者继续看。它从 `%alloc_14` 取 `%subview_16`，`linalg.generic` 直接更新这块视图。到了原本要提交补丁的位置，IR 又从 `%alloc_14` 取 `%subview_17`，生成一条 `memref.copy`。

把两条视图的来源、偏移、长度和步长并排对照。它们是同一个基址上的同一片位置。逐格写回自己不会改变数据。规范化可以继续简化这种代码。若只凭这一阶段的操作数目推断每个块都发生了一次额外的物理搬运，就混淆了表示中的回写与最终调用。

程序中还有一种不同的复制。按照 [`scf.forall` 对捕获张量的约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L320-L333)，未声明共享的外部张量若在体内有会缓冲化为写入的使用，需要给执行者私有的状态，避免它的更新泄露给别的执行者。只读偏置无需因为被多个执行者使用就复制。循环前为了同时交付 C 与 Z 而分配的第二张表，也没有为每个执行者单独分一张。

## CPU 结果能确认到哪一步

[运行脚本](../../../../../examples/mlir/tensor-compiler/scheduling/runtime.py)在缓冲化后用 `--scf-forall-to-for` 生成串行循环，再处理所有权，将 Linalg 降为循环，最后转换到 LLVM。它确实执行了切片、偏置和写回。[调用记录](../../../../../examples/mlir/tensor-compiler/scheduling/results/calls.txt)包含空归约、非连续输入、尾块与跨调用保留。

把执行者串行枚举，不能检测真实并发中是否缺了一次等待。这里的并行合法性来自前面针对所有块的读写证明和操作约定。将来把这些迭代映射到设备，还要看实际共享存储、同步范围和完成条件。

我们已经见过四种不同的操作安排。串行分块传递整个结果张量，融合改变计算位置，并行归约合并贡献，并行切片组装不同位置。下一章换一个观察角度。究竟是谁选中了要改写的操作，又怎样把一次改写的结果交给下一次？
