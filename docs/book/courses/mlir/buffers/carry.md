---
title: 循环携带的缓冲与释放责任
description: 用循环不变式确定零次、一次和多次迭代的释放点，推导累计分配数与存活峰值。
keywords: scf.for、iter_args、活跃区间、峰值、循环不变式、内存泄漏
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Carry from './Carry.vue'
</script>

# 循环携带的缓冲与释放责任

[`@carry`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/owner.mlir) 每轮申请四格，把上一轮首项加一，写入新缓冲的首项。其余三格从来不读。循环结束后返回最后读到的整数。特意让每轮都分配，这样在同一个循环体里，第一轮借来的对象与后面各轮自己创建的对象就需要不同的处理。

## 循环入口的缓冲区与所有权标志 {#第-i-轮入口的两个携带量}

把第 i 次产生的新分配记作 $P_i$，从 1 开始编号。在已经完成 i 轮、尚未决定是否继续的地方，维持以下断言。

- $i=0$ 时，`prev` 是 X，`own` 为假。没有需要本函数释放的分配。
- $i>0$ 时，`prev` 是 $P_i$，`own` 为真。此前产生的其他分配都已归还。
- 两种情况下，首格都是 X 的首格加 i，按 `i32` 计算。

若还要执行一轮，先申请 $P_{i+1}$。读取 `prev[0]`、完成加一、写入新对象之后，`prev` 在这一轮的任务已经结束。仅当 `own` 为真才释放它。这样到 `scf.yield` 时，新对象成为唯一待释放的分配，交出它和真，断言对 $i+1$ 仍然成立。

<Carry />

## 循环退出时怎样判断释放责任 {#退出时还要再判断一次}

[实际循环](../../../../../examples/mlir/tensor-compiler/buffers/results/release.mlir) 的头部带着 `iter_args(%arg3 = %arg0, %arg4 = %false)`。循环体用 `%arg4` 控制释放。循环后还有一个 `scf.if %0#1`，依据最终携带的那一位决定是否释放最后的缓冲。把两处都改成无条件释放，会分别在第一轮和零轮出错。只保留循环体中的检查，则所有正轮数的运行都会漏掉最后一次分配。

若执行 n 轮，累计申请 n 次。第一轮只有一块内部对象，以后每轮在新对象已分配、旧对象尚未释放的短暂时段有两块，故峰值为 $\min(n,2)$。[运行记录](../../../../../examples/mlir/tensor-compiler/buffers/results/lifetime.txt)中 5 轮与 13 轮的峰值都是 2，退出时都是 0。

[计数器](../../../../../examples/mlir/tensor-compiler/buffers/counter.c)在链接时包住这份共享对象所引用的 `malloc` 与 `free`，用单线程的小表核对分配基址。它能在本实验中区分累计次数、峰值与未释放数。它没有统计解释器与其他动态库的全部内存，也不能只靠一个最终为零的计数证明没有过早释放。释放时机的依据仍是上面的不变式。
