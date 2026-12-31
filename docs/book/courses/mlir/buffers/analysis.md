---
title: One-Shot 怎样为操作数选择缓冲
description: 从可能别名集合追踪读写干扰，读懂原地标记、等价关系和冲突诊断。
keywords: One-Shot Bufferization、别名集合、缓冲等价、isInPlace、分析次序、test-analysis-only、print-conflicts
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# One-Shot 怎样为操作数选择缓冲

一条操作有两个输入和一个目的张量。分析打印 `["true","true","false"]`。这三个位置分别对应三个**操作数的使用点**。最后一个 `false` 才是这次计算要为目的张量另找空间的信号。前两个 `true` 不表示输入会被覆盖。

## 缓冲区别名关系与等价关系 {#分析保存的两种关系}

先给每个张量值单独记一个名字。有的操作会把几个名字联系起来。`extract_slice` 可以给出原表的一部分。`insert` 原地实现后，新结果会对应原表的整个视图。两者对于后续分析的意义不同。

**可能别名**要求保守地考虑共享存储的影响。A 可能与 B 重叠，B 可能与 C 重叠，不代表 A 一定与 C 重叠。把它们并入同一集合，方便收集需要检查的读写，代价是要考虑一些最终可以排除的组合。

**缓冲等价**提供了更强的依据。本节的典型情形是两个张量值在缓冲化后使用完全相同的视图，坐标一一对应。即使引用等价，写前写后仍然可以代表不同的张量值。反过来，两份内容相同的独立副本也不因此就能当成同一缓冲。

## 从原地候选到读写冲突检查 {#试着接受一条复用关系}

分析从操作的缓冲化接口查询三个信息。哪些操作数需要读取，原地实现会写哪些操作数，以及哪些结果可能沿用它们的存储。假设现在考虑 `Y = update(X)` 中对 X 的这一次使用。

1. 找到 X 与候选结果 Y 已经联系起来的别名。试想把两边接通之后，一边的写是否能碰到另一边不可写的对象。
2. 收集可能受影响的读和原地写。例如一边有旧版本的读，另一边有通过 Y 的更新。还要把本次使用自己可能引入的写算进去。
3. 对潜在的写后读，检查所需的定义、区域、先后关系以及操作能证明的例外。无法排除干扰时放弃这次复用。

[判定入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L988-L1007)把不可写与读写干扰并列检查。接受一次复用后，[后面的候选](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L1134-L1186)要在新的关系上继续判断。分析也会处理必须原地实现的使用点。这里没有枚举所有合法分配，再比较它们的总代价。

## 从一次诊断反查原程序

在[随书工程](../../../../../examples/mlir/tensor-compiler/buffers/README.md)目录运行

```sh
mlir-opt ../structured/results/structured.mlir \
  '--one-shot-bufferize=bufferize-function-boundaries test-analysis-only print-conflicts'
```

先找 `@both` 函数。对照[记录](../../../../../examples/mlir/tensor-compiler/buffers/results/analysis.mlir)时只在同一次运行里按编号配对。脚本对编号按首次出现排序。记录中还附了调用方 `@probe`。

| 标记 | 先回到哪个对象看 |
|---|---|
| `NOT-WRITABLE: bbArg 2` | 入口的第 2 号参数 D，编号从 0 开始 |
| `DEF: result 0` | 矩阵乘法的第 0 号结果 C |
| `CONFL-WRITE: 1` | 偏置操作的第 1 号操作数，正是 C |
| `READ: 0` | `return` 的第 0 号操作数，调用者还要 C |

`test-analysis-only` 保留张量程序，给操作附上诊断。去掉它和 `print-conflicts` 后，才会看到[实际改写](../../../../../examples/mlir/tensor-compiler/buffers/results/buffers.mlir)。[默认的冲突处理](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/IR/BufferizableOpInterface.cpp#L204-L252)可为某个操作数或结果准备独立存储。下一节会遇到一次意外的选择，标成 `false` 的地方连写操作都没有。
