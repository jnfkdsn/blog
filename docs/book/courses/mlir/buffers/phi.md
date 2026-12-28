---
title: LLVM 方言的块参数如何翻译成 PHI
description: 跟踪两个循环状态在控制流边上的对应关系，说明为什么翻译器先建立 PHI，再补齐来值。
keywords: LLVM IR、PHI、ModuleTranslation、块参数、回边、SSA
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# LLVM 方言的块参数如何翻译成 PHI

## 同一条回边上的两项传递

第 42 章的 [`@cover`](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar-cf.mlir)在循环头接收两个参数。入口传 $(0,0)$，循环体传 $(i+4,s+w)$。LLVM 方言仍使用 MLIR 的块参数和分支实参。翻译成 LLVM IR 后，分支只保留去处，哪个前驱送来了哪个值，写在目的块的 PHI 上。

```llvm
2:
  %3 = phi i64 [ %11, %6 ], [ 0, %1 ]
  %4 = phi i64 [ %10, %6 ], [ 0, %1 ]
  %5 = icmp slt i64 %3, %0
  br i1 %5, label %6, label %12
```

在[完整函数](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar.ll)中，`%1` 是入口块，`%6` 是循环体。看第一对方括号的第二项就能找到回边来源。顺着第一项去查定义，`%11` 是 i 加四，`%10` 是 s 加本轮宽度。虽然 `%10` 先算出来，它要送到第二个 PHI。配对依据是边上传参的位置。

取上界 10，最后一次从块 6 回到块 2 时，`%11` 为 12、`%10` 为 10。两个 PHI 都选来自同一前驱的值。比较失败，出口返回 `%4`。不能把两个 PHI 看成先更新 i，再用更新过的 i 重算 s 的顺序赋值。

## 翻译循环时先有哪一个定义

如果逐行翻译，刚处理到块 2，块 6 产生的 `%11` 和 `%10` 都还不存在。反过来先处理块 6，它又要使用块 2 的两个参数。这个依赖环该怎样建立？

[块翻译](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp#L950-L988)会先按参数类型为非入口块创建 PHI，登记参数到 LLVM 值的对应关系。翻译循环体时就能引用这些 PHI。等块与指令都建立后，再沿各条前驱边寻找相应的分支实参，[补齐来值与前驱块](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp#L811-L838)。函数入口参数另有实参来源，直接对应函数参数。

## 矩阵乘加与偏置的五个循环头

在[`@both` 的 LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll)中找到 `%93`、`%97`、`%101`，它们分别推进 i、j、k。偏置加法另有两个循环头，使用 `%172`、`%176`。这里是两组共五个循环，最大嵌套深度为三。没有某个专门表示 C 的归约 PHI，原因在[上一章的 CFG](./control.md)里已经能看见。翻译保存了已有的状态传递方式，没有重新决定部分和放在内存还是寄存器中。
