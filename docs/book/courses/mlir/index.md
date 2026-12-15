---
area: 语言与编译
order: 30
description: 从一条操作读懂多层 IR，用 C++ 构造两种控制流，编译到 CPU。
---

# MLIR 与多层中间表示

读到 `%c = linalg.matmul …`，能认出这里在做矩阵乘法。若把它展开为循环，就能逐项追查谁读了哪个地址。想写一个只交换循环次序的变换，希望看见循环。想把小块矩阵乘法交给专用指令，又希望一眼认出那块计算。MLIR 允许我们把两者留在同一段程序里。

第一组章节先从读懂这种表示走到自己构造它。前四章需要知道什么是函数、分支和循环。还不熟悉控制流图，可以先读[从表达式到控制流图](../traditional-compiler/control-flow/expressions.md)。第八章接着[传统课的语法树](../traditional-compiler/control-flow/from-tree.md)来写生成器。

<!-- chapters -->

## 读懂并构造一段 IR

- [第 1 章　同一段程序的几种表示](./representation/representations.md)　外层写出了循环，为什么还留着矩阵乘法。
- [第 2 章　从文本到对象](./representation/ir-model.md)　从加法的两个输入位置找到定义，再把程序换种格式打印。
- [第 3 章　从类型到第一次构造](./representation/building-ir.md)　从函数签名建起入口块，在 C++ 里写下加法和返回。
- [第 4 章　SSA 与块参数](./representation/values-ssa.md)　让不同的边把原值和新值交给同一个出口。
- [第 5 章　区域怎样产生结果](./representation/region-results.md)　把两侧装进一次选择，再追踪展开后的结果和调用。
- [第 6 章　循环携带的值](./representation/loop-carried-values.md)　从读完前几项时的和，追到第一章那张分块的矩阵。
- [第 7 章　符号与隔离](./representation/symbols.md)　从 Operation 的通用结构出发，区分包含、使用、执行和符号引用，再看隔离边界。

<!-- chapter 8 从一棵语法树构造 IR -->

- [第 8 章 · 1　从一棵语法树构造 IR](./representation/from-tree.md)　让生成器决定在哪个块继续，下一次读变量时引用谁。
- [第 8 章 · 2　让提前返回穿过嵌套的区域](./representation/structured.md)　将尚未生成的语句交给能到达它们的分支，沿着两层选择推演构造器的递归。
- [第 8 章 · 3　从源文件一直走到 CPU](./representation/source-to-cpu.md)　从两个同名的 x 追到 LLVM 的 φ，再用一次只改变调用记录的错误检验整条路径。

<!-- /chapters -->

[随文工程](../../../../examples/mlir/first/README.md)包含构造程序、输入和输出。把一处赋值改为局部声明，观察生成器把哪个值交给后面的调用。再对照[词法作用域和求值](../programming-languages/evaluation.md)，就能把选择声明与选择路径这两步分开。

## 后续与补读

第一个单元到第八章结束。接下来的第九章《第一次修改和测试》尚未成文。课程还会进入改写与管线、方言与接口、转换、张量和存储以及目标代码生成。[全书目录](../../compiler/curriculum.md#_3-编译器构造与目标后端)列出了详细分章。

要查一种机制，可以直接看[内存与效果](../../../notes/compile/mlir/core/effects.md)、[条件循环](../../../notes/compile/mlir/dialects/scf/while.md)或[方言索引](../../../notes/compile/mlir/dialects/index.md)。已有的[专题补读目录](../../../notes/compile/mlir/chapter_plan.md)另有顺序。
