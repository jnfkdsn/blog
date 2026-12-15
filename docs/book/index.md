---
prev: false
next: false
---

# 编译器教材

同一个函数里，两个 x 可以指向不同的声明。即使指向同一条声明，执行时也可能沿不同的路带来不同的值。两门课从这两个选择出发，一路读到处理器实际执行的代码。

## 想从源文件写出一个前端

从[传统编译原理](./courses/traditional-compiler/index.md)开始。第 2–4 章研究记号、语法分析和分析表。第 5 章用相互递归、赋值和返回检查解释静态语义。第 6、7 章把执行顺序和定义写到图上。

## 想读懂和构造一段 MLIR

从 [MLIR 与多层中间表示](./courses/mlir/index.md)开始。已经熟悉语法树和控制流图，可以直接读。需要补充背景时，先看[名字解析](./courses/traditional-compiler/frontend/names-and-types.md)、[控制流图](./courses/traditional-compiler/control-flow/expressions.md)和 [SSA](./courses/traditional-compiler/control-flow/ssa.md)。

两门课在[从文件到 CPU](./courses/mlir/representation/source-to-cpu.md)会合。每一篇都有回到本课目录的入口，页面底部可沿章节顺序继续。

[课程索引](./courses/index.md)　[编译器专题](../notes/compile/index.md)
