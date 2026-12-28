---
title: 用 C、C++ 与 Python 驱动同一项变换
description: 对齐三个编辑器的输入、插入位置和管线根，划清工具接口与生成代码调用约定的边界。
keywords: C API、PassManager、Pass 管线、Python 脚本、跨语言调用
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

# 用 C、C++ 与 Python 驱动同一项变换

三个程序最后都能打印一个返回 25 的函数。若某一个程序直接把返回操作的输入改成 25，它也能做到这一点。怎样确认三个程序做了约定的编辑？

## 选择能看出差别的中间位置

在第一次运行折叠之前停下。输入中有 17 和 7。改接之后，沿 `return` 找到 `arith.addi`，它的左输入仍是原来的 17，右输入来自新常量 8。检查这两条边，比统计程序里有几个常量更有把握。

| 入口 | 找到这次使用 | 新定义出现在哪里 | 折叠前还留着 7 吗 |
|---|---|---|---|
| [C](../../../../../examples/mlir/tools/edit.c) | 在首个函数的首块按操作名查找 | 创建后转交给块 | 留着，使用已经移走 |
| [C++](../../../../../examples/mlir/tools/edit.cpp) | 按符号找 `lookup`，在入口块按类型取加法 | `OpBuilder b(add)` 插在加法之前 | 留着 |
| [Python](../../../../../examples/mlir/tools/edit.py) | 在固定的块中按位置取，再核操作名 | 在插入点构造，取出后重新插入 | 检查用途后删除 |

这里有意使用很小的[固定输入](../../../../../examples/mlir/tools/results/expanded.mlir)。加一个无关函数或在块头多放一个常量，这三种定位办法的适用范围就不同了。若做可复用的编辑器，可以反过来从符号和签名确定入口，从返回值追唯一的定义，再查它是否正好是希望修改的二元运算。若有多条返回路径，要定义清楚修改哪几处。

## 管线运行在哪个对象上

C++ 入口的 `PassManager pm(&ctx)` 使用默认锚点 [`any`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Pass/PassManager.h)。它添加 `createCanonicalizerPass()`，到 `pm.run(*m)` 才选定这次运行的实际根是模块。C 入口先创建管理器，再用下面的形式解析文本。这里只摘出驱动顺序，程序还检查各次返回状态。

```c
mlirParsePassPipeline(mlirPassManagerGetAsOpPassManager(pm),
                      S("builtin.module(canonicalize)"), chunk, stderr);
mlirPassManagerRunOnOp(pm, top);
```

第一步[把解析出的管线交给管理器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/CAPI/IR/Pass.cpp)，锚点明确限定为 `builtin.module`。此时还需要能从名字找到 Pass。比如 C 程序在这之前调用了 `mlirRegisterTransformsPasses()`。第二步需要把管理器交给符合锚点要求的操作。Python 的 `PassManager.parse(...).run(m.operation)` 同样经过管线解析与运行两个阶段。若名字根本无法解析，就算改对了模块里的所有常量，Pass 也不会开始执行。

[核对程序](../../../../../examples/mlir/tools/check.py)比较三条路径经清理后的完整模块文本，再把其中一份交给 LLVM 转换和 JIT，取得返回值 25。固定版本和固定打印方式让文本比较有用。跨版本时，SSA 重编号或类型打印变化就可能使这种比较失败。还要回到原先关心的边和结果。

## 最后一次跨语言调用

C 编辑器的 `MlirModule` 代表编译器内存中的程序。运行生成的 `lookup()` 时，调用者无需知道模块里有几条操作，只需遵守目标代码的函数签名与调用约定。[矩阵宿主实验](../buffers/host.md)的描述符也属于后一种约定。这两处都可以出现 C 函数，接收的对象与管理的寿命完全不同。

现在再多跨一步，把编辑器和编译器放进两个进程。接收方没有发送方的上下文、对象地址和已注册组件。它拿到文件后，需要从里面重建哪些信息？
