---
title: MiniTensor 独立实践 · 定位一次错误编译
description: 修复一份能完成构建却给出错误结果的 CPU 编译器，为自己的修改设计独立反例。
outline: [2, 3]
---

# MiniTensor 独立实践 · 定位一次错误编译

一位开发者希望不同的表达式在安全时可以使用同一份内部存储。他保留了原来的调用接口，提交了一份[新的放置实现](./Placement.cpp)。它能构建，也能编译 [request.mlir](./request.mlir)。使用者却报告，第二项结果有时不对。

你的任务是接手这份编译器。找到第一个失效的判断，保留有依据的复用，为没有见过的图给出一条可靠的实现。无需扩展算子集，也不需要修改外部调用协议。请保存自己的修改，后续可以在同一套程序上继续做开发。

[下载完整工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [语言和环境](../README.md) · [基线的降低过程](../LOWERING.md)

保留自己的工程版本。后续可在此基础上做[第二项实践，接入一种新来源](./FRONTEND.md)。

## 建立两份可以对照的工具

先按工程入口构建 `runs/build/mt-opt`。保持 `LLVM` 和 `PATH` 的设置，从 `examples/compiler-architecture/minitensor` 运行。用单独目录构建待修版。

```sh
cmake -S . -B runs/student -G Ninja \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release \
  -DMT_PRACTICE=ON
cmake --build runs/student -j2
python3 mtc.py practice/request.mlir -o runs/control
python3 mtc.py practice/request.mlir --tool runs/student/mt-opt -o runs/fault
python3 run.py runs/control/model.so practice/request.json --check runs/control/graph.json
python3 run.py runs/fault/model.so practice/request.json --check runs/fault/graph.json --trace
```

最后一条命令在起步版本应当报告结果不一致，位置从零编号。若没有复现，先检查两次驱动传入的工具路径、产物目录和输入。重新构建 `mt-opt` 不会更新之前生成的 `model.so`，每次试验请另选新目录。

公开检查给你一个错误表现。它没有告诉你错误最先出现在哪一步。`--trace` 显示的是解释器里的逻辑值，不能据此声称机器代码在同一时刻也产生了这些值。

## 交付一个能被反驳的解释和修复

先缩小[原始输入](./request.json)或图，使一个错误元素就能区分两种实现。记录第一处语义偏离，给出从源图到实际读写的对应关系。若两份 IR 从某处开始不同，先判断那处差异是否已经足以导致错误。合法复用本来就会改变 IR。

在自己的工程里修改实现。可以替换内部表示和算法。至少保留一个能证明安全且确实复用了内部空间的例子，对无法判定的情形可以使用基线。不能靠识别样例、交换固定返回项、跳过核验或完全关闭新功能完成这一项。这里考查的是读写是否正确。现有宿主仍按原始表达式数分配，**复用了地址不自动说明少申请了内存**。

另造一张使用关系不同的合法图，先写下预期，再编译。改变权重或偏置，交换一次返回次序，保留第一轮的全部结果到第二轮结束。试着修改一个结果，再读输入和其他返回项。指出这些观察分别能排除哪类错误。

## 核验范围

```sh
cmake --build runs/student -j2
python3 check.py --tool runs/student/mt-opt --practice
```

检查会重新编译基础程序，再运行实践用例。起步版可能在到达 `request` 之前就被其他图检出。若沿用工具协议，可以用同一驱动测试自己新增的源文件。若重新设计了内部接口，仍需给出能复现相同外部判断的命令。

提交给同伴的材料应当能让他在新目录重现旧错、构建修复、核对新的图，并指出至少一条真正发生的合法复用。公共检查没有判断你的解释是否充分，也不会替你证明任意拓扑都正确。
