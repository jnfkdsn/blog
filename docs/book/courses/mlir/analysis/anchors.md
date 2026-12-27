---
title: DataFlowSolver 的状态、锚点与程序点
description: 给一条按位与定位三类状态，沿求解器的初始化与队列找到分析的分工。
keywords: 数据流求解器、常量传播、DataFlowSolver、DataFlowAnalysis、LatticeAnchor、ProgramPoint、AnalysisState、Executable、SparseConstantPropagation
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import SolverMap from './SolverMap.vue'
</script>

# DataFlowSolver 的状态、锚点与程序点

设编译器正在看 `%low = arith.andi %t, %mask : i32`。仅为了判断这条操作能看到什么，已经有三种不同的查询。

- 这个块可能执行吗？
- `%t` 是不是一个已知常量？
- `%t` 的低四位是否保证为零？

最后两个问题问的是同一个值。步长 16 时，`%t` 可以是 32 或 48，常量分析已经不能给出一个数，整除性分析仍能给出保证。若每个值只有一个地方存放“它的分析结果”，两个回答就会互相覆盖。

## 状态表的一项怎样定位

[`DataFlowSolver::getOrCreateState`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlowFramework.h#L639-L660)先用锚点（anchor）找到一组状态，再用具体的状态类型找到其中一项。可以把下表看成求解过程中的几条记录。

| 锚点 | 状态类型 | 可能的内容 |
| --- | --- | --- |
| 值 `%t` | `Lattice<ConstantValue>` | 不再是一个常量 |
| 值 `%t` | `Lattice<Fact>` | 低四位为零 |
| `^head` 入口的程序点 | `Executable` | 可能执行 |
| 从入口块到 `^head` 的边 | `Executable` | 可能执行 |

**锚点**指出事实附着在哪里。值、程序点以及登记的其他对象都可以作锚点。**程序点**（`ProgramPoint`）标出 IR 中的具体位置，例如某个块的开头、某条操作之后。它还用来标明重新访问时应该从哪里继续。

这两个用法很容易混淆。`%t` 的整除性存在值上。它变化时，要重新访问的是使用 `%t` 的那条 `andi`。前向稀疏分析用 `andi` **之后**的程序点表示这项工作，处理时再通过 `getPrevOp()` 取回这条操作。因此状态的存放位置和队列里写的位置可以不同。

## 三份分析共用一个队列

[随书工具的 `collect`](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)中有这样的次序。省略了实验用观察者。

```cpp
DataFlowSolver solver(config);
solver.load<dataflow::DeadCodeAnalysis>();
solver.load<dataflow::SparseConstantPropagation>();
solver.load<Forward>();
if (failed(solver.initializeAndRun(module))) return failure();
```

`load` 构造并登记分析。接下来的 `initializeAndRun` 才启动它们。这里尤其不能把三行 `load` 读成先把死代码删光，再把常量折叠完，最后运行自己的 Pass。

<SolverMap />

`DeadCodeAnalysis` 维护可执行的块、边以及到达某些位置的前驱。处理条件分支时，它要知道条件能否确定，因此会读取稀疏常量传播的状态。常量传播在合并一个块参数时又只想接收可执行边的贡献。`Forward` 和常量传播走的是同一套稀疏控制流，但给值记录另一种性质。这里的 `Forward` 没有把自己的答案再交给分支分析。

在[分支分析](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L340-L380)里，若所需的常量状态尚未初始化，就先等待。若所需的状态都已到达，只是无法选出唯一后继，便保守地标记所有候选。后者一旦被纳入，本轮求解不会因为随后来了一个更方便的答案就随意撤销它。

## 谁启动第一次访问

[前向稀疏基类](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L52-L103)从顶层递归进入区域，给块的可执行性登记订阅，尝试访问块和其中的操作。此时有的块已经可执行，有的还没有。新块后来变为可执行时，[`Executable::onUpdate`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L44-L68)能把块以及块内的操作安排给订阅它的分析。

[求解器的主循环](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlowFramework.cpp#L107-L147)在各分析初始化后从队首取出一对对象，程序点和分析实例，调用相应的 `visit`。访问能再引起状态变化，队尾于是多出新的工作。求解成功返回时，登记的工作已经处理完。若某个使用者根本没有登记，队列同样可能为空。下一节先把生产事实的代码写出来，再沿一次通知去查使用者。
