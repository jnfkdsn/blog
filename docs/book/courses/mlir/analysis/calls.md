---
title: 直接调用、外部声明与间接调用的返回值
description: 从实参进入函数体再由返回操作回到调用点，检查未知目标和关闭跨过程分析时的处理。
keywords: CallOpInterface、CallableOpInterface、PredecessorState、跨过程分析、visitExternalCall、调用图
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 直接调用、外部声明与间接调用的返回值

[`@known_body`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/calls.mlir) 又改写了一次原来的程序。真侧仍然限幅到 7，只把那条操作移进了另一个函数。

```mlir
func.func private @inner(%arg: i32) -> i32 {
  %r = my.clamp %arg bounds(-4, 7) : i32
  return %r : i32
}
```

调用处现在写成 `%a = func.call @inner(%p) : (i32) -> i32`。沿 `%a` 的定义追一步只看得到调用。若要继续追到 `%r`，必须从调用点跳到被调函数的返回处。

## 两个方向的传递使用不同的前驱表

先看**实参怎样进入函数体**。`CallOpInterface` 提供调用目标和实参。对于这里能解析到模块内私有符号的调用，[可执行性分析](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L309-L337)把这个调用点登记到被调操作之后那份 `PredecessorState` 里。访问 `@inner` 的入口块时，[`visitBlock`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L181-L211) 读取这张表，把 `%p` 的格合入入口参数 `%arg`。

再看**结果怎样回到调用点**。`@inner` 的 `func.return` 一旦可达，[终结操作的处理](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L440-L459)就读取可达调用点，把自己登记为每个相应调用的返回来源。这份前驱表的锚点换成了**调用操作之后**。前向分析再读这张表，把 `return` 第零个操作数 `%r` 的事实合入调用的第零个结果 `%a`。

于是有两对对应关系，`%p → %arg` 与 `%r → %a`。对这个函数，即使入口是任意整数，限幅仍能交出 $B$。调用者的假侧也给出 $B$。两份贡献在 `scf.if` 的出口相遇，比较可以消除。

## 三种无法照此推理的情形

在实验目录保持输入不变，分别运行

```sh
"$opt" inputs/calls.mlir --course-solve
"$opt" inputs/calls.mlir --course-intra --course-solve
```

`--course-intra` 在创建求解器时关掉跨过程传递。比较[通常的查询](../../../../../examples/mlir/scalar-compiler/analysis/results/calls.txt)与[关闭后的记录](../../../../../examples/mlir/scalar-compiler/analysis/results/scope-of-call.txt)，几行相同的 `any` 来自不同原因。

| 调用 | 这次分析能走到哪里 |
| --- | --- |
| `@known_body` 中的 `@inner`，关掉跨过程传递 | 能找到函数体，本次配置没有沿调用继续 |
| `@external` 中的 `@outside` | 能解析到声明，模块里没有实现 |
| `@indirect` 中的 `%f` | 目标由入口传入，无法列全可能的返回来源 |

前两种都会进入 `visitExternalCall`。把 20.1.8 的 [`visitOperation`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L129-L162) 中这段判断单独取出来看。

```cpp
if (!getSolverConfig().isInterprocedural() ||
    (callable && !callable.getCallableRegion())) {
  visitExternalCallImpl(call, operandLattices, resultLattices);
  return success();
}
```

左边问求解器是否沿调用继续，右边问已经解析到的目标有没有可供分析的区域。只要关掉跨过程分析，左边就成立，哪怕右边的目标有完整函数体。这解释了为什么 `@inner` 也会进入名字带有 External 的回调。若允许跨过程分析却没能解析间接目标，右边也不成立，接下来才会因为前驱信息不全而保守处理。

本例三个结果都得不到上界。[随书分析](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp)另有一项可选的库函数摘要。给调用者额外的保证时，这条分派路径本身不够，还得查符号实际指向谁。[第 34 章](../conversion/library.md#同名的本地函数也会进入回调)会把同名的外部声明换成本地函数体，验证这项区别。

实验用的 `outside` 记录参数并原样返回。这个事实写在[宿主程序](../../../../../examples/mlir/ir-construction/src/runtime.c)里，求解器没有读那段 C。拿一次运行中看到的行为替代接口约定，会把对这个测试实现的了解错误地推广给其他实现。

## 未知值可以在下游重新得到保证

同一文件的 `@event` 在外部调用之后加了一次限幅。对返回值一无所知，仍能证明限幅之后的值至多为 99。即使关掉跨过程传播，这个证明也成立。可以消掉的是后面的比较。调用本身能留下事件，下一章会继续检查它的去留。
