---
title: Region 验证的次序与跨边类型约束
description: 用多一个入口参数和错误终结操作区分结构验证、边检查与自定义区域验证。
keywords: hasRegionVerifier、verifyRegions、RegionBranchOpInterface、Terminator、HasParent、区域验证
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# Region 验证的次序与跨边类型约束

一个单块区域理应以 `my.yield` 结束。最直接的写法是取出第一个块，再取出最后一条操作，检查它的名字和操作数。要是输入里连块都没有呢？如果那条终结操作还没通过自己的验证，父操作能放心地把它当成一个合法的 `my.yield` 来读吗？

<span id="谁最早有足够的信息"></span>

## Region 验证为何需要等待子操作

先把父操作和终结操作各自能说清的条件分开。

- `ScopeOp` 声明一个 Region、一个 i32 数据输入和一个 i32 结果。它的 `SingleBlock` 排除多个块。空区域没有违反“至多一个块”，但没有入口可供执行，必须另行排除。
- `YieldOp` 用 `Terminator` 要求位于块尾，`HasParent<"ScopeOp">` 限制直接父操作，还有自己的单个 i32 操作数约束。
- “如果见到 `my.yield`，它的父亲必须是 `my.scope`”不能反推出“每一个 `my.scope` 都以 `my.yield` 结束”。后一个条件需要从父操作出发看进去。

[定义](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)中 `let hasRegionVerifier = 1` 请求一个较晚的验证入口。等子操作本身通过验证，[ScopeOp::verifyRegions](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)再检查下面的条件。

```cpp
if (getBody().empty() || getBody().front().getNumArguments() != 1 ||
    !getBody().front().getArgument(0).getType().isSignlessInteger(32))
  return emitOpError("requires one i32 entry argument");
auto &entry = getBody().front();
if (entry.empty() || !isa<YieldOp>(entry.back()))
  return emitOpError("requires my.yield");
```

从左到右的短路很重要。只在知道有块以后取 `front()`，知道参数个数以后才取第零个。守住这些条件，验证器面对错误 IR 也能给出诊断。

## 入口参数出错时，哪一层验证先报错 {#实际报错的可能是另一处}

现在给入口块多加一个不用的 i32 参数。预期手写验证报告 `requires one i32 entry argument`，实际[记录](../../../../../examples/mlir/scalar-compiler/dialect/results/rejected.txt)先出现了下面这句。

```text
region control flow edge from parent operands to Region #0:
source has 1 operands, but target successor needs 2
```

这份操作还实现了 `RegionBranchOpInterface`。它说明父操作传入一个值，目的端接收全部入口参数。框架可以沿这条边检查两端的数量和类型。这里的失败发生在父操作自己那段区域验证完成之前。反过来，若终结操作换成 `func.return`，首先报错的是后者，要求自己的父操作必须是 `func.func`。

要单独看到父操作自己的检查，可以把第一条 `my.yield` 改成 `"other.end"(%v) : (i32) -> ()`，只为这项测试打开 `--allow-unregistered-dialect`。这个陌生操作没有 `func.return` 的父级限制。再次验证，才看到 `'my.scope' op requires my.yield`。放宽对未知操作的限制，没有放宽已知父操作的要求。

还有一种错误，这几道检查都无能为力。让实现把入口的 5 原封不动交回去，完全不执行区域，类型仍然处处对得上。为了能检验“什么时候允许跳过”，下一节给这种情况规定一个显式条件。
