---
title: 从 DRR 树模式到生成的 C++ 改写
description: 逐个对照 Pat 中的绑定、附加约束和替换与生成的 matchAndRewrite。
keywords: TableGen、DRR、Declarative Rewrite Rules、Pat、CPred、replaceWithValue、mlir-tblgen
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 从 DRR 树模式到生成的 C++ 改写

用 TableGen 定义 `my.add` 时，已经写明它有两个输入和一个结果。再定义改写规则，可以直接引用这个操作记录，把两个位置命名，再说明哪些位置必须满足额外条件。MLIR 把这套写法称为声明式改写规则（DRR）。

```tablegen
def IsZero : Constraint<
    CPred<"::mlir::matchPattern($0, ::mlir::m_Zero())">>;
def RemoveRightZero : Pat<
    (AddOp $x, $zero),
    (replaceWithValue $x),
    [(IsZero $zero)]>;
```

把 [Patterns.td](../../../../../examples/mlir/scalar-compiler/dialect/Patterns.td) 的三行 `Pat` 分开读。第一行匹配 `AddOp`，将左右操作数分别绑定给 `$x` 和 `$zero`。第二行说替换整个根时使用 `$x` 已绑定的值。第三行给出约束，把右侧绑定的值传给 `IsZero`。名字叫 `$zero` 不会自动赋予它任何数值含义。

## 读生成代码时先找失败出口

[CMake](../../../../../examples/mlir/scalar-compiler/dialect/CMakeLists.txt) 让 `mlir-tblgen -gen-rewriters` 生成 `MyPatterns.inc`。在 `RemoveRightZero::matchAndRewrite` 搜索 `notifyMatchFailure`，往前看三行。去掉部分限定名后，核心动作如下。

```cpp
x = castedOp0.getODSOperands(0);
zero = castedOp0.getODSOperands(1);
if (!matchPattern(*zero.begin(), m_Zero()))
  return rewriter.notifyMatchFailure(op0, /* 诊断构造函数 */);
```

这里的 1 指 ODS 定义中的第二个操作数段。第十六章见过，段可以是一个范围。此处每段都恰好有一个值，所以取其首元素。`CPred` 中的 `$0` 指这一次约束调用的第一个实参。它在这里展开成对右操作数的访问，和“取根操作第零个输入”是两回事。

越过失败出口，生成代码把 `x` 的值放进替换列表，调用 `rewriter.replaceOp`。文件末尾还有 `populateWithGenerated`，它把这条生成的规则加入模式集。[我们的 Pass](../../../../../examples/mlir/scalar-compiler/dialect/Patterns.cpp) 在 `kind=drr` 时才调用它。改变 `Patterns.td` 之后要重新生成并编译。生成成功也不会让每个 Pass 都自动启用这条规则。

## 树形描述遗漏了什么

把一个操作模式嵌到另一个的位置，可以沿定义边匹配更深的子树。但从根向上匹配到了一个生产者，只表明根使用它的结果，不能推出只有这个根在用它。上一节的 `%root` 正好有另外两处使用。如果变换依赖单一使用、支配位置或某项分析，需要给出额外约束，必要时保留手写逻辑。

这个例子还有一处明显的分工。TableGen 知道怎样找到第二个操作数和怎样替换根，`m_Zero()` 的判断仍然来自 C++。接下来保持同一个判断不变，把匹配本身也表示成能由 MLIR 工具读取的程序。进一步的限制和语法可对照 [DRR 文档](https://mlir.llvm.org/docs/DeclarativeRewrites/)。
