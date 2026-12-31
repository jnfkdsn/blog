---
title: Trait 与接口分别把什么交给通用算法
description: 对比三种限幅的结果范围、效果和可推测性，给不同查询找到合适的承诺者。
keywords: Trait、OpInterface、TypeInterface、DialectInterface、Pure、StaticBounds、内存效果
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# Trait 与接口分别把什么交给通用算法

读完 `ClampOp::verify`，我们知道合法的上下界一定有序。现在换到一个比较优化的作者面前。他手里只有一条产生左操作数的 `Operation *`。即使他知道每条操作都已通过验证，仍没有任何通用函数能从“验证成功”四个字中读出上界。

[第十四章](../rewriting/contracts.md)已经从使用者一侧见过查询结果。现在我们可以自己规定可以问什么，以及该由谁来回答。

## 从一个性质到一组方法

`SingleBlock` 是一种 Trait。操作类声明这个特征，就接受了相应的结构约束。通用代码可以询问某类操作有没有这样的特征，Trait 还可以提供验证逻辑和共用实现。

要回答“这一条限幅的结果最大可能是多少”，光知道所属的类还不够。同样是 `my.clamp`，一个实例的上界可以是 7，另一个可以是 99。我们给一类操作定义一份方法约定，称为操作接口。教学用的 `StaticBounds` 适用于只有一个整数含义结果的操作，提供 `getMinimum()` 和 `getMaximum()`，两端都包含在范围内。普通有定义的输入产生的每个结果都必须在报告的区间中。可以多包含一些实际取不到的数，不能漏掉一个可能结果。

两种机制在实现中可以合作。`Pure` 在[效果接口定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/SideEffectInterfaces.td)中组合了无内存效果和总可推测两项声明。操作也可以通过 Trait 获得接口的实现。区分它们的好处在于设计使用者时能想清楚，需要查一个固定条件，还是要调用某个实例上的一组方法。

## 三种限幅，同样的两个端点

运行 `"$opt" inputs/contracts.mlir --my-report`。只看 `@unused` 中三条没有结果使用者的操作。[原始报告](../../../../../examples/mlir/scalar-compiler/dialect/results/off.txt)的每一列来自一次独立查询。

| 操作 | 范围 | 能确认无内存效果 | 能确认可推测 | 当前可直接删 |
|---|---|---|---|---|
| `my.clamp` | $[-4,7]$ | 能 | 能 | 能 |
| `my.opaque_clamp` | 未提供 | 不能 | 不能 | 不能 |
| `my.limit` | $[-4,7]$ | 能 | 能 | 能 |

`my.limit` 从区间属性读数，结果是新类型。`my.clamp` 从两个整数属性读数，结果是 i32。查询方并不需要分别解析它们。中间那条操作也已经注册并且有验证器，只是这几个查询得不到相应保证。“不能确认无效果”包括真的有作用和缺少信息两种情况。再看 `@apply`，它的 `my.clamp` 也没有内存效果，但函数在用它的结果，`dead` 一列仍然为 0。

## 接口应当定义在类型、操作还是方言上 {#应该向谁提问}

若问题只取决于类型，沿定义链去猜生产者反而会丢掉信息。第十七章的 `TileInfo` 是一个类型接口。即使只拿到函数形参的类型，也能用 `cast<my::TileInfo>(t).getPayloadBytes()` 取得连续数据所需的字节数。这里的 `cast` 建立在探针明知类型实现了接口的前提上。

还有一些服务更适合由整个方言提供。例如[装配打印器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/AsmPrinter.cpp)收集 `OpAsmDialectInterface` 实现，向它们征求属性或类型的打印别名。一个方言可以为一组对象提供共同策略。它无需把“怎样给这些对象起短名”变成每一条计算指令的语义。
