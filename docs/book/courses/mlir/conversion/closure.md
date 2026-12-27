---
title: 完整转换之后为什么仍有范围类型
description: 一次规范化把选择移入 arith 方言，追出反复物化的原因并修正合法性判断。
keywords: arith.select、目标合法性、类型合法性、动态合法性、规范化、物化、重复转换
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 完整转换之后为什么仍有范围类型

上节的 `@both` 再做一次普通转换，剩余的限幅和读取就消失了。现在用一个更短的函数检验这种收尾方式。

回到[两条分支各交出一个范围值](./regions.md)的 `@pick`。把假分支里的常量 2 和对它的限幅提到 `scf.if` 前。提前计算安全，因为这段计算对所有输入有定义，也没有事件。于是[两个区域](../../../../../examples/mlir/scalar-compiler/conversion/inputs/select.mlir)各只剩一条 `yield`，交出已经算好的值。

直接转换，依旧可以消掉所有范围值。若先做一次 `--canonicalize`，20.1.8 把选择写成了[下面的形式](../../../../../examples/mlir/scalar-compiler/conversion/results/select-high.mlir)。

```mlir
%2 = arith.select %arg0, %0, %1 : !my.range<-4, 7>
%3 = my.as_int %2 : <-4, 7>
```

## 每次都成功，每次都多做两次限幅

先用 `--course-open-select` 恢复第 27 章只按方言名接受 `arith` 的做法。驱动器看见 `arith.select` 时认为它合格。它选择的两个值却仍然必须是范围值。把 [第一次输出](../../../../../examples/mlir/scalar-compiler/conversion/results/select-open.mlir) 按数据流读一遍。

```text
整数 → maxsi → minsi → my.limit ─┐
                                 ├→ arith.select → my.as_int → 整数
整数 → maxsi → minsi → my.limit ─┘
```

两条旧限幅都已展开。为了交给仍然读范围值的选择操作，源物化又造出两条 `my.limit`。选出的结果仍是范围值，给返回路径提供整数还要一次目标物化。若原封不动再跑，刚造的两条限幅正好是下一轮要展开的输入。这里各轮之间没有另做清理。

| 完整转换轮数 | `maxsi` 条数 | `my.limit` 条数 | `my.as_int` 条数 |
|---:|---:|---:|---:|
| 1 | 2 | 2 | 1 |
| 2 | 4 | 2 | 1 |
| 3 | 6 | 2 | 1 |

[实际记录](../../../../../examples/mlir/scalar-compiler/conversion/results/select.txt)里三轮都保留了相同的类型边界。前一节之所以能收尾，是因为第二趟不再保留任何需要旧表示的读者或定义。这里始终有同一条指令在要求旧表示。

## 将合法性判断收准到操作数和结果

普通路径在对 `arith` 的许可之上加一条更具体的判断。

```cpp
target.addDynamicallyLegalOp<arith::SelectOp>(
    [&](arith::SelectOp op) { return types.isLegal(op.getOperation()); });
```

这个重载检查操作数和结果类型。先用 `--course-disable=select` 暂时关闭对应的转换模式，诊断就落到 `arith.select` 本身。现在终于定位到了真正的缺口。

[RangeSelect](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp) 保留同一条件，按原序选择两份新整数。条件为真时，新旧结果满足真候选已有的表示关系，条件为假时沿用另一份关系。所以可以安全地把选择结果也写成 `i32`。[修正后的程序](../../../../../examples/mlir/scalar-compiler/conversion/results/select-closed.mlir)没有再造任何范围值。

这条模式只处理这里无附加属性的标量范围选择。若选的是一个会拆成多个值的包，模式会拒绝。下一章要解决的恰好是，驱动器怎样把这一组值一起交给使用者。
