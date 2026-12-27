---
title: 函数定义、调用与返回的同步转换
description: 沿范围值往返一次私有函数，找齐声明、入口参数、调用实参和返回值的约束。
keywords: FunctionOpInterface、func.call、func.return、函数类型、直接调用、符号引用
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 函数定义、调用与返回的同步转换

`@choose` 接受一个布尔值和一个普通整数。两个参数都已经是目标类型，返回值也没有问题。它却不能原样交给下游。下面用 `!R` 代指 `!my.range<-4,7>`，完整输入见 [range.mlir](../../../../../examples/mlir/scalar-compiler/conversion/inputs/range.mlir)。

```mlir
func.func @choose(%c: i1, %x: i32) -> i32 {
  %p = my.limit %x bounds(#my.bounds<-4, 7>) : !R
  %v = func.call @relay(%c, %p) : (i1, !R) -> !R
  %r = my.as_int %v : !R
  return %r : i32
}
```

`@relay` 也在模块内。它在条件为真时返回收到的范围值，否则返回同类型的 2。先把函数体盖住，从中间的调用出发，向两边找约束。

## 一次调用穿过两个方向

发出调用时，`%p` 的类型必须与 `@relay` 的第二个形参吻合。改写 `my.limit` 后，旧 `%p` 由 `arith.minsi` 的 `i32` 结果代表。于是调用实际传递的类型、被调函数签名的输入和入口块第二个参数都要变成 `i32`。

返回时，责任倒过来。每条能退出 `@relay` 的 `return` 都必须交出 `i32`，函数的结果列表也要改。调用操作本身定义了一个新的 `i32` 结果。旧 `%v` 的使用者从适配器取得它，恰好可以消掉 `my.as_int`。最后 `@choose` 自己的 `return` 类型从头到尾都没变。

```mlir
// @choose 中两条限幅运算之后，重新命名了值
%v = func.call @relay(%c, %bounded) : (i1, i32) -> i32
return %v : i32
```

## 替换 SSA 使用点为什么找不到整条路径

`%p` 的使用链可以找到 `func.call`，但 `@relay` 通过符号名引用函数。它没有把函数定义当成一个 SSA 操作数。`return` 交出的值也不会出现在调用者的操作数列表里。这里靠两端同意一份签名来接通。

[本例](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp)注册了三组模式。

```cpp
populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, types);
populateCallOpTypeConversionPattern(patterns, types);
populateReturnOpTypeConversionPattern(patterns, types);
```

第一组[生成签名映射并转换函数区域](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L3035-L3058)。其余两组分别负责直接调用与返回。它们共用同一份 `types`。若把外部接口冻结在旧表示，只换内部实现，就需要在边界增加包装，不能各自换一份规则而期待符号表自动翻译。

用 `--course-disable=call` 运行，第一处报告是 `func.call`。恢复它，改用 `--course-disable=return`，报告转到 `func.return`。这两次失败都不需要等到链接。[遗漏规则的记录](../../../../../examples/mlir/scalar-compiler/conversion/results/omissions.txt)还剩下两行，分别发生在从一个块到另一个块、从一个区域回到父操作的地方。
