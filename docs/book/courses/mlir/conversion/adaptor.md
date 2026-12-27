---
title: 旧操作数与适配器中的新值
description: 跟踪一次没有生成指令的读取，区分类型映射、值替换和使用点更新。
keywords: OpAdaptor、ConversionPattern、remapValues、getRemappedValue、SSA 值映射
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 旧操作数与适配器中的新值

一个模式可以不创建任何操作，仍然完成一次关键的转换。[`@clip`](../../../../../examples/mlir/scalar-compiler/conversion/inputs/read.mlir) 中的读取就是如此。

```mlir
%p = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
%v = my.as_int %p : !my.range<-4, 7>
return %v : i32
```

为方便追踪，把新生成的 `arith.minsi` 的结果称作 `%i`。先不要把它代入旧 IR。现在我们有三件分别成立的事实。

| 查询 | 本次答案 |
|---|---|
| 这个范围类型计划用什么表示 | `i32` |
| 哪个值代表旧的 `%p` | `%i` |
| 旧 `my.as_int` 的操作数是什么 | `%p` |

第一项可以在读入函数之前就知道。第二项必须等这一处生产者完成替换才知道。第三项在这版驱动器中可以一直保留到模式已经拿到新值的时候。

## 在模式执行时各查一次

`LowerLimit` 通过 `rw.replaceOp` 登记了旧结果的去向。到 `Read` 执行时，驱动器按照该模式的类型转换器为操作数准备适配器。给 [Read](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp) 加上两次打印，便能同时观察新旧值。

```cpp
llvm::errs() << "read original=" << op.getInput().getType()
             << " adaptor=" << a.getInput().getType() << "\n";
rw.replaceOp(op, a.getInput());
```

```text
read original=!my.range<-4, 7> adaptor=i32
```

第二行代码又登记了一次替换，这次是让 `%i` 代表旧 `%v`。到最终的 `return`，只剩整数值。若误写 `op.getInput()`，把范围值放回替换链里，就又要求别人解决一次已经解决的表示差异。

## 为什么适配器没有承诺某个定义操作

这里可以画一个简单的值映射，`%p ↦ %i`，`%v ↦ %i`。在真实的混合程序里，旧生产者可能被允许继续存在。此时要为要求整数的模式准备输入，驱动器得临时接上一段转换。适配器里的 `i32` 有可能由这段转换定义。不能因为上一份输出终于落在 `arith.minsi` 上，就在读取模式里强行把定义操作转成 `MinSIOp`。

反方向也成立。生产者已经改变表示，不代表它的每一个使用点都准备好了。有的旧使用点甚至没有运行任何模式的机会，因为目标说它本身合法。下一节让一个范围值直接分给两个使用者，就能把这两种需求分开。
