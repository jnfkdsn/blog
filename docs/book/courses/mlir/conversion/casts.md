---
title: 临时类型转换何时能消去，何时需要实际运算
description: 沿 unrealized_conversion_cast 查找活跃使用者，判别往返消解、推迟物化和缺失的表示转换。
keywords: builtin.unrealized_conversion_cast、reconcile-unrealized-casts、buildMaterializations、残留 cast
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 临时类型转换何时能消去，何时需要实际运算

<span id="未实现的转换与真实计算"></span>

把 `@both` 的命令再加上 `--course-bridge=defer`。保留旧定义时，原本该取整数的位置出现了这样一行。

```mlir
%1 = builtin.unrealized_conversion_cast %0 : !my.range<-4, 7> to i32
```

这条操作把两端暂时接成类型一致的 IR。它没有说明如何取整数。把类型换成描述符和指针，这个操作同样不会自行决定该取哪个字段。要判断能否消掉它，先看它的结果被谁使用。

## 消去首尾类型相同的往返转换 {#一个可以直接接回的往返}

[`@cancel`](../../../../../examples/mlir/scalar-compiler/conversion/inputs/roundtrip.mlir) 有两条临时转换，中间没有读取或计算。

```mlir
%a = builtin.unrealized_conversion_cast %x : i32 to !my.range<-4, 7>
%b = builtin.unrealized_conversion_cast %a : !my.range<-4, 7> to i32
return %b : i32
```

`--reconcile-unrealized-casts` 沿这条链回去，找到原来的 `i32` 输入，直接交给 `return`，中间两项都不再需要。[输出](../../../../../examples/mlir/scalar-compiler/conversion/results/roundtrip.mlir)对 12 仍返回 12。若将两行分别换成真实的 `my.limit` 和 `my.as_int`，输入 12 必须得到 7。首尾类型相同只给出了重新接线的可能，删掉真实计算还要有语义依据。

反过来看[保留定义的临时输出](../../../../../examples/mlir/scalar-compiler/conversion/results/cast-def.mlir)。`%1` 直接提供给调用和加法，没有一条把它送回范围类型的临时链。删除那一行不能凭空提供这两个使用者要求的整数。

## 为什么完整转换也能留下新的操作

读 20.1.8 的 [convertOperations](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2647-L2710)。它先收集要检查的操作，逐一尝试合法化。这个阶段成功后应用改写，收集由转换框架临时创建、仍未解决的转换，先消解能消解的部分。接下来才根据 `buildMaterializations` 决定是否对剩余项调用物化回调。

所以刚才的 `defer` 能成功返回临时操作。上一节默认调用回调后，甚至能在最终输出中见到本轮原先要消除的 `my.limit`。这些后补的操作没有重新走一遍前面的目标检查。若承诺交付纯整数 IR，必须另外检查出口，或像实验一样再做一次收尾转换。

## 遇到 remained live 怎么查

换成 `--course-bridge=missing`，保留构造物化的要求，拿掉两个回调。先从[错误记录](../../../../../examples/mlir/scalar-compiler/conversion/results/bridges.txt)读出转换方向，再跟诊断里附带的 live user 找到仍在要求该类型的操作。

```text
see existing live user here: %3 = my.as_int %2 : <-4, 7>
see existing live user here: %3 = arith.addi %1, %2 : i32
```

第一行来自 `--course-hold=user`。整数已经算出，留在原表示中的 `my.as_int` 却还要一个范围值。这解释了错误里的 `i32 → !my.range`。可以恢复源物化，或把这次读取一起转换。[这个程序里的两次读取](./material.md)分别在调用前后，工具也可能先指出后面的 `%6 = my.as_int %5`。不要用临时编号判断转换方向。

第二行来自 `--course-hold=def`。现在定义仍给出范围值，`arith.addi` 需要整数。沿[临时输出](../../../../../examples/mlir/scalar-compiler/conversion/results/cast-def.mlir)的 `%1` 回去看，左操作数来自尚未实现的 `!my.range → i32`，右操作数是已经换好签名的调用结果。此时应当补目标物化，或把定义一起展开。

两次失败在 `analysis` 模式下也能重现。查询原操作能否改写，与构造所有仍被使用的边界值，是不同环节。若后者已经报错，就没有一份成功结束的查询报告可供解释。
