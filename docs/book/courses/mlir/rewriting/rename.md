---
title: 符号改名与跨函数引用
description: 沿着一次私有函数改名，辨认声明、调用和无法穷举的外部使用者。
keywords: SymbolTable、rename、SymbolRefAttr、IsolatedFromAbove、符号可见性
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 符号改名与跨函数引用

`func.call @step(%x)` 里有两处引用。第九章替换加法时，调用的实参槽也跟着改了。现在形参 `%x` 保持原样，函数 `@step` 要换名，调用者怎样才能一起更新？

## 在一个模块里找齐引用

[输入](../../../../../examples/mlir/scalar-compiler/inputs/symbol.mlir)把恒等函数声明成模块私有。运行 `runs/build/objects rename inputs/symbol.mlir`，将得到下面这对定义与调用。

```mlir
func.func private @advance(%arg0: i32) -> i32 {
  return %arg0 : i32
}
func.func @client(%arg0: i32) -> i32 {
  %0 = call @advance(%arg0) : (i32) -> i32
  return %0 : i32
}
```

`@step` 没有一条通向 `call` 的 SSA 使用链。调用目标保存在符号引用属性里。即便函数体与外层 SSA 值隔离，仍可按符号查找规则找到同一模块里的函数。隔离约束和链接方式可以同时存在。这里可以回看[符号与作用域](../representation/symbols.md)。

工具从同时包含定义与调用的模块开始。

```cpp
SymbolTable table(module);
auto step = table.lookup("step");
if (!step || table.lookup("advance"))
  return failure();
return table.rename(step, "advance");
```

先确认旧名存在、新名空闲。再看 [SymbolTable::rename](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/SymbolTable.cpp#L222-L247)。它先尝试更新表内的符号使用，随后还要更新定义及表内索引。只对函数设置新名字会把调用留在旧名字上。反过来，全文件搜索 `step` 又会连同其他符号表里的同名定义、普通字符串甚至调试信息一起改掉。

## 私有可见性为何影响符号改名 {#私有这个条件做了什么工作}

设想先把 `@step` 变成公开入口，一个尚未链接的调用者会在运行时按旧名查找。它没有出现在这份模块里。就算模块通过验证，已存在的调用也全部改对，外部入口仍可能丢失。此时必须协调调用方，或保留原入口再转发。实验选择私有定义，正是为了能在已知范围里讨论所有使用。

还有一种困难藏在模块内部。遇到带区域的未知操作时，工具有时无法判定它是否引入新符号表。同名引用到底归谁，取决于这个答案。[符号查询接口](https://mlir.llvm.org/docs/SymbolsAndSymbolTables/)允许在无法穷举时报告未知。没有拿到完整的使用集合，不能据此认定集合为空。这里让 `rename` 的失败沿调用者返回，避免把一份依据不全的改名当成成功。

## 修改的范围由引用决定

把这三个实例放到一起。替换加法可以沿结果的使用链找到槽。改变块签名还要走向每一条入边。私有函数改名则可能牵涉同一符号表下的多个函数。第十四章会按这个差别选择 Pass 的运行范围。函数内的加零规则可以独立处理许多函数。改名时，一个函数的处理过程还要去改另一个函数的调用，在相同的调度方式下就可能出错。
