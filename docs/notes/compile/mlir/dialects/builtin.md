---
order: 1
title: Builtin：模块与公共基础
updated: 2026-11-24
---

# Builtin：模块与公共基础

[第一次建函数](../../../../book/courses/mlir/representation/building-ir.md)时，用 `module` 放置函数定义。这里可以接着查它的结构，以及哪些信息由 MLIR 统一提供。Builtin 提供模块容器，以及各方言广泛共用的类型和属性。

## 1. module 是容器 Operation

完整模块：

<!-- mlir-example: builtin-module -->
```text
module @example {
  func.func @identity(%x: i32) -> i32 {
    return %x : i32
  }
}
```

`module` 是 `builtin.module` 的简洁写法。它拥有一个 body Region，其中有一个无参数 Block；`module` 本身没有普通 SSA operands/results，可选的 `@example` 为它提供符号名。

| 契约 | LLVM 20.1.8 中的含义 |
|---|---|
| Graph Region | 用于组织定义，调用关系由操作显式引用 |
| 单 Block、无 Region 参数 | 模块体用于容纳操作 |
| NoTerminator | 不要求在模块末尾写 return/yield |
| SymbolTable | 组织并解析直接容纳的符号 |
| IsolatedFromAbove | 不能从 module 外部捕获普通 SSA 值 |

module 是常用的顶层容器。工具和 pipeline 也可以选择其他操作作为根容器。本文显式使用 module，便于解析、导航和验证。

## 2. 类型的归属与使用方言不同

`i32`、`index`、TensorType、MemRefType、FunctionType 等公共类型由 Builtin 提供。`arith.addi` 使用 i32，不会把 i32 变成 arith 专属类型；tensor/memref 方言定义操作，相关容器类型则有公共基础定义。

同一个 module 可以混合 `func`、`arith`、`scf`、`tensor`、`memref`。这些方言分别提供不同的操作语义；一次 lowering 可以只替换其中一部分，留下其他操作供后续变换处理。

公共属性包括整数/浮点、字符串、数组、字典、符号引用、类型属性、位置等。它们为方言构建静态信息提供可复用结构；具体哪些字段必须存在、怎样影响计算，由操作契约解释。

## 3. unrealized_conversion_cast 是转换中的占位桥接

逐步做类型转换时，有些使用者已改用新类型，另一些尚未转换。`builtin.unrealized_conversion_cast` 可以在转换过程中表达暂未兑现的类型衔接。

占位 cast 的局部语法如下：

```text
%new = builtin.unrealized_conversion_cast %old : !source.type to !target.type
```

`unrealized_conversion_cast` 暂时连接源类型和目标类型的值。后续 conversion/materialization 需要补全实际转换，或者在转换可相互抵消时清理这些占位操作。相比之下，`arith.extsi` 本身已经规定了符号扩展的计算语义。

本阶段只认识它的职责；TypeConverter、materialization 与 reconciliation 的算法和失败路径在 Dialect Conversion 章节展开。

## 理解检查与源码

说明 module 的 Block 为什么没有 return；为什么两个函数在模块中换排版顺序通常不改变调用逻辑；为什么混合方言 IR 不一定是“编译到一半的错误状态”。

依据：[BuiltinOps.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/BuiltinOps.td)、[BuiltinTypes.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/BuiltinTypes.td)、[BuiltinAttributes.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/BuiltinAttributes.td)。优先阅读 ModuleOp 的 traits 与描述，再按需要进入 `BuiltinOps.cpp`。

下一章：[Func：定义、调用与返回](./func)。
