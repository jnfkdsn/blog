---
title: 把整数范围写进属性还是结果类型
description: 让限幅结果穿过函数边界，观察区间保证如何传递、何时失去。
keywords: 自定义类型、自定义属性、TypeDef、AttrDef、RangeType、BoundsAttr、精化类型、函数签名
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 把整数范围写进属性还是结果类型

两个函数都保证返回 −4 到 7 之间的数。你只能看见声明，看不到函数体。

```mlir
func.func private @a(i32) -> i32
func.func private @b(i32) -> !my.range<-4, 7>
```

从 `@a` 的签名只能读出 32 位。它可能确实把结果限过幅，但也可能是任意一个返回 i32 的函数。`@b` 则用了新类型。只要模块中所有定义和外部实现都遵守这个类型的语义，调用者就有权依赖这个区间。能否在签名处直接读到这项保证，决定了需要去哪里寻找依据。

## 从两个字段到一个属性

给 `my.clamp` 的上下界各写一个 i32 属性，相当直接。如果十几条操作都要描述同一种有序区间，每一条都要记得比较上下界。这时可以先把区间本身定义成一个属性。

```tablegen
def BoundsAttr : AttrDef<My_Dialect, "Bounds"> {
  let mnemonic = "bounds";
  let parameters = (ins "int64_t":$lower, "int64_t":$upper);
  let assemblyFormat = "`<` $lower `,` $upper `>`";
  let genVerifyDecl = 1;
}
```

`#my.bounds<-4, 7>` 是一个可单独验证的常量对象。参数的存储类型允许 64 位整数，定义却只接受 $-2^{31}\le l\le h<2^{31}$。用 `genVerifyDecl` 生成验证声明，把这些条件写进 [BoundsAttr::verify](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)。于是读到 `#my.bounds<9, 7>` 就有理由拒绝它，不必先问它是哪个操作的参数。

单把 `lower` 和 `upper` 换成这个属性，并不会让 `@a` 的调用者多知道一个事实。属性描述生产者选了什么区间，普通 i32 结果仍然只带着 i32 类型。

## 把范围约束写进 SSA 值的类型 {#再把保证交给值}

实验中的第三种表示有意同时使用了属性和类型。

```mlir
%r = my.limit %x bounds(#my.bounds<-4, 7>) : !my.range<-4, 7>
```

`#` 后面是属性，`!` 后面是类型。把输入交给本版打印器，简写会变成 `bounds(<-4, 7>) : <-4, 7>`。在这两个位置，操作的格式已经确定了属性和类型的种类。对照[通用形式](../../../../../examples/mlir/scalar-compiler/dialect/results/contracts-generic.mlir)，就能找回完整的名字。

`RangeType` 的 `TypeDef` 和刚才的属性定义使用相同的参数检查。两份区间分别有序，仍可能互相矛盾。例如限定到 $[-4,7]$ 却承诺 $[-3,7]$，输入 −4 就打破了保证。因此 `LimitOp::verify` 还要比较它们。

这个方言选择严格相等。若改成承诺 $[-5,7]$，逻辑上依旧可靠，当前定义也会拒绝它。接受所有安全的放宽是另一种语言设计，需要说明包含关系、何处允许放宽、如何构造放宽后的值。

类型带来的代价在使用端马上出现。`arith.addi` 不接受一个陌生的 `!my.range` 整数。要交给普通整数算法，可以定义一个显式遗忘区间的操作，或在后续转换里一起改写使用点和签名。仅仅让两种类型在机器上都占 32 位，不能让既有操作自动接受新类型。
