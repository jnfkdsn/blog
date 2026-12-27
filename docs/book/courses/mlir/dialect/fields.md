---
title: 限幅操作的操作数、属性与结果
description: 沿同一条限幅的通用形式和 C++ 访问器，辨认运行时的值与静态参数。
keywords: I32Attr、IntegerAttr、APInt、操作数、属性、结果类型
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 限幅操作的操作数、属性与结果

把 `inputs/contracts.mlir` 的第一条限幅打印成通用形式，会看到一条输入边、两个整数参数和一个结果。三个数看起来都能写成 i32，地位却很不一样。

```mlir
%a = my.clamp %x bounds(-4, 7) : i32
// 同一条操作的另一种写法
%b = "my.clamp"(%x) <{lower = -4 : i32, upper = 7 : i32}> : (i32) -> i32
```

如果调用函数两次，`%x` 可以分别等于 −20 和 5。下界一直是 −4。把 `%x` 的定义换成常量操作，`%x` 仍然可以有使用者，仍然受支配关系约束。反过来，想让调用者在运行时给出下界，即使碰巧每次都传 −4，也不能把那个函数参数直接放进 `lower`。要修改定义，多接一条输入边，并重新决定什么时候能保证区间有序。

## 在一份定义里分清三类字段

```tablegen
let arguments = (ins I32:$input, I32Attr:$lower, I32Attr:$upper);
let results = (outs I32:$result);
let assemblyFormat =
  "$input `bounds` `(` $lower `,` $upper `)` attr-dict `:` type($result)";
let hasVerifier = 1;
```

`arguments` 里一起列出了操作数和属性。`I32` 约束 SSA 值的类型。`I32Attr` 要求一个有相应类型的整数属性。生成器把前者接进操作数列表，给后两者生成按名字读写的入口。于是 `op->getNumOperands()` 等于 1。沿[第九章的使用链](../rewriting/uses.md)替换 `%x` 时，两个边界保持不变。

`type($result)` 从冒号后取得结果类型。即便应该总是 i32，读进来的文本也可能写错。打印器只需要处理合法操作，解析器和验证器合起来要能拒绝不合法的输入。

<span id="一个有两种读法的字段"></span>

## i32 属性的有符号与无符号解释

打开 `MyOps.h.inc` 搜 `class ClampOp :`，再往下找这两个方法。

```cpp
::mlir::IntegerAttr getLowerAttr();
uint32_t getLower();
```

对刚才的 −4，[构造实验](../../../../../examples/mlir/scalar-compiler/dialect/results/builder.txt)中 `getLower()` 给出 4294967292。这个返回类型适合保留原始的位，却不能直接用来检查本章约定的有符号次序。在 [ClampOp::verify](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp) 中，我们从属性取出保留位宽的 `APInt`，显式选择有符号的大于比较。

```cpp
if (getLowerAttr().getValue().sgt(getUpperAttr().getValue()))
  return emitOpError("requires lower <= upper");
```

另一处用法在报告上界时。既然位宽已知为 32，`getUpperAttr().getInt()` 能按有符号解释扩展到 `int64_t`。这个做法依赖于数值装得下，不能照搬到任意位宽的整数上。

到这里，`I32Attr`、`sgt` 和 `arith.maxsi` 各负责一件事。第一处拒绝宽度错误，第二处决定怎样检查一对边界，第三处把同样的比较约定带到执行中。三处要对同一个数作出一致解释。
