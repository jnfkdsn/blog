---
title: 声明式装配格式与手写解析打印
description: 把一个未解析的 SSA 名还原成输入边，再检查两条打印路径能否往返。
keywords: assemblyFormat、hasCustomAssemblyFormat、OpAsmParser、OpAsmPrinter、resolveOperand、往返、自定义语法
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 声明式装配格式与手写解析打印

试着给上一节的加权和写一份更短的格式。把三个字段的名字和括号全部去掉，只留一串逗号隔开的操作数。读到 `%x, %w, %y` 时，解析器该在哪里结束第一组？

[第 16.1 节](./segments.md#能从总数推回什么)已经说明，从总数倒推会把误写的第二个权重当成初值。更早的一步也有困难。一个能读任意多个逗号分隔操作数的子程序，可能直接把后面的组也读完。为了让读者和解析器看到相同的边界，[声明式格式](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)保留了分组。

```tablegen
let assemblyFormat =
  "`inputs` `(` $inputs `)` `weights` `(` $weights `)` (`seed` $seed^)? attr-dict";
```

`inputs()` 的右括号明确结束一个空段。可选组以字面量 `seed` 开始，按我们规定的写法，它后面要跟一个操作数。本版生成代码实际接受的范围稍宽，稍后就能看见。打印时，带 `^` 的 `$seed` 是决定这组是否出现的锚点。`seed` 值为 0 和没有这个操作数要分开处理。前者仍有一条输入边。

## 手工完成一次名称解析

`my.identity` 把输入原样交出。它很简单，正适合暂时绕开生成的解析器。设文本为 `%r = my.identity same %x {course.tag = "v"} : i32`。框架已经辨认出操作名，交给 [IdentityOp::parse](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp) 的部分从 `same` 开始。

```cpp
OpAsmParser::UnresolvedOperand input;
Type type;
if (parser.parseKeyword("same") || parser.parseOperand(input) ||
    parser.parseOptionalAttrDict(result.attributes) ||
    parser.parseColonType(type) ||
    parser.resolveOperand(input, type, result.operands))
  return failure();
result.addTypes(type);
return success();
```

`parseOperand` 先记下出现了哪个名字以及它在何处。读到冒号之后，才知道这里期待的类型。`resolveOperand` 请求解析器把这次引用接到相应的 SSA 值上，并带上该类型要求。输入来自一个 i32 形参、这里却写了 i64 时，两处就会发生冲突。即便形参也换成 i64，还要过 `IdentityOp` 自己的 i32 约束。

相反方向，`print` 写出关键字和输入，用 `printOptionalAttrDict` 带上注记，再印出同一类型。它可以只印一次类型，因为合法实例的输入和结果同型。

## 往返时比较什么

[实验](../../../../../examples/mlir/scalar-compiler/dialect/check.py)先把输入规范地打印一次，取得简写 $S$。把它解析后按通用形式打印成 $G$，读回 $G$ 再按简写打印，应当回到 $S$。反方向还要能恢复 $G$。如果手写打印漏了 `course.tag`，甚至第一次取得的 $S$ 就可能已经丢失信息，后面反复打印仍会稳定。因此还要把最初输入直接印成通用形式，与经过简写的版本对照，并核对原先的注记、分组和默认值。

在这几个固定输入里，规范打印的字符串足以复查上述差异。一般的 IR 比较还要允许合法的 SSA 重命名。原文中的空白和注释也不由这两个函数负责恢复。

## 原文中的两份上界去了哪里

即使两条打印路径都通过，是否就能保证读进来的程序忠实于原文？用 LLVM/MLIR 20.1.8 运行 `"$opt" inputs/fields.mlir`。先看[第一个函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/fields.mlir)。

```mlir
%a = my.clamp %x bounds(-4, 100) {upper = 99 : i32} : i32
```

一条操作给出了两份上界。工具没有报重复，[重新打印](../../../../../examples/mlir/scalar-compiler/dialect/results/fields.mlir)只剩 `bounds(-4, 99)`。第十九章的比较优化甚至会据此判定 `%a < 100` 一定成立。沿生成代码追一下这个 99。

1. `ClampOp::parse` 把括号里的 100 放入 `result.getOrAddProperties<ClampOp::Properties>().upper`，又把花括号里的 99 放入 `result.attributes`。两者此时还在不同位置。
2. [Operation::create](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Operation.cpp) 初始化 Properties 后调用 `setAttrs`。后者识别出字典中的 `upper` 是固有字段，把 99 写回去。
3. 验证器见到的是一对有序的端点 −4 和 99。无论再打印多少次，原先的 100 都无法从这个对象中找回。

不要把这个结果记成“总是花括号获胜”。第二个函数用通用形式在 `<{…}>` 写 100，另在 `{…}` 写 99。[通用解析路径](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/AsmParser/Parser.cpp)把显式的 Properties 留到操作创建之后再设置，这次留下的恰好是 100。

第三个函数回到了章首的难题。`inputs(%x) weights(%w, %y)` 单独写会被拒绝。再附上 `{operandSegmentSizes = array<i32: 1, 1, 1>}`，重新打印时 `%y` 竟成了初值。另一个输入只写了关键字 `seed`，没有跟值。这版生成解析器在读到关键字后仍调用 `parseOptionalOperand`，重印时整个可选组消失。

这些是固定版本上故意构造的非规范输入。若语言要求拒绝它们，应在解析阶段、两份信息仍能区分时排除重复字段，并在读到关键字后要求相应的值。只补一段更严格的 `verify` 已经太迟。
