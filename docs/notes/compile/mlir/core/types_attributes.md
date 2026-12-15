---
order: 5
title: 类型、Attribute 与 Properties
updated: 2026-11-24
---

# 类型、Attribute 与 Properties

第一次构造函数时，可以先读[从类型到第一次构造](../../../../book/courses/mlir/representation/building-ir.md)。本章区分“程序传递的值”和“IR 对它的静态描述”，再解释类型、形状、属性、Properties 与 Location。自定义 Type/Attr 的存储和 ODS 生成留到编译器实现阶段。

## 1. 三种信息承担不同职责

完整模块：

<!-- mlir-example: types-constant -->
```text
module {
  func.func @add_seven(%x: i32) -> i32 {
    %seven = arith.constant 7 : i32
    %y = arith.addi %x, %seven : i32
    return %y : i32
  }
}
```

先沿加法的输入追踪一次。`%x` 来自调用者，`%seven` 由前面的 constant 定义。加法的 operands 引用这两个 Value；文本中的数字 `7` 由 constant 操作保存并解释。

那么 constant 又从哪里得到 7？它没有输入操作数，而是在自身保存了整数 7 这份静态数据；操作语义规定，它的结果就是这个常量值。由此形成一条关系：**静态整数内容 → constant 操作 → 可被加法引用的 SSA 结果**。编译器读取静态内容，可以知道结果恒为 7；use-list 连接的仍是结果 Value 与使用者。

`i32` 则限制这条关系中的表示：这里保存的是一个有类型的整数属性，constant 产生 i32 结果，加法也在 i32 上运算。有了这条过程，再归纳各部分的职责：

| 文本 | 类别 | 解释 |
|---|---|---|
| `%seven` | SSA Value | 常量操作的结果，可以作为 operand |
| `i32` | Type | 对值的表示和合法运算作静态约束 |
| `7 : i32` | IntegerAttr | 常量的静态内容；无需另一条运行时计算提供 7 |
| `arith.constant` | Operation 名称 | 规定如何把静态常量内容表示成可使用的 SSA 结果 |

所以“常量是 Attribute”和“常量可以作为 SSA Value 传递”不矛盾：前者是 constant Op 存储的内容，后者是它产生的结果。Attribute 可以携带 Type，如 `IntegerAttr`；有 Type 的对象不一定就是 SSA Value。

## 2. Type 不仅是标量位宽

MLIR 类型系统可由 Dialect 扩展。基础阅读先区分以下层次：

| 类型示例 | 静态知道的内容 | 仍需确认的信息 |
|---|---|---|
| `i32`、`f32` | 标量类别与位宽 | `i32` 的每个运算都采用有符号解释 |
| `index` | 索引/尺寸计算使用的整数类型 | 在所有目标上恒为 i64 |
| `tensor<4x8xf32>` | rank=2、静态 shape、元素类型 | 已分配 128 字节 GPU 内存 |
| `tensor<?x8xf32>` | rank=2、第一维动态 | 第一维必然等于另一个 tensor 的动态维 |
| `tensor<*xf32>` | 元素类型已知、rank 未知 | rank 已知只是尺寸未知 |
| `memref<4x8xf32>` | 可寻址存储视图的类型及默认布局等信息 | 指针不与其他 memref 别名 |
| `vector<4xf32>` | 向量形状与元素类型 | 必然一条某种 GPU 向量指令完成 |
| `(i32) -> i32` | 函数输入/输出类型列表 | 自己是一个函数定义或可调用 SSA Value |

类型表达抽象层次的约束，实际存储、指令和 ABI 还需要 lowering 与目标信息。特别是 `index` 的最终位宽受目标/转换约定影响；当前示例用小范围非负 index，避免把宿主机位宽默认为所有后端的语义。

## 3. 静态形状与运行时尺寸

`?` 表示该维度的尺寸不在类型里固定。程序可以通过 `tensor.dim` 等操作取得运行时尺寸，再作为 index Value 使用。

<!-- mlir-example: types-dynamic-dim -->
```text
module {
  func.func @rows(%t: tensor<?x8xf32>) -> index {
    %axis = arith.constant 0 : index
    %n = tensor.dim %t, %axis : tensor<?x8xf32>
    return %n : index
  }
}
```

`%axis` 在 IR 中以 SSA 值表示，编译器可以沿其 constant 定义得知数值恒为 0；`%n` 则由传入 tensor 的尺寸决定。判断信息是否已知，需要结合类型、定义操作和分析结果。

两个 `tensor<?x8xf32>` 的第一维可以分别为 3 和 7。要确认它们相等，需要操作契约、形状分析或运行时检查。某次变换推导出尺寸后，还可以继续细化类型和计算。

## 4. 类型相同与显式转换

操作通过约束规定输入和结果类型。常用标量 `arith.addi` 要求两侧及结果类型一致；将 i32 与 i64 相加前，需要显式选择扩展方式并统一类型。

<!-- mlir-example: types-explicit-cast -->
```text
module {
  func.func @widen_add(%x: i32, %y: i64) -> i64 {
    %wide = arith.extsi %x : i32 to i64
    %sum = arith.addi %wide, %y : i64
    return %sum : i64
  }
}
```

`extsi` 做符号扩展，`extui` 做零扩展；i32 最高位为 1 时，两者产生不同的 i64 数值。类似地，`bitcast` 保留位模式并换一种类型解释，`sitofp` 则按整数数值生成浮点表示。

类型相等只是合法性的一个条件。两个同类型数值的相除仍可能遇到除零，两个同类型 memref 仍可能别名；verifier 不负责解决所有运行时前提。

## 5. Attribute、inherent 与 discardable

Attribute 保存 IR 中不通过 SSA 动态传入的结构化数据，例如比较谓词、符号名、函数类型、常量内容、稠密元素数组和方言特定配置。

- inherent attribute 属于该 Op 自身的定义与语义，例如 `arith.cmpi` 的比较谓词。
- discardable attribute 的语义由操作外部的方言/基础设施约定，例如带方言命名空间的附加标注。

这一区分决定由谁定义、验证和解释信息。删除静态信息前，应查明相应方言和变换对它的使用约定，包括标为 `discardable` 的属性。

例如 `arith.cmpi slt, %a, %b : i32` 中，`slt` 指定有符号小于比较。操作执行后产生 i1 结果，该结果可作为 if 或 cond_br 的条件。

## 6. Properties 与 Attribute 的关系

在采用 Properties 的操作中，inherent 信息可以放入操作专属的 Properties 存储，而顶层 attribute dictionary 保存 discardable attributes。Properties 还可以容纳该操作定义的其他数据；它提供通用序列化所需的 Attribute 表达。

Properties 保存 Op 定义的静态信息。查找这些信息时，可以使用该版本生成的访问器；存储在 Properties 中的字段与 attribute dictionary 分开管理。

下面是与本章第一个例子等价的完整通用格式模块：

<!-- mlir-example: types-generic-properties -->
```text
"builtin.module"() ({
  "func.func"() <{function_type = (i32) -> i32, sym_name = "add_seven"}> ({
  ^bb0(%x: i32):
    %seven = "arith.constant"() <{value = 7 : i32}> : () -> i32
    %y = "arith.addi"(%x, %seven) : (i32, i32) -> i32
    "func.return"(%y) : (i32) -> ()
  }) : () -> ()
}) : () -> ()
```

通用文本把 Properties 写在 `<{...}>` 中，把 attribute dictionary 写在 `{...}` 中。自定义语法则可把常量数字、函数名和函数签名写得更紧凑。两种文本形式描述相同的操作结构。

## 7. 别名与 Location

文本可用 `!` 类型别名和 `#` 属性别名简化重复写法。解析时，别名引用原来的类型或属性；方言类型 `!dialect.type` 的含义则由方言定义。

Location 描述 IR 与源位置或生成位置的联系，用于诊断和变换后溯源。操作在内存中有 Location，即使普通 printer 没有显示它；没有准确源位置时可用 unknown location。下面是完整模块：

<!-- mlir-example: types-location -->
```text
module {
  func.func @located() -> i32 {
    %v = arith.constant 7 : i32 loc("example.py":4:8)
    return %v : i32
  }
}
```

`loc(...)` 保存来源位置，帮助诊断和调试。查看位置通常使用 `--mlir-print-debuginfo`；组合多条操作的变换可融合多个来源或保留调用位置链，让后续诊断仍能追到相关代码。

## 理解检查

1. `7`、`%seven`、`i32`、`value` 的含义分别是什么？
2. 两个 `tensor<?x8xf32>` 是否一定可逐元素相加？还缺什么信息？
3. 为什么读取所有顶层 attributes 可能漏掉某个 Op 的语义信息？
4. 改变 `%v` 名字和把 `slt` 改为 `ult`，哪一个可能改变程序结果？

<details>
<summary>核对要点</summary>

常量内容、SSA 结果、类型、Properties 中的字段名；动态维相等或操作允许的广播规则仍需证明；inherent 数据可能存于 Properties；改变比较谓词会改变部分位模式上的比较结果，SSA 名字变化本身不会。

</details>

依据：[LangRef](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/LangRef.md) 的 Types/Attributes/Properties；[BuiltinTypes.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/BuiltinTypes.td)、[BuiltinAttributes.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/BuiltinAttributes.td)；[ArithOps.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)。

[回到函数构造](../../../../book/courses/mlir/representation/building-ir.md)　[符号、作用域与隔离](../../../../book/courses/mlir/representation/symbols.md)
