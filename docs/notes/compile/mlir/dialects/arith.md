---
order: 3
title: Arith：标量计算与数值语义
updated: 2026-11-24
---

# Arith：标量计算与数值语义

前置：[类型与静态信息](../core/types_attributes)。Arith 提供整数/浮点常量、算术、比较、选择和类型转换。本文完整展开读控制流所需的标量核心，并说明整数溢出、浮点与推测执行边界；不逐项罗列整个方言。

## 1. constant 与二元运算

完整模块：

<!-- mlir-example: arith-affine-expression -->
```text
module {
  func.func @twice_plus_one(%x: i32) -> i32 {
    %two = arith.constant 2 : i32
    %one = arith.constant 1 : i32
    %scaled = arith.muli %x, %two : i32
    %r = arith.addi %scaled, %one : i32
    return %r : i32
  }
}
```

constant 没有 operand，由静态常量内容产生一个结果；addi/muli 各使用两个输入并产生一个结果。这里输入和结果同为 i32。Arith 中许多操作还支持 vector/tensor，具体形状和元素类型约束由各自的 Op 定义规定。

## 2. signless integer 与运算解释

`i32` 是 signless integer。加法本身可以按固定宽度位运算理解；需要区分有符号与无符号时，由具体操作或谓词表达，例如 `divsi/divui`、`slt/ult`、`extsi/extui`。

完整模块用同一 i8 位模式展示两种比较：

<!-- mlir-example: arith-signed-unsigned -->
```text
module {
  func.func @compare_bits() -> (i1, i1) {
    %minus_one = arith.constant -1 : i8
    %zero = arith.constant 0 : i8
    %signed = arith.cmpi slt, %minus_one, %zero : i8
    %unsigned = arith.cmpi ult, %minus_one, %zero : i8
    return %signed, %unsigned : i1, i1
  }
}
```

`-1` 的 8 位模式是全 1：按有符号数解释为 `-1`，按无符号数解释为 255。比较谓词选择解释方式，因此两个比较分别得到 true、false。

## 3. 比较产生条件值

`arith.cmpi` 的静态谓词规定比较规则，结果是 i1 条件。标量常用谓词如下：

| 谓词 | 解释 |
|---|---|
| `eq` / `ne` | 位值相等 / 不相等 |
| `slt` / `sle` / `sgt` / `sge` | 按有符号解释进行大小比较 |
| `ult` / `ule` / `ugt` / `uge` | 按无符号解释进行大小比较 |

`arith.cmpf` 使用浮点谓词，其中包括 NaN 的处理规则。ordered 比较要求参与值都不是 NaN；unordered 类比较则把无序情形纳入相应规则。选择谓词和改写浮点比较时，都需要考虑这一点。

## 4. 固定位宽溢出、poison 与 UB

不带溢出标志的 `arith.addi` 按固定位宽保留结果低位，即进行模 `2^N` 的加法。

`overflow<nsw>` 和 `overflow<nuw>` 分别声明有符号、无符号运算不溢出。添加标志前需要证明这个条件；违反约定会产生 poison，后续操作按 poison 的传播规则处理它。

除法有自己的有效输入范围：`divui` 要求除数非零；`divsi` 还要排除最小负数除以 -1 的溢出情形。这些情况的行为由各操作规范规定。

本系列整数执行表使用小数值，保证索引计算可表示；需要测试溢出行为时另给明确类型、标志和预期。

## 5. 浮点舍入与代数变换

`arith.addf`、`mulf` 等遵循相应浮点与标志语义。有限精度舍入、NaN、无穷、正负零会影响等价变换。

将 `(a+b)+c` 改成 `a+(b+c)`，在实数下保持结果，在浮点下可能改变舍入。fastmath 中的具体标志规定编译器可以采用哪些假设和变换。

这会直接影响后续 Softmax/attention：归约顺序、近似指数、累加精度和容差都是语义/数值设计的一部分。当前先建立边界，后续在具体算子项目中测量误差。

## 6. select 选择值，if 选择执行区域

完整模块中的两个候选值已经在 select 前可用：

<!-- mlir-example: arith-select -->
```text
module {
  func.func @max_signed(%a: i32, %b: i32) -> i32 {
    %take_a = arith.cmpi sge, %a, %b : i32
    %r = arith.select %take_a, %a, %b : i32
    return %r : i32
  }
}
```

select 没有 then/else Region。它根据条件选择两个 SSA operand 中的一个，不会把产生这两个 operand 的操作自动变成按需执行。

将 `scf.if` 改成先计算两个候选值、再执行 select，需要保证两个计算都可以提前执行。若其中有副作用或除零，提前执行就可能改变程序行为；后面的 select 无法撤销已经发生的操作。[SCF if](../../../../book/courses/mlir/representation/region-results.md) 和[效果模型](../core/effects)给出了具体例子。

## 7. cast 表达明确的转换选择

| 操作族 | 含义 | 需要注意 |
|---|---|---|
| `extsi` / `extui` | 符号扩展 / 零扩展整数 | 扩展结果取决于选定解释 |
| `trunci` | 截断整数位宽 | 信息可能丢失 |
| `sitofp` / `uitofp` | 按有符号/无符号数值转浮点 | 可能发生舍入 |
| `fptosi` / `fptoui` | 浮点转整数 | 范围与异常输入需查契约 |
| `index_cast` 等 | index 与整数表示之间转换 | 目标位宽、扩展/截断规则要明确 |
| `bitcast` | 兼容位宽下重新解释位模式 | 保留位模式，改变类型解释 |

本章用于辨认和选择语义；每种边界值的完整测试放在使用该转换的后续章节，不宣称已经覆盖所有 cast 细节。

## 8. 从操作定义读到优化实现

Arith 的 ODS 定义通常先列类型约束、trait/interface，再描述数值规则和 assemblyFormat。常量折叠（fold）利用已知输入推导结果，但折叠必须服从当前类型、溢出和浮点标志。

源码阅读可以围绕“同为 i8 的 slt 和 ult 为什么折叠成不同 i1”展开：先读 CmpIOp 契约，再找 C++ fold 中选择谓词和 APInt 比较的分支，最后用常量折叠测试核对结果。

## 理解检查

解释 i32 的位模式如何由具体运算解释；比较普通 addi 和带 nsw 的 addi；说明浮点重结合的条件，以及将分支计算提前到 select 之前需要满足的要求。

依据：[ArithOps.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)、[ArithOps.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp)、[Arith 测试](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir/test/Dialect/Arith)。

下一章：[CF：显式控制流](./cf)。
