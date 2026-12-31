---
title: 无用操作删除与重复读取的条件
description: 从四个查询辨认一次无人使用的 load 为什么可以删，却不能随意复用或提前。
keywords: DCE、isOpTriviallyDead、wouldOpBeTriviallyDead、isPure、可推测性
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 无用操作删除与重复读取的条件

执行 `runs/build/objects effects inputs/effects.mlir`。在[结果](../../../../../examples/mlir/scalar-compiler/results/effects.txt)里，`memref.load` 那一行很特别。

```text
memref.load free=0 spec=0 dead-if-unused=1 dead=1
```

编译器知道它要读内存，也不保证任意时候都能执行，却判断现在可以删掉它。理解这四个数，要把准备做的变换写清楚。

## 不再读取，和沿用上一次读取

设地址有效，操作是普通的非易失读取，内存访问没有同步或设备输入这类额外含义。

```mlir
%first = memref.load %a[%i] : memref<4xi32>
memref.store %x, %b[%j] : memref<4xi32>
%last = memref.load %a[%i] : memref<4xi32>
```

若 `%last` 再无人使用，去掉最后一条既不改存储，也不影响任何使用者。换一种程序，让它返回 `%last`。这次想省掉读取，可以把 `%first` 交给调用者吗？

令两次读和那次写命中同一格。该格原为 2，`%x` 为 9。原程序返回 9，复用旧值就返回 2。两次 `load` 的文本、操作数完全相同，但它们之间的存储状态不同。要证明可以复用，需要排除沿途可能改变所读内容的干扰，或证明写入后仍给出同一值。这里才需要[读写干扰分析](../../program-analysis/motion/loads.md)。

## 区分内存效果、可推测性与删除条件 {#四个查询的分工}

[对象工具](../../../../../examples/mlir/scalar-compiler/src/objects.cpp)分别向 MLIR 提出四个问题。记录摘取自同一份函数。两条除法的区别还包括结果有没有被使用。

| 操作 | 无内存效果 | 可推测 | 假设结果无用，能否直接删 | 当前能否直接删 |
|---|---:|---:|---:|---:|
| 除以 2，商被返回 | 1 | 1 | 1 | 0 |
| 除以参数，商无用 | 1 | 0 | 1 | 1 |
| 普通读取，值无用 | 0 | 0 | 1 | 1 |
| 写入 | 0 | 0 | 0 | 0 |
| 外部调用 | 0 | 0 | 0 | 0 |

`isMemoryEffectFree` 与 `isSpeculatable` 关心两件不同的事。前一个检查上节介绍的内存效果，后一个查询能否在原先可能没有执行它的路径上求值，例如能否排除新引入的未定义行为。这个版本的 `isPure` 同时要求两者成立。即使两者都成立，到新位置还得取得正确的操作数。

`wouldOpBeTriviallyDead` 暂时撇开结果的使用，检查是否具备直接删除的条件。`isOpTriviallyDead` 还要求结果确实无人使用。检查也保护终结操作等特殊对象。可以沿[删除判断](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/SideEffectInterfaces.cpp#L44-L110)找到对普通只读效果的处理。这里的“直接”限定了推理范围。若想删除一笔后来被覆盖的写入，通常还得检查后继路径，仅查询这条操作得不到结论。

把第一行的返回改成返回函数参数，除以 2 的最后一列就有机会变成 1。把第二行的商接到返回上，最后一列反而会变成 0。**使用关系变了，除法发生的风险没有变。** 下一节把这个风险放到一次循环边界上。
