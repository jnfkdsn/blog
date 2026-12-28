---
title: IRDL 动态定义与约束变量的相等关系
description: 用同一条移动比较两个独立的整数约束与一个复用的约束变量。
keywords: IRDL、irdl.base、irdl.is、约束变量、动态方言、SSA
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import ConstraintSlots from './ConstraintSlots.vue'
</script>

# IRDL 动态定义与约束变量的相等关系

若接收方只想筛掉缺字段、类型不合的输入，为每种操作重编一个动态库有些昂贵。IRDL 允许把一部分定义本身写成 IR，交给能读取这些定义的工具。这里用它为 `my.advance` 建立一个只检查部分结构的版本。

```mlir
irdl.dialect @my {
  irdl.operation @advance {
    %i = irdl.is i32
    %n = irdl.base "#builtin.integer"
    %s = irdl.base "#builtin.integer"
    irdl.operands(base: %i)
    irdl.attributes {"count" = %n, "step" = %s}
    irdl.results(result: %i)
  }
}
```

把[定义文件](../../../../../examples/mlir/tools/dynamic.mlir)与待检查的程序分开。`mlir-opt --irdl-file=dynamic.mlir results/small.mlir` 在处理输入之前把定义装入上下文。两条移动都通过了检查。换成缺少步幅的旧文本，则会报告要求提供 `step`。

## 定义里的 SSA 值表示什么

原程序里的 `%x` 表示一个编号。定义里的 `%i` 表示一个约束变量，输入类型和结果类型都得是 i32。`%n` 与 `%s` 也各自表示约束变量，它们的条件都是属于内建整数属性这一类。这里检查的是属性，和检查操作数的类型有区别。

两条 `irdl.base` 看起来一模一样。可以删去第二条，把 `step` 也接到 `%n` 上吗？

<ConstraintSlots />

独立变量允许两次各挑一个满足条件的属性。复用变量却要求找到**同一个属性**同时满足两处。给 `count` 传 `2 : i32`，给 `step` 传 `4 : i32`，二者的类型相同，属性本身仍不相等。若两边都传 `2 : i32`，两种定义才都会接受这对输入。

## 验证过程怎样记住第一次选择

[`IRDLLoading.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/IRDL/IRDLLoading.cpp) 为每次操作验证建立一个 `ConstraintVerifier`。在这个操作内部，约束结果有自己的编号。沿[验证实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/IRDL/IRDLVerifiers.cpp)读 `assigned` 即可看到两条路径。

- 尚未赋值时，检查相应的约束，例如是否为整数属性。成功就把这次收到的属性记到该编号。
- 已经赋值时，比较当前属性和记住的属性。相同则通过，不同就报告冲突。

本例有两个属性名，检查时经由 `DenseMap` 遍历。实测有时诊断期望 2 却收到 4，有时先记住 4 而后遇到 2。两次检查都在拒绝同一对不同的属性。回归测试固定冲突的双方，不要求诊断里谁排在前面。开始检查下一条移动时，前一条的选择不会跟过去。

## 结构验证的范围

这个动态定义也接受 `step = 0 : i32`，因为整数属性这个集合包含零，定义中没有加正值条件。还有一处区别，`irdl.base` 没有限定属性的位宽。若要把这套定义交给一个要求正 i32 的消费者，就要进一步检查。切勿把这里选用的简单约束当成 IRDL 全部的表达能力。

[Fehr 等人的 IRDL 论文](https://doi.org/10.1145/3519939.3523700)在[原文第 6 页](https://grosser.science/papers/fehr-2022-irdl.pdf#page=6)给出了一个很适合对照的例子。求复数的模时，输入复数的分量类型要与实数结果类型相同。若只要求两处分别属于浮点类型，就会放过分量是 f32、结果却是 f64 的组合。那里恰好需要复用变量。论文中的写法与现在的 [IRDL 方言](https://mlir.llvm.org/docs/Dialects/IRDL/)有差异，决定能否共享变量的语义问题是相同的。
