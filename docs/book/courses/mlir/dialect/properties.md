---
title: 操作属性、默认值与 Properties
description: 从两种打印结果追到生成的属性访问器，判断哪些信息能安全省略。
keywords: Properties、inherent attribute、discardable attribute、DefaultValuedAttr、attr-dict、prop-dict、属性字典
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 操作属性、默认值与 Properties

在[分组实验](../../../../../examples/mlir/scalar-compiler/dialect/inputs/groups.mlir)里，第一条操作有这样一对花括号。

```mlir
%a = my.weighted_sum inputs(%x) weights(%w) seed %y {course.note = "keep"}
```

用 `--mlir-print-op-generic` 打印它。下面把新分配的 SSA 名换回原名，便于对照。

```mlir
%a = "my.weighted_sum"(%x, %w, %y)
    <{operandSegmentSizes = array<i32: 1, 1, 1>, scale = 1 : i32}>
    {course.note = "keep"} : (i32, i32, i32) -> i32
```

多出来的两个字段来源不同。段长可以从输入括号里数出来。系数 1 则是定义者指定的默认值。只有看到定义，才知道没写系数时应该乘几。这里先约定每个字段只交代一次，已经由括号表达的段长不再出现在简写的属性字典里。

## Properties 与可丢弃属性字典怎样分工 {#为什么有两个字典}

操作执行需要知道分段和系数。这些固有信息由 `my.weighted_sum` 的定义解释。`course.note` 是另外附加的注记，本例没有给它规定任何参与计算的作用。去掉它仍能得到同样的和，但一次声称无损的打印往返应该保留它。

本方言在 `My_Dialect` 中启用了 `usePropertiesForAttributes`。通用形式的 `<{…}>` 展示操作的 Properties，后面的 `{…}` 放可丢弃属性。这里“可丢弃”说明它不属于这条操作自身规定的语义字段。产生或消费元数据的其他工具仍可能关心它。

打开 `MyOps.h.inc`，找到 `WeightedSumOpGenericAdaptorBase::Properties`。段长放在一个固定大小的整数数组中，系数放的是 `IntegerAttr` 句柄。两者都能以属性形式展示，内存里却不必都是一个字典里的键值对。读它们时，可以直接用生成的访问器。若在通用算法中按名字查固有属性，应走操作提供的属性接口，单独遍历可丢弃属性字典会漏掉它们。[MLIR 语言参考](https://mlir.llvm.org/docs/LangRef/#properties)还允许定义具有其他存储形式的 Property。

## 省略默认值对打印往返与版本兼容的影响 {#哪些信息可以不印}

`DefaultValuedAttr<I32Attr, "1">` 让生成代码知道缺省系数。读写简写时，格式里的 `attr-dict` 可以承载没有单独印出的属性。这里没有另写 `prop-dict`。生成的打印器排除了已经由分组语法表达的段长，也可以省略等于默认值的系数。第二条操作的系数是 2，打印时 `{scale = 2 : i32}` 就得留下。即使这一例恰好是空和，打印器也不应擅自用求值结果代替字段。

假如在下一版定义里把缺省系数从 1 改成 2，旧的简写仍然能通过解析。给它输入 3、权重 4、初值 5，原来是 $3\times4+5=17$，现在会得到 29。一个字段能否省略，取决于读写双方共享的约定。需要让旧文本继续表示原有行为时，应当保留原默认值，或在迁移时把旧值显式写出来。
