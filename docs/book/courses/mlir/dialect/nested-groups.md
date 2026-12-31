---
title: 嵌套变长组、空组与结果分段
description: 同样三条边切成不同的组，用编译后的返回值检验分组含义。
keywords: VariadicOfVariadic、groupSizes、AttrSizedResultSegments、空段、结果组
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import GroupCuts from './GroupCuts.vue'
</script>

# 嵌套变长组、空组与结果分段

如果每一行都要求和，但每行长度都可以不同，连“共有几行”也只有看见具体实例才知道。可以给每行建一条求和操作。这里研究另一种表示，保留“一次对这些行分别求和”这个整体。

```mlir
%g:3 = "my.group_sum"(%x, %y, %z) <{groupSizes = array<i32: 1, 0, 2>}>
    : (i32, i32, i32) -> (i32, i32, i32)
```

三个值是三行拼在一起的内容。第一行取 `%x`，第二行没有元素，第三行取 `%y, %z`。空行的和规定为零。取 `%g#1` 可以读到这个零，取 `%g#2` 可以读到最后一行的和。删掉空行会改变后面所有行的结果编号。

<GroupCuts />

## 字段分段与组内分段分别需要哪张长度表 {#两种长度表解决不同问题}

上一节的操作有三个命名字段。无论放进几个操作数，长度表始终是三项。这次的[定义](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)里只有一个名为 `groups` 的操作数段，段内又有不定数目的行。

```tablegen
let arguments = (ins VariadicOfVariadic<I32, "groupSizes">:$groups,
                     DenseI32ArrayAttr:$groupSizes);
let results = (outs Variadic<I32>:$results);
```

`groupSizes` 的每一项给出一行的长度。有三个零就有三行，空表则连一行都没有。生成的检查会核对各行合起来是否正好用完所有操作数。[自定义验证](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)再要求行数等于结果数。这是两个独立的等式。把长度改成 `[1,2]`，总数仍为三，结果却多了一个。

现在结果列表里只有一个变长段，所以所有结果都属于它。设想一次运算还交出若干失败行的诊断值。在 IR 构造时，若两组结果数均已确定、长度可独立变化，单凭结果总数就分不清哪些是和、哪些是诊断。`AttrSizedResultSegments` 用 `resultSegmentSizes` 记录各段长度，取结果时照样求前缀和。若失败行数要到运行时才知道，就不能临时给已有的 SSA 操作多长几个结果，需要换成容器或其他运行时表示。

## 变长操作数的分组怎样改变计算结果 {#合法的另一份程序}

[实验函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/partition.mlir)只返回第一行之和。`--my-expand` 逐行从常量零开始累加。把输入固定为 6、3、2，比较[第一种展开](../../../../../examples/mlir/scalar-compiler/dialect/results/left.mlir)和[第二种展开](../../../../../examples/mlir/scalar-compiler/dialect/results/middle.mlir)末尾的 `return`。

第一种返回 `0 + 6`。把空行移到最前面，第二种直接返回常量零。两次都通过验证，也都得到了[相应的 CPU 结果](../../../../../examples/mlir/scalar-compiler/dialect/results/execution.txt)。如果这两份 IR 号称是一项保持行为的变换的前后版本，刚才的 6 和 0 就是反例。检查一个操作自身能否成立，和比较两个操作是否表达同一份分组，是两种不同的判断。
