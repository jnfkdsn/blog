---
title: 部分转换、完整转换与分析转换
description: 用同一份输入区分保留未知操作、要求全部合法化和查询可转换集合。
keywords: applyPartialConversion、applyFullConversion、applyAnalysisConversion、legalizableOps、unlegalizedOps
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import TargetPolicy from './TargetPolicy.vue'
</script>

# 部分转换、完整转换与分析转换

只展开第一条限幅，可能是这趟编译的失败，也可能正好完成了本阶段的工作。区别在于下一位接手者有没有准备处理剩余的操作。

在[随书工程](../../../../../examples/mlir/scalar-compiler/conversion/README.md)的 `conversion` 目录执行下面的命令。`--course-mode` 是工程选项。换成 `full` 和 `analysis`，驱动器入口会改变，转换规则仍然只有第一条限幅能用。

```sh
opt=../runs/conversion/course-opt
"$opt" inputs/target.mlir --course-convert --course-mode=partial --course-steps
```

<TargetPolicy />

## 部分转换保留了谁

在[部分转换的输出](../../../../../examples/mlir/scalar-compiler/conversion/results/partial.mlir)里，第二条限幅还在，但它读到的已是 `arith.minsi` 的结果。设边界约定为“清除所有 `my.clamp`，其余尚未安排的原操作可以留下”，这份交付满足要求。`ConversionConfig::unlegalizedOps` 记录了这里留下的未知操作。

再加 `--course-disable=clamp`，拿走第一条规则。现在两条限幅都没法展开，部分转换也会失败。因为 `my.clamp` **明确非法**。同理，不能把对原有未知操作的宽容套到模式新造的任意操作上。驱动器还会检查这次替换引入的操作能否合法化。

## 完整转换在哪里失败

完整转换要求在本次目标覆盖的范围内完成合法化。先前的 `my.clamp` 确实匹配成功了。但走到 `my.opaque_clamp` 时，既得不到许可，也没有可用规则。整次调用失败，调用方应当像本工程这样报告 `signalPassFailure()`，不能拿半份转换结果继续编译。

再把 `--course-mode` 换成 `recursive`。它仍然调用完整转换，只是改变了上节的目标声明。即使两个限幅都在也能成功。因而阅读一条“完整转换通过”的记录时，还得找到当时交给驱动器的目标。

## 分析转换交回一组操作

想安排迁移次序，可以先问哪些原操作有希望处理。在 `analysis` 下，[本次报告](../../../../../examples/mlir/scalar-compiler/conversion/results/target.txt)有这五行。

```text
analysis my.clamp yes
analysis my.opaque_clamp no
analysis func.return yes
analysis func.func yes
analysis builtin.module yes
```

`yes` 包括原本就合法的操作。函数那一项不能代替第二行的结论。这里 `applyAnalysisConversion` 调用成功，输出仍是原模块，`legalizableOps` 才是要读的集合。第 30 章还会遇到一次分析调用本身失败的情形。

三次运行都可以打印 `try clamp`。可见“模式执行过”“输出里有这次替换”“整个目标已满足”是三件分别需要证据的事。接下来要改变值的类型，驱动器还得记住每个输入原来的来源。原先读某个值的所有位置，现在各应该读什么。
