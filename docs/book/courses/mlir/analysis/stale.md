---
title: 修改上界以后，旧证明在哪里失效
description: 用 99 改成 100 的实验，区分重算事实与重新生成已经被特化的代码。
keywords: 分析失效、AnalysisManager、DataFlowSolver、重算、特化、增量维护
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import EditOrder from './EditOrder.vue'
</script>

# 修改上界以后，旧证明在哪里失效

给 [`@edit`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/consumers.mlir) 的限幅上界加一，操作和结果的身份都可以不变。原来的证明却在输入 100 上立刻失效。

$$
C_{99}(100)=99,\qquad C_{100}(100)=100 .
$$

左边再做严格小于 100 的比较得到真，右边得到假。只要分析结果还按原来那个 SSA 值查表，就有可能得到一份仍然能查到、内容却已经过时的回答。

## 一次只改变程序规格的实验

[`--course-edit`](../../../../../examples/mlir/scalar-compiler/analysis/Queries.cpp)只查找名为 `edit` 的函数，原地把 `my.clamp` 的上界属性从 99 写成 100。这是模拟作者改动程序规格的实验步骤，允许改变行为。我们要比较的是**相同规格下**，重新分析与继续使用旧证明会有什么不同。

先不启用任何比较替换。

```sh
opt=../runs/analysis/course-opt
"$opt" inputs/consumers.mlir \
  --course-solve --course-edit --course-solve -o /dev/null
```

[前后两组日志](../../../../../examples/mlir/scalar-compiler/analysis/results/edit.txt)里的 `edit` 从 `below … proved` 变成 `any … keep`。`branch` 的上界仍是 99，第二次照样可以证明。`collect` 每次在栈上新建求解器，前一次返回时它就结束了。我们没有请旧的求解器去猜哪些属性改了。

## 比较已被替换，重新分析能恢复原程序吗 {#若比较已经消失}

现在允许替换。先编辑源程序，再分析和替换，得到新规格的实现。反过来，若先把旧程序里的比较替换成了真，之后只改限幅的上界，会得到什么？

<EditOrder />

[四份实调记录](../../../../../examples/mlir/scalar-compiler/analysis/results/execution.txt)的最后几行分别来自原程序、按旧上界特化的程序、先编辑的程序、特化后才编辑的程序。最后一份仍然返回 1。打开[特化后的 IR](../../../../../examples/mlir/scalar-compiler/analysis/results/replaced.mlir)，`extui` 用的是 `%true`。再改限幅的属性，根本没有一条使用链能把新结果送到返回位置。

此时即便扔掉所有缓存，从头分析这段已特化的 IR，它也确实只会返回 1。这次差异来自编辑对象已经变化。若要支持更改原程序的上界，需要保留未特化版本，或保留足以重新生成受影响代码的依赖和原始表示。

## 活跃性快照、Pass 缓存和局部求解器何时失效 {#三类生命周期}

[活跃性快照](./liveness.md)让人看见第一类问题。IR 有了新使用关系，手中的旧对象仍在回答旧问题。[Pass 分析缓存](../rewriting/invalidation.md)把一部分管理工作交给 `AnalysisManager`，变换必须如实声明哪些分析仍可保留。本章的 `DataFlowSolver` 是 Pass 内部自己创建的局部对象，通知 Rewriter 或使管理器里的某项分析失效，都不会自动替这份任意的局部状态重新传播。

再往后还有第三类对象，**已经根据结论生成的程序**。状态依赖负责谁应当重新计算，代码生成依赖还要负责哪段旧代码需要撤回或重建。这里选择先求解、收集、退出求解器，再统一应用已证明的等价替换。它适用于这批不会互相推翻前提的比较。若第一项改动会放宽另一项改写使用的上界，沿用同一张候选表就必须另给理由。
