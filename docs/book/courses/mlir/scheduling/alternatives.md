---
title: 序列中的失败传播与 alternatives 的作用域
description: 让第一步成功、第二步拒绝，比较传播、抑制与在函数副本上尝试另一种块形。
keywords: transform.sequence、failures(suppress)、failures(propagate)、transform.alternatives、隔离、回滚、IsolatedFromAbove
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Attempts from './Attempts.vue'
</script>

# 序列中的失败传播与 alternatives 的作用域

固定[同一个函数](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir)，在同一段调度里连续做两件事。先把逐元素乘二分成 $2\times3$ 的块，接着故意要求相同的扩展也给矩阵乘法分块。第二步一定不适用。

现在想改用 $1\times5$。如果在第一步留下的内层乘二上再分块，得到的是**嵌套在原来块里的新分块**。如果希望两套块形成为并列的候选，第二次尝试从哪里开始就很重要。

<Attempts />

## 序列控制如何处理诊断

[第一份脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/suppress.mlir)用 `transform.sequence` 包住这些操作。改成 `failures(propagate)` 时，第二步的可抑制失败向外传播，最终命令报错。这次运行没有交出一个可供调用的候选。报错本身不表示先前的改写已经撤销。

改回 `failures(suppress)`，[顺序解释器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Transform/IR/TransformOps.cpp#L1780-L1804)处理这次可抑制失败，继续执行后面的指令。本例下一条就是结束区域。查看[所得程序](../../../../../examples/mlir/tensor-compiler/scheduling/results/suppress.mlir)，两层循环的步长仍为 2 和 3。驱动还将它与[只做第一步](../../../../../examples/mlir/tensor-compiler/scheduling/results/strict.mlir)的结果按规范化后的文本比较，两者相同。

仅仅把原程序的形状、值和输出算对，不能区分“什么都没做”和“做完第一步后停下”。在这里，循环结构直接回答了这个问题。

## 让两个候选从同一函数出发

[第二份脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/retry.mlir)选择一个 `func.func` 作范围，把两条路线写进不同区域。下面是控制结构，区域内的匹配与类型已省略。

```mlir
transform.alternatives %f : !transform.any_op {
^bb0(%arg: !transform.any_op):
  // 在 %arg 内重新匹配，先做 [2,3]，再故意选择不支持的目标
  transform.yield
}, {
^bb1(%other: !transform.any_op):
  // 在 %other 内重新匹配，只做 [1,5]
  transform.yield
}
```

[固定版实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Transform/IR/TransformOps.cpp#L136-L214)先检查作用范围。接下来为第一条路线克隆范围内的操作，把区域参数关联到副本。可抑制失败使这次尝试结束，副本被丢弃。第二条路线从原函数的新副本出发。成功后用成功副本替换原范围。

[最终程序](../../../../../examples/mlir/tensor-compiler/scheduling/results/retry.mlir)与独立从原函数只做 $1\times5$ 的结果相同。矩阵宽度正好是 5，列循环只执行一次，规范化后只剩行循环。用“最终还剩几层循环”倒推扩展刚返回时给了几个句柄，会把中间的规范化漏掉。

## 能撤回哪些改动

这里的 `func.func` 具有 `IsolatedFromAbove`，不直接捕获外层 SSA 值。克隆它时，参数、计算和返回可以一起处理。范围还不能包含正在执行的调度程序。脚本要在每个副本里重新取得目标，不能拿原函数内部的句柄当作副本里的对象。

这种隔离只覆盖被复制和替换的 IR。假如一个扩展顺手向外部文件追加了一行记录，丢弃 IR 副本不会撤销那次写入。克隆本身也有编译时间和空间成本。若只需提前检查一个属性，先匹配再选择可能更合适。

最后，把第二步换成对已经消耗的句柄再次查询。解释器发现了不合法的引用。[两种外层组织都停止](../../../../../examples/mlir/tensor-compiler/scheduling/results/diagnostics.txt)，没有把它当作“这个候选碰巧不合适”。这正是备选策略不能用来掩盖调度程序自身错误的原因。
