---
title: 从 scf.for 到控制流图，尾块与循环携带值
description: 用最后一个不满四项的块推导入口边、回边和退出值，再辨认矩阵循环里由存储传递的状态。
keywords: SCFToControlFlow、CF、基本块、循环回边、尾块、块参数
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Coverage from './Coverage.vue'
</script>

# 从 scf.for 到控制流图，尾块与循环携带值

将 n 个元素每四项分成一块。下标每次前进 4，本轮实际覆盖的元素却可能不到 4 个。[`@cover`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/scalar.mlir)把这两种进度分别保存在归纳变量 i 和累计量 s 中。n 非负，且第一次越过或到达上界的 i 也应当能用所选有符号索引类型表示。

```mlir
%total = scf.for %i = %z to %n step %d iter_args(%s = %z) -> (index) {
  %left = arith.subi %n, %i : index
  %w = arith.minui %left, %d : index
  %next = arith.addi %s, %w : index
  scf.yield %next : index
}
```

取 n 为 10。循环头最后一次判断条件时 i 已经到 12。若把循环结果直接换成此时的 i，就凭空多算了两个元素。

<Coverage />

## 两条边给同一对块参数赋值

对照[控制流图的文本](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar-cf.mlir)，`^bb1` 是循环头。把编号还原后，两条传参的边可以写成

```mlir
// 入口
cf.br ^head(%z, %z : index, index)
// 循环体末尾
cf.br ^head(%iNext, %sNext : index, index)
```

循环头按位置把来值交给 i 和 s。`arith.cmpi slt` 成立就进循环体，否则到出口。循环体内先算 `left`，用 `cmpi ult` 加 `select` 取小值。出口直接使用头部的 s。进入出口只有这一条路径，头部定义支配出口，无须再加一次参数传递。

证明出口值只要维持 $s=\min(i,n)$。初始为 0。能进入体内就有 $i<n$，故 $s=i$，剩余 $n-i$ 严格为正。更新后

$$
s'=i+\min(n-i,4)=\min(n,i+4)=\min(n,i').
$$

退出时 $i\ge n$，所以 $s=n$。当 n 为零，入口边送来的 s 直接成为答案。这里的步长为正常量。不要将归纳变量任意回绕到负数后仍能退出当成循环语义的一部分。

## 矩阵乘加的回边为何只传一个值

在[矩阵 CFG](../../../../../examples/mlir/tensor-compiler/buffers/results/cfg.mlir)中找到 `^bb5`。从 `^bb4` 来时 k 为零，从 `^bb6` 回来时传入 `%15`，也就是 k 加一。上一节的部分和去了哪里？

`^bb6` 既读取 `%alloc[%4,%6]`，又写回同一格。两次进入该块之间，i 和 j 不变，缓冲中的内容已经更新。跨迭代的依赖仍在。只数循环头的参数会漏掉这条经由内存传递的依赖。
