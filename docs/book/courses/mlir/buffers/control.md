---
title: 从 scf.for 到控制流图，尾块与循环携带值
description: 用尾块推导循环头与回边，分开追踪控制流转换和最小值运算的展开。
keywords: SCFToControlFlow、convert-scf-to-cf、arith-expand、arith.minui、CF、基本块、循环回边、尾块、块参数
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

循环头按位置把来值交给 i 和 s。`arith.cmpi slt` 成立就进循环体，否则到出口。循环体内先算 `left`，再取它与 4 中较小的一项，加到 s 上。出口直接使用头部的 s。进入出口只有这一条路径，头部定义支配出口，无须再加一次参数传递。

证明出口值只要维持 $s=\min(i,n)$。初始为 0。能进入体内就有 $i<n$，故 $s=i$，剩余 $n-i$ 严格为正。更新后

$$
s'=i+\min(n-i,4)=\min(n,i+4)=\min(n,i').
$$

退出时 $i\ge n$，所以 $s=n$。当 n 为零，入口边送来的 s 直接成为答案。这里的步长为正常量。不要将归纳变量任意回绕到负数后仍能退出当成循环语义的一部分。

## 循环条件与尾块宽度分别由哪个 Pass 展开

最后一块开始时 $i=8$。循环头要判断 $8<10$，循环体要算 $\min(10-8,4)$。打开刚才的控制流图，会在两个地方各看到一次比较。要知道它们从哪里来，可以对[原始文件](../../../../../examples/mlir/tensor-compiler/buffers/inputs/scalar.mlir)分别运行两条命令，只看 `@cover`。

```sh
mlir-opt inputs/scalar.mlir --convert-scf-to-cf
mlir-opt inputs/scalar.mlir --arith-expand
```

下表省略算术操作的 `arith.` 前缀。

| 转换 | 循环控制 | 本轮宽度 |
|---|---|---|
| 无 | `scf.for` | `minui` |
| 只转控制流 | `cmpi slt` 和 `cf.cond_br` | `minui` |
| 只展开算术 | `scf.for` | `cmpi ult` 和 `select` |
| 先展开算术，再转控制流 | `cmpi slt` 和 `cf.cond_br` | `cmpi ult` 和 `select` |

[控制流转换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp#L317-L380)生成的比较决定去哪个块。这里 $8<10$ 成立，程序进入循环体。[无符号最小值的展开](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp#L155-L169)生成的比较决定用哪个值。这里 $2<4$ 成立，`select` 选出 2，控制流没有分叉。等到 $i=12$，只需做循环头的判断，取宽度的比较已经不会执行。

## 矩阵乘加的回边为何只传一个值

在[矩阵 CFG](../../../../../examples/mlir/tensor-compiler/buffers/results/cfg.mlir)中找到 `^bb5`。从 `^bb4` 来时 k 为零，从 `^bb6` 回来时传入 `%15`，也就是 k 加一。上一节的部分和去了哪里？

`^bb6` 既读取 `%alloc[%4,%6]`，又写回同一格。两次进入该块之间，i 和 j 不变，缓冲中的内容已经更新。跨迭代的依赖仍在。只数循环头的参数会漏掉这条经由内存传递的依赖。
