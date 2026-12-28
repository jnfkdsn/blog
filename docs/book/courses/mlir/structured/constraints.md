---
title: 静态形状验证与运行时维度检查
description: 把七个轴长分成三个相等组，用同一组关系实现 verifier 和运行时断言。
keywords: 动态维、形状约束、维度相容、Verifier、tensor.dim、cf.assert、静态检查、动态检查、形状守卫
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import ShapeCheck from './ShapeCheck.vue'
</script>

# 静态形状验证与运行时维度检查

把下面四个类型交给 `lesson.matmul_bias`。第三个操作数有一个问号。需要等到运行时才能知道这次调用是否相容吗？

```text
A        tensor<2x3xi32>
B        tensor<3x4xi32>
init     tensor<2x?xi32>
bias     tensor<5xi32>
```

B 已经决定结果应有 4 列，偏置却有 5 项。初值的列数无论取多少都救不了它。用 `runs/tensor-opt inputs/bad-width.mlir` 就能看到 [`N mismatch: 4 vs 5`](../../../../../examples/mlir/tensor-compiler/structured/results/rejections.txt)，连分解也不需要运行。

## 从每个坐标的用途列出相等组

看定义 $D[i,j]+\sum_k A[i,k]B[k,j]+b[j]$。字母 $i$ 同时给 A 和 D 选行，$k$ 在 A 上选列、在 B 上选行，$j$ 则同时出现在三个地方。写 `A0` 表示 A 第 0 轴的长度，便得到

| 迭代轴 | 必须相等的长度 | 全动态时采用的比较 |
|---|---|---|
| M | A0、D0 | A0 = D0 |
| K | A1、B0 | A1 = B0 |
| N | B1、D1、b0 | B1 = D1，B1 = b0 |

这张表既规定了哪些条件必须成立，也解释了为什么不需要比较所有的两两组合。同一行里只要每项都等于第一项，任意两项当然也就相等。含 $r$ 项的一行只需 $r-1$ 条连接，总数为 $7-3=4$。

若删去任一连接，两侧就可分别填入不同的数，其余比较仍成立。例如删掉 B1 与 b0 的连接，令 N 为 4，偏置只有 1 项。余下三条都能通过，而按 $j$ 直接取偏置会越界。这里讨论的是这个接口要求的严格相等。若要允许长度 1 自动广播，连访问规则都要一起改。

<ShapeCheck />

## 静态验证不能只做相邻比较

[广播的零宽反例](./bounds.md#零长度也要参加相容性检查)提醒我们，0 也要当作已知长度参加比较。若 B 有 3 列而 D 有 0 列，这两个长度已经冲突，无需等到执行时再试。

[操作定义](../../../../../examples/mlir/tensor-compiler/structured/Lesson.td)先要求四个输入与两个结果都是有阶张量。接着 [`MatmulBiasOp::verify`](../../../../../examples/mlir/tensor-compiler/structured/tensor-opt.cpp)检查阶、元素类型和编码，明确限制两项结果的类型都与初值相同。它还需要找出每个相等组中**已知**的长度。

考虑开头的 $(4,?,5)$。如果只要某一边是问号就放过，那么相邻比较 $(4,?)$ 和 $(?,5)$ 都不会失败。但“目前尚未发现矛盾”没有传递性。这和运行时已获得具体数后用等号传递完全不同。

实现中为每组保留一个 `known`。扫描到动态长度就略过，遇到第一个静态长度就记住，以后每个静态长度都必须和它相同。扫描过任意前缀后，要么还没有静态信息，要么所有已知长度都等于记录值。因而这一次遍历一定能发现两个已知值之间的矛盾。零是普通的已知长度，不能拿它作“尚未遇到”的标志。

## 动态检查放在第一次使用之前

下面换成[全动态输入](../../../../../examples/mlir/tensor-compiler/structured/inputs/contract.mlir)。两个 `?` 互不绑定，哪怕 A 与 B 的类型打印出来完全相同。`checkShapes` 重用刚才的分组，在每组中选第一项和其余各项比较。两边都是静态值时验证器已经处理，否则构造维度查询与断言。以下是其中一条，名称已简化。

```mlir
%k1 = tensor.dim %a, %one : tensor<?x?xi32>
%k2 = tensor.dim %b, %zero : tensor<?x?xi32>
%ok = arith.cmpi eq, %k1, %k2 : index
cf.assert %ok, "K mismatch"
```

[实际分解结果](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)的两份函数都先完成四条检查，再进入 `linalg.matmul`。检查只需要各轴的长度，无须先读任何矩阵元素。假如先做乘法再检查内积长度，即使最终没有交付错误的矩阵，内部也可能已经访问了不存在的元素。

本例选择 `cf.assert` 规定调用失败，当前 CPU 路径最终会终止进程。[实验](../../../../../examples/mlir/tensor-compiler/structured/native.py)在独立子进程里一次只改一个长度，核实消息与终止方式。面向服务的实现可以在入口返回错误状态或分派另一套合法计算，不能指望这里有自动回退。

即使 $M=0$，所有轴仍按接口约定核对。没有实际读取可以解释为什么某一次错误输入碰巧不越界，却不能让要求拒绝的调用合法返回空矩阵。
