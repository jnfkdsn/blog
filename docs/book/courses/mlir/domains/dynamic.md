---
title: 动态广播的形状条件与分支生成
description: 分清单行扩展、原样使用和形状拒绝三种情况，核对分支合流后的下标。
keywords: 动态形状、动态广播、tensor.dim、scf.if、形状守卫、广播合法性
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

<script setup>
import DynamicRows from './DynamicRows.vue'
</script>

# 动态广播的形状条件与分支生成

把偏置的类型从 `tensor<1x3xf32>` 改成 `tensor<?x3xf32>`。有些调用仍只传一行，另一些调用会给每行传各自的偏置。A 和结果始终是 `2×3`。

设调用时 B 有 $m$ 行。取结果第二行的最后一个数，访问式只有两种。

$$
C[1,2]=
\begin{cases}
A[1,2]+B[0,2]&m=1,\\
A[1,2]+B[1,2]&m=2.
\end{cases}
$$

这两个分支只定义在 $m\in\{1,2\}$ 上。若 $m=3$，两个地址倒是都读得到，**地址合法也无法为这个广播赋予含义**。

## 先在分支内把输入准备好

[转换后的 `rows`](../../../../../examples/mlir/domains/results/broadcast-linalg.mlir) 有两条 `linalg.generic`。从末尾往前读，最后一条的三张映射全是恒等，那里已经看不出广播。区别在于第二个输入来自 `scf.if` 的结果。

```mlir
%dim = tensor.dim %b, %c0 : tensor<?x3xf32>
%one = arith.cmpi eq, %dim, %c1 : index
%ready = scf.if %one -> (tensor<?x3xf32>) {
  // 此处的 generic 用 (0,j) 读取 B，写满一张 2×3 表 %wide
  %cast = tensor.cast %wide : tensor<2x3xf32> to tensor<?x3xf32>
  scf.yield %cast : tensor<?x3xf32>
} else {
  scf.yield %b : tensor<?x3xf32>
}
```

一行时先用一个只转交元素的标量区生成 `%wide`。`tensor.cast` 让两支的结果类型相同，实际行数仍是 2。两行时直接交出原输入。于是在允许的调用范围内，合流后的值总有两行。类型上虽然写着问号，证明这件事并不需要把类型改回静态，只需用上分支条件和入口约束。

<DynamicRows />

## 分派条件与合法性条件

在[这版转换器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L761-L843)生成的路径中，`%one` 负责选择实现。要是把“走了 else”当成“两行”的证明，就少用了一个前提。由 $m\ne1$ 得到 $m=2$，还需要知道 $m=1\lor m=2$。

[调用者](../../../../../examples/mlir/domains/native.py)接收已经展平成连续数组的输入，行宽固定为 3。A 必须有 6 个元素，B 只能有 3 或 6 个。检查通过才构造描述符，调用[宿主入口](../../../../../examples/mlir/domains/row-call.mlir)。对外来描述符还要检验它的形状和布局，单看元素总数无法推回这些条件。本实验自己创建描述符。

[实调记录](../../../../../examples/mlir/domains/results/graph.txt)中，两次输入的第一行都是 $[10,20,30]$。只传一行，第二行输出 $[14,25,36]$。另传一行 $[40,50,60]$ 后，第二行变为 $[44,55,66]$。零行和三行都由调用者拒绝，没有让机器代码尝试一次越界或无定义的广播。

生成分支还有别的办法。例如把整个加法分成两个版本，分别使用静态的两套映射，就不需要在张量层单独生成扩展后的 B。代价是两份加法代码。当前 IR 中能看到一个中间张量，是否真的会分配和写满一块额外内存，还得继续读缓冲化和融合的结果。
