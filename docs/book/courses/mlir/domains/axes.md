---
title: StableHLO 的显式广播与轴对应
description: 将同一偏置改写为 broadcast_in_dim 与 add，用方阵区分两个都能通过形状检查的程序。
keywords: StableHLO、broadcast_in_dim、broadcast_dimensions、张量轴、JAX、图交换
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# StableHLO 的显式广播与轴对应

再把一维向量 $v=[10,20,30]$ 传给另一套系统，要求它将这三个数加到三列上。这次输入连表示“只有一行”的轴也省掉了。那个轴原来携带的信息去哪了？

在 [JAX 入口](../../../../../examples/mlir/domains/exchange.py)里，调用者明确指定向量的第 0 轴对应矩阵的第 1 轴。

```python
def plus(matrix, vector):
    return matrix + jax.lax.broadcast_in_dim(vector, matrix.shape, (1,))
```

用 `jax.jit(plus).lower(a, v).compiler_ir(dialect="stablehlo")` 取得[模块](../../../../../examples/mlir/domains/results/matrix.mlir)。它和本章开头的 TOSA 示例来自两份独立输入。

```mlir
%0 = stablehlo.broadcast_in_dim %arg1, dims = [1]
     : (tensor<3xf32>) -> tensor<2x3xf32>
%1 = stablehlo.add %arg0, %0 : tensor<2x3xf32>
```

## 从输出坐标反查较低阶的输入

这里的 `dims` 按**输入的轴顺序**列出对应的输出轴。只有一个输入轴，所以只有一项。`[1]` 表示输入下标跟着输出坐标的第 1 个分量变化，轴号从 0 开始。查询 $(i,j)$ 时读 `v[j]`。没有输入轴对应输出的行轴，改变 $i$ 因而不改变读到的数。

更一般地，令 $d_k$ 是列表第 $k$ 项，$o$ 是输出坐标。若输入轴 $k$ 长度为 1，该轴总读 0。否则读 $o_{d_k}$，这就要求该输入轴与对应输出轴等长。对应的输出轴必须存在且互不重复。可以对照 StableHLO 对 [`broadcast_in_dim`](https://openxla.org/stablehlo/spec#broadcast_in_dim) 的规定。

这里的 [`stablehlo.add`](https://openxla.org/stablehlo/spec#add) 接收的已经是两张同形的浮点表。若要生成前面那样的一次循环，沿 `add` 的第二个操作数回到广播，复合两次下标查询，就得到 $(i,j)\mapsto(i,j)\mapsto j$。TOSA 版的第二个输入带着单位轴，得到 $(i,j)\mapsto(0,j)$。在约定 $B[0,j]=v[j]$ 后，两种查询读到同一个值。两份程序就这样对应起来。显式广播给了我们一个可以追踪的中间结果，仍然允许把两步合成一次访问。

## 最容易漏过的轴错误

在两行三列上，把 `[1]` 改成 `[0]`，就要把三个数配给两行。注册了 StableHLO 的读取器[当场拒绝](../../../../../examples/mlir/domains/results/axis-error.txt)。现在换一个更难发现的错误，输入矩阵为

$$
\begin{bmatrix}1&2\\3&4\end{bmatrix},
\qquad v=[10,20].
$$

两条轴都长 2，两个程序完全合法。只看左上角和右下角又会读到相同结果，因为在对角线上 $i=j$。要分辨发送方到底把偏置加给了谁，必须找一个 $v[i]\ne v[j]$ 的位置。

| 轴对应 | 第一行结果 | 第二行结果 |
|---|---|---|
| `[1]`，按列 | 11，22 | 13，24 |
| `[0]`，按行 | 11，12 | 23，24 |

这就是[实测的两个方阵](../../../../../examples/mlir/domains/results/exchange.txt)。即使接收方严格检查了全部形状，错误的导出器仍有可能交付另一个合法程序。矩形用例检查约束能否发现不匹配，方形用例检查合法程序表达的含义。这两类样本值得同时保留。
