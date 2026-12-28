---
title: 矩阵乘加与偏置的两次复制
description: 从调用者的返回要求逆推每个目的缓冲的内容，改写偏置的输入输出以消去一次预复制。
keywords: linalg.matmul、linalg.generic、目的操作数、初值、缓冲复用、内存复制消除、tensor.empty
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import CopyPath from './CopyPath.vue'
</script>

# 矩阵乘加与偏置的两次复制

回到第 37 章的[两份张量函数](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)。两者都计算

$$
C=D+AB,\qquad Z[i,j]=C[i,j]+b[j].
$$

D 必须保留。`@last` 只返回 Z，`@both` 还返回 C。先看[缓冲化的结果](../../../../../examples/mlir/tensor-compiler/buffers/results/buffers.mlir)，两份程序都为矩阵乘法申请了存储，先将 D 复制进去。到了加偏置这一步，只有 `@both` 还多出一次复制。

## 第一次复制给归约提供起点

`linalg.matmul` 把 D 放在 `outs` 里。令 $U$ 为实际用于累加的缓冲，第 $t$ 项处理完后，每一格应当满足

$$
U[i,j]=D[i,j]+\sum_{k=0}^{t-1}A[i,k] B[k,j].
$$

取 $t=0$，在任何一次累加发生之前，U 的每一格都必须是 D 中的相应元素。只读约定排除了直接写 D。给 U 新空间而不提供 D，会让第一次累加读到没有定义的内容。即使 K 为 0，结果也该等于 D。

## 第二次复制同时涉及两个使用者

偏置操作把 C 当成 `outs`，在标量区域读取这格的旧值，算出旧值加偏置再写回。`@last` 中，这一格读完以后再没有人要求原来的 C。在相同坐标上读后写即可。`@both` 中，返回操作还要用 C。若也在原位置写回，调用者就会拿到两份 Z。

<CopyPath />

于是这一版 `@both` 为 Z 新建缓冲，并先填入 C。这里有两条不同的原因。要保留 C，解释了为什么不能覆盖它。加法要读自己目的地里的数，解释了为什么申请新空间后还要复制。

## 保留两份结果一定要复制 C 吗

保持数值要求不变，把 C 从目的操作数改为只读输入。用一个同形状的 `tensor.empty` 提供新的目的地。改变前后的标量数据流可以写成

```text
原写法   ins(b)    outs(C)      yield 旧目的值 + b[j]
新写法   ins(b,C)  outs(empty)  yield C[i,j] + b[j]
```

[替代区域](../../../../../examples/mlir/tensor-compiler/buffers/inputs/separate.mlir)的第三个块参数无人使用。两个并行轴使每个输出坐标正好被覆盖一次，新的目的缓冲无需预先含有 C。[Linalg 的外部模型](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.cpp#L99-L114)正是通过标量区域是否使用对应参数来判断这里的读取。

[实际分解](../../../../../examples/mlir/tensor-compiler/buffers/results/separate.mlir)中 `@both` 仍然分配两次，只剩 D 到累加缓冲的一次复制。[16 种输入布局的实调](../../../../../examples/mlir/tensor-compiler/buffers/results/variants.txt)都得到两份正确结果。省下的是这处 IR 中的一次预复制，没有测量机器上的总流量或运行时间。

反过来，若只需 Z，原来的 `@last` 已经可以把 C 就地改成 Z。机械地把所有目的操作数改成独立的空张量，反而可能放弃已有的复用机会。
