---
title: 张量的值语义与一次元素更新
description: 在更新之后同时读取新旧张量，沿 SSA 找到每次读取依赖的版本。
keywords: 张量值、SSA、动态形状、tensor.dim、tensor.extract、tensor.insert、值语义
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 张量的值语义与一次元素更新

[第 1 章](../representation/representations.md)的矩阵乘法按小块交付结果。算好右下角两格以后，怎样把它们放回一张已有十三格算好的矩阵？在数组上，给两个位置赋值就够了。再加一个要求，调用者还想查看更新前的矩阵。刚才那两次赋值可能已经毁掉了它想看的内容。

接下来的张量编译从这里起步。先说明**更新前后分别可以读到什么**，继而把逐个位置的计算写成结构化算子。到第 37 章，同一份矩阵乘法要交给两种调用者，其中一位还要读取加偏置前的矩阵。至于实际用几块内存、能否把一次更新编成在原地址上的写入，后面要靠用途与写权限来判断。

## 插入之后再读旧值

先把更新缩到一格。下标从 0 开始，给 `%x` 传入

$$
X=\begin{bmatrix}0&1&2&3&4\\10&11&12&13&14\end{bmatrix}.
$$

[`@patch`](../../../../../examples/mlir/tensor-compiler/structured/inputs/values.mlir) 的主体如下。`%one`、`%two`、`%zero` 是 `index` 常量，`%v` 是整数 99。

```mlir
%y = tensor.insert %v into %x[%one, %two] : tensor<?x5xi32>
%old = tensor.extract %x[%one, %two] : tensor<?x5xi32>
%now = tensor.extract %y[%one, %two] : tensor<?x5xi32>
%rows = tensor.dim %y, %zero : tensor<?x5xi32>
```

两次读取都在 `insert` 之后。`%old` 从 `%x` 读取第 1 行第 2 列，结果是 12。`%now` 读的是 `%y` 的同一个位置，得到 99。把两行读取交换一下，各自拿到的数也不会变。

`tensor.insert` 定义了另一个张量值。给定任意合法坐标 $p$，它的定义是

$$
Y[p]=\begin{cases}
99 & p=(1,2),\\
X[p] & \text{其他位置}.
\end{cases}
$$

这条式子还告诉我们，哪怕后面再也没有人直接读 `%x`，构造 `%y` 也不能随便丢掉 X 的其余九个元素。反过来，如果后面唯一的用途是读 `%y[1,2]`，编译器就有机会让这次读取直接使用 `%v`。能从定义推出这个等式，和某条现成的优化规则能识别它，是两件事。

## 动态的行数也属于这个值

`tensor<?x5xi32>` 已知有两条轴，每行有 5 个 `i32`，行数留到运行时确定。`tensor.dim %y, %zero` 问第 0 轴有多长。这里返回 2。插入前后形状相同，查询 `%x` 也行。

同一个函数能接收 8 行，类型上甚至允许 0 行。可它无条件访问第 1 行，因此这段计算只对行数至少为 2 的输入有定义。程序如果要服务任意行数，就得在进入这段计算前建立这个条件，或给行数不足的调用另定行为。类型里的问号不会自动生成检查。

## SSA 中的张量和指向存储的句柄

把 `%x` 和 `%y` 看成两张数学上的表，已经足够解释这段程序。可以真的复制 X 再改一格，也可以先把旧的 12 读出来，在允许写入且没有其他旧读的条件下复用原位置。两种实现必须交出同一组结果。

注意 SSA 本身只保证一个名字有一个定义。指向可变存储的句柄也可以只定义一次，而同一地址两次读出的数完全不同。这里从 `%x` 仍然读到 12，依据是 [Tensor 方言的操作语义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L785-L827)。

[实验包](../../../../../examples/labs/index.md#mlir)里的[第一组执行记录](../../../../../examples/mlir/tensor-compiler/structured/results/elements.txt)首行是 `[12, 99, 2]`。下一节把一个坐标换成一组坐标。要得到同样精确的更新规则，先得说清切片里的第 $q$ 个元素在原表的什么位置。
