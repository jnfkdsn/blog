---
title: 从 linalg.softmax 分解出四段结构化计算
description: 用 Transform 的分解接口读取索引映射，解释为什么 NaN 初值要和 maxnumf 一起理解。
keywords: linalg.softmax、DecomposeOpInterface、transform.structured.decompose_interface、arith.maxnumf、NaN
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

<script setup>
import SeedFold from './SeedFold.vue'
</script>

# 从 linalg.softmax 分解出四段结构化计算

[可执行的起点](../../../../../examples/mlir/kernels/softmax.mlir)很短。输入和输出由调用者分别分配，函数内部先把输入当作张量值。下面的 `%empty` 来自 `tensor.empty`，形状取自输入。

```mlir
%p = linalg.softmax dimension(1) ins(%x : tensor<?x?xf32>)
     outs(%empty : tensor<?x?xf32>) -> tensor<?x?xf32>
```

`dimension(1)` 指定第二维。只看这一句就知道每行各做一次 Softmax，却读不出分母先加哪一项，也看不到指数的去向。要观察这版编译器具体采用的算法，可以请操作自身把计算展开。

## Transform 怎样找到分解规则

[调度文件](../../../../../examples/mlir/kernels/decompose.mlir)先匹配操作名，再把命中的操作交给 `transform.structured.decompose_interface`。这个变换负责发起请求。如何求最大值、怎样构造输出，由 [MLIR 20.1.8 的 SoftmaxOp 实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L2877-L2919)决定。想改变初始化，应该先读这个方法。

[展开、规范化和公共子表达式消除后的 IR](../../../../../examples/mlir/kernels/results/expanded.mlir)只用了两张坐标映射。

```mlir
#map  = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
```

固定一次迭代 $(2,4)$。第一段读输入 `%0` 上的 `[2,4]`，通过 `#map1` 找到要更新的下标为 2 的累加器。第二段仍读这个输入，但从第一段结果 `%4` 取下标为 2 的最大值，更新的位置变成了 `%5[2,4]`。映射 `#map1` 从输出侧移到了输入侧。同样“忽略列号”，写时让多列贡献给同一行，读时让多列共享这个结果。还要结合前一段的 `reduction` 声明和块内合并操作，才能知道这些贡献怎样相遇。

沿 `%5` 往后看。它一次作为求和的输入，另一次作为最后一次除法的分子。`%7` 是各行分母，`%8` 是概率。这里已经能画出权重的两个使用点。

## 归约初值 0xFFC00000 从哪里来

先读第一段填充值和归约体中的两行。中间省略了 `linalg.fill` 和循环声明。

```mlir
%cst_0 = arith.constant 0xFFC00000 : f32
// ...
%9 = arith.maxnumf %in, %out : f32
```

这个位型是安静 NaN。第一次归约若读到 $-8$，两个实参就是 $-8$ 和 NaN。[`maxnumf` 的规则](https://mlir.llvm.org/docs/Dialects/ArithOps/#arithmaxnumf-arithmaxnumfop)规定恰好一个实参是 NaN 时取另一个。因此第一项直接成为当前最大值。此后实参都是有限数，每次更新都维持“已读前缀的最大值”。求和段用的是另一对搭配，零和 `arith.addf`。

<SeedFold />

如果把初值设成零，图中全负行的最大值会错。差值仍然只是整体平移，温和的样例可能照样产出看似正确的概率。把每项都降到 $-1000$ 以下，零初值便失去了防止分母整体下溢的作用。

源码里调用 `getIdentityValue` 时还能看到 `useOnlyFiniteValue=true`。跟进 [Arith 的分支](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L2529-L2534)，这版对 `maxnumf` 直接构造 NaN。把实参名字当成生成结果，会错过这件事。

[对照程序](../../../../../examples/mlir/kernels/contrast.py)保留填充，只将 `maxnumf` 换成会传播 NaN 的 `maximumf`。IR 依然可以编译。三个有限输入行的 [15 个概率全变成 NaN](../../../../../examples/mlir/kernels/results/contrast.txt)。做归约改写时，要搬走的是初值和更新规则共同定义的那次折叠。
