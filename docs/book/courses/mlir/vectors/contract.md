---
title: 从逐元素乘法恢复 vector.contract
description: 用索引映射吸收两次广播和一次换轴，比较先后次序不同的两条改写路径。
keywords: reduction_to_contract、transfer_permutation_patterns、索引映射、向量收缩、广播消除
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 从逐元素乘法恢复 vector.contract

上一节的向量程序已经能说清矩阵乘法的含义，却留下一个实际困难。只看 `arith.muli` 的两个输入类型，二者都是 2×3×4，完全看不出哪一个操作数沿输出行共享，哪一个沿输出列共享。若计划把它改成一系列外积，该从哪里找到这层结构？

## 从乘法和加法归约找到收缩

[第一条模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L143-L174)从 `vector.multi_reduction` 往回找。合并种类必须是加，直接提供待归约值的操作必须是它认识的乘法。这里是 `arith.muli`。若中间插入了一个对乘积的截断，就不能跳过去假装仍对原乘积求和。

可以先把整理中的一个中间状态写成三张映射。乘法的两个输入都已经扩到了完整的迭代形状，所以都用恒等映射。去掉归约轴得到结果映射。

```text
左操作数     (u,v,t) -> (u,v,t)
右操作数     (u,v,t) -> (u,v,t)
累加器和结果 (u,v,t) -> (u,v)
迭代器       parallel, parallel, reduction
```

这些信息连同两个因子和初始值，足以构造一次 `vector.contract`。它把按映射选取因子、相乘和合并三个动作放到同一个操作里。此时还没有消掉输入里的重复项。

## 把广播和转置并入索引映射

以右因子为例。把 B 的局部矩阵按原顺序读成 $B_0$，先换轴成 $B_1[v,t]=B_0[t,v]$，再沿 u 广播成 $B_2[u,v,t]=B_1[v,t]$。刚才收缩要取的是

$$
B_2[u,v,t]=B_1[v,t]=B_0[t,v].
$$

直接传入 $B_0$，把右映射换成 `(u,v,t) -> (t,v)`，每一项乘积都能拿到原来的因子。左因子同理，只需去掉 v。累加器不变，归约顺序也无需改变。

对照[最终的收缩](../../../../../examples/mlir/tensor-compiler/vectors/results/contract.mlir)，去掉包在外面的掩码、缩写名称后，能认出第 36 章的三张表。

```mlir
%r = vector.contract {
  indexing_maps = [affine_map<(u,v,t)->(u,t)>,
                   affine_map<(u,v,t)->(t,v)>,
                   affine_map<(u,v,t)->(u,v)>],
  iterator_types = ["parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
} %a, %b, %acc : vector<2x4xi32>, vector<4x3xi32> into vector<2x3xi32>
```

原先广播后的每份输入有 24 个逻辑位置，现在分别为 8 个和 12 个。乘法仍有 24 个贡献位置，外面的归约掩码也仍是 2×3×4。若把它缩到 2×3，例如最后一个 K 块只有一项有效，单靠每个输出一位就无法拒绝末尾的三项乘积。

## 为什么同一组模式提前运行会得到另一种程序

拿[原向量程序](../../../../../examples/mlir/tensor-compiler/vectors/results/blocks.mlir)做两次实验。每次都跑[同一组折叠模式](../../../../../examples/mlir/tensor-compiler/vectors/schedules/fold.mlir)，然后要求优先按外积展开。唯一区别是折叠前有没有执行 `--lower-vector-mask`。

| 观察点 | 直接折叠 | 先处理传送的外层掩码 |
|---|---|---|
| 传送的结果 | 外面还有 `vector.mask` | 掩码已成为读写操作数 |
| 收缩的两个因子 | 2×3×4 和 2×3×4 | 2×4 和 4×3 |
| 两个函数合计 | 12 次一维归约 | 8 次向量外积 |

这里数的是[静态操作](../../../../../examples/mlir/tensor-compiler/vectors/results/matrix.txt)。在右边，[掩码改写](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorMask.cpp#L208-L258)先暴露出直接传送，传送置换模式得以把隐含的广播、转置改写为显式操作。[收缩组合模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L2098-L2103)再把它们吸收入索引映射。左边依然能把乘后求和识别为收缩，但在本版这组模式下，因子仍是展开后的值。

两种表示都能表达同一批贡献。外积实现还需要认出“一个列片与一个行片相乘”的具体映射。知道计算在数学上等价，并不能保证这条模式在任何表示上都能匹配。
