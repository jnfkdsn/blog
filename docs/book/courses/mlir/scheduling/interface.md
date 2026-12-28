---
title: TilingInterface 如何连接通用循环与算子实现
description: 顺着 SCF 分块驱动和 Linalg 模型，区分从迭代块生成局部操作与按结果块请求计算。
keywords: TilingInterface、tileUsingSCF、SCFTilingResult、getResultTilePosition、getTiledImplementation、投影置换
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# TilingInterface 如何连接通用循环与算子实现

上一节的循环可以包住乘二，也可以包住转置。循环外形相似，写回坐标却未必相同。设某个操作在迭代 $(i,j)$ 写结果 $(j,i)$。迭代块从 $(2,3)$ 开始，大小为 $1\times2$。输出补丁应该落在 $(3,2)$，形状为 $2\times1$。通用循环驱动若总把自己的归纳变量当成写回位置，就写错了。

这说明接口需要同时表达两个空间。**迭代块**说哪些工作交给这次循环，**结果块**说这些工作产出了哪一部分值。分块和融合从不同的一端进入。

## 从迭代域出发给操作分块

以最后的乘二为例。[SCF 驱动](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L936-L1054)拿到一个实现 `TilingInterface` 的操作，以及用户给的块大小。沿这条串行路径，可以把它和模型的分工读成四步。

- `getIterationDomain` 给出每个迭代轴的起点、范围大小和步长。乘二有两轴。每轮处理多少点是调度另外提供的 2 和 3。
- 驱动生成循环并计算本轮偏移、实际大小。到右下角，传给操作的是 `[2,3]` 和 `[1,2]`。
- `getTiledImplementation` 在循环体内创建切片和局部操作。Linalg 模型依据各操作数的索引映射[生成局部操作数并克隆计算](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp#L115-L151)。两个输入可能投到完全不同的轴。
- `getResultTilePosition` 告诉驱动第几个结果的哪一块已被算出。驱动据此[插入补丁、构造循环返回值](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L399-L464)。乘二的输出映射是恒等，转置的例子则要交换两轴。

`getLoopIteratorTypes` 另行提供哪些轴是并行、哪些是归约等信息。即便框架能生成矩形循环，也不能凭矩形形状推断不同块的更新可以同时执行。

## 从结果块出发融合生产者

现在消费者已经分好了块，局部乘二要求读乘法结果的 `[2,3]`、`[1,2]`。若把这两个数组直接当成乘法的迭代范围，会连第三个轴都没交代。

生产者的 `generateResultTileValue` 接受**结果编号**和结果块。对这个矩阵乘法，[Linalg 实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp#L227-L269)先调用 `getIterationDomainTileFromResultTile`。它检查结果索引映射是否为投影置换，然后把结果中的轴对应回迭代轴。

```text
结果轴             i    j
结果偏移           2    3             大小   1  2
写映射           (i, j, k) → (i, j)
迭代偏移           2    3    0        大小   1  2  4
```

投影置换的每个结果取一个独立的维度，允许改变顺序和略去一些维度。保留下来的轴可以直接填入对应区间。对于没出现的 k，[模型从完整迭代域取得它的范围](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp#L153-L170)。恢复迭代块之后，又可以使用刚才的 `getTiledImplementation`。这正是第 46 章取逆像在一个常见特例上的实现。

若映射把两轴相加，给定一个结果区间得到的可能是斜带。即便数学上能写出整组整数约束，也不能靠分发各轴的偏移和大小恢复那条斜带。这里的投影置换检查限定了这条实现路径。

## 三种返回值不能互换

[接口的 `TilingResult`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/TilingInterface.h#L26-L37)分别记录新操作、局部结果值和新建的切片操作。局部值可以喂给同块的消费者，切片又提供了继续向上寻找生产者的位置。

[SCF 驱动的返回值](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/Transforms/TileUsingInterface.h#L130-L155)还记录循环和合并结果。给旧消费者的外部使用者换操作数时，需要的是已经补齐所有块的 `mergeResult.replacements`。把内层局部值交给循环外的 `return`，除了尺寸可能不符，还违反了 SSA 作用域。等到第 50 章亲手调用驱动，这个区别就会落实为一次 `replaceOp`。
