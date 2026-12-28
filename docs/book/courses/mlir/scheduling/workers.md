---
title: scf.forall 的共享输出与并行切片组装
description: 从虚拟执行者坐标求出每块的写集合，证明无遗漏、无重复并解释未写位置的语义。
keywords: scf.forall、shared_outs、in_parallel、tensor.parallel_insert_slice、并行切片、冲突写
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

<script setup>
import Workers from './Workers.vue'
</script>

# scf.forall 的共享输出与并行切片组装

回到原始的 `@both`。矩阵乘法已经得到 C，接下来要把列偏置加到每行上，形成 Z。每个位置只需要自己的 C 和一项只读偏置。把这最后一步分给多个执行者，不必先决定哪个执行者的结果传给下一个。

[实际的并行版本](../../../../../examples/mlir/tensor-compiler/scheduling/results/forall.mlir)中，循环头和结尾可以简写成

```mlir
%Z = scf.forall (%u, %v) in (%nr, %nc)
    shared_outs(%out = %C) -> (tensor<?x?xi32>) {
  // 从 %out 取局部矩阵，用本块的偏置计算 %patch
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %patch into %out[%r,%c] [%h,%w] [1,1]
      : tensor<?x?xi32> into tensor<?x?xi32>
  }
}
```

外面的 `%C` 提供初值。区域里的 `%out` 表示各执行者共同参与组装的那个输出，相关访问要通过这个块参数表达。最内层的插入操作没有自己的张量结果。完整的 `%Z` 在 `scf.forall` 结束时产生。

## 从执行者编号到输出坐标

执行者的行、列数量分别为 $\lceil M/2\rceil$ 与 $\lceil N/3\rceil$。编号 $(u,v)$ 是第几块，块的起点为 $(r,c)=(2u,3v)$。实际高度 $h=\min(2,M-r)$，宽度 $w=\min(3,N-c)$。

<Workers />

给任意合法输出 $(i,j)$，唯一可能的执行者是 $(\lfloor i/2\rfloor,\lfloor j/3\rfloor)$。它的矩形区间确实包含该点。这个唯一性同时给出覆盖和无重叠。更进一步，每个执行者只读自己负责的 C 区域，偏置可被多行共同读取，没有其他执行者来改写它。只证明写写不相交而忽略读写关系，会重新遇到本章开头的递推。

## 少写与多写的后果不同

[`tensor.parallel_insert_slice` 的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L1481-L1502)对每个返回位置分别给出约定。

- 恰有一个更新覆盖，结果取那个切片的相应值。
- 没有任何更新覆盖，保留初始目标在这里的值。若漏掉右下块，这里保留的是没有加偏置的 C。若目标来自 `tensor.empty`，就没有可依赖的初值。
- 多个更新覆盖同一位置，冲突写的语义未定义。即使两个补丁的数值碰巧相同，也不能拿“最后写入者胜出”当作组合规则。

图里的错误偏移只用来检查位置，没有运行竞争程序。把它换成沿 k 分块会遇到更一般的冲突。即使每个执行者算出的部分和都正确，向同一位置插入多个部分和也不会自动把它们相加。需要上一节那样的合并机制，或先保留彼此独立的部分结果，再另做一次归约。

## 空域与等待

M 或 N 为零，没有执行者，结果保留初始的空张量。K 为零时情况不同，C 来自 D，只要 M 和 N 非零，仍有执行者需要加偏置。

[`scf.forall` 是隐式同步点](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L319-L361)。后续使用 `%Z` 可以依赖合成已完成。它没有规定区域内某个编号一定比另一个先执行，也没有指定这些虚拟执行者对应多少 CPU 线程或 GPU 线程。若后来用异步启动实现它，仍须在相应的使用前兑现这项完成关系。
