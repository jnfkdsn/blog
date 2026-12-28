---
title: 从 Linalg 索引映射生成循环与标量读写
description: 把矩阵乘加与列偏置展开为两组循环，用归约不变式核对初值、每次写回和空归约。
keywords: convert-linalg-to-loops、Linalg、循环边界、归约、标量化、scf.for
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Partial from './Partial.vue'
</script>

# 从 Linalg 索引映射生成循环与标量读写

[`@both` 的缓冲版本](../../../../../examples/mlir/tensor-compiler/buffers/results/owned.mlir)已经规定 C 和 Z 存在哪里。要从这条矩阵乘加得到可执行的程序，还得分别确定**哪些迭代会读写同一格**，以及**每次写回的数是怎样算出来的**。

本章先从索引映射恢复循环，沿控制流追踪每次更新。到[最后一个不满四项的块](./control.md)，这两件事的区别会格外清楚。循环条件决定还要不要执行一次，循环体里的标量运算决定这次处理几项。后半章就从这一次计算出发，看标量的位宽、求值顺序和表示怎样约束指令的选择。

先把目标缩到 C 的一个元素。假定它的初值为 10，归约轴长为 2，两项乘积依次是 −3 与 8。在哪一行代码执行完以后，可以从 C 中读出 7？

## 先求循环边界，再算各自的下标

`linalg.matmul` 的三个迭代维依次记作 i、j、k。A 用 $(i,k)$，B 用 $(k,j)$，C 用 $(i,j)$。由 A 的第一轴取得 M，由 B 的第二轴取得 N，再由 A 的第二轴取得 K，便能生成三层循环。这里多个操作数可以提供同一维的长度。前面的形状检查保证它们相等。生成三个上界不会顺带检查其他来源是否一致。

[`convert-linalg-to-loops` 的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Loops.cpp#L128-L238)将每个索引映射应用到当前的一组归纳变量上，为标量区域准备所需的值，再按输出映射写回区域产出的标量。把[生成的循环](../../../../../examples/mlir/tensor-compiler/buffers/results/loops.mlir)换回数学名字、略去类型如下。

```mlir
scf.for %i = %zero to %M step %one {
  scf.for %j = %zero to %N step %one {
    scf.for %k = %zero to %K step %one {
      %a = memref.load %A[%i, %k]
      %b = memref.load %B[%k, %j]
      %old = memref.load %C[%i, %j]
      %p = arith.muli %a, %b
      %next = arith.addi %old, %p
      memref.store %next, %C[%i, %j]
    }
  }
}
```

<Partial />

图里跟踪的是 $(1,2)$。第一轮 `store` 结束后就能读到 7，下一轮又通过 `load` 取得这个部分和。输出映射省去了 k，恰好使连续两轮访问同一个 C 元素。偏置加法的另一组循环只含 i 和 j，每次去偏置向量读第 j 项。

## 用归约前缀检查每个写回

对固定的 i、j，已完成 t 轮时，该位置应为

$$
D[i,j]+\sum_{k=0}^{t-1} A[i,k] B[k,j]\pmod {2^{32}}.
$$

进入循环前复制 D，给出 $t=0$ 的值。循环体读这一格，只增加第 t 项，再写回原位。不同输出坐标使用不同的输出位置，其他坐标的迭代不会改变这个结论。取 $t=K$ 就得到 C。随后 Z 从 C 的副本出发，每格恰好加一次偏置。若 K 为 0，乘加体一次也不执行，复制的初值仍须参与偏置加法。M 或 N 为 0 时则连输出坐标都没有。

这份 IR 的循环体合计执行 $MNK+MN$ 次标量写回，另有两次整块复制。以后若把部分和放到循环携带的标量中，一个非空归约可以只在最后写回一次。能否省掉中间的存储，要看有没有其他读者观察到这些中间值。上面的数目描述这一版 IR，后端仍可能继续提升加载或消去存储。
