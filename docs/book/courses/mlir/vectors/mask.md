---
title: 边界、填充值与掩码的坐标系
description: 让转置前后的形状不同，追踪掩码控制的读取与写回，判断哪些维度仍需界内保证。
keywords: in_bounds、vector.create_mask、vector.mask、padding、读掩码、写掩码
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 边界、填充值与掩码的坐标系

上一节起点 $(2,3)$ 附近只有两项可读。现在把起点移到 $(1,1)$，周围的两行三列全部在界内。仍然只想读取左上角的两项，其他位置填 −1。此时用边界已经选不出想要的元素了。

## 掩码描述的是哪张表

[源程序](../../../../../examples/mlir/tensor-compiler/vectors/inputs/window.mlir)先读，再把行列互换。两件事放进了同一条传送指令中。

```mlir
%gate = vector.create_mask %c1, %c2 : vector<2x3xi1>
%t = vector.transfer_read %a[%c1, %c1], %pad, %gate
    {permutation_map = affine_map<(i,j) -> (j,i)>, in_bounds = [true, true]}
    : memref<3x5xi32>, vector<3x2xi32>
```

`vector.create_mask` 的两个参数是各维的有效长度。对非负坐标 $(u,v)$，当 $u<1$ 且 $v<2$ 时该项为真。逐轴比较再取交集，选出的是一个从原点开始的矩形。更一般的掩码也能逐项给出任意真假分布。

```text
来源窗口        掩码          读取与填充       交换两轴
11 12 13       1 1 0         11 12 -1        11 -1
21 22 23       0 0 0         -1 -1 -1        12 -1
                                             -1 -1
```

源窗口有两行三列，结果有三行两列。**读掩码与置换和广播之前的读取形状相同。** 把 `%gate` 的类型改成结果对应的 `vector<3x2xi1>`，会得到[类型不匹配的诊断](../../../../../examples/mlir/tensor-compiler/vectors/results/windows.txt)。[传送置换模式的输出](../../../../../examples/mlir/tensor-compiler/vectors/results/transfer.mlir)把这件事拆成两条操作，先带掩码读取 2×3，再转置成 3×2。

写入时也可以从存储一侧判断。若把 3×2 的值转置写进 2×3 的窗口，写掩码按置换**之后**的 2×3 组织。假位让原来的目标元素保持不变。

## 界内承诺与主动屏蔽

映射中的某条向量轴标有 `in_bounds = true`，编译器就可以省掉该轴的越界处理。`false` 表示没有这项承诺，完全位于界内的块也可以用 `false`。数组的各项按向量轴排列，转置后要重新对应。

上例起点位于 $(1,1)$，整个矩形本来都合法，因此两轴都可以标为真。`%gate` 依然让第二行不被读取。三种情况可以放在一起核对。

| 请求 | 要求的结果 |
|---|---|
| 坐标在界内，且没有被屏蔽 | 读取来源值，或更新目标 |
| 掩码关闭该位置 | 读给出填充值，写保留原值 |
| 允许越界的向量轴上超出范围 | 读给出填充值，写不更新 |

还有一类错误不能靠这张表补救。降秩取一行时行号没有对应的向量轴，调用者必须先保证该行存在。给 `memref<3x5xi32>` 传入行号 3，再把列轴标为允许越界，仍然不满足前提。对一个实际会访问的越界位置谎报界内，同样不能指望得到填充值。[第 52 章的行传送](./lowering.md#降秩后的行号检查)会再遇到这个问题。

## 从包围一条操作到直接传掩码

还会见到另一种写法。

```mlir
%v = vector.mask %m {
  vector.transfer_read %x[%i], %zero {in_bounds = [true]}
      : memref<?xi32>, vector<4xi32>
} : vector<4xi1> -> vector<4xi32>
```

`vector.mask` 包住一条支持掩码的操作。该操作的接口规定掩码应该多大，关闭时返回什么。对这里的读，[本版降低模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Vector/Transforms/LowerVectorMask.cpp#L208-L258)能把外层掩码交给内部传送。`in_bounds` 不会让它丢掉这个额外条件。下一节的分块程序就靠掩码排除尾部不存在的元素。

不能把读取的填充规则推广到任意运算。例如累加时，某一项贡献被屏蔽，通常需要保留已经得到的部分和。若直接把整项结果填零，前几步的计算也会丢掉。
