---
title: 轴的合并与展开怎样保持元素次序
description: 推导 collapse_shape 的坐标双射，辨别恢复原形状需要的尺寸与实现能推断的信息。
keywords: tensor.collapse_shape、tensor.expand_shape、形状变换、重塑、reshape、reassociation、动态维、连续轴、零长度、形状折叠、tensor.dim
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import Reshape from './Reshape.vue'
</script>

# 轴的合并与展开怎样保持元素次序

把 $2\times3\times3$ 的张量变成 $6\times3$，再变回来。仅看数字，第一步很容易，第二步需要回答一个问题。原先的 6 来自 $2\times3$，还是 $3\times2$？

在 Tensor 方言里，合并和展开有两个不同的约定。**哪些位置合到同一条轴上**由分组决定。**沿这条轴按什么次序排列**由坐标规则决定。两者都固定以后，还得知道展开的各条轴分别有多长。

## 先把两个坐标写成一个

```mlir
%flat = tensor.collapse_shape %x [[0, 1], [2]]
    : tensor<2x3x3xi32> into tensor<6x3xi32>
```

`[[0, 1], [2]]` 叫作重关联分组（reassociation）。前两条轴合为一条，最后一条保持独立。对 $X[i,j,t]$，先固定 $i$，让 $j$ 取完 0、1、2，才前进到下一个 $i$。因此

$$
F[3i+j,t] = X[i,j,t].
$$

例如 $X[1,0,2]$ 落到 $F[3,2]$。若用 $2j+i$ 编号，所有位置一样都能填满，刚才那个元素却到了第 1 行。那对应先交换前两条轴再合并。

<Reshape />

对于一般的 $M\times N\times T$，令 $p=iN+j$。当 $N>0$ 时，对任一合法 $p$ 作带余除法，

$$
i=\lfloor p/N\rfloor,\qquad j=p\bmod N.
$$

余数小于 $N$，而 $p<MN$ 保证商小于 $M$。商和余数唯一，所以合并既不重复也不漏掉任何元素。若 $N=0$，两边都没有合法元素，根本不需要做除法。形状仍然重要，$4\times0$ 与 $7\times0$ 的第一轴长度不同。

合并三条相邻轴时，只要再做一次相同的编号，得到 $(iN+j)T+t$。分组要按原轴次序连续覆盖所有轴。不能把 `[[0, 2], [1]]` 当作先把第 2 轴搬到中间的简写。这里讨论的是**元素在两组坐标之间的对应**，能否用同一段存储只换一组步长，要等知道实际布局才能判断。

## 乘积相同不保证恢复原形状

[这份函数](../../../../../examples/mlir/tensor-compiler/structured/inputs/two-dynamic.mlir)在折叠前用 `tensor.dim` 分别保存行数 `%m` 与列数 `%n`。展开时显式传回两者。

```mlir
%flat = tensor.collapse_shape %x [[0, 1], [2]]
    : tensor<?x?x3xi32> into tensor<?x3xi32>
%out = tensor.expand_shape %flat [[0, 1], [2]] output_shape [%m, %n, 3]
    : tensor<?x3xi32> into tensor<?x?x3xi32>
```

如果只知道合并后的长度为 6，按 `[3, 2, 3]` 展开也是一种合法的重塑。两种展开都保持元素的线性次序。可新坐标 $[1,0,2]$ 按宽度 2 去找 $F[2,2]$，原来按宽度 3 取的却是 $F[3,2]$。即使运行时形状不同，两份 IR 都能写成 `tensor<?x?x3xi32>`。**要消去一对合并与展开，需要证明恢复的是原尺寸。**

## 显式给出的尺寸为什么还会丢

这组操作还能说明一个工程问题。用 LLVM/MLIR 20.1.8 检查这段函数，得到[合法的张量 IR](../../../../../examples/mlir/tensor-compiler/structured/results/restore.mlir)。但在本实验的开启断言构建中，沿后续 One-Shot Bufferize 继续处理，构造 `memref.expand_shape` 时遇到 `unable to infer output shape`。

沿着这两个位置读源码，就能定位究竟哪一步缺了信息。

1. [张量操作的缓冲化实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.cpp#L331-L350)取得结果**类型**里的形状、源缓冲和分组。在这个版本里，它没有把 `output_shape` 的两个运行时值一起交给新操作的构造器。
2. [MemRef 的构造器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L2282-L2317)尝试重新推断尺寸。它看见一个乘积和同一组内的两个未知量。正如刚才的 6，信息不足。

## 两条路径都能还原张量，哪一条计算了轴长

把[原程序](../../../../../examples/mlir/tensor-compiler/structured/inputs/values.mlir)里的 `@restore` 单独取出。它把第二条轴固定为 3，合并后的第一个长度就是 $3m$。现在只剩一个未知量。直接做缓冲化，在[结果](../../../../../examples/mlir/tensor-compiler/structured/results/direct.mlir)中能找到恢复它的除法。

```mlir
%dim_1 = memref.dim %collapse_shape, %c0_0 : memref<?x3xi32>
%c3 = arith.constant 3 : index
%0 = arith.divsi %dim_1, %c3 : index
```

这里拿到了合并后的长度，`memref.expand_shape` 随即把商用在 `output_shape [%0, 3, 3]` 中。若输入为 `2×3×3`，合并后的第一个长度是 6，商为 2。

再看[第 35.3 节分解拼接后的文件](../../../../../examples/mlir/tensor-compiler/structured/results/values.mlir)。同一个 `@restore` 只剩 `return %arg0`。怎么连除法也不见了？这一遍还做了折叠。合并后立即按照原来的分组展开，首尾类型相同，且同组中已知的因子 3 非零。这里能确定恢复的是原张量，[折叠规则](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Utils/ReshapeOpsUtils.h#L96-L109)直接把使用者接回了原输入。

随书的 CPU 调用走第二条路径。[逐项读回的 18 个数](../../../../../examples/mlir/tensor-compiler/structured/results/elements.txt)验证了折叠后的结果。要看这一版编译器如何推断尺寸，得读第一条路径的 IR。若想回到同组有两个动态长度的情形，还要恢复本节开头的输入。

## 零宽张量的行数由谁决定

假定一组轴合并后的长度是 $p$，已知轴长的乘积是 $q$，只剩行数 $m$ 未知。要解的是 $qm=p$。当 $q>0$ 且 $p$ 能被 $q$ 整除时，行数唯一。即使 $p=0$，也能确定有零行。真正丢失信息的是 $q=0$。此时只要 $p=0$，任意非负行数都满足等式。

回到开头的 $4\times0$ 和 $7\times0$。把前者合并成长度为 0 的一维张量，再**指定**按后者展开。按[展开操作的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L1101-L1116)，新尺寸按分组乘起来要与合并后的尺寸一致。这里 $7\times0=0$，条件成立。若只看元素，什么也看不出来。让函数返回第 0 轴的长度，就能区分 7 和 4。

```mlir
%flat = tensor.collapse_shape %x [[0, 1]]
    : tensor<?x0xi32> into tensor<?xi32>
%out = tensor.expand_shape %flat [[0, 1]] output_shape [%n, 0]
    : tensor<?xi32> into tensor<?x0xi32>
%m = tensor.dim %out, %z : tensor<?x0xi32>
return %m : index
```

[实验](../../../../../examples/mlir/tensor-compiler/structured/inputs/empty-rows.mlir)里 `%z` 为 0。`@four_to_seven` 把 4 行的输入转成动态行数类型，并把 `%n` 定为 7。`@rows` 直接接收张量与请求的行数 `%n`。两份函数都从原始 IR 出发，在 MLIR 20.1.8 上分别试三条路径，表里写的是最终返回值来自哪里。

| 处理方式 | `@four_to_seven` | `@rows` |
|---|---|---|
| [按形状接口消解维度查询](../../../../../examples/mlir/tensor-compiler/structured/results/rows-resolved.mlir) | 7 | 请求的 `%n` |
| [运行 canonicalize](../../../../../examples/mlir/tensor-compiler/structured/results/rows-canonical.mlir) | 7 | 输入的行数 |
| [沿用上一节的 apply_patterns](../../../../../examples/mlir/tensor-compiler/structured/results/rows-folded.mlir) | 4 | 输入的行数 |

最后一行尤其值得追。两个函数里都没有拼接，去掉规则列表里的 `decompose_concat`，观察仍然相同。看[形状接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.cpp#L78-L91)，它会取出展开时给出的各轴长度。再看[一对重塑操作的折叠](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Utils/ReshapeOpsUtils.h#L96-L109)，首尾类型相同、动态轴少于两条时，就有一条直接返回原输入的路径。它没有检查我们刚才做除法所需的非零条件。一旦 `%out` 被换成 `%x`，查询的自然就是旧行数了。

这组记录保留了这个版本的差异。要在自己的变换中消掉这对操作，可以另找证明，例如确认 `%n` 恰好取自 `tensor.dim %x, %z`。即使宽度为零，这条证据也成立。到了[检查 CPU 返回值](./execution.md#有效输入、失败路径和返回之后)时，还要看调用者有没有办法取得这些尺寸。

到这里，已经可以给一个张量的每个位置找出来源。接下来还要处理另一种计算，同一个位置由许多次乘加共同决定。Linalg 会把“访问哪个位置”和“每次拿到元素以后如何计算”分开表示。
