---
title: 张量切片的坐标、步长与降阶
description: 从一个跨列读取的窗口推导提取与插入的坐标关系，核对边界和单位轴。
keywords: tensor.extract_slice、tensor.insert_slice、切片、步长、降秩、降阶、rank reduction、偏移
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import Stripe from './Stripe.vue'
</script>

# 张量切片的坐标、步长与降阶

要把第二行的第 0、2、4 列复制到第一行相应的位置。每行 5 个数，选中的只有 3 个。下面[这段程序](../../../../../examples/mlir/tensor-compiler/structured/inputs/values.mlir)把取出的结果写成了一维张量。

```mlir
%v = tensor.extract_slice %x[1, 0] [1, 3] [1, 2]
    : tensor<2x5xi32> to tensor<3xi32>
%y = tensor.insert_slice %v into %x[0, 0] [1, 3] [1, 2]
    : tensor<3xi32> into tensor<2x5xi32>
```

## 三组参数规定一次坐标映射

先把第一行的三个方括号**竖着读**。行方向从 1 开始，取 1 项，每次走 1。列方向从 0 开始，取 3 项，每次走 2。中间一组记录的是取多少项。若把 3 当成右端点，就会漏掉第 4 列。

在保留两条轴时，切片内坐标是 $(r,q)$，满足 $0\le r<1$、$0\le q<3$。它对应原坐标 $(1+r,2q)$。一般地，对每条轴 $d$，给出起点 $o_d$、项数 $s_d$、步长 $t_d$，便得到

$$
p_d=o_d+t_d q_d,\qquad 0\le q_d<s_d.
$$

这里步长用正整数。取非空窗口时，检查 $o_d\ge 0$ 和 $o_d+t_d(s_d-1)<D_d$ 就能保证这一轴的访问落在长度 $D_d$ 内。列上最后一次是 $0+2(3-1)=4$。把起点改成 1 就会读第 5 列，超出范围。运行时才知道的起点也要满足同样的约束。空窗口没有最后一个元素，不能用“最后一次访问”解释它。

<Stripe />

## 为什么能从两维变成一维

行方向只有一个选择 $r=0$。省去这条轴以后，凭 $q$ 就能恢复 $(0,q)$，所以 `tensor<1x3xi32>` 可以在这里降为 `tensor<3xi32>`，第 $q$ 项就是 $X[1,2q]$。被省掉的是**窗口**中静态长度为 1 的轴。原张量这一轴完全可以有 2 行。

降阶也可能有多种合法结果。窗口为 `1×6×1` 时，要求保留两条轴，省掉前一条单位轴得到 `6×1`，省掉最后一条得到 `1×6`。在 [20.1.8 的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L380-L451)里，推断规范结果时优先从前面消去单位轴。验证一份已有 IR 时则看能否通过允许的消轴得到指定结果。把推断偏好当作唯一合法结果，会错误拒绝第二种写法。

## 提取与插入可以用不同的映射

第二行把省掉的单位轴补回，再把窗口坐标送到 $(0,2q)$。因此 $Y[0,2q]=X[1,2q]$，目的窗口外仍是原来的 X。[运行结果](../../../../../examples/mlir/tensor-compiler/structured/results/elements.txt)中第一行变成 `[10, 1, 12, 3, 14]`，两个奇数列没有移动。

把这两行改写成循环时，容易觉得可以边取边写。这里两组坐标互不相交，确实方便。若改为同一行，把第 0 到 3 列整体右移一格，源和目的就会重叠。按列递增直接写回，刚写到第 1 列的数会被当成旧的第 1 列继续右移。张量程序要求每次从旧行取数。逆序复制能解决这个特例，后面还会遇到无法靠换次序解决的更新。
