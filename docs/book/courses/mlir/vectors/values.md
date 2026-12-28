---
title: 多维向量的元素次序与形状变换
description: 沿同一个元素比较 shape_cast 和 transpose，再追到 LLVM 的数组与一维向量。
keywords: vector.extract、vector.insert、vector.shape_cast、vector.transpose、多维向量、固定长度、可伸缩向量
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Reindex from './Reindex.vue'
</script>

# 多维向量的元素次序与形状变换

[第 50 章的程序](../../../../../examples/mlir/tensor-compiler/scheduling/results/tile.mlir)按两行三列切分输出。若输出有三行五列，最后一块只有一行两列。上章让这块的形状随实际范围缩小。现在打算让每一块都用同一条加法。

```mlir
%z = arith.addi %x, %bias : vector<2x3xi32>
```

输入只有两个位置需要计算，加法却接收两份各有六个元素的值。多出来的四个位置从哪里取数，算完以后又能写到哪里？回答这两个问题之前，先看中间这条加法本身。

## 一条操作能规定多少次计算

`vector<2x3xi32>` 的每个元素用两个下标选出。对于 $0\le i<2,\ 0\le j<3$，上面的操作规定

$$
z[i,j]=(x[i,j]+bias[i,j])\bmod 2^{32}.
$$

这里用不带额外溢出标志的整数加法，假定操作数已定义。六个加法彼此独立。输入已经是值，执行这条指令不必再告诉它矩阵起始地址、行步长或哪个线程负责哪一项。

这与之前的 `tensor<?x?xi32>` 有什么关系？两者都能以 SSA 值的形式交给使用者。张量程序可以让形状延续到运行时，分块也能保留这样的动态形状。这里选择的固定长向量在类型里定下了每一轴的项数，接下来能按这些项数展开计算。MLIR 还支持含可伸缩维度的向量，例如 `vector<[4]xi32>` 的长度是 4 乘以目标决定的缩放因子。本专题只推导固定长度的情形。

## 取出一行，换掉一行

设 `%x` 的两行依次为 `[0,1,2]`、`[3,4,5]`。

```mlir
%a = vector.extract %x[1] : vector<3xi32> from vector<2x3xi32>
%b = vector.extract %x[1, 0] : i32 from vector<2x3xi32>
%y = vector.insert %v, %x[1] : vector<3xi32> into vector<2x3xi32>
```

给一个下标，只选定外层，`%a` 还保留长度为 3 的一维向量。给足两个下标，`%b` 就是标量 3。若 `%v` 为 `[7,8,9]`，`%y` 的第二行会变成这三个数。以后再用 `%x`，第二行仍然是 `[3,4,5]`。

## 改形状与换轴保存的关系不同

把两行三列改成三行两列。两种操作都接受相同的源类型，也给出相同的结果类型。选定一个元素，看它被放到了哪里。

<Reindex />

[`vector.shape_cast`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L2229-L2260) 保留的是按最末轴优先递增的元素次序。原坐标 $(i,j)$ 的编号是 $p=3i+j$。新形状每行两个位置，于是新坐标为 $(\lfloor p/2\rfloor,p\bmod 2)$。

[`vector.transpose`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L2565-L2599) 用置换 `[1,0]` 交换两条轴，$(i,j)$ 直接变为 $(j,i)$。例如原来第二行第一项 3，改形状后在 $(1,1)$，换轴后在 $(0,1)$。若随后沿末轴求和，两种操作决定了完全不同的配对。

## 到了 LLVM，六项还在一起吗

[随书输入](../../../../../examples/mlir/tensor-compiler/vectors/inputs/shape.mlir)里的 `@keep` 把一行换掉再返回。[翻译结果](../../../../../examples/mlir/tensor-compiler/vectors/results/shape.ll)用一条 `insertvalue` 表示整行替换。

```llvm
%3 = insertvalue [2 x <3 x i32>] %0, <3 x i32> %1, 1
```

[这条类型转换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/TargetLLVMIR.md#L269-L283)把最末维保留成 LLVM 一维向量，在外面套一层长度为 2 的数组。沿着 `@reshape` 往下读还能看到从数组取一行、从行中取一项的两种操作。数组出现在 SSA 类型里，并不要求先在内存中分配两行。至于三项会占用几个寄存器、是否要补齐宽度，得继续追到目标代码。

到这里可以分清三件事。块是调度选中的计算范围，向量给出一组有坐标的值，机器指令负责实现对这些值的操作。下一节把这组值接回矩阵。
