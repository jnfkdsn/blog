---
title: 目的操作数、归约初值与空迭代域
description: 对照广播、按列求和与零次归约，判断 outs 提供了哪些形状和旧值。
keywords: Destination-Passing Style、DPS、目的操作数、归约、初始化、空归约、初值、payloadUsesValueFromOperand、linalg.fill
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 目的操作数、归约初值与空迭代域

现在把广播方向倒过来。输入有两行三列，输出只有三项。希望每一列的数加到原有的累计值上。

```mlir
%r = linalg.generic {
    indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (j)>],
    iterator_types = ["reduction", "parallel"]
  } ins(%x : tensor<2x3xi32>) outs(%init : tensor<3xi32>) {
  ^bb0(%v: i32, %s: i32):
    %next = arith.addi %s, %v : i32
    linalg.yield %next : i32
  } -> tensor<3xi32>
```

## 省掉的是输入轴还是输出轴

在广播里，$(0,1)$ 和 $(1,1)$ 读取同一个位置，各有自己的输出。上面的 [`@sum`](../../../../../examples/mlir/tensor-compiler/structured/inputs/maps.mlir) 中，这两点读取不同的输入，却都把结果交给第 1 列。`reduction` 表明沿 $i$ 要把贡献合并起来。合并规则写在区域里，本例用整数加法。

给初值 `[10, 20, 30]` 和输入 `[[4, 7, 9], [2, 1, 8]]`。沿着第 1 列，按行号递增逐步执行。

| 迭代点 | `%v` | 进入这一次的 `%s` | 交出的 `%next` |
|---|---:|---:|---:|
| (0,1) | 7 | 20 | 27 |
| (1,1) | 1 | 27 | 28 |

第二次收到的 27 来自同一目标位置上一次的结果。若每次都重新读取初值 20，第二次只会得到 21。最终的向量应该是 `[16, 28, 47]`。

## outs 在张量程序中的三种作用

这种把目标作为操作数传入的形式叫作目的传递风格（Destination-Passing Style，DPS）。对这里的纯张量操作，`outs` 中的每个目标与一个张量结果对应。看一条操作时，可以从三个不同的位置查它的用途。

**结果形状。** `@sum` 收到 `tensor<3xi32>`，交出的也是这个形状。`@stamp` 的目标甚至提供了输入中完全没有的行数。

**元素初值。** 目标对应一个标量块参数。向量广播里 `%old` 没有用途，求和里的 `%s` 出现在加法上。[检查器](../../../../../examples/mlir/tensor-compiler/structured/tensor-opt.cpp)调用 [`payloadUsesValueFromOperand`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td#L326-L341)，在[两次输出](../../../../../examples/mlir/tensor-compiler/structured/results/maps.txt)中，同样是编号 1 的目标，分别得到 `used=0` 与 `used=1`。它查的是参数有没有使用者。即使写出 `old * 0`，整数结果在数学上不依赖旧值，删除这次使用之前，查询依然会看到它。

**后续存储选择。** 结果与目标按位置配对，给后续缓冲化提供了一个值得尝试的存储位置。若有别处还要读旧值，或调用者只准读输入，直接向该位置写入就需要另找依据。张量层的 `outs` 不授予这种写权限。

## 归约轴长度为零，为什么还有结果

把行数一般化为 $M$。令 $S_t[j]$ 表示处理前 $t$ 行之后的状态。在小整数且不溢出的约定下，

$$
S_0[j]=\mathrm{init}[j],\qquad
S_{t+1}[j]=S_t[j]+X[t,j].
$$

由于第 $t$ 行只向自己的列交付一次，递推给出 $S_t[j]=\mathrm{init}[j]+\sum_{i<t}X[i,j]$。当 $M=0$ 时，迭代域没有任何点，结果仍是包含三项的 $S_0$。相反，若列数为 0，则连输出坐标都不存在了。

这就解释了为什么普通求和通常先用 `linalg.fill` 写入零。`tensor.empty` 能提供形状，却没有提供加法单位元。甚至把标量区域改成完全不使用 `%s`，在零次迭代时也没有一次 `yield` 能为这个位置提供新值。仅凭 `used=0` 推不出全部结果都有确定来源，还要查覆盖。

上面的递推选定了一种顺序来理解整数求和。要把它改成分组或并行归约，还需确认合并法则、初值的使用次数以及数值约定。特别是初值 20 只能进入总和一次。各组若都从 20 开始，最后再相加，贡献的项数就变了。

还有一种更难发现的错误。两次加法都照原样写，只把 `i` 标成可以并行，生成普通循环时甚至看不出区别。[换一种循环生成方式](./iterators.md)，就能看见这条声明改变了什么。
