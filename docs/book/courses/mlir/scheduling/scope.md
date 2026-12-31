---
title: 匹配范围、句柄基数与逐函数调度
description: 把一个成功的脚本用于两个函数，解释 foreach 如何保持生产者与包含循环的对应。
keywords: transform.structured.match、transform.foreach、句柄基数、fuse_into_containing_op、匹配范围
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 匹配范围、句柄基数与逐函数调度

用上一节完整的调度文件处理[第 37 章的模块](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)。两个函数各有一个矩阵乘法、一个逐元素加法。这次想让每个加法都分块，再把它所依赖的乘法融合进去。

分块成功了，后面的融合却报告

```text
requires exactly one containing_op handle (got 2)
```

脚本明明只传了一个 `%inner`。诊断里的 2 是从哪里来的？

## 一条 SSA 定义能关联多少个对象

先不运行融合，单独运行[分块脚本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/tile.mlir)。模块根下的匹配得到两条 `linalg.generic`。分块变换对两者都执行，产生的三个结果句柄各自关联两个对象。

| 句柄 | 在 `@both` 中 | 在 `@last` 中 |
|---|---|---|
| `%local` | 局部加偏置 | 局部加偏置 |
| `%outer` | 行循环 | 行循环 |
| `%inner` | 列循环 | 列循环 |

再查找 `linalg.matmul`，生产者句柄也关联两个操作。两个序列长度相同，能把第一项配第一项、第二项配第二项吗？[融合操作的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L956-L975)会先检查包含操作的数目。它接受一组待处理的生产者和**一个**容器，不会在这里对两个序列配对。

即使另写一个按序配对的操作，插入一个与本次优化无关的矩阵乘法，就能让按位置猜出的对应关系失效。这里有更好的范围可用。

## 用函数边界保持对应

[逐函数版本](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/each.mlir)把匹配拆成两层。下面保留控制结构，省略循环体内的类型和变换细节。

```mlir
%functions = transform.structured.match ops{["func.func"]} in %root
  : (!transform.any_op) -> !transform.any_op
transform.foreach %functions : !transform.any_op {
^bb0(%f: !transform.any_op):
  // 只在 %f 内匹配加法，给它分块
  // 只在 %f 内匹配乘法，把它融合到这次得到的 %inner
  transform.yield
}
```

这段 `foreach` 在编译时执行，第一次区域调用只把一个函数交给 `%f`，第二次交给另一个函数。每次都在同一函数里取得生产者与新循环。它没有给运行时的矩阵程序多加一层遍历函数的循环。

这个组织依赖一个具体前提，两个函数都恰有一组想处理的计算。若模块后来加了一个只做形状检查的辅助函数，匹配 `func.func` 也会选中它。若同一函数有三段逐元素计算，函数边界也不足以决定选哪一个。生产环境常要继续按属性、结构或定义使用链筛选，或在动手前显式检查数量。单看 `!transform.any_op` 的类型无法知道关联的基数。

## 改为逐函数调度后，融合为何仍然失败 {#现在能走多远}

拿同一份原输入重试，[第二条诊断](../../../../../examples/mlir/tensor-compiler/scheduling/results/diagnostics.txt)已经变成 `could not find next producer to fuse into container`。这次确实找到了一条内层循环，只是没有在那个范围内找到所选乘法的合适使用者。

先保留这个问题。在进入循环体找使用者之前，要确定分块以后手中的句柄仍指向什么。否则一次旧引用失效，很容易被误解成没有找到数据依赖。
