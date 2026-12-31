---
title: PatternBenefit 与改写预算的边界
description: 对照五次驱动轨迹，定位优先级、每轮改写上限和外层迭代上限各自的作用。
keywords: PatternBenefit、maxNumRewrites、maxIterations、贪心驱动、未收敛
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# PatternBenefit 与改写预算的边界

把前三个表达式做成真正的 `arith` 操作。每次试验都重新解析一份只有 `x+x` 和 `return` 的函数。规则的匹配要检查根的类型、标志、两个输入是否相同，或右边是否为指定常量。下面截取[规则程序](../../../../../examples/mlir/scalar-compiler/src/rules.cpp)中创建新根的部分。

```cpp
constexpr bool mul = std::is_same_v<After, Mul>;
auto rhs = rw.create<arith::ConstantIntOp>(op.getLoc(), mul ? 2 : 1, 8);
rw.replaceOpWithNewOp<After>(op, op.getLhs(), rhs.getResult());
trace += mul ? 'M' : 'S';
```

选择乘法时得到常量 2，选择左移得到常量 1。每成功更换一次根，就记录新根的字母。常量的创建和回收不记入这条轨迹。

## 两条规则同时可用

运行 `runs/build/rules`。程序给优先的一条从 A 出发的规则 benefit 2，另一条 1。这里使用默认的排序策略，[模式应用器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Rewrite/PatternApplicator.cpp#L85-L112)先考虑较高的候选。若它不匹配，还可以尝试下一个。驱动不会先把两条路全走完、比较两份最终代码。

| 可用规则 | 从 A 优先尝试 | [实际记录](../../../../../examples/mlir/scalar-compiler/results/rules.txt) | 收敛 |
|---|---|---|---|
| A 到 M 或 S | M | M | 是 |
| 同上 | S | S | 是 |
| 再允许 M 到 S | M | MS | 是 |
| 同上 | S | S | 是 |
| 再允许 S 回 M | M | MSMSMSMSMSMS | 否 |

前两行展示了两个不同的正规形。第三、四行终点相同，成功改写次数却相差一倍。即使有唯一正规形，求到那里花多少工作也仍取决于策略。这个次数只统计改写，不能直接当编译耗时或生成代码的性能。

## 为什么要分别限制迭代次数与改写次数 {#为什么要设两种上限}

```cpp
config.maxNumRewrites = 4;
config.maxIterations = 3;
```

每次 M 改成 S，S 又是一条可以匹配的操作。若新操作继续入队，内层循环甚至没有机会把工作表取空。只限制外层重建几次工作表，在这种情形下等不到第二轮。于是实验也给[内层循环](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp#L456-L459)设上限。它在本例每轮做四次模式改写就交回控制权。

[区域驱动](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp#L826-L895)接着检查是否还要迭代。三轮都发生改变，申请下一轮时已超过上限，返回未收敛。记录里的十二个字母由此而来。此刻的 IR 仍可通过验证，最后的 S 也照样能改成 M。工具在这项故意构造的试验里核对失败信号。正式的 `course-pattern` 遇到未收敛会让自己的 Pass 失败。

## 怎样判断有环

一条由十三个独立位置组成的有限改写任务，四乘三的预算也可能不够。仅从“预算耗尽”推不出有环。本例能断言存在无限路径，是因为每一步构造的新根都确实满足反向规则的全部前提。即使创建了新的 SSA 对象，下一步依然可以重新造出前一种形式。

若复现自己的问题，先缩小规则集合，记下每次更换的根以及保留下来的输入。需要确定一个方向时，可以把相反目标留给不同阶段，明确每个阶段交给下游的形式。调高优先级能解决一个局部分叉的选择，管不住两个互相接力的唯一候选。
