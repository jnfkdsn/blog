---
title: 转换日志、监听器与分析模式的副本
description: 把模式尝试、插入通知、最终输出三份记录对齐，测量一次失败候选多做了多少工作。
keywords: RewriterBase::Listener、notifyOperationInserted、applyAnalysisConversion、克隆、模式尝试次数、编译成本
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 转换日志、监听器与分析模式的副本

同一次运行里，可以找到两个看似冲突的观察。模式打印了 `try limit -> opaque_clamp`，监听器却没有打印 `insert my.opaque_clamp`。换到 `staged`，它又打印了 `insert my.clamp`，但最后的程序没有这条操作。

## 模式日志、改写通知和最终 IR 各能证明什么 {#三份记录各能回答什么}

在 [Lower.cpp](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp) 里，`try` 是普通的标准错误输出，写在模式自己的代码里。重写器能撤销 IR，不能从终端里收回一行字。同理，更新一个全局计数器或把指针放进自己的缓存，都不会自动随候选撤销。

`insert` 则来自接在 `ConversionConfig` 上的监听器。20.1.8 的通知可以延迟发送。失败候选中撤销的插入没有出现在这份记录里。但成功路径曾经插入中间的 `my.clamp`，再继续把它改掉，监听器仍可收到插入通知。根据[接口说明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/DialectConversion.h#L1250-L1268)，这里仅读取操作名。不能在回调时按当初插入那一刻的状态去解释其余字段。

最后，是否还留有旧操作，要回到转换完成的模块上查。把这三种证据混在一起，就会误把一条打印当作交付成功，也可能误报一条原本已经消失的中间操作。

## 分析转换为什么能打印插入

还有一个值得复查的版本差异。20.1.8 同一段头文件注释说分析转换不会发送这一类修改通知。实际运行

```sh
../runs/conversion/course-opt inputs/target.mlir --course-convert \
  --course-mode=analysis --course-steps --mlir-disable-threading
```

在[记录](../../../../../examples/mlir/scalar-compiler/conversion/results/target.txt)中确实看到了四条 `insert arith.` 开头的通知。打印出的原模块与没有运行转换时相同。查看[此版本实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L3424-L3460)，它克隆包含待查操作的 IR，把带监听器的配置交给副本上的转换，再把 `legalizableOps` 映回原操作，最后删除副本。这能同时解释两种观察。代码若要依赖稳定的查询结果，应读映回的集合，别靠副本上的通知次数。

## 一次失败候选的代价

将 `@clip` 改名后重复放入同一模块。只统计改写 `limit` 的两处尝试，不计读取和算术操作。[实验](../../../../../examples/mlir/scalar-compiler/conversion/check.py)得到

| 限幅数 | 只注册直接路径 | 多试一次死路 |
|---:|---:|---:|
| 1 | 1 | 2 |
| 8 | 8 | 16 |
| 32 | 32 | 64 |

这里可以给出一般解释。各函数互不引用，每个根恰好触发一次直接展开。加入优先的死路后，每个根多一次创建、检查和撤销，所以这组程序上尝试次数从 $n$ 变成 $2n$。它没有测量总编译时间，更没有说明机器代码会慢一倍。两条成功路线最后产生的 IR 甚至逐字相同。

如果改写把两个分量弄反，却恰好生成合法 IR，以上三份记录都可能显得再正常不过。下一章要换一个判定标准。
