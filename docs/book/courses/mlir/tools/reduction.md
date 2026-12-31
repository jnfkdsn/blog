---
title: 最小复现与保留故障的缩减判据
description: 比较两种缩减目标，亲自判断删掉加零之后究竟丢了什么。
keywords: 测试用例缩减、用例约简、mlir-reduce、Delta Debugging、interestingness、reproducer、错算
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import ReduceVote from './ReduceVote.vue'
</script>

# 最小复现与保留故障的缩减判据

现在能把报告缩成几行了。不过，下面两位维护者想收到的文件会不一样。

- 维护 `my-mix` 的人只想在它运行前得到[两次直接相连的移动](../../../../../examples/mlir/tools/results/adjacent.mlir)，方便单步调试。
- 维护默认管线的人还想重现一个现象。加上第一道规范化之后，原本正确的管线开始错算。

第一份文件可以交给第一位维护者。交给第二位时，即使关掉第一道规范化，错误也照样发生。

## 用移除规范化前后的结果构造缩减判据 {#把反事实写进测试}

令 $D$ 直接展开，$M$ 在合并之前先做规范化，$N$ 只从 $M$ 里去掉这次规范化。三者都保留末尾的常量折叠。记 $R(P,x)$ 为对输入文件 x 执行管线 P 后，`@lookup` 返回的 i32。我们只接受可以明确读出这个数的成功输出。

$$
\begin{aligned}
I_1(x)&=[R(D,x)=24]\land[R(M,x)=18],\\
I_2(x)&=I_1(x)\land[R(N,x)=24].
\end{aligned}
$$

$I_2$ 的最后一项把一次干预也写进了规格。它问同一份文件若不先做规范化会怎样。只拿其中一条管线做测试，就无法回答。

<ReduceVote />

[判据程序](../../../../../examples/mlir/tools/interesting.py)要求空参数的 `@lookup` 恰好折叠成一条 i32 常量，且 `return` 使用该常量。这样既不依赖具体 SSA 编号，也不会把 `@other` 当成目标。它会放弃一些真的错算，例如仍然需要运行循环才能得出 18 的程序。对本次缩减，这个保守取舍很合适。运行超时、工具不存在和解析错误都不提供保留理由。原样例也无法重放时，驱动停止。

## 一次只接受一种删改

[缩减器](../../../../../examples/mlir/tools/shrink.py)在一份新副本上尝试删除整个函数，或者用左操作数替代一次加零的结果。每次接受后，从短程序重新枚举。编辑器只需认得通用写法，真正的方言检查和三条管线全交给 `opt2`。这是针对这组单块整数函数的小程序。

```text
删除 @noise     接受
删除 @lookup    拒绝
绕开 +0         拒绝
删除 @other     接受
删除 @lookup    拒绝
绕开 +0         拒绝
```

每次接受都严格减少操作数目，所以会停。结束时，从[保留的程序](../../../../../examples/mlir/tools/results/small.mlir)出发，没有一次允许的编辑还能通过 $I_2$。这个结论叫作相对于给定编辑集合的局部最小性。换一组常量、同时删除几处、加入其他等价改写，都可能另得更短的复现。甚至把“返回 24 与 18”放宽成“返回不同的值”，允许的候选集合也会改变。

一般的 [`mlir-reduce`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Reducer/Tester.cpp) 也把生成候选和判断是否保留分开。接入时须让工具认识所用方言，且在 20.1.8 的 `Tester` 里，外部脚本正常返回非零才表示有趣。随书脚本的命令行只打印 `keep` 或 `discard`，由 Python 调用布尔函数，不能原样当作该工具的退出码接口。

## 一个能重放的文件也可能已经丢了故障

对这次**成功完成**的错误管线使用 `--mlir-generate-reproducer`，再用 `--run-reproducer` 重放，结果是 18。看起来很好。可对保存的 IR 改走直接展开，结果还是 18。

在这一版 [`MlirOptMain.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Tools/mlir-opt/MlirOptMain.cpp) 中，这条生成路径在 `pm.run(*op)` 成功后才把当前操作交给 `makeReproducer`。打开 `runs/snapshot.mlir` 会发现，函数体已经只剩返回 18。它没有机会再经历那次合并。这里讨论的是主动生成文件的这个选项，遇到崩溃时由 Pass 管理器保存现场是另一条路径。

所以交付的是变换前的文件、具体工具与参数，以及能在两条对照管线上重新拉开结果的测试。即使只有几行 IR，缺了最后一项，也可能把结果当成原因寄给了同事。
