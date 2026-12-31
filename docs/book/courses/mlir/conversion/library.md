---
title: 限幅展开、外部库调用与返回值摘要
description: 在同一对比较上改变运算的可见性，用一条明确的库函数约定恢复优化依据。
keywords: visitExternalCall、course-intra、库调用、观察能力、函数摘要、跨过程分析、降级时机、分析精度
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 限幅展开、外部库调用与返回值摘要

既然最终要把限幅降低，为什么不一开始就降低？暂时放下 `decide.toy`。下面单独编译方言实验中的 [`@known` 和 `@border`](../../../../../examples/mlir/scalar-compiler/dialect/inputs/bounds.mlir)。它们都先把输入限到某个区间，再把结果与 100 比较，返回一个 0 或 1。两处的上界分别是 99 和 100。

对同一项数学运算，交给分析器两种下层表示。第一种把 `my.opaque_clamp` 展开为整数最大、最小值。第二种在相同位置改用[两个外部调用](../../../../../examples/mlir/scalar-compiler/conversion/inputs/library.mlir)，实现放在独立编译的 [library.c](../../../../../examples/mlir/scalar-compiler/conversion/library.c) 里。

## 从展开后的整数运算重新推导上界 {#什么时候可以重新推出来}

看[整数版](../../../../../examples/mlir/scalar-compiler/conversion/results/inline.mlir)。最后一条 `minsi` 的一个操作数始终不超过 99 时，即使另一个操作数完全未知，两者的较小值也必然小于 100。已有的最小值转移规则足以得到 `below`。所以在这一版上，即使先展开再分析，仍能消除 `@known` 的比较。

在[只有声明的版本](../../../../../examples/mlir/scalar-compiler/conversion/results/opaque.mlir)里，求解器只能看见 `func.call @clip99`。函数名对人很有暗示性，但声明允许返回任意整数。实际交给链接器的两个实现都很短，编译这份模块时却没有它们的函数体。两处比较都要保留。

## 用一个能逐项核实的摘要恢复依据

现在额外承诺，实际链接的 `clip99(i32) -> i32` 每次正常返回都严格小于 100。对照 C 源码，输入小于 −4 返回 −4，大于 99 返回 99，其余原样返回，三种情况都满足。这个关于函数的一般事实就是当前分析所需的**摘要**。

在 [Forward::visitExternalCall](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp) 中，`--course-library99` 表示我们为这份外部实现担保。当前分析要问的必须是上界，调用必须是直接调用，符号要能解析到只有声明的 `@clip99`，形参和结果都须是一个 `i32`。这些条件成立，才能向这次调用的结果格加入 `below`。声明本身没有提供这个数值保证。若换掉链接的实现，使用选项的人还要重新确认前提。

| 分析所见 | `@known` | `@border` |
|---|---|---|
| 整数展开，启用最小值规则 | 消去比较 | 保留 |
| 只有库声明 | 保留 | 保留 |
| 库声明和上述摘要 | 消去比较 | 保留 |

[第三份输出](../../../../../examples/mlir/scalar-compiler/conversion/results/contract.mlir)里 `@clip99` 的调用本身还在。知道返回值的范围，不意味着可以删除可能有事件的调用。单独验证了返回值摘要，也不足以证明用这个库函数替换原限幅是正确的。这里还得对照两个 C 函数的每一段值和无外部事件的性质。

三条路都做了本机结果核对。它们说明了在什么信息条件下能找回证明。要选择优化实际安排在哪一层，还得考虑摘要维护、其他消费者与编译开销。单看[这六行分析结果](../../../../../examples/mlir/scalar-compiler/conversion/results/library.txt)排不出速度名次。

## 同名的本地函数也会进入回调

把 `@clip99` 的外部声明换成[模块内的恒等函数](../../../../../examples/mlir/scalar-compiler/conversion/inputs/local-clip.mlir)，保持 `@known` 不变。

```mlir
func.func private @clip99(%x: i32) -> i32 {
  return %x : i32
}
```

现在传入 120，`@known` 应返回 0。若还用那份外部库的上界摘要，比较就会被错误地换成真。沿[第 24 章的分派条件](../analysis/calls.md#三种无法照此推理的情形)想一想，关闭跨过程传递会怎样？

```sh
opt=../runs/conversion/course-opt
"$opt" inputs/library.mlir --course-solve --course-replace --course-intra --course-library99
"$opt" inputs/local-clip.mlir --course-solve --course-replace --course-intra --course-library99
```

两次调用都进了 `visitExternalCall`。这只说明本次分析不沿调用边继续走。回调必须另做一次符号解析。第一份输入的直接调用解析到只有声明的函数，符合选项约定。第二份解析到有函数体的定义，不能使用外部实现的摘要。此时分析既没有查看定义，又不能借用外部承诺，正确的结果就是保留比较。

[八种组合的实调](../../../../../examples/mlir/scalar-compiler/conversion/results/library-scope.txt)可以分成下面四组。表中每一列只检查 `@known`。

| `clip99` 的来源 | 库摘要开关 | 允许跨过程传递 | 关闭跨过程传递 | 输入 120 的返回值 |
|---|---|---|---|---:|
| 外部声明 | 关 | 保留 | 保留 | 1 |
| 外部声明 | 开 | 消去 | 消去 | 1 |
| 本地恒等函数 | 关 | 保留 | 保留 | 0 |
| 本地恒等函数 | 开 | 保留 | 保留 | 0 |

这项检查防的是把外部保证套在模块内的另一份定义上。若仍然只有声明，最终链接的库却被替换了，符号解析也无从识破。还得直接核对交付给调用者的实现。

## 比较结果正确，限幅就实现对了吗

沿用[第 33 章的观察方法](./observer.md)。调用者只报告 `y < 100`，能把整数区分成两类。把 7 错算成 0，调用者照样报告真。对于限到 99 的函数，甚至把所有结果都换成 0，这一位仍然完全正确。

`clip100` 的情形更有意思。令 $C(x)=\min(100,\max(-4,x))$。若 $x<100$，$x$ 与 $-4$ 都小于 100，限幅后仍小于 100。若 $x\ge 100$，结果正好等于 100。所以

$$
C(x)<100 \iff x<100.
$$

哪怕穷举全部 32 位输入，只观察这个比较也区分不了限幅和恒等函数。反过来，若唯一用途就是这次比较，且原调用没有事件、总会正常返回，这个等式恰好能为一次更直接的改写提供理由。

[实验记录](../../../../../examples/mlir/scalar-compiler/conversion/results/library-values.txt)分开两种核对。先直接调用共享库里的 `clip99` 和 `clip100`，各用 17 个输入与完整的限幅定义逐值比较，两者都相符。再用相同输入在 Python 中模拟两种错误实现，不替换实际链接的库。

| 假想实现 | 完整返回值不同 | 比较结果不同 |
|---|---:|---:|
| `clip99` 一律返回 0 | 16 / 17 | 0 / 17 |
| `clip100` 直接返回输入 | 5 / 17 | 0 / 17 |

对一次比较消除而言，可以只证明调用者依赖的性质。要把库函数交给能直接读取整数的其他调用者，就还得保住整数本身。
