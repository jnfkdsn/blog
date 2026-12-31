---
title: LLVM 循环向量化的运行时检查与余数
description: 从两份相同的 LLVM 输入追到两组四路运算，推导向量入口条件和标量收尾。
keywords: Loop Vectorizer、向量宽度、交错因子、别名检查、循环展开、运行时分派、标量尾循环、向量化
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

<script setup>
import Branch from './Branch.vue'
</script>

# LLVM 循环向量化的运行时检查与余数

[向量化报告](../../../../../examples/mlir/tensor-compiler/vectors/results/remarks.txt)给 auto 留下了两行相同的消息，其中一行写着

```text
vectorized loop (vectorization width: 4, interleaved count: 2)
```

这里有三个容易搞混的数。报告有两行，每个向量有四项，一个向量循环体内又并列了两组。究竟一次迭代处理多少个输入，长度为 7 时又会怎样？

## 先沿调用入口找到两个条件

在 [auto.ll](../../../../../examples/mlir/tensor-compiler/vectors/results/auto.ll) 搜索 `define void @_mlir_ciface_elementwise`。包装函数从输入描述符的字节偏移 24 处取得长度 N，从两个描述符的偏移 8 处分别加载数据指针 X 和 Y。N 不大于零就返回。其余调用还要经过两项检查。把中间值换成名字，分支相当于

```text
short = N < 8
close = unsigned(Y - X) < 32       // 地址以字节计，做 64 位整数减法
if short or close: 从第 0 项开始走标量路径
else:              从第 0 项开始走向量路径
```

为什么一个检查计 8 项，另一个计 32 字节？进入 `vector.body`。第一个加载取 $x_i$ 到 $x_{i+3}$，第二个从相隔 16 字节的地址取 $x_{i+4}$ 到 $x_{i+7}$。每组四项各自计算，结果也分两组写回。循环计数一次增加 $4\times2=8$，刚好跨越 $8\times4=32$ 字节。

<Branch />

## 检查地址差保住了哪一种次序

设想为同一段标量循环传入 $Y=X+4$ 字节。第一轮写 $y_0$ 就会改掉下一轮应读的 $x_1$。若先读足八项再写，第二项用的是被覆盖之前的数。向量化在这一组内部颠倒了有依赖的读写。

实验入口约定两块互不重叠，但 LLVM 接到的指针上没有足够的静态信息推出这个保证。因此生成代码仍有动态检查。它排除的是输出起点位于输入起点之后不足一组的情形，也把起点相同的情形送去标量路径。它没有试图证明两个完整数组互不相交。

例如 Y 比 X 低 4 字节，在这里做无符号减法会得到一个很大的数，比较不成立。又如 Y 比 X 高 32 字节，第一组的写可能影响第二组的读，但组与组仍按原次序执行。以上重叠例只用来解释这段循环，随书调用者一直传入分开的存储。

## 长度 11 和 16 的机器路径

向量路径先算 $E=8\lfloor N/8\rfloor$。到 E 时，如果 $E=N$ 就返回，否则把 E 作为标量路径的首项。长度 11 会做一轮两组，再算三项。长度 16 做两轮后直接退出。长度 7 即使能凑出一组四项，也进不了这个向量循环。

[汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/auto.s)中，`movups` 取一组数，`addps` 先加四个 1，又让结果与自身相加，完成这里的乘 2。尾部可以看到多条依次排列的 `addss`。展开标量循环能减少回跳次数，每条 `addss` 仍然只完成一次标量加法。

至于两条报告，优化结果中本体和包装函数里都能找到向量循环。一次调用走过多少条指令，要沿入口的可达分支数，不能按报告行数相乘。
