---
title: 把 Arith 运算降到 SMT 方言
description: 从符号输入构造带类型的位向量比较，在 xDSL 中生成反例条件，经 Z3 求解后回放模型。
keywords: xDSL、SMT 方言、位向量、二进制补码、Z3、可满足性、语义降级
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Signs from './Signs.vue'
</script>

# 把 Arith 运算降到 SMT 方言

四个四位参数可以全部枚举。换成 `i32`，笛卡尔积已有 $2^{128}$ 项。我们可以保留“找一个使等式失败的输入”这个问题，用**一个符号量表示尚未选定的位模式**，再把整个计算翻译成关于这些符号量的约束。满足约束的一组赋值就是反例。

这里用到的 SMT 是可满足性模理论。布尔运算组合条件，位向量理论规定固定位宽的加法、按位运算等怎样求值。构造这些公式也可以像写编译器一样，先生成有类型的操作和 SSA 使用链，再交给求解器。

## 从位模式恢复有符号顺序

[教学实现](../../../../../examples/mlir/research/solve.py)使用 xDSL 的 `smt` 方言。打开[对实际程序生成的 IR](../../../../../examples/mlir/research/results/pair-4.mlir)，前四个值是一个未知输入和三个常量。

```mlir
%0 = smt.declare_fun "x" : !smt.bv<4>
%1 = smt.bv.constant #smt.bv<14> : !smt.bv<4>
%2 = smt.bv.constant #smt.bv<3> : !smt.bv<4>
%3 = smt.bv.constant #smt.bv<4> : !smt.bv<4>
```

原来的 −2 成了 14。两者的低四位都是 `1110`。存储这四位没有丢失信息，接下来比较时怎样解释它们至关重要。求解理论本身有有符号比较。为看清其中的语义，实验用这个版本方言里的几条基础操作拼出它。

若 $a,b$ 符号不同，$a<b$ 当且仅当 $a$ 为负。若符号相同，两数同在 $[-8,-1]$ 或 $[0,7]$，差一定落在 $[-7,7]$。这时取低四位后仍可用最高位判断差是否为负。记 $N(v)$ 为 `(v & 8) == 8`，得到

$$
\operatorname{slt}(a,b)=
\operatorname{ite}\big(N(a)=N(b),\ N(a-b),\ N(a)\big).
$$

<Signs />

`smt.ite` 按第一个布尔量选取后两项之一。差由位向量取负、位向量加法组成，按模 16 运算。即使中间计算 $-(-8)$ 只能得到位模式 `1000`，最终的模减法仍然正确。异号时一个根本不能用来判断大小的差也可以被算出来，选择器不会使用它。这一点依赖这里的运算对所有位模式都有定义。

## 沿 SSA 边翻译一条指令

`Query.lower` 解析一份单块函数，把输入块参数映射到 `%0`。每翻译一个操作，从映射表取已有的符号操作数，再给原结果登记新定义。以 `maxsi x,l` 为例，先生成上面的比较，再生成 `ite(x<l,l,x)`。`minsi a,u` 选择的次序变为 `ite(a<u,a,u)`。最后一条 `cmpi slt` 的结果是 `!smt.bool`，和 `!smt.bv<4>` 分属不同的类型。

处理优化后的函数时，形参也映到**同一个** `%0`。否则即使对两份恒等函数也可能找到 $x_1\ne x_2$ 这样的假反例。在[文件的末尾](../../../../../examples/mlir/research/results/pair-4.mlir)，`%38` 是原比较，`%39` 是优化后的真。

```mlir
%40 = smt.eq %38, %39 : !smt.bool
%41 = smt.not %40
smt.assert %41
```

断言的是**存在分歧所需的条件**。若断言相等，求得一组满足的输入只说明有一次运行结果相同。`interpret` 逐条读取生成的操作，建立对应的 Z3 项，再检查能否满足全部断言。正确的一对返回 `unsat`。把目标换成假，记录里得到 `sat` 和 $x=3$。代回去，限幅结果是 3，原程序返回真，错误目标返回假。

## 用 SMT 检验参数化改写规则 {#将同一套操作用于规则}

[参数化问题](../../../../../examples/mlir/research/results/strict-4.mlir)一共声明了四个变量，结尾的合取要求

$$
l\le u\quad\land\quad u<t\quad\land\quad\neg(C(x,l,u)<t).
$$

在[求解记录](../../../../../examples/mlir/research/results/proof.txt)里，`strict` 和 `bound` 分别检查严格规则和只报告 $u$ 的上界。后者直接找 $y>u$，并没有验证上一节更精确的 $C(b,l,u)$ 实现。`relaxed` 放宽规则，`too-tight` 错把上界说成 $y<u$。两种错法都找到了反例。求解器可能选择不同的赋值，因此程序会把赋值交回普通整数运算检查。

这条流水线包含两种工具。LLVM/MLIR 20.1.8 负责产生一对 Arith 程序。xDSL 0.81.0 负责解析这个小片段、创建并检查 SMT 操作。[实验手册](../../../../../examples/mlir/research/README.md)还保留了[送往求解器的公式](../../../../../examples/mlir/research/results/strict-4.smt2.txt)。若对照 [SMT-LIB 位向量定义](https://smt-lib.org/theories-FixedSizeBitVectors.shtml)查出某一步翻译错了，求解器即使完全正确，也只会回答那个写错的问题。
