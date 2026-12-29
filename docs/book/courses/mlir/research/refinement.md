---
title: poison、未定义行为与精化方向
description: 从布尔恒等式丢失定义性的反例，推出标量精化关系，再考察提前执行除法的后果。
keywords: 精化、refinement、poison、立即未定义行为、arith.select、nsw、可推测性
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Poison from './Poison.vue'
</script>

# poison、未定义行为与精化方向

把一个布尔选择写成与、或、非，查完八行真值表就能证明

$$
\operatorname{select}(c,a,b)=(c\land a)\lor(\neg c\land b).
$$

如果使用这个证明把 `arith.select` 改写成几个逻辑运算，会漏掉什么？[验证方言论文](https://doi.org/10.1145/3729309)第 6.1 节报告过一组与此有关、已经修复的错误。要理解其中一例，需要先看一条会产生特殊值的指令。

## 选择操作怎样阻断 poison 的传播

`arith.addi` 的普通定宽加法保留低位。加上 `overflow<nsw>`，就有了额外约定。若有符号加法溢出，结果为 **poison**。例如 `i4` 的 $7+1$，普通结果按有符号数读是 −8，带这个标记的结果却不能再当作一个正常整数使用。

令 $a$ 来自把这样一个溢出结果与零作比较。比较也产生 poison。现在取 $c=0,b=1$。在[这版 Arith 语义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)中，`select` 不传播未选中分量的 poison，结果是 1。右式中，位与即使有一个操作数为零，另一个操作数的 poison 仍然会传播。再做位或，整个表达式变成 poison。

<Poison />

这里的 poison 不能理解成某个尚未选定的正常布尔量。若只是缺少关于 $a$ 的知识，可分别代入 0 和 1，右式的结果都等于 1。这种求值遗漏了**结果是否还具有普通值**这一维。

## 从源程序的保证推出精化条件

对一个纯标量片段，先把执行分成三种情况。发生立即未定义行为，正常完成但得到 poison，或完成且得到普通值。记 $U$ 表示发生前一种情况，$P$ 表示完成时产生 poison，$v$ 是普通值时的位模式。目标程序 $T$ 精化源程序 $S$，直观上要求它保留源程序已给出的保证。对这个简化片段，可写成

$$
\neg U_S\ \Rightarrow\
\Big(\neg U_T\ \land\
   (\neg P_S\Rightarrow(\neg P_T\land v_S=v_T))\Big).
$$

按源的三种结果读一遍。源返回普通值，目标必须返回同一个普通值。源只产生 poison，目标可以给出更明确的结果，但不能因此立即触发未定义行为。源已经发生立即未定义行为，这条关系对该输入不再施加限制。后两种情况说明交换两侧会改变命题。

对 `addi` 去掉 `nsw`，在不溢出的输入上结果相同，在溢出输入上把 poison 确定成回绕结果。按上述模型，这个方向成立。反向添加标记就需要排除溢出，或另证在具体上下文中不会暴露差异。上面的布尔改写也违反了精化条件，源明明交出了 1，目标却失去了这个保证。

## 未选中并不等于未执行

再换成一个真正不能提前执行的操作。源程序只在除数 $d$ 非零时执行无符号除法，否则返回 0。有人把除法提到分支前，最后用 `select` 挑结果。

```mlir
%q = arith.divui %n, %d : i32
%r = arith.select %nonzero, %q, %zero : i32
```

当 $d=0$，执行除法本身已是未定义行为。此时是 $U_T$ 成立，不存在一个可以交给 `select` 丢掉的普通计算结果。原来 $U_S$ 为假，这次变换已经违背了第一项要求。这也解释了[第 11 章外提除法](../rewriting/speculation.md)时，为什么要先判断循环有没有可能一次都不执行。

本节把定义性单独列出来，方便逐项检查。[LLVM 的未定义行为说明](https://llvm.org/docs/UndefinedBehavior.html)还讨论了更多情形。内存、外部事件、非确定选择、向量逐元素的 poison 等，都需要相应的观察和传播规则。上一节的验证程序只接受有完整位向量含义的小片段，不能拿它的 `unsat` 替这里的变换背书。
