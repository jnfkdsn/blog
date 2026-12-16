---
title: 类型环境的弱化与代换引理
description: 把实参写进函数体，逐一处理变量、同名遮蔽与不同名绑定，证明代换前后的类型关系。
keywords: 弱化、代换引理、闭值、变量遮蔽、上下文
updated: 2026-12-17
pageClass: compact-tables
---

# 类型环境的弱化与代换引理

应用规则核对的是函数和实参的类型。运行一步后，函数的外壳和形参都消失了。

```text
(λx:Int. λy:Int. x + y) 3
    ↦ λy:Int. 3 + y
```

原来检查 `x + y` 时，能假设 `x : Int` 和 `y : Int`。现在要在只剩 `y : Int` 的环境中检查 `3 + y`。原来的证明树里有一片叶子查了 x。能否把这片叶子换成 3 的类型推导，让树的其余部分仍然接得上？

## 代换引理需要保留哪些假设

用 $e[x:=v]$ 表示将 e 中 x 的**自由出现**替换成 v。第 2 章处理过[变量捕获](../functions/binding.md)。这里的实参已经是闭值，没有自由变量会被新的绑定捕获，仍然要避开遮蔽 x 的内层函数。

**闭值代换引理**可以写成一条可推导的规则。

$$
\frac{\Gamma[x\mapsto A]\vdash e:B
       \quad \varnothing\vdash v:A}
     {\Gamma\vdash e[x:=v]:B}
$$

在最外层调用时，$\Gamma$ 可以为空。不过做证明时必须允许任意 $\Gamma$。当归纳走到 `λy:Int. x + y` 里面时，y 的类型仍然要保留。

现在看那片叶子。我们手中的树证明 $\varnothing\vdash 3:\mathsf{Int}$，替换的位置要求的是 $y:\mathsf{Int}\vdash 3:\mathsf{Int}$。对数字可以当场重新用常量规则。若 v 是一个内部还有很多绑定和调用的函数值，就需要一个一般办法，把原来的证明放在更多假设下使用。

## 弱化允许增加不冲突的假设

称 $\Delta$ 扩展 $\Gamma$，记为 $\Gamma\subseteq\Delta$，如果 $\Gamma$ 中每个名字在 $\Delta$ 中仍有原来的类型。可以增加名字，不能改掉已有的条目。

**弱化引理。** 若 $\Gamma\vdash e:T$ 且 $\Gamma\subseteq\Delta$，则 $\Delta\vdash e:T$。

按原来的类型推导归纳。变量查表依然成功，常量规则根本不用查表。应用、投影、有序对、加法、判零和条件式的各个前提都用相同的环境，因此逐个换到 $\Delta$ 后就能重新应用原来的规则。

函数引入值得单看。参数是 y、标注为 C 时，进入函数体用的是更新后的环境。即使新环境已经碰巧有一个 y，仍有

$$
\Gamma[y\mapsto C]\subseteq\Delta[y\mapsto C].
$$

因为 y 在两边都变成 C，其他名字的扩展关系不变。由归纳假设把函数体的推导迁过去，再用函数引入即可。特别地，空环境被任何环境扩展，故闭值的推导可以放进任意 $\Gamma$。

## 代换证明中的变量与两种函数绑定

现在按 e 的类型推导归纳，允许引理中的 $\Gamma$ 随归纳改变。

**e 是变量 z。** 若 $z=x$，最后的查表取到 A，因此 $B=A$。代换后的表达式是 v，弱化刚好给出 $\Gamma\vdash v:A$。若 $z\ne x$，更新 x 没有改变 z 的条目。代换也不改 z，直接在原环境 $\Gamma$ 里查表即可。

**e 是函数 $\lambda x:C.\,p$。** 新的形参与要替换的名字相同，代换在这里停止。原推导检查函数体时用的是

$$
\Gamma[x\mapsto A][x\mapsto C]=\Gamma[x\mapsto C].
$$

外层的 A 早已被遮蔽。函数体的整棵推导正好可以在目标推导里原样复用，哪怕 C 和 A 完全不同。

**e 是函数 $\lambda y:C.\,p$，且 $y\ne x$。** 若函数体类型为 D，从原推导取得

$$
\Gamma[x\mapsto A][y\mapsto C]\vdash p:D.
$$

想对 p 用归纳假设，需要把待替换的 x 写在环境更新的最后。两个不同名字的更新可以交换，因此有

$$
(\Gamma[y\mapsto C])[x\mapsto A]\vdash p:D.
$$

现在把括号内整张表看作引理中的环境，得到 $\Gamma[y\mapsto C]\vdash p[x:=v]:D$。再包回函数，类型仍是 $C\to D$。这里没有改 y 的名字，依据正是 v 已经闭合。

**其余构造。** 常量不变。以应用 `p q` 为例，原来两个前提分别给出 $C\to B$ 与 C。对子推导各使用一次归纳假设，就在 $\Gamma$ 下得到同一对类型，仍能使用应用规则。加法、判零、条件、积和投影也只递归替换各自的子项，不改变需要核对的类型。

## 一个函数体里同时发生替换和遮蔽

```text
(λx:Int.
    (λy:Int. x + y, λx:Bool. x)) 3
↦ (λy:Int. 3 + y, λx:Bool. x)
```

左侧函数需要交换两次环境更新，再把 3 的推导弱化到包含 y 的环境中。右侧函数直接保留。整个有序对仍是 `(Int → Int) × (Bool → Bool)`。这也解释了[代换实现](../../../../../examples/programming-languages/semantics/core/typed_steps.py)的 `replace_closed` 为什么必须在同名参数处停下。

[Software Foundations 的 STLC 性质一章](https://softwarefoundations.cis.upenn.edu/plf-current/StlcProp.html)也采用闭项代换的表述。若希望在开放表达式内部化简，还要允许实参带自由变量。此时需要重新处理捕获和实参依赖的假设，不能直接删去本节前提中的空环境。
