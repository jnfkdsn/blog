---
title: 存储传递与从左到右的求值
description: 给分配、读取和赋值写出求值规则。沿一条赋值的左侧、右侧与最后一次写入追查同一格里的三个数。
keywords: 大步语义、存储传递、求值次序、解引用、赋值、分配、unit
updated: 2026-12-17
pageClass: compact-tables
---

# 存储传递与从左到右的求值

同一格存储，两个表达式，最后都留下 7。

```text
let p = ref 2 in !p + (p := 7; !p)
let p = ref 2 in (p := 7; !p) + !p
```

按从左到右的次序，第一行算出 $2+7=9$。第二行算出 $7+7=14$。第一次读取结束时，那个 2 已经是加法拿到的一个整数。后面再修改格子，不能追回去把这个整数改成 7。

要把这件事写进[大步语义](../operational/judgments.md)，只需让每个子推导同时交出两样东西。

<span id="从前一个子式接过存储"></span>

## 求值规则中的存储传递

把成功求值写成

$$
\rho;\sigma\vdash e\Downarrow v;\sigma'.
$$

在环境 $\rho$ 和起始存储 $\sigma$ 下计算 e，得到值 v，结束时的存储为 $\sigma'$。名字的作用域沿语法嵌套，存储的变化沿实际执行顺序传递。看加法规则就能分辨两者。

$$
\frac{
 \begin{gathered}
 \rho;\sigma_0\vdash e_1\Downarrow n_1;\sigma_1\\
 \rho;\sigma_1\vdash e_2\Downarrow n_2;\sigma_2
 \end{gathered}
}{
 \rho;\sigma_0\vdash e_1+e_2\Downarrow n_1+n_2;\sigma_2
}
$$

这里的 n 是数学整数。两次用的是同一份环境。右边不能直接使用 $\sigma_0$，它要接收左边交出的 $\sigma_1$。**真正规定先后的是这个依赖。** 即使把两个前提在纸上的位置调换，只要下标不动，仍然得先知道 $\sigma_1$。

把开头第二行代进来。忽略其他位置，进入加法时 $\sigma_0(\ell)=2$。左边执行完后 $n_1=7$，$\sigma_1(\ell)=7$。右边据此取到 $n_2=7$。倘若两个子推导都读旧存储，右边会错误地得到 2。

## 分配和读取

整数、布尔值、变量查找和形成闭包都原样交回存储。下面用 $\sigma[\ell\mapsto v]$ 表示只在 $\ell$ 这一处增添或更换内容的表。先看分配。

$$
\frac{
 \rho;\sigma_0\vdash e\Downarrow v;\sigma_1
 \quad \ell\notin\operatorname{dom}(\sigma_1)
}{
 \rho;\sigma_0\vdash \mathrm{ref}\ e
 \Downarrow\ell;\sigma_1[\ell\mapsto v]
}
$$

位置要对**初始化完成后的存储**新鲜。计算 `ref (ref 2)` 时，内层先用去一个位置。如果外层只看最初那张空表，可能第二次选中同一格，最后竟得到一格指向自己的存储，原本的整数也丢了。

读取先求出引用，再到那时的存储中找内容。

$$
\frac{
 \rho;\sigma_0\vdash e\Downarrow\ell;\sigma_1
 \quad \sigma_1(\ell)=v
}{
 \rho;\sigma_0\vdash {!e}\Downarrow v;\sigma_1
}
$$

`!(ref 2)` 正好说明这里也要用 $\sigma_1$。那个位置在最早的 $\sigma_0$ 里还不存在。

<span id="写入要等到最后"></span>

## 赋值的目标、右侧求值与最终写入

赋值 `a := b` 也是一个表达式，成功后交回特殊值 `()`，读作 unit。它表示这项计算正常结束，没有额外的数据需要传出。后面若需要刚写入的整数，可以再读。

$$
\frac{
 \begin{gathered}
 \rho;\sigma_0\vdash a\Downarrow\ell;\sigma_1\\
 \rho;\sigma_1\vdash b\Downarrow v;\sigma_2\\
 \ell\in\operatorname{dom}(\sigma_2)
 \end{gathered}
}{
 \rho;\sigma_0\vdash a:=b\Downarrow();\sigma_2[\ell\mapsto v]
}
$$

这条规则写的是成功的情形。这里约定，先把两侧从左到右求完，再检查能否写入。例如 `3 := (p := 7; 1)` 会卡住，内层对 p 的写入却已经发生了。

左边也可以是一段程序。这里的分号表示先求前项，丢掉它的值，把它交出的存储传给后项，返回后项的结果。括号里的表达式最后交回位置 p。

```text
let p = ref 1 in
  (p := 2; p) := (!p + 3)
```

| 正在做的事 | 交给外层的值 | 那一格的内容 |
|---|---|---:|
| 初始化 p | $\ell$ | 1 |
| 求外层赋值的左侧，做完内层写入，再求 p | $\ell$ | 2 |
| 求右侧 `!p + 3` | 5 | 2 |
| 向先前选中的位置写入 | `()` | 5 |

在右侧途中，5 已经算出来，存储里仍是 2。最后一步才把它写回。如果右侧本身又写过这格，外层写入仍会覆盖那一次。要是右侧没有正常返回，最后一步根本没有机会发生。[异常处理](../effects/exceptions.md)会把这两次写入的区别显露出来。

<span id="离开一层作用域-保留哪部分变化"></span>

## 离开作用域后，哪些更新会保留

`let x = a in b` 仍是函数应用的缩写。在 a 的求值结束后，把 x 绑定到得到的值，只对 b 扩展环境。用一个同时涉及作用域和写入的算式看它如何结束。

```text
let p = ref 2 in
  (let q = p in (q := 7; 1)) + !p
```

左侧的 q 在右侧没有作用域。右侧仍能读到 7，因为 q 记下的正是 p 所指的位置。这里要恢复的是名字的查找范围。若把进入左侧前的存储也一并恢复，结果便会从 8 变成 3。

[可执行版本](../../../../../examples/programming-languages/semantics/core/effects.py)用一个运行对象保留当前存储。每次新的求值重新建表，递归求子表达式时共享这一张。纸上的 $\sigma_0,\sigma_1,\sigma_2$ 便于比较时刻，执行时无须每一步都复制整张表。

```python
from effects import cases
from core.effects import evaluate

for name in ("left", "right", "target"):
    r = evaluate(cases[name])
    print(name, r.value, list(r.store.values()))
```

前两行最后一列都是 `[7]`，返回值相差 5。最后一行返回 `Unit()`，存储才是 `[5]`。把返回值和存储并列记录，也就能分清一个函数到底给后续计算留下了什么。
