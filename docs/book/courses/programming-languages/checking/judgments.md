---
title: 类型环境与类型判断
description: 从一条只执行了左分支的条件式，推导两条分支共同需要满足的类型规则，解释静态拒绝能说明什么。
keywords: 静态语义、类型环境、类型判断、推导树、条件式
updated: 2026-12-17
pageClass: compact-tables
---

# 类型环境与类型判断

[大步语义的第一棵树](../operational/judgments.md)只用到了条件式的一条分支。把没有执行的那一支换成一个错误的加法，求值推导依然成立。

```text
if true then 7 else 1 + false
```

结果是 7。现在请把条件换成由调用者传进来的 c。测试时如果一直传入 `true`，依然看不到任何问题。想在**还没有收到实参时**检查这段程序，就得有办法谈论“c 可以是任意布尔值”。

## 类型环境记录对自由变量的假设

先看一个两条分支都能工作的表达式。

```text
if c then x + 1 else x
```

在第 2 章，我们会给出运行时环境 $\rho$，例如 $\rho(c)=\mathsf{true}$、$\rho(x)=8$，据此推出结果 9。把两个值改成 `false` 和 20，结果随之改变。

这两次运行有个共同点。无论 c 的值如何，总能据此选择分支。无论 x 究竟是多少，把它加一或者直接返回，得到的都是整数。把所需的假设记在一张**类型环境**里。

$$
\Gamma=\{c:\mathsf{Bool},\ x:\mathsf{Int}\}
$$

$\Gamma$ 读作 Gamma。它把当前作用域里能用的变量名映射到类型。$\rho$ 负责回答“x 现在是多少”，$\Gamma$ 只回答“允许把 x 当什么用”。只要各个名字取到的值符合约定，很多份不同的 $\rho$ 都能满足同一个 $\Gamma$。

我们写下一个**类型判断**。

$$
\Gamma\vdash e:T
$$

读作“在 $\Gamma$ 的假设下，表达式 e 有类型 T”。符号 $\vdash$ 左边是可用的假设，右边是要证明的结论。即使表达式没有自由变量，仍然可以写这个判断，左边填空环境 $\varnothing$。

## 加法与条件式的类型推导

从现在起先取一个小的纯语言。整数是数学整数，布尔值与整数分开。表达式有变量、整数、布尔、加法、判零和条件式。[下一节](./functions.md)再加入函数与有序对。`fail`、`loop`、引用与异常暂不属于这套规则。这样可以先把“加法收到布尔值”这类错误研究清楚。

判断成立的标准是能用规则造出一棵有限的推导树。整数 n 总有类型 `Int`，布尔字面量 b 总有类型 `Bool`。变量要查环境，找不到名字就不能用变量规则。

$$
\frac{}{\Gamma\vdash n:\mathsf{Int}}
\qquad
\frac{}{\Gamma\vdash b:\mathsf{Bool}}
$$

$$
\frac{\Gamma(x)=T}{\Gamma\vdash x:T}
$$

加法要求两边都是整数。判零 `zero(e)` 也要求整数，结果则是布尔值。

$$
\frac{\Gamma\vdash e_1:\mathsf{Int}\quad\Gamma\vdash e_2:\mathsf{Int}}
     {\Gamma\vdash e_1+e_2:\mathsf{Int}}
$$

$$
\frac{\Gamma\vdash e:\mathsf{Int}}
     {\Gamma\vdash \mathsf{zero}(e):\mathsf{Bool}}
$$

条件式的前提有三个。用同一个字母 T 写两次，要求两个分支能给出**相同的类型**。

$$
\frac{\begin{gathered}
\Gamma\vdash c:\mathsf{Bool}\\
\Gamma\vdash p:T \qquad \Gamma\vdash q:T
\end{gathered}}
{\Gamma\vdash \mathsf{if}\ c\ \mathsf{then}\ p\ \mathsf{else}\ q:T}
$$

拿 `if c then x + 1 else x` 来填这条规则。查 c 能完成第一个前提。左分支的推导多一层。

$$
\frac{\displaystyle\frac{\Gamma(x)=\mathsf{Int}}{\Gamma\vdash x:\mathsf{Int}}
\quad \displaystyle\frac{}{\Gamma\vdash 1:\mathsf{Int}}}
{\Gamma\vdash x+1:\mathsf{Int}}
$$

右分支再查一次 x。两边恰好都给出 `Int`，于是 T 取 `Int`。整个推导从没问过 c 是真是假。

设条件式的结果还要加 2。外层加法只需检查条件式的类型，就能确定两条路径交给它的结果都会是整数。如果允许 `if c then 7 else false` 也直接取得 `Int`，传入 `false` 就会使外层加法卡住。要容纳两种可能的结果，可以设计更丰富的类型，同时规定接收者怎样区分它们。

## 静态拒绝与运行时卡住

回到开头恒真的条件。要让 `1 + false` 通过检查，必须能推出 `false : Int`。哪条规则能给字面量 `false` 指定类型？只有布尔字面量规则适用，它给出的是 `Bool`。因此，加法的第二个前提无法成立。

这和求值得到 7 并不矛盾。求值规则会依据条件的**值**选择一支。类型规则只用了条件的**类型**，即便判断恒真也照样检查另一支。换一种能证明分支不可达的分析，完全可以接受更多程序。

第 4 章还有一种[没有触发错误加法的情况](../effects/exceptions.md)。在 `true + (raise 2)` 中，右侧抛出异常，整个加法得不到两个操作数。这里没有为 `raise` 写类型规则。若扩展语言，允许一个只抛异常的表达式出现在需要整数的位置，同时保留加法的两个前提，左边的 `true` 依然通不过检查。运行时哪一步先发生，与静态规则逐项要求什么，需要分别说明。

因此，类型检查失败时，我们知道程序不满足这套静态要求。它可能在某个输入上卡住，也可能在任何输入上都不会执行出错的部分。反过来，“凡是通过检查的闭程序，执行时都不会卡住”是一条有实质内容的承诺。它把这里刚定义的类型推导树和第 1 章的小步关系联系起来，还需要[专门的证明](../safety/progress.md)。
