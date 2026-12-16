---
title: 异常传播、存储与事件轨迹
description: 一次抛出跳过了两次输出，却留下了更早的一次。把处理程序收到的异常、存储和事件分别推出来。
keywords: 异常、处理程序、操作语义、状态回滚、事件轨迹、raise、try
updated: 2026-12-17
pageClass: compact-tables
---

<span id="异常传播与处理后的存储"></span>

# 异常传播、存储与事件轨迹

一段程序做到一半抛出了异常。负责处理异常的代码还能读到刚才写过的数吗？

```text
let p = ref 0 in
  try
    (p := 7;
     emit (!p);
     emit ((raise 2) + emit 9))
  catch k → !p + k
```

这里增加了三种构造。`emit n` 让外部看到整数 n，并把 n 作为值交回。`raise n` 抛出编号 n，当前位置收不到正常结果。`try e catch k → h` 先执行 e，若 e 抛出异常，就把编号绑定到 k，转而求 h。

先沿[上章的次序](../storage/sequence.md)走到第一次输出。p 所指的格子里已经是 7，外部已经看到一个 7。做最后一个 `emit` 时，先要算完它的参数。那是一个加法，先求左边的 `raise 2`。

左侧一旦抛出，右侧的 `emit 9` 就没有执行机会了。整个加法也交不出结果，因此包着加法的那次 `emit` 同样无法输出。程序接下来进入处理式 `!p + k`。这里规定**保留抛出时的存储**。处理式读到 7，k 绑定到 2，最后返回 9。外部见到的序列却只有 `[7]`。返回 9 和输出 9 是两件事。

<span id="给求值再增加一种出口"></span>

## 正常返回、异常出口与事件轨迹

把一次正常结束记作 $\mathsf{ok}(v)$，把带着异常离开记作 $\mathsf{exn}(n)$。以下用 o 统称这两种结果。判断写成

$$
\rho;\sigma\vdash e\Downarrow o;\sigma';t.
$$

t 是**这一段求值新增**的外部事件。空序列记为 $\epsilon$，先后两段的事件用 $t_1\cdot t_2$ 拼接。存储由前一步交给后一步，轨迹则把每一步新发生的事按顺序接起来。

`emit` 和 `raise` 都先把参数求成整数。设它们的参数 e 有下面这份推导。

$$
\rho;\sigma\vdash e\Downarrow\mathsf{ok}(n);\sigma_1;t
$$

那么两个动作各自得到

| 表达式 | 出口 | 存储 | 新增事件 |
|---|---|---|---|
| `emit e` | $\mathsf{ok}(n)$ | $\sigma_1$ | $t\cdot[n]$ |
| `raise e` | $\mathsf{exn}(n)$ | $\sigma_1$ | $t$ |

如果参数已经抛出，两者都直接传出那份异常。比如 `raise (raise 3)` 只有里层成功取得整数并执行了抛出，外层收不到自己的参数。

<span id="哪些推导可以省掉"></span>

## 异常如何中止后续求值

以加法为例。正常时沿用前一章的规则，把两个子式的事件拼起来。左侧抛出时，只有一个前提。

$$
\frac{
 \rho;\sigma_0\vdash a\Downarrow\mathsf{exn}(n);\sigma_1;t_1
}{
 \rho;\sigma_0\vdash a+b\Downarrow\mathsf{exn}(n);\sigma_1;t_1
}
$$

b 可以是一段漫长的程序，甚至永远不结束。这个推导里根本没用到它。若改成右侧抛出，就必须留下左侧已经完成的那一段。

$$
\frac{
 \begin{gathered}
 \rho;\sigma_0\vdash a\Downarrow\mathsf{ok}(v);\sigma_1;t_1\\
 \rho;\sigma_1\vdash b\Downarrow\mathsf{exn}(n);\sigma_2;t_2
 \end{gathered}
}{
 \rho;\sigma_0\vdash a+b\Downarrow\mathsf{exn}(n);\sigma_2;t_1\cdot t_2
}
$$

这里的 $v$ 可以是**任意正常返回的值**。本课先从左到右求出两个操作数，再检查它们能否相加。右侧一旦抛出，执行就到不了检查整数的那一步。

把左侧固定为 `true`，只换右侧。外面都用 `try … catch k → k` 包起来。

| 主体 | 右侧发生了什么 | 整段结果 |
|---|---|---|
| `true + (raise 2)` | 抛出异常，跳过加法 | 处理式返回 2 |
| `true + 1` | 返回 1，加法开始检查两个值 | 布尔值不能与整数相加，程序卡住 |
| `true + fail` | 发生不可恢复的错误 | 错误传出，处理式没有执行 |

这三个程序都不能完成整数加法。[第一章区分的错误和卡住](../operational/outcomes.md)在这里仍然不同，只有第一行产生了可处理的异常。如果另一门语言规定一拿到左侧的值就先检查类型，那么连第一行的结果也会改变。

同样的异常传播规则适用于其他需要等待子结果的构造。`ref (raise 3)` 不会执行最后的分配。`p := (q := 5; raise 3)` 跳过对 p 的最后一次写入，却已经写过 q。若 q 和 p 正好是别名，异常到达时，沿 p 仍能读到 5。说“赋值失败，所以 p 没变”就漏掉了这条路径。

<span id="处理式从哪里继续"></span>

## 异常处理程序接收的环境与存储

如果主体正常返回，整段 `try` 直接交回它的值、存储和事件，处理式连一次也不求。异常出口才启用下面的规则。为看清两份存储，把整个 `try e catch k → h` 简记为 $T$。

$$
\frac{
 \begin{gathered}
 \rho;\sigma_0\vdash e\Downarrow\mathsf{exn}(n);\sigma_1;t_1\\
 \rho[k\mapsto n];\sigma_1\vdash h\Downarrow o;\sigma_2;t_2
 \end{gathered}
}{
 \rho;\sigma_0\vdash
 T
 \Downarrow o;\sigma_2;t_1\cdot t_2
}
$$

**环境**来自写下 `try` 的地方。主体内部临时引入的名字，出了它的作用域就找不到了。若外层 x 是 3，主体又绑定 x 为 50 再抛出 2，处理式 `x + k` 得到 5。

**存储**来自主体的异常出口。若刻意改用 $\sigma_0$，开头的结果会变成 2，输出仍然是 `[7]`。想让外界连 7 都没见过，还得把输出暂存起来，决定整段成功以后再交付。这需要另一套关于外部交互的约定。

**处理式的结果** $o$ 可以又是异常。把 `catch k → !p + k` 换成 `catch k → raise (k + 1)`，这次就带着 3 离开，当前这层处理已经用完。下一节从[控制栈](./frames.md)看这个限制怎样实现。

## 哪一类失败可以被接住

`try` 只处理显式抛出的异常。除了表里的几种结果，还可能一直得不到主体的结果。例如 `try loop catch k → 0` 会一直执行主体。它既没有抛出，也没有正常返回，处理式里的常量 0 永远不会被求值。

```python
from effects import cases
from core.effects import evaluate

for name in ("rescue", "nested", "right-raise", "stuck", "right-fail"):
    r = evaluate(cases[name])
    print(name, r.status, r.value, r.events)
```

[实验](../../../../../examples/programming-languages/semantics/effects.py)中 rescue 正常返回 9，记录 `[7]`。nested 在外层处理第二次抛出，返回 13。后三次就是表中三行，分别得到 `value 2`、`stuck` 和 `error`。

若想比较一门实际语言如何把异常与普通值分开，可参看 [Cornell 对 OCaml 异常传播的说明](https://cs3110.github.io/textbook/chapters/data/exceptions.html)。本课固定从左到右，只用整数做异常负载。
