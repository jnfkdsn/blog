---
title: 求值上下文、控制栈与异常处理范围
description: 把等待中的计算逐帧写出。比较在处理范围内创建函数和在其中调用函数，追踪异常由谁接住。
keywords: 动态范围、词法作用域、异常处理、栈展开、续延、控制栈、求值上下文
updated: 2026-12-17
pageClass: compact-tables
---

<script setup>
import Unwind from './Unwind.vue'
</script>

# 求值上下文、控制栈与异常处理范围

下面两次都建立了相同的函数，最后也都把 0 传给它。第一段返回 7，第二段却带着异常 7 离开。

```text
try
  (let f = λu. raise 7 in f 0)
catch k → k

(try (λu. raise 7) catch k → (λu. 0)) 0
```

关键在于，形成函数值时并没有进入函数体。第一段在 `try` 里完成调用。第二段的 `try` 只负责产生一个函数值，它早已正常结束，外面的应用才开始调用这个函数。

词法环境能告诉我们函数体里的自由名字去哪里找。要知道遇到异常由谁处理，还得另外保存一件事，**眼下还有哪些计算正在等这次调用返回**。

<span id="把带孔的表达式逐层存起来"></span>

## 从求值上下文到续延帧

在[求值上下文](../operational/steps.md)里，`(1 + 2) + 3` 求完左侧后还有一步“把结果与 3 相加”。现在程序能读变量，右侧也可能是一段任意表达式。设当前要算 `a + b`，环境为 $\rho$。先保存一份等待记录，再转去求 a。每一条记录描述当前子式返回后紧接着要做的事，称为一个**续延帧**。

| 续延帧 | 子式正常返回之后 |
|---|---|
| $\square + b$，另存 $\rho$ | 保存左操作数的值 v，换成下一行的帧，在 $\rho$ 中求 b |
| $v + \square$ | 检查 v 和右操作数的值。若都为整数，就求和，否则卡住 |
| $\mathrm{emit}\ \square$ | 若收到整数，就把它追加到事件轨迹并返回它，否则卡住 |
| $\mathrm{try}\ \square\ \mathrm{catch}\ k\to h$，另存 $\rho$ | 返回主体的值，跳过处理式 |

最后一行有第二种工作方式。收到抛出的编号 n 时，它会进入 h，用保存的 $\rho$ 绑定 $k\mapsto n$。前三行都需要一个正常返回的值才能继续。遇到异常时，执行器会丢弃这些帧。

从外到内进入表达式，每进入一个要等结果的地方就压入一帧。返回时从内到外取出，恰好是栈的次序。这一叠帧把当前计算结束以后要做的事写了出来，也就是当前的**续延**。它可以直接用一列数据表示。实现它的解释器未必要借用宿主语言的函数调用栈。

<span id="一次栈展开"></span>

## 异常传播中的栈展开

回到[上一节](./exceptions.md)最后那次输出。前面的写入与第一次输出已经完成，剩下的主体是

```text
emit ((raise 2) + emit 9)
```

执行 `raise 2` 时，栈顶的加法帧正在等待左操作数，下一帧等着输出加法结果，最外层才是处理帧。下图从抛出异常的那一步开始。

<Unwind />

栈展开时，每一步只检查栈顶。用 $F::K$ 表示顶上有一帧 F，下面是剩下的栈 K。若 F 是普通等待帧，

$$
\begin{gathered}
\langle\mathsf{throw}\ n,F::K,\sigma,t\rangle\\
\longrightarrow\langle\mathsf{throw}\ n,K,\sigma,t\rangle .
\end{gathered}
$$

这一步没有执行 F 里保存的表达式。存储和外部事件一项都没改。遇到处理帧 $H$ 时，先取出它保存的名字 $k$、处理式 $h$ 和环境 $\rho$，下一步才换回求值状态。

$$
\begin{gathered}
 \langle\mathsf{throw}\ n,H::K,\sigma,t\rangle\\
 \longrightarrow
 \langle\mathsf{eval}\ h,\rho[k\mapsto n],K,\sigma,t\rangle .
\end{gathered}
$$

注意第二行的 K。**进入处理式前已经取下了处理帧。** 看一个只有异常编号的例子。

```text
try
  (try raise 2 catch k → raise (k + 1))
catch x → x + 10
```

第一次抛出遇到内层处理帧，取下它后算出 3。第二次抛出时，栈上只剩外层处理，于是得到 13。要是内层帧还在，就会不断把自己抛出的异常接回来。

## 沿调用找处理程序，沿定义找名字

回到开头。求第一段的 `f 0` 时，调用只把环境换成函数的定义环境加形参，外面等待这次调用的处理帧仍留在栈中。第二段先把处理帧取下，拿到函数值，然后才调用。两个程序甚至可以共用完全一样的闭包。决定谁接住 7 的是**抛出那一刻仍处于活动状态的处理范围**。

处理式本身的名字却遵守词法作用域。两种查找可以发生在同一条轨迹里。

```text
let x = 3 in
  try (let x = 50 in raise 2)
  catch k → x + k
```

把主体中的 50 换成任意整数，结果仍是 5。进入 `try` 时保存的是能找到 3 的那张表。主体在抛出前对共享位置做过的修改，却会沿正在使用的存储保留下来。

<span id="换一种实现复查"></span>

## 递归求值器与显式控制栈

[递归求值器](../../../../../examples/programming-languages/semantics/core/effects.py)用 Python 的异常把编号带回包住主体的处理处。[逐帧执行器](../../../../../examples/programming-languages/semantics/core/frames.py)只在循环里改写当前状态。在[语义实验目录](../../../../../examples/programming-languages/semantics/README.md)执行下面的命令。`--trace` 只显示逐帧执行器的运行过程。先看 `rescue` 何时从 `eval` 进入 `throw`，又在哪里切回 `eval`。

```sh
python3 effects.py --trace rescue
python3 effects.py --trace escape
python3 effects.py --trace late
```

记录将栈顶写在最右边。rescue 连续三行 `throw 2` 的栈依次是 `[catch, emit, left]`、`[catch, emit]` 和 `[catch]`，下一行才进入加法。另两次在抛出点的栈分别还有一帧和零帧。

以上两条转换也能解释上一节为什么能用一个大步前提跳过整个右侧。每多包一层普通等待，异常就多经过一个丢帧步骤。对连续的普通帧数做归纳，任意有限层都保持同一个编号、存储与事件，直到最近的处理帧或空栈。编译器日后可以把这一段控制转移实现成别的形式，但被跳过的计算和留下的效果都得对上。
