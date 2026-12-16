---
title: 循环中的静态单赋值
description: 循环头的 φ 用到循环体的加法，加法又读这个 φ。把依赖环按执行次数展开，再看一条 break 怎样改变出口的值。
keywords: 循环头、循环携带值、loop-carried
updated: 2026-12-16
pageClass: compact-tables
---

<script setup>
import LoopPhi from './LoopPhi.vue'
</script>

# 循环中的静态单赋值

[第 6 章的循环](./expressions.md#回到已经执行过的地方)每执行一轮，就给 x 加一。假如只给每个定义起一个名字，第二轮加法应该用哪个名字去读第一轮的结果？

```text
var i: i32 = 0
while i < n {
    x = x + 1
    i = i + 1
}
return x
```

先把控制流画回来。A 给 i 初值，H 判断条件，B 做两次加法，X 交回结果。H 有两个前驱。第一次从 A 来，后来每次从 B 来。B 通往 H 的这条边回到了一个[支配](./dominance.md#dominator) B 的块，叫作**回边**。H 是循环头，发出回边的 B 常称为 latch。

```text
A ──→ H ──假──→ X
      │ ↑
     真 │
      ↓ │
      B─┘
```

## 循环头的 φ 如何接收初值和回边值 {#循环头也是合流点}

先只管 x。把传给函数的原值记成 `x0`，本轮加法的结果记成 `next`。在 H 定义一个新名字 x。它负责把从两条边来的值交给同一处加法。

```text
H:  x = φ [x0, A], [next, B]
    ...
B:  next = add x, 1
    jump H
```

只看静态的使用关系，的确出现了一个环。**x 供给加法，加法产生的 next 又供给定义 x 的 φ。** 两个名字各有且只有一个定义位置。单赋值限制了定义的位置数，并没有要求把所有定义排成一条从前往后的链。

第一次到 H 并不需要 `next`。从 A 来，φ 只取 `x0`。等程序真的走上 B → H，B 中的加法已经执行完，`next` 正好在这条边上可用。这就是[把 φ 的输入看成在入边上使用](./dominance.md#把使用放回正确的位置)的好处。

把 i 也写全，在 X 里读循环头的 x。

```text
A:  jump H
H:  i = φ [0, A],  [step, B]
    x = φ [x0, A], [next, B]
    more = lt i, n
    br more, B, X
B:  next = add x, 1
    step = add i, 1
    jump H
X:  return x
```

两条 φ 根据**同一次进入 H 的边**取值。从 A 来，就一起收到 `(0, x0)`。从 B 来，就一起收到 `(step, next)`。改用块参数，[手写的 MLIR](../../../../../examples/traditional/first/merge.mlir) 中这三处正好能对上。

```mlir
  cf.br ^H(%zero, %x0 : i32, i32)
^H(%i: i32, %x: i32):
  // 比较和分支略
^B:
  // 两条加法略
  cf.br ^H(%step, %next : i32, i32)
```

说“一起”还有一层含义。假如两个块参数是 a 和 b，回边写 `jump H(b, a)`，它们会交换。先收好两个旧值再交出去，才有这个效果。依次执行 `a = b` 和 `b = a`，第二句已经读不到旧的 a 了。

## 把依赖环按执行次数展开 {#把这个环按时间展开}

给 x 初值 10、n 取 2。先让回边传 `next`。沿“下一步”走到第二次进入 H，找出此时的 11 是哪一次加法产生的。也可以直接点选执行记录中的某一行。

<LoopPhi />

纸上只有一处 `x = φ …`。若给每次到达 H 的值加上一个表示**已完成轮数**的下标，执行的先后就清楚了。下面的下标只用于记账，IR 中没有这么多名字。

```text
进入 H 收到 10     x[0] = 10
执行 B 得到 11     next[0] = x[0] + 1
进入 H 收到 11     x[1] = next[0]
执行 B 得到 12     next[1] = x[1] + 1
进入 H 收到 12     x[2] = next[1]
```

这条展开的链里，每个数都来自已经发生的计算。把每次进入 H 合回同一处定义、把每次执行 B 合回同一处加法，才重新看到依赖环。**静态定义只有一处，一次调用中却可以产生许多次动态取值。**

n 改为 0，第一次进入 H 就去 X，`next` 连一次也没有产生。H 支配 X，B 却不支配 X。这就是出口要返回 x 的原因。n 为 1 时，H 进入两次，分别接收 `(0, 10)` 和 `(1, 11)`。最后一次进入是为了发现循环已经结束。

## 回边传错了值，为什么还能通过验证 {#一个验证器同意的错误循环}

把图切到“传回 x”。唯一的改动是让 B 跳回 `H(step, x)`。计数器仍然前进。加法照样写在 B 中，刚得到的 `next` 却不再供给下一轮。

先不看执行结果，试着说清原程序每次来到 H 时应该满足的关系。只考虑加法不溢出的输入，完成 $k$ 轮后应该有

$$
i=k,\qquad x=x_0+k .
$$

第一次来时 $k=0$，两个初值使它成立。假定本次成立且条件为真，B 产生的 `step` 是 $k+1$，`next` 是 $x_0+k+1$。把这两个数送回 H，就证明了下一次仍然成立。换成传 x，第二个数仍是 $x_0+k$。错误出现在这一步，头一次进入和零次迭代都看不出来。

两份 MLIR 都能通过验证。旧的 x 支配 B，类型又恰好是 `i32`。[实验程序](../../../../../examples/traditional/first/verify.py)分别把它们翻译成 LLVM IR，编成 x86-64 代码后执行。[结果](../../../../../examples/traditional/first/results/merge.txt)如下。

```text
n=0: correct=10, stale=10
n=1: correct=11, stale=10
n=2: correct=12, stale=10
```

[错误版本的汇编](../../../../../examples/traditional/first/results/stale.txt)中，循环体只剩一条 `addl $1, %ecx`，递增的是计数器。这里用的是没有溢出检查的 MLIR 整数加法，`next` 无人读取，也没有别的可见效果。即使用 `llc -O0` 生成代码也没有为它留下加法指令。若按小语言的规定在溢出时报告错误，结果无人使用这一点不足以删掉检查。

## break 怎样改变循环出口的值 {#如果从循环体直接离开}

刚才把 x 送到出口的办法有个前提，**每次退出都经过 H 的条件判断**。再看[第 6 章的 `scan`](./from-tree.md#嵌套的循环体把出口交给谁)。它在本轮先给 i 加一，遇到 `continue` 就回去测试，遇到 `break` 就直接去出口。

在[这次实际生成的普通图](../../../../../examples/traditional/first/results/lower.txt)中，把 B1 每次判断时的 i 叫作 `head`，把 B2 中刚加过一的结果叫作 `inc`。下面只摘出与它们有关的边，手工标上值。

```text
A   → B1     初值 0
B6  → B1     continue，带 inc
B10 → B1     正常走完，带 inc

B1  → B3     条件为假，带 head
B9  → B3     break，带 inc
```

循环头 B1 收到的 `head` 有三个来源，其中两条边传的是同一个定义。B3 是**另一个合流点**。B1 支配 B3，所以写 `return head` 总能拿到数。可把循环上界 x 取成 10，第四次进入 B1 时 `head` 是 3，B2 已经把 i 加到了 4。接着 B9 直接跳到 B3，根本没有下一次进入 B1 的机会。返回 3 会丢掉这次加一。

```text
B1:  head = φ [0, A], [inc, B6], [inc, B10]
     ...
B3:  out  = φ [head, B1], [inc, B9]
     return out
```

若上界为 0，连 B2 都没去过，`inc` 又不能替代 `head`。分别沿两个出口找最后一次定义，才知道这里为什么还要一条 φ。这个判断与循环里有多少条 `if` 没有直接关系。

<span id="memory-和-ssa"></span>
<span id="mem2reg"></span>

## mem2reg 会为哪些变量插入循环 φ {#从-c-程序里认出真正的循环-φ}

[同一份 C 源文件](../../../../../examples/traditional/first/functions.c)中有 `repeat`。在 [Clang 14 的输出](../../../../../examples/traditional/first/results/original.ll)中，入口有三条 `alloca`，分别为 n、x、i 留出 `%n.addr`、`%x.addr`、`%i` 三个栈槽。形参和局部变量都用到了存储。它们只在函数内直接读写，LLVM 的 `mem2reg` 能把这些存取换成对 SSA 值的引用。

三个槽都消失，循环头会出现几条 φ？先在原图里数一数每个槽有哪些写入，再运行 [`opt-14 -passes=mem2reg`](../../../../../examples/traditional/first/README.md)。下面是[输出](../../../../../examples/traditional/first/results/promoted.ll)中的 `@repeat`，省略了块尾注释和循环元数据。

```llvm
entry:
  br label %while.cond

while.cond:
  %x.addr.0 = phi i32 [ %x, %entry ], [ %add, %while.body ]
  %i.0 = phi i32 [ 0, %entry ], [ %add1, %while.body ]
  %cmp = icmp slt i32 %i.0, %n
  br i1 %cmp, label %while.body, label %while.end

while.body:
  %add = add nsw i32 %x.addr.0, 1
  %add1 = add nsw i32 %i.0, 1
  br label %while.cond

while.end:
  ret i32 %x.addr.0
```

只有两条。n 只在入口写过一次，循环头第一次和以后每次比较都直接用参数 `%n`。x 和 i 在入口各有一个初值，在循环体内又各写一次，所以要在循环头分别接收初值和更新值。

从 `ret` 往回读，`%x.addr.0` 带着 `addr` 这个拼写，类型却是 `i32`，正是我们在 H 接收的整数 x。它在回边上取 `%add`，`%add` 的第一个操作数又是 `%x.addr.0`。再沿 `%i.0` 找到 `%add1`，第二个环也就找到了。`nsw` 涉及有符号溢出时的约束，这次只用不溢出的输入，并没有从 C 得到小语言的报错行为。

### 遮蔽与赋值，哪个函数需要 φ {#再看第一个函数}

第一次[拆开机器指令](../frontend/source-to-function.md#看见机器最后读了哪一格)时，`shadow` 和 `update` 都会在条件为真时调用 `outside(7)`。前者在分支内声明了另一个 x，后者给形参赋值。在同一次提升之后，`shadow` 的出口直接写着 `ret i32 %x`。内层的声明从来没有改变外层形参。

`update` 的出口多了一条 φ。假侧从入口直达这里，真侧从 `%if.then` 过来。

```llvm
%x.addr.0 = phi i32 [ 7, %if.then ], [ %x, %entry ]
ret i32 %x.addr.0
```

一个[名字](../frontend/names-and-types.md)指向哪条声明，决定了哪些赋值值得去看。控制流决定其中哪些能到达这次读取。SSA 把沿各条入边该接收哪个值写进了程序。我们已经能读出这份答案，往后还要让编译器从任意一张普通图自己算出来。

最后留意 `mem2reg` 能做这件事的条件。假如函数收到一个地址 p，从 p 读一次整数，调用另一个函数，再从 p 读一次，两个地址操作数完全可以指向同一个 SSA 定义。可是被调用者能不能改掉那格存储？下一章从[数组视图与别名](../storage/views.md)继续。
