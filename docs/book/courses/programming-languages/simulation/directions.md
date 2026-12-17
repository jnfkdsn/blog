---
title: 模拟方向与完整行为的包含关系
description: 从源程序或目标程序出发，能分别排除哪些错误？沿 CompCert 的两个定理读出源程序安全性所起的作用。
keywords: 正向模拟、反向模拟、行为包含、CompCert、源程序安全性
updated: 2026-12-17
pageClass: compact-tables
---

# 模拟方向与完整行为的包含关系

源程序 S 只允许返回 0。编译之后，目标程序 T 可以返回 0，也可以返回 1。

若逐条检查 S 的执行，容易找到 T 中返回 0 的对应路径。可是目标多出来的 1 从来没有被问到。**由哪一边提出必须匹配的步骤，决定了证明能排除哪一边的错误。**

## 正向模拟与反向模拟各自保证什么

固定编译方向 $S\longrightarrow T$。仍采用[上一节](./progress.md)对初态、进度、事件和终态的要求。先看两种简单的逐步证明。

| 模拟 | 从哪一边取一步 | 直接得到 |
| --- | --- | --- |
| 正向 | 源 S | $\mathcal B(S)\subseteq\mathcal B(T)$ |
| 反向 | 目标 T | $\mathcal B(T)\subseteq\mathcal B(S)$ |

正向模拟为源的一步找目标的一段执行，反向模拟为目标的一步找源的一段执行。“反向”是相对编译方向说的。两边的程序仍然从初态向后执行。检查反向模拟时，选定的是目标实际可能采取的一步。源程序提供一条允许的路径，就能为这一步给出依据。

若源允许返回 0 或 1，目标固定返回 0，目标确实满足[单向精化](../equivalence/refinement.md)。若硬要为源返回 1 的那条路径也在目标里找对应，就会要求目标保留规范给出的全部选择。

## 正向证明什么时候足够

回到初值和请求序列都固定的计数器。A 和正常的 B 各自都有且只有一个完整行为。可以从 A 的一步出发，安排 B 的一到三步，匹配结束后总让 B 回到 `ready`。空序列时两边都直接结束。由此得到从 A 到 B 的行为包含。

这里存在一项额外推理。令 A 的行为为 x。由包含知道 B 也能产生 x。B 只有一种行为，所以 B 只能产生 x。两个集合相等。要证明这一点，实际上只用了出发一方至少有一种行为，匹配一方至多有一种行为。若只知道 B 对每个状态的下一步唯一，还需核对初态是否唯一、外部输入是否固定、终局如何分类。

在大型编译器中，先按源操作构造目标路径往往比较自然。比如先看一条源加法，再查它展开成哪些机器指令。想从这种证明得到目标没有新行为，就要核对额外前提。

## 从 CompCert 的反向模拟读出行为包含

在 CompCert 的 [Smallstep](https://compcert.org/doc/html/compcert.common.Smallstep.html) 中，正向模拟的单步条件 `fsim_simulation` 提供两种匹配。可以用 `Plus`，让目标至少走一步。也可以用 `Star`，允许目标走零步，但要同时证明一个良基序上的下降。若目标确实没动，就只能选第二种。这里能认出[防止无限空转](./progress.md)的论证。

从正向转到反向，还要处理程序和外界的交互。`forward_to_backward_simulation` 对源端要求 `receptive`，涉及外界给出其他合规响应时能否跟着执行。对目标端要求 `determinate`，约束给定外部响应后执行有多确定。即使我们已经证明了每一步都能匹配，这两项前提仍需另证。

假设现在已经拿到了反向模拟。打开 [Behaviors 中的 `behavior_improves`](https://compcert.org/doc/html/compcert.common.Behaviors.html#behavior_improves)。任取一个目标行为 $b_T$，由 [`backward_simulation_behavior_improves`](https://compcert.org/doc/html/compcert.common.Behaviors.html#backward_simulation_behavior_improves) 找到一个源行为 $b_S$。它们的关系有两个分支。

1. $b_S=b_T$。目标的这次行为也在源程序中。
2. 源行为是 `Goes_wrong(t)`，即产生有限轨迹 t 后出错。目标行为必须以 t 为前缀。比如源先输出 3 再出错，这一分支仍然要求目标从输出 3 开始。

再加一个前提，源程序的**所有**行为都排除了 `Goes_wrong`。刚才找到的 $b_S$ 也满足它，第二种情况就矛盾了。只剩相等这一支。起初选的目标行为是任意的，因此

$$
\mathcal B(T)\subseteq\mathcal B(S).
$$

这正是紧接着的推论 [`backward_simulation_same_safe_behavior`](https://compcert.org/doc/html/compcert.common.Behaviors.html#backward_simulation_same_safe_behavior) 的证明思路。只找到一次没有出错的源执行，还不足以排除第二支。

回看[越界前的调用](../equivalence/outcomes.md)。教学语言规定 `bounds` 是一种明确的失败。若把它误当成 `Goes_wrong`，原来空的调用轨迹会成为任意轨迹的前缀，额外调用一次 `outside(7)` 也可能被放过。换了一种错误的定义，能证明的结论就变了。

对目标的每一种完整行为，都能在源程序里找到同样的行为。能否反过来，从这个结论构造出反向模拟？[下一节](./bisimulation.md)比较两个只能输出两次的系统。
