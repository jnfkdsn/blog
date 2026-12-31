---
title: 数据依赖的分支与宿主副作用
description: 沿一条布尔条件追到 stablehlo.case，分清跟踪两个分支、选择一个结果和保留一次外部观察。
keywords: 控制流、TracerBoolConversionError、lax.cond、stablehlo.case、可观察效果
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Branch from './Branch.vue'
</script>

# 数据依赖的分支与宿主副作用

对于 `x=[2,3]`，下面的函数返回 `[3,4]`。对于 `x=[-2,-3]`，返回 `[2,3]`。两次输入的形状和类型相同。如果打算只编译一次，谁来做这个选择？

```python
def f(x):
    if x[0] > 0:
        return x + 1
    return -x
```

直接运行 Python 时，取得首元素、比较、转成布尔值都能在进入分支前完成。`jax.jit(f).trace(x)` 却在这里报告 `TracerBoolConversionError`。取得首元素和比较都能写进图，接下来 Python 的 `if` 需要一个**现在就能决定跳向哪一行的值**。跟踪器只能给出将来会有一个布尔值。

## 把选择本身写进程序

将两个分支分别写成函数，把选择交给 `jax.lax.cond`。

```python
def branch(x):
    return jax.lax.cond(x[0] > 0, lambda a: a + 1, lambda a: -a, x)
```

为理解新程序，先把两个分支都写出来。它们各自以一个长度为 2 的整数向量为形参，返回同类型、同形状的向量。这样后继操作在分支执行前就知道自己会收到什么。若一个返回向量、一个只返回首元素，这个接口在此处就无法给出统一的结果类型。

[跟踪记录](../../../../../examples/compiler-architecture/representations/results/staging.txt)里，`cond` 的分支表先放取负，再放加一。源码传参的顺序正好相反。在[降低后的 StableHLO](../../../../../examples/compiler-architecture/representations/results/cond.mlir) 中可以找出理由。

<Branch />

首元素与 0 比较得到一个谓词，转成 `i32` 后，假对应 0，真对应 1。`stablehlo.case` 用这个数选区域。第 0 个区域取负，第 1 个区域加一。只检查两段算术各自正确，漏查谓词与区域编号的对应，两种输入都会算错。

## 两次跟踪与一次选择

实验在两个分支的 Python 函数里分别追加标记。构造同一份条件程序时，列表里出现了 `positive` 和 `otherwise`。这两次调用让跟踪器获得两段计算。清空列表，再分别用正负输入实调，列表始终为空，两个结果却不同。

因此可以分别作出三个判断。

- 构图时需要看到两条路径，才能生成这个条件程序。
- 在这里的标量谓词语义下，一次调用的结果由一条路径决定。
- 机器执行了哪些指令，单看上两点仍无法确定。对无副作用、可安全提前计算的表达式，后端可能先算两边再选值。

尤其不要把 Python 中的列表写入当成目标程序的一项效果。换成真实 I/O 后，即使最终数值只取一边，擅自执行另一边的 I/O 也可能被用户看见。[JAX 控制流文档](https://docs.jax.dev/en/latest/control-flow.html)与[纯函数的说明](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)分别解释了这两类限制。

## 日志应该在程序生成时还是请求执行时写出 {#回到乘法之后的日志}

现在可以判断一种看似省事的修改。把 `log(c)` 直接写进按符号值运行的生成器，日志得到的可能只是一个形状，发生的时刻也在请求之前。想记录真实的乘积，必须让记录者在请求期间接触到乘积的值。想保留失败前已经发生的事件，还要在程序中保留那条先后关系。

有时语言把这种行为放在图内。有时语义的一部分留给了图的调用者。下一章会遇到后一种情形。即使拿到了完整的张量运算列表，也需要另外一份信息才能知道应该把哪些实参交给它，怎样把结果还给原来的用户。
