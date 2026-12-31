---
title: JAX 跟踪、降低和编译各阶段的调用签名
description: 把同一个乘数分别作为静态整数和动态标量，逐层核对 jaxpr、StableHLO 和可执行对象留下的实参。
keywords: JAX、jaxpr、分阶段编译、StableHLO、static_argnums、AOT
updated: 2026-12-29
pageClass: compact-tables
---

# JAX 跟踪、降低和编译各阶段的调用签名

<span id="从-jax-的跟踪、降低与编译读出调用签名"></span>

一个函数有两个参数，编译后有几个？用 $f(x,k)=xk+1$ 做一次可以逐层核对的实验。固定 `x` 为两个 32 位整数，乘数先取 3。两个版本第一次都得到 `[7,10]`。

```python
def affine(x, k):
    return x * k + 1

x = jnp.array([2, 3], dtype=jnp.int32)
t = jax.jit(affine, static_argnums=(1,)).trace(x, 3)
l = t.lower()
fixed = l.compile()
fixed(x)
```

这里的 `trace`、`lower`、`compile` 把通常连着发生的工作拆开了。以下摘录来自 [JAX 0.7.2 的 CPU 实验](../../../../../examples/compiler-architecture/representations/staging.py)。程序在函数中多记了一次宿主事件，用来定位 Python 执行的时刻。

## jaxpr 如何区分静态参数与运行时输入 {#跟踪留下了什么}

`static_argnums=(1,)` 把从零计数的第二个参数指定为静态参数。跟踪时 Python 收到普通整数 3。传给 `x` 的是带有形状和类型信息的跟踪值。对它做乘法和加法，JAX 记下两个基本操作。

```text
{ lambda ; a:i32[2]. let
    b:i32[2] = mul a 3:i32[]
    c:i32[2] = add b 1:i32[]
  in (c,) }
```

这段小语言叫 [jaxpr](https://docs.jax.dev/en/latest/601/jaxpr.html)。先读分号与点之间的形参，只有 `a`。点后面的两行逐条定义新值，末尾的 `in` 列出返回值。`i32[]` 表示没有轴的整数标量。乘法读到的 3 直接写在表达式中。这个例子没有额外的闭包常量，分号前的变量表为空。

把乘数改成动态标量，保留同样的样本值。

```python
u = jax.jit(affine).trace(x, jnp.int32(3))
general = u.lower().compile()
general(x, jnp.int32(4))
```

```text
{ lambda ; a:i32[2] b:i32[]. let
    c:i32[2] = mul a b
    d:i32[2] = add c 1:i32[]
  in (d,) }
```

现在乘法读 `b`，而 `b` 的值由调用者提供。跟踪时给过一个 3，生成的程序仍然允许乘 4。**提供一次样本和允许编译器固定它的值是两项不同的决定。**

## StableHLO 怎样广播常量和标量形参 {#降低把标量怎样参与向量运算写了出来}

看 [固定乘数的 StableHLO](../../../../../examples/compiler-architecture/representations/results/fixed.mlir)，入口只剩 `tensor<2xi32>`。乘数从常量操作得到。

```mlir
%c = stablehlo.constant dense<3> : tensor<i32>
%0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<2xi32>
%1 = stablehlo.multiply %arg0, %0 : tensor<2xi32>
```

[动态版](../../../../../examples/compiler-architecture/representations/results/dynamic.mlir)的第二个形参是 `%arg1: tensor<i32>`。广播读 `%arg1`，乘法仍读两个相同形状的向量。`dims = []` 说明源标量没有轴需要对应，结果的两个位置都取同一个数。这里明确规定了每个位置要用的值，尚未要求机器先把标量复制到一块新内存。

降低前后，同一个决定保留了两次痕迹。跟踪记录里的常量与形参之分，变成了目标操作读取的不同来源。

## 已编译函数的参数与调用条件 {#编译后的对象还接受什么}

| 本次调用 | 输出 | 哪个量在变 |
|---|---|---|
| `fixed(x)`、`fixed(-x)` | `[7,10]`、`[-5,-8]` | 向量内容 |
| `general(x,3)`、`general(x,4)`，乘数用 `jnp.int32` | `[7,10]`、`[9,13]` | 乘数内容 |

`fixed` 是这一次编译得到的对象。想用静态乘数 4，需要另一份专门化程序。平时直接调用 `jax.jit` 包装过的 Python 函数，外层还可以根据静态参数和动态参数的抽象信息选择已有编译结果或重新跟踪。把两种入口统称为“编译后的函数”，就很难说清谁有能力换版本。

[事件记录](../../../../../examples/compiler-architecture/representations/results/staging.txt)中，两次跟踪各留下了一项宿主记录。清空列表以后，降低、编译和两次实调都没有追加。这是对当前实验的观测。JAX 要求变换的数学函数具有纯函数性质，重新跟踪的次数不应被当成业务事件的次数。详细的阶段接口见 [JAX 提前降低与编译](https://docs.jax.dev/en/latest/aot.html)。
