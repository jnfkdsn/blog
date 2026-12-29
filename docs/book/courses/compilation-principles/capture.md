---
title: PyTorch 如何捕获带形状分支的程序
description: 分支可能保留在图里，可能由图外的代码负责，也可能在跟踪时就已经消失。
keywords: PyTorch、FX、symbolic_trace、TorchScript、torch.jit.trace、torch.compile、Dynamo、形状守卫、fullgraph、重新编译
---

# PyTorch 如何捕获带形状分支的程序

<span id="pytorch-怎样处理同一个形状分支"></span>

仍然使用上一节的 `branch`。一行时乘 2，其他行数加 1。现在给它真正的 PyTorch 张量。

```python
a = torch.tensor([[3., -2.]])
b = a.repeat(2, 1)
```

[实验的 `capture.py`](../../../../examples/labs/index.md#principles) 在 PyTorch 2.7.1+cpu 上运行，保留了[实际输出](../../../../examples/compilation-principles/graphs/results/capture.txt)。我们关心四种捕获方式各自把 `if` 放到了哪里。这里的输入和结果都能用 32 位浮点数精确表示，不把上一节对任意整数的证明推广到浮点数。

## FX 符号跟踪为何不能判定分支 {#当-python-要求一个真假值}

先试第 2 章用过的 `torch.fx.symbolic_trace(branch)`。这次连第一张图都没有得到。

```text
symbolically traced variables cannot be used as inputs to control flow
```

那次跟踪 `t = x * 2` 时，FX 可以给出一个代表乘法结果的对象，让 Python 接着拿它做加法。这里同样能用对象代表未来的行数，甚至代表“行数等于 1”这次比较的结果。

困难出在下一步。Python 现在就要知道真假，才能决定执行哪条 `return`。这次没有提供具体行数，FX 的符号跟踪器也没有在这里转去分析两个分支，于是拒绝做决定。可对照 [FX 的控制流限制](https://docs.pytorch.org/docs/2.7/fx.html#limitations-of-symbolic-tracing)。

## TorchScript 的路径跟踪与显式分支

```python
one = torch.jit.trace(branch, (a,))
print(one.code)
```

这次有一个真实张量，条件可以求值。运行时同时收到一条警告，提示转为 Python 布尔值可能令跟踪结果无法推广。看生成的函数就能明白原因。

```python
def branch(x: Tensor) -> Tensor:
    return torch.mul(x, CONSTANTS.c0)
```

单行样例走了乘法路径，这里的常量是 2。用 `one(b)` 计算两行，第一行得到 `[6., -4.]`。直接调用 `branch(b)` 则是 `[4., -1.]`。跟踪工具发出了警告，调用时却没有替我们拒绝这份输入。使用这张图的人还得负责它的适用条件。[`torch.jit.trace` 的说明](https://docs.pytorch.org/docs/2.7/generated/torch.jit.trace.html)也专门讨论了依赖输入的控制流。

换成 `torch.jit.script(branch)`。对这段它能处理的 Python 源码，编译器可以读到两个分支，不需要提供样例。打印出的函数中保留了判断。

```python
if torch.eq((torch.size(x))[0], 1):
    _0 = torch.mul(x, 2)
else:
    _0 = torch.add(x, 1)
return _0
```

这里同一份程序处理了两次调用。每次取得实际张量以后才选路径。我们使用这两种 TorchScript 接口来分辨捕获方法，结论只限于这里的版本和代码。

## torch.compile 如何在图外选择路径 {#图里没有分支-程序仍能正确选路}

```python
compiled = torch.compile(
    branch, backend=record, fullgraph=True, dynamic=False
)
for x in (a, b, a + 1):
    y = compiled(x)
```

这里给 `torch.compile` 换了一个很小的后端。每收到一张图，就保存它的代码，给它一个编号，再返回一个可调用函数。**只有实际执行这个函数时，才把它的编号写进另一份记录。** 这样就能把生成过几份和这次调用了哪份分开观察。

| 实参 | 至今收到的图数 | 本次执行的图 | 第一行结果 |
|---|---:|---:|---|
| `a` | 1 | 1 | `[6, -4]` |
| `b` | 2 | 2 | `[4, -1]` |
| `a + 1` | 2 | 1 | `[8, -2]` |

查看两张图，第一张只有乘 2，第二张只有加 1。它们和上一节的两张图一样，都没有 `if`。只拿到第一张图，几乎看不出它与刚才产生错误结果的跟踪有何差别。

打开 `TORCH_LOGS=guards,recompiles`，从[日志](../../../../examples/compilation-principles/graphs/results/guards.txt)中抽出三行。第一行与第三行只保留张量检查中的形状和步长。

```text
size=[1, 2], stride=[2, 1]
tensor 'x' size mismatch at index 0. expected 1, actual 2
size=[2, 2], stride=[2, 1]
```

`size` 是各维长度。`stride` 是沿各维走一步，存储位置相差多少个元素。这里移到下一行跨过两格，移到下一列跨过一格。日志中还检查了类型等属性。

第二次调用换成两行，第一份程序要求一行，检查没有通过。系统重新编译，得到了做加法的第二张图。第三次传入 `[[4., -1.]]`，它满足第一份程序的检查，运行记录确实又出现了 1。**复用的是做乘法的程序，乘法读到的是新输入。**

上一节已经证明，加法图可以处理两行及以上的输入。这里第二份程序检查的却是恰好两行。实验特意指定了 `dynamic=False`，让各维大小按具体值特化。

既然还写了 `fullgraph=True`，为什么后端收到了两张图？[这个选项](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html)约束的是**一次捕获**。如果捕获到一半必须中断，退回 Python 执行一段再继续，系统会报错。本例每次捕获都能用一张图表示当次选中的计算。另一批输入没通过原来的守卫，仍然可以另行捕获一个完整版本。两张图来自两次捕获，没有哪次调用要先后执行这两张图。

这次后端原样执行收到的图，没有调用 Inductor。运行记录能说明版本选择，不能据此比较机器代码或速度。

---

如果有人只递给你一张乘法图，就连“它遇到两行时会不会算错”也还无法断定。得去找图在什么条件下被选中。最后我们换一种更费事的判断。[如果必须先把分数算出来，才能知道走哪一条路](./resume.md)，还能在函数入口就完成选择吗？
