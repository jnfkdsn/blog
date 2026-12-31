---
title: 从 torch.compile 的后端入口观察断图
description: 在同一函数中开关宿主回调和整图要求，对照收到的 FX 图、两次执行和一次捕获失败。
keywords: torch.compile、Dynamo、FX、graph break、fullgraph、编译缓存、图中断
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import CaptureTrace from './CaptureTrace.vue'
</script>

# 从 torch.compile 的后端入口观察断图

这次让 PyTorch 的 Dynamo 充当前端。它跟踪 Python 函数中的张量计算，构造图，并在需要时安排图外的 Python 代码继续执行。我们自己给 `torch.compile` 写一个后端。每当 Dynamo 把图交过来，就收下图和示例输入，交回一个直接执行这张图的函数。这样既能看见前端如何分段，也能在图实际执行时留下记录。

## 分别记录 FX 图编译与执行事件 {#在两个时刻记录事件}

这是[实验程序](../../../../../examples/compiler-architecture/boundaries/capture.py)中后端的简化写法。`gm` 是一个 FX GraphModule，即一份带有可调用 Python 表达的计算图。

```python
def backend(gm, example_inputs):
    number = len(graphs) + 1
    graphs.append(gm)
    record("compile", number)

    def invoke(*args):
        record("enter", number)
        result = gm(*args)
        record("leave", number)
        return result
    return invoke
```

`compile` 是这个后端**收到图**的时刻。`enter` 与 `leave` 是运行交回的函数的时刻。这个实验没有生成新的机器码。把后端换成 Inductor，接收图以后的工作会复杂得多。

被观察的是下面的前向函数。`host_call` 是实验开关，每组都在重置编译状态后固定下来。通过 [torch.compiler.disable](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/compiler/__init__.py#L231-L246) 要求在编译区域外执行 `observe`。因此不必猜测某个版本是否会自动捕获标量读取。

```python
@torch.compiler.disable
def observe(c):
    log.append(float(c[0, 0]))

def model(x, w, b):
    c = x @ w
    if host_call:
        observe(c)
    return (c + b).relu()

compiled = torch.compile(model, backend=backend,
                         fullgraph=whole, dynamic=False)
```

在 PyTorch 2.7.1 CPU 环境，先给 `x` 的首行 `[1,-2,3]`，权重第一列是 `[2,1,1]`。第一次记录 $2-2+3=3$。再把输入的每项加一，形状不动，第二次记录 $4-1+4=7$。如果记录只发生在第一次构图时，第二个数就不会出现。

<CaptureTrace />

## 两张图之间传递了什么

打开[原始记录](../../../../../examples/compiler-architecture/boundaries/results/capture.txt)，找 `observe True fullgraph False`。把临时变量改成较短的名字，去掉清空临时引用的语句，两份 `forward` 的主体如下。

```python
def first(x, w):
    c = x @ w
    return (c,)

def second(c, b):
    z = c + b
    return (z.relu(),)
```

第一张图交还乘积。回调由图外的宿主执行，第二张图接收乘积与偏置。第一张图没有接收 `b`，因此它也不必为了第二张图再把 `b` 返回一次。宿主早已持有这个参数。

还有一层包装很容易漏看。第一份图返回单元素元组，原来的乘法表达式产生张量。外层程序负责从区域的返回结构中取得张量并继续执行。第二份图同样交回一个元组，但源函数的返回值是其中的 `y`。

重复调用时，两份图都再次执行，后端却没有再次接收图。这说明这两次具体调用复用了已准备的区域。仅仅换一个输入值能复用，并不证明换形状、更改宿主状态或替换回调也能复用。Dynamo 会按捕获时依赖的条件检查已编译的代码。这里没有枚举那些条件。

## 整图要求改变了什么

[这个版本对 fullgraph 的说明](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html)给了两种选择。允许分段时，框架可以只编译它能处理的部分。要求整图时，一旦发现无法按要求捕获的部分就会报错。

对照刚才的四组执行。没有回调时，两种设置都只收到一张图。有回调且要求整图时，本例在后端收到第一张图之前就报告 `Unsupported`，日志仍为空。这个结果只说明**这一条捕获路径**无法同时满足两项要求。逐算子执行本来就能运行该函数，允许分段的版本也能给出两个日志值。

若有人要求“保证只有一次设备启动”，这里的整图选项帮不了他作出那份保证。要判断这件事还得看后端和设备执行。反过来，若关心宿主何时可以看到乘积，单看设备启动记录也不够。[区域接口](./cut.md)正好把两层连起来。
