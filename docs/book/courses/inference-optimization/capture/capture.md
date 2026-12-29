---
description: 从 Qwen3 的词表投影划出捕获范围，跟踪 Python 栈帧怎样变成带守卫的程序，以及程序下次怎样被调用。
keywords: torch.compile、TorchDynamo、图捕获、字节码、帧求值、PEP 523、编译后端、GraphModule
updated: 2026-12-28
pageClass: compact-tables
---

# TorchDynamo 从一次 Python 调用中捕获什么

推理服务把一批请求交给模型，模型返回分数。程序员只在启动时写了一次 `torch.compile`。一小时之后，服务已经处理了许多形状、许多批次。要判断哪部分工作做了一次，哪部分每轮都在做，得先找到编译器与 Python 交接的地方。

## 先划出要交给编译器的程序

[前两轮 Qwen3 调用](../entry/rows.md)中，每轮都有四个新词元。模型执行完 28 层，输出四行隐藏状态。A、B 同批时需要第 0、3 行的预测。B 退出、C 加入以后，C、A 需要第 2、3 行。直到词表投影前，这两轮的计算都可以用同一段 Python 表达。

```python
class Tail(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm = model.model.norm
        self.head = model.lm_head
        self.scaled = False

    def forward(self, hidden, take):
        x = hidden.index_select(0, take)
        y = self.head(self.norm(x))
        if self.scaled:
            y = y * 0.5
        return y
```

[实验程序](../../../../../examples/inference-optimization/capture/qwen.py)运行原来的模型，在取行之前保存真实的 `hidden` 和 `take`，再单独运行上面的末段。归一化和词表权重沿用原模型。最后的缩放是特意加的开关，关闭时这段程序就与原来的末段一致。

两条请求的身份、原始提示和页表没有传入。它们已经分别影响了隐藏状态和取行表。编译器即使完全理解这段代码，也无法凭它检查“第 2 行是否属于 C”。**选择编译入口的同时，就选择了编译器能直接看见哪些事实。**

## 从首次进入栈帧到后端收到图

```python
opt = torch.compile(tail, backend=backend, fullgraph=True, dynamic=False)
y1 = opt(hidden_ab, take_ab)
y2 = opt(hidden_ca, take_ca)
```

第一行得到一个可以像原模块一样调用的对象。这时还没给出任何一轮的输入。真正建立本例第一份执行程序的时刻在第二行。

Python 函数有一份代码对象，里面存着字节码等信息。每次调用又有一份栈帧，带着这一次的局部变量和执行进度。两次 `forward` 可以共享同一个代码对象，帧里的 `hidden` 却指向不同张量。TorchDynamo 利用 CPython 的[帧求值接口](https://peps.python.org/pep-0523/)，在执行栈帧时有机会检查和替换即将执行的代码。

第一次没有可复用的版本。Dynamo 用自己的解释器跟踪这次调用经过的 Python 指令。看见 `hidden.index_select`，它为张量操作建立节点。看见 `self.norm`，可以继续进入该模块的计算。看见 Python 布尔值 `self.scaled`，它这次知道值是 `False`，于是沿跳过乘法的路径继续，同时留下对这个值的检查。

这里的“跟踪”需要知道行数、数据类型等信息，却不必先把 151936 个词的分数都算出来才能建图。很多张量操作可以在仅有元数据的张量上推演，用产生的形状和类型继续解释后续指令。真正的数值计算由随后调用的程序完成。

## 后端返回的可调用对象放在哪里

Dynamo 把记录下来的张量计算交给后端。这里用的后端只做一件便于观察的事，把每次收到图与每次执行图分开计数。下面省略了保存图文本的代码。

```python
graphs, runs = [], []

def backend(gm, examples):
    graphs.append(gm)
    i = len(graphs)
    def run(*flat):
        runs.append(i)
        return gm.forward(*flat)
    return run
```

`gm` 是可以执行的 FX 图模块，`examples` 提供这次交付的示例输入。后端返回一个可调用对象。Dynamo 还要生成替代原帧中相应工作的 Python 字节码，负责取出这次的参数、调用该对象，并把结果整理成原函数约定的返回形式。即使所有张量操作都在一张图里，这些工作仍然存在。

一份缓存条目可以先理解成两部分。

| 组成 | 在本例中做什么 |
|---|---|
| 守卫（guards） | 检查本次调用是否满足建立这份程序时使用的假设，例如 `scaled` 仍为假 |
| 替代代码 | 从本次调用取得张量和权重，调用已经准备好的执行对象，把返回值交还 Python |

第一次得到这份代码后就要用它完成当次调用。第二轮同一入口再次被调用，若守卫通过，就能执行已有代码。**复用的是求值过程。** 第二轮依然要从新的四行隐藏状态里选出两行，重新计算分数。

## 一次交付，两次执行

在 [PyTorch 2.9.0 的设备记录](../../../../../examples/inference-optimization/results/capture/qwen.json)里，前两次调用共向后端交付一张图，执行日志为 `[1,1]`。两次 `hidden` 存储地址不同，两个取行表的内容也不同。分别与原模型对照，两轮所有输出分量的数值都相同。这个后端直接运行 FX，尚未生成新的 GPU 内核。

[下载实验包](../../../../../examples/labs/index.md#inference-optimization)后进入 `examples/inference-optimization`，运行 `python3 capture/report.py 4 --fx` 能读到这份图和后续的四次变更。只需 Python 标准库。需要自己捕获时，见[复采办法](../../../../../examples/inference-optimization/README.md)。

[PyTorch 2 论文第 3 节](https://pytorch.org/assets/pytorch2-2.pdf)解释了为什么选择在帧上做这次改写。它允许程序继续使用原来的调用接口，也允许一个函数在不同条件下拥有多份代码。这给下一步留下了一个具体问题。`forward` 只有两个显式张量参数，为什么后端收到的函数却有四个？
