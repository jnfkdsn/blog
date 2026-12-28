---
description: 沿一次停止判断读原字节码、两段 FX 和恢复函数，找出跨过中断点仍要保留的值。
keywords: 断图、图中断、graph break、Tensor.item、continuation、恢复函数、字节码、活跃值
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Resume from './Resume.vue'
</script>

# 图中断后，Python 从哪条指令继续执行

[采样结果返回主机](../entry/events.md)以后，执行器要决定还要不要安排下一次调用。把一部分判断放进待编译函数，会遇到一种不同于守卫失效的情形。编译器可以处理判断前后的张量计算，却难以把中间的 Python 操作也放进同一张图。它能否先运行已经处理好的部分，然后交回 Python 继续？

## 给一条请求做停止判断

为了能逐项查清返回值，[下面的函数](../../../../../examples/inference-optimization/capture/branch.py)只处理一条请求。输入 `scores` 是一个长度为 16 的受控分数向量，`count` 是到上轮为止已经生成的词元数，用零维整数张量表示。这里改用贪心选择，专门指定编号 11 为停止符。这是实验约定，和上一章模型词表中逗号的含义无关。

```python
def choose(scores):
    return scores.argmax(-1)

def step(scores, count):
    token = choose(scores)
    new = count + 1
    if token.item() == 11:
        return token, new, torch.zeros_like(new)
    return token, new, new + 1
```

函数返回选出的编号、生成后的计数，以及下一次生成应达到的计数。第三项为 0 表示停止。即便本次选出停止符，计数仍要加一。这样两个分支都有相同的返回结构。

前两行把整数留在张量里。`item()` 则要把这个整数交给 Python。对本次 PyTorch 2.9 的试验，明确设 `capture_scalar_outputs=False`，允许捕获中断。日志给出的原因是 `Unsupported Tensor.item() call`。在这里结束当前图，后面的 Python 代码仍然要执行。

## 第一张图需要交出哪些值

第一段图的实际计算只有这些，节点名已简化。

```python
token = scores.argmax(-1)
new = count + 1
return (token, new)
```

原函数说要返回三项，这里只有两项。判断点之后还需要 `token` 交给调用者，`new` 既要返回，又参与后面的计算。至于 `scores` 和 `count`，后续不会再读，传过去没有必要。

这个例子给出了寻找**跨界活跃值**的办法。沿中断点后的每条可能路径往前找，遇到一次读取，若它依赖前面已经产生且不能丢弃的结果，就要在交接处保留相应的值或可恢复它的信息。即使一项只在一个分支被使用，在决定走哪条路径之前也得保护它。更一般的 Python 程序还可能保留局部对象、求值栈中的项以及尚未反映到外部的副作用。

## 在偏移 64 处恢复求值

[Python 3.12 的原始字节码](../../../../../examples/inference-optimization/results/capture/step.txt)中，`if` 看似一行，实际经历了下面几步。

```text
34   LOAD_FAST          token
36   LOAD_ATTR          item
56   CALL               0
64   LOAD_CONST         11
66   COMPARE_OP         ==
70   POP_JUMP_IF_FALSE  to 120
```

执行完偏移 56 的调用，`item()` 产生的 Python 整数还没与 11 比较。它在求值栈上。若只恢复 `token` 和 `new` 两个局部变量，直接跳到偏移 64，下一条比较就会缺一个操作数。

在[替代代码记录](../../../../../examples/inference-optimization/results/capture/branch-cpu.json)里可以找到 `__compiled_fn_…`、`item` 和 `__resume_at_64_3`。用功能等价的伪代码表达这次交接如下。生成的真实代码还要恢复求值栈和整理参数。

```python
token, new = graph1(scores, count)
value = token.item()
return resume_at_64(value, token, new)
```

恢复函数从原来的比较继续。它本身也可以再次被 Dynamo 处理。走继续分支时，第二段只计算 `new + 1`。走停止分支时，第二段只计算 `zeros_like(new)`。两张后续图都只接收 `new`，`token` 由图外代码保留到返回。这也是只看后半张图，找不到原函数完整输出的原因。

## 三次调用用了三张图，每次只执行两张

<Resume />

第二次输入第一次走到停止路径，新增一份后半段程序。第三次又走继续路径，没有重新交付图。第一段的输入形状和处理过程从未变过。

**图中断描述一次追踪在哪里停下，守卫失败描述一份已有程序为什么不能用于这次调用。** 中断会产生新的交接位置，交接后建立的程序也有自己的复用条件。观察到后端收到了第三张图，还需要知道它对应哪个函数、从哪条指令接入。

这里的偏移值依赖 Python 版本和函数源码。[论文第 3.8 节](https://pytorch.org/assets/pytorch2-2.pdf)和[恢复函数的实现](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_dynamo/resume_execution.py#L289-L345)说明了如何为不同位置生成后续代码。若要理解有副作用时为什么不能简单地从函数开头重跑，可以接着读[数据依赖分支与执行恢复](../../compilation-principles/resume.md)。
