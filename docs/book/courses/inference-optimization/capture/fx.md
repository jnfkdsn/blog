---
description: 逐步还原取行、RMSNorm 和词表投影，解释权重怎样进入图、Python 常量去了哪里，以及调用方怎样取回一份张量。
keywords: FX、GraphModule、placeholder、call_function、call_method、get_attr、RMSNorm、图输入、提升参数
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Flow from './Flow.vue'
</script>

# 读懂 FX 图的输入、节点和返回值

## Python 的两个参数和图的四个输入

第一轮后端收到的函数开头如下。保留了[此次实际生成的名字](../../../../../examples/inference-optimization/results/capture/qwen.json)，只改了换行并略去类型注解。

```python
def forward(self, L_hidden_, L_take_,
            L_self_modules_norm_parameters_weight_,
            L_self_modules_head_parameters_weight_):
    ...
```

这里的 `self` 属于生成的图模块。后面四个参数才是这张图的四个输入。前两个可以直接从原函数中找到，后两个来自原模块的对象树。

| 图输入 | 尺寸、类型 | 调用方从哪里取得 |
|---|---|---|
| 隐藏状态 | `[4,2048]`，BF16 | `forward` 的 `hidden` |
| 行下标 | `[2]`，int64 | `forward` 的 `take` |
| 归一化增益 | `[2048]`，BF16 | `tail.norm.weight` |
| 词表矩阵 | `[151936,2048]`，BF16 | `tail.head.weight` |

Python 可以在执行到 `self.head` 时再查找权重。交付这张图时，权重已经提升为显式输入。调用方在每次执行时传入对应的张量。这种做法不要求先复制一份词表矩阵。其他捕获方式也可能让图自己通过 `get_attr` 读取模块属性，判断依据是实图。

## 顺着一行隐藏状态读计算依赖

FX 用节点表示一次取值或一次操作，用对其他节点的引用表达参数。`placeholder` 从调用者接收一个值，`call_method` 在对象上调用方法，`call_function` 调用函数，`output` 说明哪些值需要交还。`GraphModule` 把这些节点和所需的模块属性组织在一起，还能将图生成为可执行的 Python 函数。下面是首张图的计算部分，变量改用短名。

```python
x = hidden.index_select(0, take)
f = x.to(torch.float32)
s = f.pow(2).mean(-1, keepdim=True)
u = f * torch.rsqrt(s + 1e-6)
z = gain * u.to(torch.bfloat16)
y = torch._C._nn.linear(z, weight, None)
return (y,)
```

用 $i$ 表示取行后的行号，$j$ 表示隐藏维分量。第一步得到 $x_{ij}=\mathrm{hidden}_{\mathrm{take}_i,j}$。归一化给这一行求一个公共因子

$$
r_i=\left(\frac{1}{2048}\sum_{j=0}^{2047} x_{ij}^2+10^{-6}\right)^{-1/2}.
$$

`keepdim=True` 使均方张量的形状为 `[2,1]`，所以每个 $r_i$ 能与本行 2048 个分量相乘。原先的 `f` 有两个用途，一路算出 $r_i$，另一路保留原值供乘法使用。两路在 `u` 汇合。增益沿隐藏维逐项相乘，最后才进入词表矩阵。词表编号 $v$ 的分数为 $\sum_j z_{ij}W_{vj}$。

<Flow />

这份公式写出了实数运算。还原数值程序时需要再读一遍类型转换。输入先转 FP32，`u` 在和增益相乘前转回 BF16。数学式里只差一对括号或一个舍入步骤，实际分量就可能不同。

## 图里少了一条分支，多了一层元组

`1e-6` 直接出现在加法里，没有对应的 `placeholder`。`scaled` 连一个节点都没有。前者是本次使用的常量，后者决定了哪些操作进入图。在本次[守卫记录](../../../../../examples/inference-optimization/results/capture/qwen.json)中，前者有相等检查，后者有布尔值检查。

图末尾的 `return (y,)` 返回长度为一的元组。原入口 `tail(hidden, take)` 则直接返回一个张量。后端按约定交付图的结果集合，替代代码再按原 Python 接口取回其中一项。断图时，这个集合还可能包含原函数没有打算返回、但后续代码仍需要的临时量。

在 [`qwen.json`](../../../../../examples/inference-optimization/results/capture/qwen.json) 的 `data.tail.entries` 中找到 `compile_id` 为 `0/0` 的条目。`code` 记录了替代代码的反汇编。偏移 56、58 分别加载 `hidden` 和 `take`，60–148 从 `self` 沿 `_modules` 和 `_parameters` 取得两份权重。偏移 198 的 `CALL` 完成调用，206 存下 `graph_out_0`。208–212 又把它和常量 0 压到栈上，用 `BINARY_SUBSCR` 取第 0 项。这就是原来的两个参数怎样变成图的四个输入，图的元组又怎样变回一个张量。偏移只针对这次 Python 3.12.4 的记录。

## 图文本能回答什么

在完整的 `gm.code` 中可以看到 `x = None` 一类赋值。它们帮助生成的 Python 代码放下已用完的引用。若另有视图、其他调用者或异步设备操作仍在使用底层存储，不能单凭这一句断言显存此时可被覆盖。

从 [FX 节点](https://docs.pytorch.org/docs/2.9/fx.html)和实际参数可以读出，`linear` 应当给两行隐藏状态算分。这是程序要求的逻辑行数。换一个后端，设备上的矩阵乘法一定也只算两行吗？先看哪些输入还会走这张图，再到生成代码中查实际发出的矩阵乘法。
