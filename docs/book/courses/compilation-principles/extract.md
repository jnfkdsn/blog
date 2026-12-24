---
title: 用 PyTorch FX 提取子函数并恢复返回顺序
description: 子函数返回分数在前，模型却要差值在前。从生成的取项指令看外部每一处使用怎样接回去。
keywords: 子图提取、FX、GraphModule、validate_partition、fuse_by_partitions、子函数、返回顺序、多输出融合、getitem
---

# 用 PyTorch FX 提取子函数并恢复返回顺序

<span id="在-fx-中提取子函数与重接返回值"></span>

[实验记录](../../../../examples/compilation-principles/transform/results/fx_region.txt)中，PyTorch FX 为双输出模型生成了下面这个外层函数。

```python
def forward(self, x, c):
    fused_0 = self.fused_0(x, c)
    getitem = fused_0[0]
    getitem_1 = fused_0[1]
    return (getitem_1, getitem)
```

原模型先交出差值，再交出原始分数。这里却先取第 0 项，再取第 1 项，最后倒过来返回。要确认次序对不对，先得找到 `self.fused_0` 里真正计算这两个结果的定义。

## 提取子图前如何排查依赖环 {#用上一章的函数取得原图}

[`fx_region.py`](../../../../examples/compilation-principles/transform/fx_region.py)直接复用第 8 章的 `single` 和 `pair` 源函数。这次第二个形参仍叫 `c`，实参换成长度为 3 的**列偏置** `b`。调用的是原函数，没做消去行偏移的改写。跟踪得到三个计算节点。

| 实验编号 | FX 名字 | 输入和含义 |
|---|---|---|
| 0 | `add` | `x + c`，产生 `t` |
| 1 | `amax` | 读 `add`，沿列求最大值 `m` |
| 2 | `sub` | 读 `add` 和 `amax`，产生 `y` |

原图的返回位置 0 指向 `sub`，位置 1 指向 `add`。把这两个对应关系留在纸上。后面可以用它们检查生成代码，哪怕换成全零输入，根本无法从数值区分两个输出。

下面的代码摘自实验的 `extract`，`nodes` 是所选编号对应的节点。使用固定在 PyTorch 2.7.1 的内部工具，先验证分组，再做提取。

```python
if not validate_partition(nodes):
    return None
fuse_by_partitions(module, [dict.fromkeys(nodes)])
module.graph.lint()
module.recompile()
```

`dict.fromkeys` 把每个节点作为键，方便查询它是否属于这组。`(0, 2)` 在第一步就被拒绝。实验打印的 `cycle` 来自这里，根本没有生成那个无法调用的子函数。

## 把内部节点复制到新函数

选 `(0, 1, 2)`。读[这个版本的 `fuse_as_graphmodule`](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/fx/passes/utils/fuser_utils.py#L145-L210)，可以沿两张映射表看懂复制过程。

第一张是 `node_map`。把原图的一条定义复制到子图之后，在这里记下对应的新节点。第二张是 `node_to_placeholder`。若某个输入来自组外，子图无法直接引用外层的定义，就为它创建形式参数。下一处再读同一个外部输入，复用上次的参数。

复制 `add` 时，`x` 和 `c` 都来自外面，产生两个参数。复制 `amax` 时，它读的 `add` 已经在第一张表里。轮到 `sub`，两个输入都能直接从第一张表找到。若只抽取 `(1, 2)`，情况就反过来了，`add` 来自外面。`amax` 和 `sub` 都读它，函数签名里却只有一个 `add` 参数。

这里复制的是**图节点**。在新函数接入之后，外层原有的三条计算会被移除。与[上一节复制生产者](./fusion-choices.md#给减法单独做一份加法)相比，这次并没有要求执行两遍加法。

## 把输出位置接回原来的使用者

继续沿源码里的 `output_mapping` 看。按组内的拓扑序访问每个节点，检查它的使用者有没有留在外面。以双输出、三步全选为例。

- `add` 的两个计算使用者已经在里面，但外层 `output` 也读它。登记为子函数的第 0 项。
- `amax` 只给 `sub` 使用，留在内部。
- `sub` 也被外层 `output` 使用。登记为第 1 项。

生成的 [`fused_0` 函数体](../../../../examples/compilation-principles/transform/results/fx_region.txt)恰好与这个次序相符。这里删去了清理局部变量的赋值。

```python
def forward(self, x, c):
    add = x + c
    amax = add.amax(dim=1, keepdim=True)
    sub = add - amax
    return (add, sub)
```

在[插入调用的代码](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/fx/passes/utils/fuser_utils.py#L214-L272)里，每个旧输出都对应一条从新调用取出结果的指令。沿着最初的两个返回位置走一遍。

| 外层位置 | 原来读谁 | 现在读谁 |
|---|---|---|
| 0 | `sub` | `fused_0[1]` |
| 1 | `add` | `fused_0[0]` |

于是得到了开头的 `return (getitem_1, getitem)`。选择其他顺序来组织子函数的返回也可以，只要这张对应表随之改变。只返回一个值时，这个版本默认直接交出张量，无须再从一项元组里取值。

拿第 9.1 节的输入运行，模型第一项的首行是 `[0, -4, -2]`，第二项的首行是 `[3, -1, 1]`。实验还在子模块上登记了一段每次执行后触发的函数，核对每次模型调用确实进入该子模块一次。修改差值的第一格后，原始分数仍然保持原值。

## 改写差值以后，原来的环还在吗

让我们用这份提取程序再做一次判断。仍然要返回 `y, t`，仍然只想把加法和减法放在一起。换回第 8 章的**行偏移**，用两行输入和两个偏移。

```text
x         c         t          y
0  1       3        3   4     -1  0
1  0      -2       -1  -2      0 -1
```

在原图上，`add → amax → sub` 仍然存在。即使选择了适合消去偏移的输入，`validate_partition` 也会拒绝把首尾两个节点合在一起。它只能沿着图上已有的边检查依赖。

保持这份输入和返回要求不变。先用[第 8 章的改写](./fx-rewrite.md)替换差值。两行分数都在 $[0,1]$ 内，偏移在 $[-2,3]$ 内，行数也一样。新图的最大值从哪里取？

```python
t = x + c
m_new = row_max(x)
y_new = x - m_new
return y_new, t
```

`m_new` 读取的是 `x`。从 `t` 出发再也走不到最大值了。外面可以先算出 `m_new`，把它和原来的输入一起交给逐点函数。这次 [`after_rewrite` 的实际记录](../../../../examples/compilation-principles/transform/results/fx_region.txt)中出现了下面两行。

```python
amax_1 = x.amax(dim = 1, keepdim = True)
fused_0 = self.fused_0(x, c, amax_1)
```

这个子函数同时计算 `x + c` 和 `x - amax_1`。它们共用输入 `x`，彼此没有依赖。两份输出和原图逐项相同，写入差值也没有改变分数。原先为保留 `t` 而不能省掉的加法，仍然执行了一次。**一次局部改写没有减少计算节点的数量，却改变了哪些操作可以一起执行。**

也正因为如此，我们要重查分组。第 8 章的数值证明给出了改变依赖的理由，第 9 章的路径证明给出了改变调用边界的理由。倘若还是本章开头的列偏置，第一步一般就不成立。

## 从一次子函数调用能推断出什么 {#调用边界与执行保证}

若继续追问“这一次调用是否只把分数从内存里读了一遍”，这段程序不足以回答。子模块的 Python 函数体清楚地列着加法、归约和减法。每个操作怎样执行，是否另有编译步骤把它们变成共同的循环，还要向下查。

这也解释了为什么在不同系统里读到 `fusion`，得先辨认它对当前表示作了什么承诺。例如 [XLA:GPU 的架构说明](https://openxla.org/xla/gpu_architecture)对其特定的 fusion 指令给出了单个 GPU kernel 的保证。这里抽出的 FX 模块只建立了新的调用边界。下一节去读[真实的循环和调用参数](./fused-loops.md)，把这两层证据接起来。
