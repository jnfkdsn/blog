# 图改写与融合边界

配合《AI 编译通用原理》第 8–9 章。以下命令都在 `examples/compilation-principles/transform/` 执行。保留同级的 `tensors/`、`graphs/`，分别用于复用区间判据和对读模型记录。

有 Python 3.10 或更高版本就能完成第一、三部分，也能读取其余部分的程序和真实产物。第二、四部分要在本机重新生成图，请使用[环境矩阵](../../environments/README.md)里的 PyTorch 2.7.1+cpu。最后重新生成 CPU 代码还需要 C++ 工具链。

## 一　先用一次写入检查改写

```bash
python3 orders.py
```

[程序](./orders.py)里三种 `two_outputs` 的初值相同。遮住[记录](./results/orders.txt)中三行 `after`，先预测各自写入以后第二项的内容。再把写入换到第二个返回值，试试先前的解释是否仍然成立。

后半段是一棵小型整数表达式树，每一遍 `change` 都从子表达式走向根。`library` 是选中一个库入口后的表示，数值由本地解释器给出。要定位是哪一步失去了匹配机会，可以在同一个 Python 会话中运行下面几行，依次看树根和偏置参数。

```python
from orders import START, change, evaluate
expr = START
for rule in ("select", "fold", "select"):
    expr = change(expr, rule)
    print(rule, expr, evaluate(expr))
```

现在把 `split` 放到最前面。多跑一次 `select` 能恢复刚才的结果吗？检查最后一个数值，也检查最后的表达式。

## 二　在真实 FX 图上改动一个出口

```bash
python3 fx_shift.py
```

[实验](./fx_shift.py)只接受手册所列的纯函数族。使用普通无名 CPU 张量、常规 FP32 运算，不求梯度，不在执行中途修改输入。`prepare` 接受源函数、两份固定形状和两份整数区间。区间端点是 Python 整数。

`prepare` 一开始就用 `symbolic_trace` 跟踪源函数。请先确认它能安全地被[符号跟踪](https://docs.pytorch.org/docs/2.7/fx.html#limitations-of-symbolic-tracing)。跟踪失败时异常直接传出，此时运行入口还没生成。跟踪期间执行过的 Python 写入也不会被撤销。

下面的 `narrow` 和 `wide` 才是接收张量的运行入口。没有可用的改写版本，或实参的形状、类型、整数性、范围检查未通过时，入口会执行源函数。直接调用 `rewrite` 交出的图模块会绕开实参检查。

对照[完整记录](./results/fx_shift.txt)中的 `single`、`pair` 和 `peak`。每次都是同一块形状为 `(1,2)` 的输入加上 `(2,1)` 的偏移。`erase?` 打印的是“即将检查的节点，以及此时还在使用它的节点”。先在 `peak` 中找一个没有直接出现在返回元组里、却必须保留的定义。

```python
import torch
from fx_shift import prepare, single, Interval, B
x = torch.tensor([[0., 1.]])
c = torch.tensor([[2.], [-3.]])
narrow = prepare(single, (1, 2), (2, 1), Interval(0, 1), Interval(-3, 2))
wide = prepare(single, (1, 2), (2, 1), Interval(0, 1), Interval(-3, B))
print(narrow(x, c))
print(wide(x, c))
print(narrow(x, torch.full_like(c, B)))
```

最后两次都显示 `original`。分别去 `rewrite` 和 `fits` 找出各自原因。若想观察返回后的差别，在临时副本中让 `expand` 后直接使用视图。运行 `fx_shift.py`，查第一次数值比较和后续写入检查各自发生了什么。保留原始参考文件。

## 三　改动计算图的边界

```bash
python3 regions.py
python3 rows.py
python3 -m unittest -v test_transform
```

第 9 章换用列偏置。读[分组记录](./results/regions.txt)时，前两列分别是组内的定义名与模型返回顺序。`ty yt` 表示合并加法和减法，外层模型返回 `y, t`。后面先列子函数参数和返回项，再给出组间次序或一条冲突路径。

[`regions.py`](./regions.py) 的输入是按拓扑序排列的纯图，字典键为每次计算唯一的结果名，值为有序的输入名序列。未定义的名字视为模型形参。保留 `return` 作为外部使用者名，给组取一个新名字。

给 `interface`、`excursion` 或 `schedule` 指定一组节点时，传入非空的节点名集合或序列。`"ab"` 是 `("a", "b")` 的简写。单独选中名为 `ab` 的节点要写 `{"ab"}` 或 `("ab",)`。在 `a → ab → b` 这条链上，选两端会产生依赖环，只选中间点就不会。

用以下片段检查边界上重复出现的使用。

```python
from regions import ROW, interface
ops = {**ROW, "z": ("t", "t")}
print(interface(ops, ("y", "t", "z"), {"t", "m", "y"}))
```

依次返回参数、子函数输出和每个待重接的位置。试着把两个 `t` 换成同一个外部值，或让 `z` 也进入组内。用 `schedule(ops, {"G": group})` 检查组间次序，若出现 `CycleError`，对单组用 `excursion(ops, group)` 找回原路径。`schedule` 来自同一模块。

[`rows.py`](./rows.py)手写了三个具体分组的循环基线。`events` 记录程序选定的逻辑分组，`adds` 在实际求一次分数时加一。对照[两种返回约定](./results/rows.txt)，找到哪一版把一份加法计算复制给两个使用者。测试还独立枚举四节点图的拓扑序，检查单组缩点条件。测试只核对课堂程序。

## 四　抽取子函数，再独立编译源程序

```bash
python3 fx_region.py
python3 check_fx.py
```

[`fx_region.py`](./fx_region.py) 的 `0, 1, 2` 分别对应 `add, amax, sub`。在[记录](./results/fx_region.txt)中找到 `pair (0, 1, 2)`，先遮住最后一行，只读子函数和外层函数。两个返回位置的对应关系是怎样恢复的？换到 `pair (1, 2)`，这次外层从哪里得到原始分数？

最后的 `after_rewrite` 把第 8 章接入同一次实验。仍然用 `pair`，但把列偏置换回行偏移。先看改写前为什么无法抽出 `(0, 2)`，再看改写后外层的 `amax_1` 从谁取值。原始分数仍要交给调用者，检查子函数现在怎样同时生成两项。

[`check_fx.py`](./check_fx.py)另外检查四种返回、形状、拒绝条件以及两种模型输出下的全部单组选择。

下面独立从源函数开始，使用同一批 `3×17` 数据。已有[单输出源码](./results/single.cpu.txt)和[双输出源码](./results/pair.cpu.txt)可以直接读。重建时在 Linux shell 运行

```bash
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=1 python3 cpu_code.py
```

[生成程序](./cpu_code.py)使用 2.7.1 的内部接口保存生成代码，排除已有编译缓存。新文件写在 `runs/`，不会覆盖 `results/`。记录里临时 C++ 头文件路径已换成占位符。处理器、编译选项或软件版本会改变向量宽度、缓冲区编号和生成形式，不要求源码逐字相同。

从返回语句沿指针追到最后一列。纸上记下第一次加法的两个来源、结果第一次写到哪里、第二次扫描的减法从哪里读分数。如果只掌握上一步的 FX 子函数，哪些空格仍填不出来？最后换到[第 1 章 TVM 记录](../graphs/results/from_fx.txt)的 `FuseOps`、`FuseTIR` 和 `# VM`，辨认每一份记录能证明哪一层的分组。

## 独立任务　为一份带旁路的结果安排调用

<!-- #region branch -->

这次有两张独立的输入表 `x` 和 `z`，形状均为 `(M,N)`，`M≥0`、`N>0`。使用绝对值不超过 8 的整数值 FP32，结果按数值精确比较。`*` 是逐元素乘，行归约保留列轴。一次调用中输入只读。返回结果由调用者独立写入，下一次调用也不得破坏先前结果。

```python
u = x + z
v = relu(u)
p = row_max(v)
q = u * v
r = q - p
return r, v
```

目标支持任意数量的纯逐点操作组成一次调用，允许多输出，允许读取已经准备好的行统计量。归约必须单独调用。开发者提议把 `u, v, q, r` 全交给一个逐点函数，并用增加一个输出的办法向归约提供所需输入。

请写一份可以交给同事复查的判断，给出这个提议的合法执行次序或无法安排的依据。再自行设计两份满足目标约束的程序，一份保持每个定义只算一次，另一份允许复制纯计算。列出接口，交付可运行的函数和最能区分两种实现的输入与观察记录。若认为一份更合适，写明依据，以及还缺哪些信息才能判断实际速度。可以自行选择语言，使用自己的工作目录。

<!-- #endregion branch -->
