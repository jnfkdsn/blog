# 张量计算与改写条件

给每个分数减去本行的最大值。假设有人在这之前加过偏置，编译器能省去那一步吗？

先用小整数查清楚谁与谁相减，再让计算机在每一步舍入，最后实际运行一个会选择实现的分析器。所有命令都在 `compilation-principles/tensors/` 目录下执行。前四项只用 Python 3.10 及以上的标准库。后两项有原始记录可供对读。

## 一格输出用到了哪几格分数

```bash
python3 coordinates.py
```

在 [coordinates.py](./coordinates.py) 里，`X` 是加偏置之前的二维表，`BIAS` 给每列加一个数。`explain(X, BIAS, 0, 0)` 的五项返回值依次是减号左边的位置、右边归约所看的位置、左边的数、最大值及其原列号、最后的差。下标从 0 起。

暂时只看左边。第一格是 3。在同一个 Python 会话里，保持第一格不动，只改最后一列的偏置。

```python
from coordinates import X, BIAS, explain
print(explain(X, BIAS, 0, 0))
print(explain(X, (1, -1, 1, -2), 0, 0))
```

先后两次输出的差应为 −1 和 0。两次检查的列完全相同，胜出的列却变了。试着把“求最大值”改成“返回最大值首次出现的位置”。[运行记录](./results/coordinates.txt)末尾的偶数列块和奇数列块都拿到了 8。交换合并次序，检查结果是否仍然指向原行中靠前的那个 8。

## 从结果的宽度反推输入

```bash
python3 shapes.py
```

[shapes.py](./shapes.py) 里的 `infer(M,K,L,N,P)` 接收两张矩阵的形状 `(M,K)`、`(L,N)` 和偏置的长度 `P`。先别看实现，拿 `(2,3,3,1,8)` 分别试 `fixed=False` 与 `fixed=True`。哪一种调用让乘积的一列参与了八列计算？另一种调用在哪条规则上失败？

[记录](./results/shapes.txt)里的 `width 0` 只检查加法。`infer` 还要做减行最大值。把 `(2,3,3,0,1)` 和 `(0,3,3,8,1)` 放在一起，两次乘积都没有元素，为什么只有一个通过了这份模型的接口检查？

## 比较发生舍入的那一步

```bash
python3 arithmetic.py
```

[arithmetic.py](./arithmetic.py) 把每个需要舍入的位置显式写成 `f32`。它用 Python 计算中间值，再按二进制单精度打包、读回。这些小整数的精确和与差可以用 Python 的双精度表示。涉及乘加的一对数也是特意选择的，不能由此把这段程序当成支持任意输入、异常和舍入模式的硬件模拟器。

在[位模式记录](./results/arithmetic.txt)里找到第一个不同的整数却有相同编码的位置。回看 `shift` 三行，只要两格分数在相加以后已经相等，后面即使用精度更高的减法也无法恢复它们的原始间距。再看 `two trees`，这一回连输入的三个数都能精确表示。发生变化的是哪两个数先相加。

## 让分析结果选择一份程序

```bash
python3 analysis.py
python3 -m unittest -v test_semantics
```

[analysis.py](./analysis.py) 中有三个可以分别运行的片段。先沿 `analyze` 看每条分支的入口区间，对照 `box` 丢掉了哪些信息。再看 `update`，把读写都换算成同一数组的下标。最后在 [记录](./results/analysis.txt)末尾找出 `plan` 何时保留加法。

这里用 Python 的 `int` 把“输入是某个区间内的整数”这条前提传给实验。`Interval` 的端点、行内每个元素和偏移都用整数写。`[0, 1]` 可以传入，`[0.0, 1.0]` 会被接口拒绝，即使数值相等。原程序在加减处仍遵守 FP32 的舍入规则。

```python
from analysis import Interval, plan
X = Interval(0, 1)
C = Interval(0, 2**24)
general, run_general = plan(X, C)
specialized, run_specialized = plan(X, Interval(3, 3))
print(general, run_general([0, 1], 3))
print(specialized, run_specialized([0, 1], 3))
```

两次调用的输入完全相同，结果也都为 `[-1.0, 0.0]`。先后打印的 `keep addition` 和 `subtract only` 却说明两份实现不同。接下来只改偏移，分别在同一个 Python 会话里试这两次调用。

```python
print(run_general([0, 1], 2**24))
print(run_specialized([0, 1], 2**24))
```

第一份程序在承诺的范围内算出 `[0.0, 0.0]`。第二份程序只接受偏移 3，预期会抛出 `ValueError`。回到 `plan` 中，找出选择加法是否保留的那一行和拒绝实参的那一行。它们分别在什么时候执行？若在创建程序时设置 `expose_t=True`，调用者还要取走加完偏置的分数，返回顺序为 `(差值, 分数)`。

`unsafe rounded upper bound` 展示了误用 FP32 检查上界的后果。用纸笔推一遍整数端点，再查错误检查会放行哪个输入。再看 `before merge` 和 `after merge`。前者让每条路径单独接受检查，后者先分别合并分数和偏移的范围。把导致后者拒绝的那对数写下来，试着沿第一条、第二条路径各走一遍。有没有一条路径能同时提供这两个数？

[单元测试](./test_semantics.py)覆盖若干边界和四列短行上的所有二分方法。判据对任意长度非空行成立的理由见第 7.5 节的推导。

## PyTorch 导出时共用的符号

可选。使用 [torch-cpu 环境](../../environments/README.md)的 PyTorch 2.7.1+cpu。

```bash
python3 export_shapes.py
```

对照 [导出程序](./export_shapes.py) 与 [完整输出](./results/export_shapes.txt)。先找 `dynamic_shapes` 里重复的 `n`，再找图中相同的符号。符号的具体编号可以不同。对 `(2,8,1)`，先看原模块交出了什么，再看导出模块是在检查哪两个维度。对 `(1,5,5)` 和 `(7,5,5)`，分别记下声明范围和本版入口实际接受的输入，不能从一次接受推断出新的适用范围。

第二张图用掩码选择整行。只换掩码中的布尔值，输出的宽度和行数哪一个还能仅由原表形状确定？找出图中读取结果行数的指令，以及随后对这个数做的检查。

## 两行结果和一行结果能通过同一次比较吗

同一套 PyTorch CPU 环境可以复现第 7.5 节的[张量改写](./tensor_shift.py)。

```bash
python3 tensor_shift.py
```

先对照[运行记录](./results/tensor_shift.txt)中 `source`、`drop` 和 `restore` 的形状与数值。这里的输入只有一行，偏移有两行。为什么 `torch.allclose` 通过了，`same shape` 却是假？再查 `expand` 之后的 `clone`。试着在临时副本中省去复制，写第一行以后，第二行会怎样？

随后几组 `rows` 改变了分数与偏移的行数，列数始终为 2。最后一组 `rounding` 让形状完全相同，换成大偏移后，单行的数值证明还能成立吗？

## LLVM 对相同地址的两次读取

可选。记录使用 LLVM 14.0.0 的 `opt-14`，输入 [offsets.ll](./offsets.ll) 使用这一版本的有类型指针写法。第一条命令的报告写到标准错误。

```bash
opt-14 -aa-pipeline=basic-aa -passes=aa-eval -print-all-alias-modref-info -disable-output offsets.ll
opt-14 -S -passes='gvn,instcombine' offsets.ll -o -
```

先在[别名查询](./results/alias.txt)中只圈出 `%a` 与 `%b` 配成的一对。再在[优化后程序](./results/optimized.ll)中查两次 `load`、一次 `store` 和返回值的去向。读写四字节时，哪些偏移能让中间那次写入影响返回值？这两个命令分别从原文件出发，第二条没有读取第一条的报告。

## 独立任务　转置之后还可以删掉偏置吗

<!-- #region transpose -->

一位同事把减最大值的程序用在了另一张表上。`A` 有 `M` 行、`N` 列，两个长度都大于 0。`b` 是一维向量。加法采用双向广播，`.T` 交换两个轴，`row_max` 保留长度为 1 的列轴。

```text
t = (A + b).T
y = t - row_max(t)
return y
```

同事提议用 `A.T` 直接替代 `t`。请提交一段可调用的检查程序和一份给调用者看的短说明。没有获得足够保证时，允许保留原程序。原程序形状不合法时，要保留对输入的拒绝。

- 先按精确整数讨论。用下标写出一格结果的来源，给出允许删掉加法的形状条件。用一个非方阵和一组长度含 1 的输入检验你的判断。
- 再改用第 7.5 节的逐步舍入规则。入口提供两个整数区间，端点都在 `[-2**24, 2**24]` 内。说明你的检查对哪些输入作出了保证。准备一组靠近表示边界的数据，尝试找出只查形状会犯的错误。
- 调用者把返回改成 `return y, t`。重新划定你的改写范围。用一个能区分两份实现的调用说明理由。

保留你自己的输入、预测、实际输出和依据。把“检查器不知道”和“已经找到错误输入”分开报告。包里的自动测试只检验上面的课堂实验，不判这道题的答案。

<!-- #endregion transpose -->
