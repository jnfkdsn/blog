# 从点积到两遍扫描

[AI 编译通用原理第 10–12 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/lowering.html) · [参考环境](../../environments/README.md)

在 `examples/compilation-principles/schedules` 运行。前四个程序和单元测试只需要 Python 3.10 及以上的标准库。下面几项可以分别做。另有三条可选路线，分别进入 C、PyTorch 和 TVM。未安装相应环境时可以直接读 `results/`。

## 第 0 行第 16 列从哪里来

```sh
python3 matrix.py
```

先看[输出](./results/matrix.txt)开头的七项乘积。在两个 `kernel` 里各找出值为 12 的那次更新。第一份程序中 `j` 是多少？第二份中 `lo` 和 `u` 各是多少？再看它们更新之前各自的累加器。第 16 列最终为 0，不能只靠预先清零的数组检查这一格是否真的写过。

`build` 只把尺寸和分块参数交给生成器。输入值不参与生成。下列几行在本目录的 Python 解释器里运行。故意把一次合法的输入换成空收缩轴，观察两张都没元素的输入如何仍产生六格结果。

```python
from matrix import build, example, reference
run = build(3, 7, 17, 16)
data = example()
assert run(*data) == reference(*data)
empty = build(2, 0, 3, 16)
print(empty([[], []], [], [5, 6, 7]))
```

把最后一行的 `empty` 换成 `run` 时应当在计算前报告形状不匹配。改变形状要重新生成相应的循环。这里的输入是矩形整数列表，形状符合并不能保证任意对象都能拿来做算术。

## 分块后谁能先结束

```sh
python3 tiles.py
```

[前三行](./results/tiles.txt)按列分组，`phased` 分别写出各组分数、取所有局部最大值中的最大者、逐组做减法。试画出第 16 列在组宽 8 时要等哪些结果。接着追踪 `split` 的两份部分和。打印元组依次是传递累加器的结果、各段独立再合并的结果、各段独立的部分和。

`split` 默认按整数相加。传入 `binary32=True` 时，程序先将每一项和偏置转成 FP32，每次加法后再舍入到 FP32。请用有限的 Python 浮点数或绝对值不超过 `2**53` 的整数，避免转换或求和溢出。程序接收已经算好的项，无法复现形成这些项时的乘法舍入或融合乘加。

`interleavings` 枚举四个不可分割动作的顺序。选两条前两步相同、最后和不同的记录，找出覆盖发生在哪一步。这个程序按指定的顺序模拟，没有运行数据竞争，也没有测量真实并行硬件。

## 调整计算位置和保留的内容

```sh
python3 windows.py
python3 retain.py
python3 -m unittest -v test_schedules
```

[窗口记录](./results/windows.txt)中的每个内层列表是当前组真正求过值的下标。把组宽固定为 2，比较 `carry` 的两次执行。改变的工作发生在组内还是交界？再将组宽设为 3，用五个输出检查推导中的尾组。

[预算记录](./results/retain.txt)里的 `calls` 按先后列出宽度 8 时实际调用的组号。`scalar` 和 `grouped` 两列都从 `grouped` 函数得到，区别是组宽 1 和 8。两条路径只写最终输出，另用字典模拟跨两遍的暂存，按保留的有效分数个数计预算，忽略对象开销。函数 `scalar` 另用输出暂存，核对同一组结果。

试在 Python 里给逐格生产者加一份记录。请先在纸上写出 `calls` 应有的顺序，再运行。

```python
from retain import scalar
calls = []
def score(j):
    calls.append(j)
    return [3, -2, 1, 4, 0][j]

y, t = scalar(5, score, 2, pair=True)
print(calls, y, t)
```

测试会在短行上枚举整组的所有保存子集，对照 `choose` 的选择。换一个能从任意位置开始的入口时，原来的搜索范围和证明都得重审。

## C 实现的输出读写

```sh
python3 native.py
```

参考环境 Linux x86-64、GCC 11.4。脚本在临时目录编译并加载本目录的 [row.c](./row.c)，用输入 `x`、偏置 `b`、输出 `y` 和可选输出 `t` 调用函数。每次处理一行，`n>0`、`0≤keep≤n`，数组互不重叠，每个至少有 `n` 个 FP32 元素，输入为绝对值至多 8 的整数。由调用者保证条件，C 函数不做越界保护。脚本使用 `-O2`，不打开快速数学优化。

[调用记录](./results/native.txt)里最后一格是 −11。这里沿用第 9 章的逐元素加法输入，前面 `matrix.py` 的 −47 属于另一份输入。试从两个循环中各找一次 `saved` 的使用，解释为什么双输出时 `y` 每格只写一次。这里用普通可读写数组。写入次数从代码推得，输出对照本身无法验证某种硬件的只写权限。

## 读两条独立的系统路径

**PyTorch 2.7.1+cpu。** 第一条只需要 CPU 框架。第二条还要能在本机编译 C++，请保留相邻的 `transform/` 和 `tensors/` 目录。

```sh
python3 addmm.py
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=1 python3 compiled.py
```

- [矩阵乘加事件](./results/addmm.txt)在构造好输入以后开始记录。按形状区分目的地和输入复制。若要试 `(14,1)`，另开一张 `3×14` 的表，先把原来的 `a` 写入前七列，再把这七列传给 `profile`，保证逻辑值仍然一致。
- [六次调用](./results/compiled.txt)最后两项对应第 10 章的[只交分数](./results/score_only.cpu.txt)和[另交点积](./results/with_product.cpu.txt)。检查要求交付的结果分别位于加偏置之前还是之后，再找出这次选用的矩阵入口。
- [只返回差值](./results/one.cpu.txt)与[同时返回分数](./results/both.cpu.txt)是本课小整数输入、单线程、静态形状下的生成记录。先从 `return` 找对应指针，再追到 `addmm`、尾部读取和最后的写入。对读第 9 章的[单输出](../transform/results/single.cpu.txt)和[双输出](../transform/results/pair.cpu.txt)，按“生产者、返回要求、第二遍读什么、谁覆盖谁”整理四份记录。这里给第 9 章的两个函数换成由本章整数参考实现提前准备的 `X`。`same listing` 只比较生成文本，略去临时头文件路径和 AOT 编号。两种输入方式交付的各格都对照同一份整数参照。
- `compiled.py` 用参考版本的内部接口保存生成源码，临时头文件路径替换为占位符。新生成的文件在 `runs/`，不会覆盖 `results/`。不同处理器与版本可能选择不同路径。两个 PyTorch 实验分别跟踪直接调用和编译模型，前者的事件没有采自后者。

前四次调用用到的 `X` 有多大，可以只用标准库检查。将偏置设为全零就能取出未加偏置的点积。

```python
from matrix import example, reference
a, w, b = example()
x = reference(a, w, [0] * len(b))
magnitudes = [abs(v) for row in x for v in row]
print(x[0][:5], sum(v > 8 for v in magnitudes), len(magnitudes), max(magnitudes))
```

这里有 40 格超出第 9 章的输入范围。将 `example()` 改为 `example(k=32)`，再用第 10 章的乘积界限解释为什么仍然能逐格核对数值。这里只改变整数参照的输入，编译记录对应的 `K` 仍为 7。

**TVM 0.20.0 与 LLVM 14。** 按环境说明启用对应 Python 绑定、运行库和 NumPy。本实验独立构造计算块，不读取 PyTorch 生成的代码。

```sh
TVM_NUM_THREADS=2 python3 blocks.py
```

在[三份 TensorIR](./results/blocks.txt)里都找出第 0 行第 16 列、归约下标 3 的更新。观察 `T.reads` 在初始化拆开以后怎样变化。最后一次故意尝试并行化归约轴，脚本捕获预期的调度错误。更换组宽后可以继续核对结果，实际并行度与性能需要另外测量。

## 独立任务　为分段提供的分数交付两种结果

<!-- #region segments -->

一行有 11 个分数。生产者接受段号，分别提供第 0–2、3–8、9–10 列。一次调用只能交出其中一段的全部分数，下次调用会覆盖上次借给你的那一段空间。不能拆段或把这份借用延长到两遍之间。相同段号每次都得到相同的有限整数分数，绝对值至多 8。请在自己的工作目录实现这个接口和调用它的程序。

第一遍按段号递增各调用一次。到这一遍末尾，除循环控制信息外，允许保留整行最大值、达到它的最小原始列号和至多 6 个位置的原分数。第二遍必须用保存或重新取得的原分数计算差值，不从统计量恢复原值。所有输出都只允许写一次，不能再读回来。

调用者索要每列减去整行最大值的差值，以及**把第一个最大值排除后**剩余 10 列中最大的值与其最小原始列号。第二项必须在第二遍确定。分别考虑两种目标，尽量减少生产者调用数，或尽量减少生产者算出的有效分数个数。

交付能运行的程序、每次调用的段号、跨两遍保留的内容与理由。自行设计能暴露错误的输入和独立的数值参照，判断两个目标是否会选出同一份安排。再说明如果整行宽度变化，哪些假设需要重新检查。独立任务不由上面的作者测试代为完成。

<!-- #endregion segments -->
