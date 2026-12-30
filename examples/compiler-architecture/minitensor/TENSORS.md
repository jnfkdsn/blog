---
title: MiniTensor · 张量语言与坐标语义
description: 让分支汇合、沿行归约与转置后重塑进入同一条原生路径。检查轴、舍入、返回值与标量描述符。
outline: [2, 3]
---

# MiniTensor · 张量语言与坐标语义

[取得完整工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [上一阶段的前端](./FRONTENDS.md) · [独立扩展](./practice/TENSORS.md)

同一张两行两列的矩阵，两个程序都逐行求和、把两个行和分别除以 2，再做四次减法。两者都通过类型检查，结果却不同。要在输出第一次出错之前找到差异，得沿着一个坐标追到它读的源元素。

## 运行三份互相独立的程序

在解压目录下，用 Python 3.10+ 标准库即可构图并与手算值对照。可以只运行其中一个名字。

```sh
cd examples/compiler-architecture/minitensor
python3 tensors.py branches
python3 tensors.py center
python3 tensors.py order
python3 run.py results/center/graph.json results/center/input.json --trace
```

要实际生成代码，按[第一阶段的构建说明](./README.md#构建编译器并生成第一份制品)准备 LLVM/MLIR 20.1.8 和 `PATH`，用**这版源码重新构建** `mt-opt`。如果正在维护自己的实践版本，保留它，另建参考构建目录。以下假定参考工具在 `runs/build`。生成目录用新名字。

```sh
python3 tensors.py --output runs/graphs --tool runs/build/mt-opt
python3 run.py runs/graphs/center/cpu/model.so runs/graphs/center/input.json \
  --check runs/graphs/center/cpu/graph.json --trace
python3 test_tensors.py --tool runs/build/mt-opt
```

[驱动](./tensors.py)每次给出构图后的操作序列和解释结果。带 `--tool` 才编译和调用原生库，输出中另有 `native`。还可以独立走方言文件入口。例如

```sh
python3 mtc.py results/order/program.mlir -o runs/file-order
python3 run.py runs/file-order/model.so results/order/input.json --check runs/file-order/graph.json
```

这三份程序都用正尺寸的静态张量，元素为 `f32`，最多两阶。`[]` 表示标量，`[1]` 表示向量，二者各有一个元素。当前不接收空维、运行时轴和任意用户归约体。数值继续采用[逐次舍入与独立返回](./README.md#输入语言的约定)。这里用默认的 `off` 把每个操作单独降到 CPU 循环。[下一阶段的偏置实验](./OPTIMIZATION.md#按列加偏置的两种写法)再看同一计算的两种表示如何影响融合。

## 分支汇合　把按列加偏置写成两种形式

```python
@mt.function
def branches(x, w0, b0, w1, b1):
    h = mt.relu(mt.bias_add(x @ w0, b0))
    p = h @ w1
    q = mt.relu(h + mt.broadcast_in_dim(b1, h.shape, [1]))
    return p, q, p + q
```

[方言程序](./results/branches/program.mlir)第一层用 `mt.bias_add`，第二处刻意展开。设 `h` 的形状是 `[M,N]`。从结果坐标 $(i,j)$ 倒着找输入，`[1]` 表示偏置的唯一轴跟随结果的第 1 轴，因此读 `b1[j]`。扩展后两侧已经等形。每个位置只做一次 `f32` 加法，和按列偏置操作的定义相合。 [test_bias_decomposition](./test_tensors.py) 在同一份两行三列的输入上同时交付两种写法的结果，还在末列核对了负零。

在 [fork 输入](./results/branches/input.json)下，$H$ 的第一行是 $[1,3]$，第二组偏置是 $[2,-4]$。第一行的 $P$ 为 $[10,5]$，$Q$ 为 $[3,0]$。从[图文件](./results/branches/graph.json)末尾找到 `[8,11,12]`。第 12 号值是两个分支之和，首行 $[13,5]$。这里额外交付两个分支，便于区分乘法错、偏置取错与汇合错。

一般地，`broadcast_in_dim(x, shape, dims)` 为输入每个轴指定它跟随的输出轴。`dims` 严格递增，不重复。输入长度为 1 时源下标恒为 0，否则长度必须等于所跟随的输出维。未映射的输出轴不影响源下标。把 `[1]` 换成 `[0]`，在这个方阵上仍然合法，第一行却会把 2 同时加到两列。

前端对 `+ - * /` 先按尾维对齐，必要时插入显式广播。矩阵加匹配的列偏置向量仍保留 `mt.bias_add`，一般的 `mt.add`、`mt.sub`、`mt.mul`、`mt.div` 在方言中要求等形。两侧同形的 PyTorch `aten.add.Tensor` 在 `alpha=1` 的既有入口约束下也可导入，见[分支回归](./test_frontends.py)。下面的整套语言扩展可以经 Python 构图或方言文件进入，框架导入只开放它已经解释过的子集。

## 行中心化　用一条轴映射解释两个合法结果

```python
@mt.function
def center(x):
    total = mt.reduce_sum(x, axis=-1, keepdims=True)
    mu = total / x.shape[1]
    return x - mu, mu
```

输入 `[[1,3],[5,9]]`。两行分别求和得 4 和 14，均值为 2 和 7。对照[生成的程序](./results/center/program.mlir)，从 `return %v6, %v4` 向上读。

- `%v4` 的形状是 `[2,1]`，保留了行号。`%v5` 用 `dims = array<i64: 0, 1>` 把它广播到 `[2,2]`。输出坐标 $(0,1)$ 要读 `mu[0,0]`，所以 `3 - 2 = 1`。
- `%v3` 也来自广播，但它的源是零阶常量 2，轴表为空。`x.shape[1]` 在构图时已知。它在参与除法前转成 `f32`，对本例的 2 正好精确。这项语言选择也适用于不能由 `f32` 精确表示的大整数。形状计算本身仍使用整数。
- `%v1` 的 `axis = 1` 来自前端将 `-1` 规格化。归约维若保留，长度变成 1。去掉它，均值形状就成了 `[2]`。

现在只把 `keepdims` 设为假。写 `x - mu` 时尾维对齐，$(0,1)$ 会读 `mu[1]`，得到 `3 - 7 = -4`。两个结果分别是

```text
逐行减均值    [[-1, 1], [-2, 2]]
按列取均值    [[-1,-4], [ 3, 2]]
```

若已去掉归约轴，又想让向量跟随行号，可以显式写 `mt.broadcast_in_dim(mu, x.shape, [0])`。[轴对照测试](./test_tensors.py)同时运行两种程序，还把第二行换成 `[4,0]`。此时两个均值恰好相同，错误程序也能通过这一组数值检查。把形状换成 `[2,3]`，错误的尾维对齐才会在构图时暴露。

### 在两条实现里核对同一个归约

打开[循环](./results/center/loops.mlir)，找到最前面的 `iter_args`。循环外固定结果 $(i,0)$，循环内按 `k` 读输入 $(i,k)$，以正零为初值逐项相加。`scf.yield` 把部分和送给下一轮，结束后才写出 `total[i,0]`。继续在 [LLVM IR](./results/center/kernel.ll) 中找 `fadd`、`fdiv` 和 `fsub`，核对除法与减法出现在哪些循环里。

[解释器](./reference/scalar.py)让输入主动找到自己的结果。设归约轴长为 $n$，其后各轴长度乘积为 $s$。行主序的输入平坦编号可以写成 $p=(u n+k)s+v$。去掉 $k$，输出位置就是

$$
q=\left\lfloor p/(sn)\right\rfloor s+(p\bmod s).
$$

例如 `[2,3]` 沿第 0 轴归约时 $s=3$，编号 1 和 4 都进入结果 1。保留一个长度为 1 的轴不改变平坦编号。按输入编号递增访问，每个结果收到的 $k$ 仍按顺序递增。这样两条实现使用不同的遍历来检查同一项语义。

### 初值、最大值与有符号零

`mt.reduce_max` 和求和使用同一套轴规则，从负无穷开始，遇 NaN 得 NaN，两个不同符号的零并列取正零。全部为负零时仍为负零。原生路径在 [Lower.cpp](./lib/Lower.cpp) 使用 [`arith.maximumf`](https://mlir.llvm.org/docs/Dialects/ArithOps/#arithmaximumf-arithmaximumfop)。只含一个负零的向量做求和却会得到正零，因为正零初值真的参加了第一次加法。长度为一的归约并不总能删掉。

[测试程序](./test_tensors.py)还用 $2^{24},1,-2^{24}$ 和另一次序检查求和，覆盖除以有符号零、溢出、NaN 以及标量与向量的差异。比较时 NaN 看类别，其他值比较 `f32` 位型。对普通数据采用近似相等会漏掉零的符号。

假如最大值应为 NaN，内核漏写了这个位置，比较能发现吗？[宿主](./runtime/host.py)默认把输出的每个字节填成 `0xff`，这四个字节当作 `f32` 读取恰好也是 NaN。于是带 `--tool` 的数值用例在检查公开调用结果之后，再把输出分别预填为 $-12$ 和 $19$，用同一组输入各执行一次。即使正确答案恰好是某个填充值，始终漏写的那个位置也无法两次都通过。

## 转置后重塑　相同元素数，不同读取顺序

[第三个程序](./results/order/program.mlir)同时交付转置、转置后展平、原矩阵展平。输入是两行三列的 0 到 5。按行看转置矩阵，第 1 个元素（从 0 编号）是转置的 $(0,1)$，对应输入的 $(1,0)$，值为 3。两条展平路径分别得到

```text
[0, 3, 1, 4, 2, 5]
[0, 1, 2, 3, 4, 5]
```

`mt.transpose` 交换矩阵的两个坐标。`mt.reshape` 要求元素总数不变，先把结果坐标按结果形状展平成序号，再按输入形状把序号拆回坐标。这里的“输入”是该操作的直接输入。若跳过转置去读最早的连续数组，两个结果会错误地相同。形状必须给全，当前不推导 `-1`。

## 标量怎样通过原来的调用接口

`mt.constant` 接收数字或矩形列表，构图时冻结为稠密 `f32` 字面量。方言中标量类型写作 `tensor<f32>`，在[图文件](./results/center/graph.json)中形状为 `[]`，位型 `1073741824` 表示 `2.0`。全体元素相同时可以只记录一个位型。显式常量与每次调用重新绑定的权重有不同的更新约定。

宿主把 Python 整数先转换为 binary64，再转为 binary32，字面量和输入数据采用同一条路径。对于很大的整数，这和直接从精确整数舍入一次可能不同。例如 `2**53 + 2**29 + 1` 在第一步丢掉末尾的 1，恰好落到两个相邻 `f32` 的中点，最终得到 `0x5a000000`。从原整数直接舍入则会得到 `0x5a000001`。从常量进入图的那一刻起，计算使用的是已经确定的 `f32` 值。

向量去掉归约轴也会产生标量。`mt.relu` 现在接受三种阶数。外部 [MtTensor](./runtime/mt.h) 仍有固定容量的尺寸与步长字段，`rank=0` 时没有有效维度，仍需四字节数据。传给内部 MLIR 函数的零阶描述符只保留分配指针、数据指针和偏移量。看[绑定生成器](./tools/binding.py)和循环中的 `memref.load %arg2[]`。没有坐标也要读一次。常量函数还允许没有形参。

原有三种操作，加上常量、四则、广播、两种归约、重塑和转置，共十三种。沿[方言定义](./include/mt/Ops.td)、[验证](./lib/Ops.cpp)、[图导出](./tools/mt-opt.cpp)和[降低](./lib/Lower.cpp)找其中一种，检查前端没有参与时它仍然要满足哪些条件。接下来可以着手[自己的语言扩展](./practice/TENSORS.md)。
