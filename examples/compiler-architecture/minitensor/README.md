---
title: MiniTensor · 从张量程序交付 CPU 共享库
description: 从最初的三种操作开始，构建 MLIR 张量编译器，把不同计算图编译成可由 Python 或 C 独立调用的程序。
outline: [2, 3]
---

# MiniTensor · 从张量程序交付 CPU 共享库

一份矩阵乘的程序已经能算出正确的数。现在另一位使用者要求同时拿到激活前的乘积，他要改其中一个数，再拿第二批数据来算。第一次返回的两个数组还要继续可用。

我们将这项要求做成一门小语言的约定。你可以改输入图、重编译、在新进程里调用，再沿着生成的循环回查某个结果元素。第一阶段交付一个静态 CPU 编译器。计算来自实际解析的程序，下面的示范只选了其中一张图。

[下载 MiniTensor](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [工程总图与七个版本](./ARCHITECTURE.md) · [编译器内部](./LOWERING.md) · [独立实践](./practice/README.md) · [架构课](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/)

已经能从图文件生成程序，可以直接进入[第二阶段的多前端接入](./FRONTENDS.md)。它接收 Python 构图函数和受限的 PyTorch 导出模型，仍然可以把输出的图文件拿回来单独编译。

[第三阶段的张量语言](./TENSORS.md)把核心扩展到十三种操作，包括标量、显式广播、归约和形状变换。本页用最初三种操作的子集讲清调用约定，当前工具仍可直接执行这些程序。

[第四阶段的优化与调度](./OPTIMIZATION.md)沿相同的图比较逐项降低、融合、权重打包和分列累加。可以先看保存的循环与实测分配，再试做[独立优化实践](./practice/OPTIMIZATION.md)。

[第五阶段的动态部署](./VERSIONS.md)把一行和四行内核组成可独立运行的服务，实调两种宿主，检查参数更新和编译缓存。另有[版本管理实践](./practice/VERSIONS.md)。

[第六阶段的多目标编译](./TARGETS.md)把一张图交给 CPU、GPU 或两个目标共同执行。可以核对两次请求的实际传输与完成通知，再尝试[接入另一种实现](./practice/TARGETS.md)。

[第七阶段](./EVOLUTION.md)为 RMSNorm 增加一项有序浮点操作，把它接进带残差的 MLP。另在旧图上做[跨请求驻留实验](./RESIDENCY.md)，再[独立交付一项架构改动与研究](./practice/EVOLUTION.md)。

## 不装编译器，先当一次调用者

完整解压。在含 `examples` 的目录运行以下命令。用 Python 3.10 或更高版本的标准库即可。

```sh
cd examples/compiler-architecture/minitensor
python3 check.py
python3 run.py results/pair/graph.json inputs/pair.json --trace
```

`check.py` 先把两张图的解释结果与手算值相比。第二条 Python 命令会逐步打印一张图。

```text
v3 mt.matmul [[3.0, -16.0], [7.0, 2.0]]
v4 mt.bias_add [[4.0, -14.0], [8.0, 4.0]]
v5 mt.relu [[4.0, 0.0], [8.0, 4.0]]
reference [[[3.0, -16.0], [7.0, 2.0]], [[4.0, 0.0], [8.0, 4.0]]]
```

[输入数据](./inputs/pair.json)依次是矩阵 `x`、权重 `w` 和偏置 `b`。三个输入先占了编号 0、1、2，所以乘积是 v3。第一行与第二列的点积为 $1\times0-2\times5+3\times(-2)=-16$。这一列加 2，再取激活，得到 0。打开[解释器读取的图](./results/pair/graph.json)，末行计算的是 v5，返回列表却写着 `[3, 5]`。

把这两个编号交换，只会改变返回顺序。把其中一个换成 4，操作数和计算也都没变，交给使用者的值却变了。程序含义还取决于**哪几个值以什么顺序离开这个函数**。

## 输入语言的约定

真正交给编译器的是 [pair.mlir](./inputs/pair.mlir)。用 MLIR 的函数、张量类型和 SSA 书写，操作的意义由 MiniTensor 自己规定。双引号是 MLIR 通用操作语法。`%c` 只定义一次，可以读很多次。

```mlir
func.func @entry(%x: tensor<2x3xf32>, %w: tensor<3x2xf32>, %b: tensor<2xf32>)
    -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %c = "mt.matmul"(%x, %w) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
  %z = "mt.bias_add"(%c, %b) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %y = "mt.relu"(%z) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %c, %y : tensor<2x2xf32>, tensor<2x2xf32>
}
```

首版只接收一个公开的 `@entry`、一个基本块和末尾至少一项结果。形参可以是向量或矩阵，元素全为 `f32`，各维是正的静态整数。函数体不允许自定义属性、副作用和其他计算。返回参数、返回同一个值多次、把一个值送往多个消费者都合法。

| 操作 | 输入 | 输出与计算 |
|---|---|---|
| `mt.matmul` | `[M,K]`、`[K,N]` | `[M,N]`，从正零开始，按 k 递增依次乘、加 |
| `mt.bias_add` | `[M,N]`、`[N]` | `[M,N]`，位置 (i,j) 只加偏置第 j 项 |
| `mt.relu` | `[M,N]` | 同形。小于零的元素写正零，其他元素原样通过 |

点积的次序值得写得更精确。记 $r$ 为舍入到最近的 binary32，恰在中点时取末位为偶的那个数。每个位置从 $a_0=+0$ 出发，重复

$$
a_{k+1}=r\bigl(a_k+r(x_{ik}w_{kj})\bigr).
$$

只把 $a_K$ 交给下一项计算。偏置加法也单独舍入。这个模式称为 `ordered_f32`。工作环境保留次正规数、屏蔽浮点陷阱。忽略浮点异常标志，NaN 按类别比较，其余结果逐位比较。负零不小于零，所以通过 ReLU 后仍为负零。把乘加合并成一次舍入、先加偏置或者改用某个库的最大值函数，都需要重新核对这些规定。

接口另有一个张量类型中看不到的要求。每个返回位置都得到一份独立、可写的结果。输入只读，下一次调用不能擅自改写以前交付的数组。[repeat.mlir](./inputs/repeat.mlir) 同时返回输入和两次相同的激活值，专门用来检验这一点。

## 构建编译器并生成第一份制品

以下命令均在 `minitensor` 下执行。原生路径按 Linux x86-64、Python 3.10+、C++17、CMake 3.20+、Ninja、GNU 链接器和 LLVM/MLIR 20.1.8 配置。使用带 X86 目标、开发头文件、库、CMake 配置及 `mlir-tblgen` 的完整构建。先让 `LLVM` 指向包含 `bin` 和 `lib/cmake/mlir` 的目录。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
cmake -S . -B runs/build -G Ninja \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release -DMT_PRACTICE=OFF
cmake --build runs/build -j2
runs/build/mt-opt verify inputs/pair.mlir
python3 mtc.py inputs/pair.mlir -o runs/pair
python3 run.py runs/pair/model.so inputs/pair.json --check runs/pair/graph.json --trace
```

最后一行启动新的 Python 进程。`--check` 先核对库中登记的源图，再分别执行解释器和本地代码。看见 `ordered_f32 OK` 说明本组输入的输出数目、次序、各元素及输入保护检查通过。`--trace` 列出的中间矩阵来自解释器。要检查原生程序到底写了哪些地址，还需查看[循环与调用接口](./LOWERING.md)。

[驱动](./mtc.py)把源文件复制一份，再从同一份快照生成各阶段产物。请使用新的输出目录。若 `runs/pair` 已存在，换成 `runs/pair-2` 并相应更换后面的读取路径。工具不会把一次失败的构建和先前能执行的库混在一起。

用 `runs/build/mt-opt verify inputs/bad-bias.mlir` 看一次预期失败。输入有三列，偏置只有一个数。错误应该指到源文件的 `mt.bias_add`。`mt.bias_add` 要求每列一个偏置，不能自动把这个数复制三次。

## 把库单独带走

如果调用者已经按 [mt.h](./runtime/mt.h) 写好，部署时连图文件也不用另带。用同一份双输出库链接 [client.c](./runtime/client.c)。

```sh
cc -std=c11 runtime/client.c -Lruns/pair -l:model.so \
  -Wl,-rpath,'$ORIGIN/pair' -o runs/client
./runs/client
ldd runs/client
```

把 `client` 与它旁边的 `pair/model.so` 一起复制到空目录也能在兼容的系统上执行。链接时保留单引号，加载器会从可执行文件所在目录找库。本次 Linux 环境还用到了系统加载器、C 库和数学库。执行无须 Python、MLIR 或编译器进程。

```text
C[0,1]=-16  Y[0,1]=0 then 3  overlap rejected
```

第二次调用把偏置换成 `[-9,19]`，第二列从 $-16+2$ 变成 $-16+19$。程序等第二次调用结束才检查两轮的完整结果，随后故意让两个输出部分重叠，检查拒绝后原数组是否仍保持原样。调用者每次都提供了新的结果空间。如果主动把同一块空间再次交给库当输出，就不能要求保留旧内容。

## 换一张图，沿用同一个工具

```sh
python3 mtc.py inputs/fork.mlir -o runs/fork
python3 run.py runs/fork/model.so inputs/fork.json --check runs/fork/graph.json --trace
python3 check.py --tool runs/build/mt-opt
```

在 [fork.mlir](./inputs/fork.mlir) 中，`%h` 既参与另一次矩阵乘，又进入一条偏置与激活分支。沿[图记录](./results/fork/graph.json)找到两处对它的读取，检查第一个分支交付的值有没有被第二个分支取代。工具没有识别这一整张图的专用分支。它逐项翻译操作，最后按 `return` 收集结果。

[完整检查](./check.py)重新编译单输出、双输出、内维为 1 且返回次序颠倒的双输出、分支、重复返回和直接返回参数六种程序，改变输入和浮点边界，修改每项结果并保留它到后续调用。另有非法程序诊断与外部描述符拒绝。不要用 `python3 -O` 运行检查。检查不能代替对任意图的论证，尤其是解释器与原生路径都经过同一个源文件解析器。

为什么 `repeat` 要换两种输出初值？给激活输入 `[-0, NaN, -1, +∞]` 时，第二格应当得到 NaN。[宿主](./runtime/host.py)通常把未写的输出字节填成 `0xff`，按 `f32` 解释恰好也是 NaN。即使第二格漏写，[按类别比较](./reference/scalar.py)仍会通过。检查程序给同一份输入先后准备填满 −12 和 19 的输出。原生程序必须把这一格都改成 NaN。同样的比较规则，现在能识别这一处漏写。它仍不能说明程序具体写了几次。

可以进一步[从方言跟到一条机器指令](./LOWERING.md)，也可以开始[独立修复一个会算错的编译器](./practice/README.md)。后一个任务需要保留自己版本的源代码、反例与编译记录。
