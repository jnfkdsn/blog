---
order: 5
title: AI 编译器技术全景
updated: 2026-12-14
next:
  text: TVM 全链路编译
  link: /notes/compile/tvm/
---

# AI 编译器技术全景

在 PyTorch 里写一个带偏置和激活函数的线性层，只用一行就能表达它的计算。

```python
y = torch.relu(x @ w + b)
```

打开这行代码在一块 NVIDIA GPU 上的[编译结果](../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/output_code.py)，最外层依然是一个 Python 文件。往里看，有一处调用现成的矩阵乘法，还有一段新生成的 Triton 程序，专门负责加偏置和 ReLU。在文件里搜索 `def call`，就能在 `Runner` 的这个方法里先找到 `extern_kernels.mm`，再找到名字以 `.run` 结尾的内核调用。

这份文件里能同时看到 AI 编译器的两项工作。**一项是为每段计算找到实现，另一项是把这些实现接成能运行的程序。** 前一项会深入到线程、内存和指令，后一项要知道谁先算、结果放哪里、谁接着用。

## 从模型到一次执行

下图按职责画出从模型到执行的过程。分叉处为**一段计算**选择实现。开头那份程序的矩阵乘法走左边，加偏置和 ReLU 走右边。

![函数或模型被捕获或导入为计算图。改写后，各段计算可调用已有实现，或生成新内核。调用程序安排存储和顺序，运行时接收输入并产生输出。](./images/stack-overview.svg)

**计算图**把程序里的运算和依赖关系记下来。例如加偏置要用到矩阵乘法的结果。在图上，我们可以先讨论这两步能否合在一起，暂时不用决定每个线程做几次乘法。

**内核**（kernel）是执行一段具体计算的程序。选择一个现成的矩阵乘法实现，编译器就要按它的接口准备输入、尺寸和输出位置。若决定自己生成内核，还要安排循环怎样分块、哪些工作可以并行、数据放在哪一级存储中。

两条路在**调用程序**里汇合。这段代码常被称为 wrapper。它可以调用库函数，也可以启动刚刚编译好的内核。等真实输入到来，运行时负责提供执行所需的资源，例如加载设备代码、分配内存、向 GPU 提交工作。

图上方准备程序，下方用这批数据执行程序。两件事有时隔了几天，比如先构建推理引擎，再部署到服务器。有时它们发生在同一次调用里，比如第一次执行 `torch.compile` 包装后的函数。

第一次读，能在图里分清模型写了什么、谁负责计算、谁安排调用，就可以转到 [TVM 首页](./tvm/index.md)和[第一章](./tvm/01_execution.md)，跟一批数据走完一次执行。想先弄清 `x`、`w` 和 `b` 分别是什么，下面的[两行输入](#pytorch-的图与调用程序)可以手算。

想追开头那份 GPU 程序，可以继续读到[合成一个内核能省下什么](#合成一个内核能省下什么)。部署、内核编译与各套工具的分工可从表中选读。

### 技术定位速查

有些系统可以从接收模型一直管到执行，有些只接手其中一段。还有些工具会在几条不同的编译路径里反复出现。

| 技术 | 在图中的位置 |
|---|---|
| [PyTorch 编译器](#pytorch-的图与调用程序) | 从 Python 捕获计算，交给后端准备可调用的实现 |
| [TVM](#tvm-的-relax-与-tensorir) | 组织模型计算，编译张量函数，安排运行时调用 |
| [TensorRT](#tensorrt-推理引擎) | 从推理网络构建引擎，并提供运行引擎的接口 |
| [Triton、TileLang](#同一个-softmax-的四种写法) | 从块计算出发，编译一个内核 |
| [昇腾工具链](#triton-的昇腾后端) | 图引擎接收模型，目标编译器可单独接收内核 |
| [MLIR](#mlir-如何容纳多种表示) | 让编译器能定义、组合和转换多种程序表示 |
| [LLVM](#llvm-ir-能看出什么) | 优化低层程序，生成目标代码 |
| [StableHLO](#stablehlo-与模型交换) | 在框架和编译器之间交换张量计算 |

## PyTorch 的图与调用程序

先用一个能手算的输入，看清图上每步计算怎样变成一次实际的读写。稍后再回到开头的 GPU 程序。

```python
def predict(x, w, b):
    m = x @ w
    y = torch.relu(m + b)
    return y
```

`x` 的每行有三个输入特征。矩阵 `w` 把它们映射到两个输出。偏置 `b` 只有两个数，每一行的第一列都加 0.5，第二列都加 −0.5。这种按形状扩展运算的规则叫**广播**。ReLU 将负数变成零。

```text
x             w          b
[ 1 -2  3 ]   [ 1  0 ]   [ 0.5 -0.5 ]
[ 0  1 -1 ]   [ 2 -1 ]
              [ 1  2 ]
```

只跟踪右下角，取 `x` 的第二行和 `w` 的第二列。乘积之和为 `0×0 + 1×(−1) + (−1)×2 = −3`。加上第二列的偏置 −0.5 得到 −3.5，最后 ReLU 写出 0。

### 捕获与图改写

在装有 PyTorch 2.7.1 CPU 版的机器上，用下列代码编译这个函数。这里固定形状，关闭梯度记录。

```python
run = torch.compile(
    predict, backend="inductor",
    fullgraph=True, dynamic=False,
)
with torch.no_grad():
    y = run(x, w, b)
```

[`torch.compile`](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html) 先返回一个可以调用的对象。第一次调用 `run` 时，TorchDynamo 跟踪 Python 的执行，把捕获到的张量运算记成 FX 图。这里要求整段函数能捕获成一张图。普通模式下遇到无法捕获的 Python 行为，也可能先结束当前图，回到 Python 执行，再从后面开始捕获。这就是[图中断](./pytorch-compiler/02_capture.md)。

编译器用来分析和改写程序的数据结构叫**中间表示**（IR）。FX 图是其中一种。在这条 [PyTorch 编译路径](https://docs.pytorch.org/docs/2.7/torch.compiler.html)上，捕获之后还要[整理图中的操作](./pytorch-compiler/04_normalization.md)。例如有些原地修改可以改写成产生新值的运算，便于后端分析数据依赖。需要训练时，AOTAutograd 还会准备反向计算。

这里选用的后端是 **Inductor**。它接收整理过的图，为图里的计算选择实现并生成调用程序。先看它怎样改图。下面省略类型并简写节点名。

```text
捕获的计算        改写后的计算
m = x @ w
t = m + b         t = addmm(b, x, w)
y = relu(t)       y = relu(t)
return y          return y
```

这里 `addmm` 计算 `b + x @ w`。原来只有加法需要 `m`，调用者也只取 `y`。因此矩阵乘法和加偏置可以一起交给 `addmm`，外面只接收带偏置的结果。对右下角来说，ReLU 拿到的仍然是 −3.5。

这样的改写是一种图优化。编译器通常把一组分析或变换组织成一个 **Pass**。有的 Pass 把复合运算拆成后端认识的操作，有的把几个操作合成更适合目标的形式。这次合并后，下一步就能直接调用现成的 `addmm`。

### 已有实现与生成代码

在[生成的调用程序](../../../examples/pytorch-compiler/inductor/stack/results/cpu.txt)里搜索 `def call`。把输入名换回 `x, w, b`，略去检查和释放语句，主要工作只有几行。

```python
buf0 = empty_strided_cpu(
    (2, 2), (2, 1), torch.float32
)
extern_kernels.addmm(
    b, x, w, alpha=1, beta=1, out=buf0
)
buf1 = buf0
cpp_fused_relu_0(buf1)
return (buf1,)
```

`empty_strided_cpu` 申请一块能放四个 32 位浮点数（FP32）的空间。`(2, 2)` 是形状，`(2, 1)` 是步长，往下一行跨两个元素，往右一列跨一个。

接下来可以辨认出总图的两个分支。

- `extern_kernels.addmm` 调用了已有实现。`out=buf0` 约定把结果写到哪里。仅凭这个调用名，还看不出库在内部选了哪种矩阵乘法实现。
- `cpp_fused_relu_0` 是 Inductor 为此处生成的 C++ 函数。打开上面的文件，能在函数体里找到从 `in_out_ptr0` 读取、用 `clamp_min` 把负数截到零、写回同一地址的三步。

中间的 `buf1 = buf0` 只给同一块存储换了一个名字。右下角的 −3.5 可以直接改成 0，因为后面再也没人要读 −3.5。

到这里，原来的三步数学运算对应 **两次数值函数调用、一次显式的结果分配**。这个数是从 wrapper 里数出来的，库函数内部还可能使用自己的临时空间。

### 只改返回值

保留函数里的全部计算，只把 `return y` 改成 `return m, y`。调用者既要右下角的 −3，又要最后的 0。

![只返回 y 时，A 的右下角由负 3.5 改写为 0。多返回 m 时，A 保留负 3，另一块 B 写入 0。](./images/stack-returns.svg)

图里的 A、B 表示两块存储。第二种情况下，原先那次 `addmm` 只交出 −3.5，调用者要的 −3 在接口上就已经找不到了。看[第二份生成代码](../../../examples/pytorch-compiler/inductor/stack/results/cpu.txt)里的 `with_product`，这次连加法归谁做都变了。

```python
extern_kernels.mm(x, w, out=buf0)
# 此处另给 buf1 分配空间
cpp_fused_add_relu_0(buf0, b, buf1)
return (buf0, buf1)
```

矩阵乘法单独写出 `m`。新生成的函数读取 `m` 和 `b`，加完立刻做 ReLU，写入另一块空间。数值调用仍有两次，显式的结果分配变成了两次。

**返回一个值，也算使用了它一次。** 在这个版本的 Inductor 里，合并加法和矩阵乘法的[改写规则](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/fx_passes/post_grad.py#L982-L1022)要求中间的 `mm` [只有一个使用者](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/pattern_matcher.py#L530-L561)。把 `m` 接到输出后，它有了第二个使用者。如果另一种内核能同时写出 `m` 和 `y`，它仍有机会把这些计算合起来做。

### 再调用一次

把输入换成 `2*x`，保持形状、步长和类型不变。这次看右上角。它的矩阵乘积从 8 变成 16，偏置仍是 −0.5，输出就从 7.5 变成 15.5。这组小数都能用 FP32 精确表示。换成一般浮点输入，调整乘加和舍入次序还得考虑[数值误差](../../book/courses/traditional-compiler/optimization/vectorization.md#向量归约为什么可能改变结果)。

PyTorch 用一组运行时条件（guard）判断已有版本能否继续用。条件成立，直接执行准备好的程序。若把两行换成五行，当前例子固定了形状，原来的版本就不再适用，可能需要重新编译。可复用的是计算方法，每次调用仍要读入本次数据。[形状特化](./pytorch-compiler/03_specialization.md)会继续讨论怎样让不同大小的输入共用一份代码。

## 一段计算怎样交给 GPU

回到开头那份程序。模型仍然只返回 `y`。这次看的是一份[已有的 GPU 实验记录](../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/run_info.json)，用的是 PyTorch 2.14.1、Triton 3.8.0 和 RTX 4060 Laptop GPU。两个矩阵都是 4096×4096，偏置有 4096 项。

[FX 图](../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/fx_graph_readable.py)仍然能认出矩阵乘法、加法和 ReLU。[调用程序](../../../examples/pytorch-compiler/inductor/fusion/results/linear_relu/output_code.py)的两处计算简写如下。

```python
extern_kernels.mm(x, w, out=buf0)
buf1 = buf0
triton_poi_fused_add_relu_0.run(
    buf1, b, 16777216, stream=stream
)
```

把这一版和刚才两份 CPU 程序放在一起看。加法跟着 ReLU 走，和双输出版本一样。但程序只返回激活后的结果，后面的函数可以覆盖前面的输出，和单输出版本一样。**哪几步放在一起算，和哪块空间可以覆盖，是两个可以分别决定的问题。**

### 偏置广播与列下标

`16777216` 恰好是 `4096 × 4096`。矩阵乘法已经完成，后面的内核只要遍历这些输出位置。打开同一文件里以 `@triton.jit` 开头的函数，可以找到这两行。

```python
x2 = xindex
x0 = (xindex % 4096)
```

把矩阵按行摊平，位置 4095 还在第一行末尾，应该加 `b[4095]`。位置 4096 已经到了第二行开头，应该重新加 `b[0]`。所以同一批位置有两种读法。

- 以 `x2` 读取矩阵，每前进一个位置就取下一个元素。
- 以 `x0` 读取偏置，每过 4096 个位置就从头读起。

在图上，广播只需要写一个加号。到了内核里，**广播变成了两组地址之间的关系**。这里没有先把偏置复制成 4096 行。

### Inductor 和 Triton 的分工

在这份产物里，Inductor 已经决定调用 `mm`、让加法和 ReLU 一起执行、把原来的结果空间交给新内核。它把输出位置分成一块一块，交给 Triton 的是处理其中一块的程序。Triton 接下来要把块里的工作分给具体的线程，为读取、加法、取最大值和写回生成设备代码。

把任务提交给 GPU 的是调用程序。上面的 `stream` 指定了提交工作的 [CUDA 流](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)，同一条流上的工作按顺序执行。后面的内核要读前面的结果，主机可以先把两项工作依次提交，无需在每次提交后都等 GPU 运行完毕。具体的装载、传参和等待过程见[主机与设备的分工](./mlir/compiler/targets/host_device.md)。

### 合成一个内核能省下什么

刚才的内核在原地做完加法和 ReLU，已经省了一块输出空间。再看一次 `buf0`。矩阵乘法仍要先写出它，后面的内核仍要读它。

这块矩阵有 `4096 × 4096` 项，每项 4 字节，合计 64 MiB。假如矩阵乘法能在写回之前就加好偏置、做完 ReLU，只写最终结果，就能省掉一次 64 MiB 的中间写入和一次 64 MiB 的中间读取。**复用存储节省了空间，省掉中间结果才消除了这两次访问。**

这 128 MiB 是按数组算的读写量。缓存可能接住一部分读取，实际显存流量要另测。还得看现成的矩阵乘法是否支持在末尾接上这两步。若改用另一个内核，矩阵乘法本身慢下来的时间也可能超过节省的时间。

调用程序能告诉我们这一版选了什么。要解释它为什么胜过另一版，还需要知道编译器考虑过哪些候选、怎样估算或测量成本。上面的 CPU 和 GPU 例子连版本和矩阵大小都不同，适合看分工，无法用来单独比较两种硬件的性能。

回到开头的 `def call`，现在可以从两次调用读出加法交给了谁、哪个结果被覆盖了。如果想先在一套系统里走完一次编译，可以转到 [TVM](./tvm/index.md)。想深入理解刚才的中间结果何时可以省去，可以选读[计算图中的值与使用](../../book/courses/compilation-principles/values.md)。要看整个模型怎么交付，接着读下去。要看一个内核怎么变成线程和指令，可以直接看[一行 Softmax 的实现](#内核编译与硬件映射)。

## 模型编译与部署

PyTorch 的例子里，调用顺序写在 Python 函数中。换一套系统，同样的安排也可以写成虚拟机指令，或者保存在部署用的引擎里。

### TVM 的 Relax 与 TensorIR

把同一个小模型直接写进 TVM 的 Relax 函数。Relax 用张量运算描述函数的计算关系。下面摘出三个操作，省略类型标注。

```python
mm = R.matmul(x, weight)
added = R.add(mm, bias)
result = R.nn.relu(added)
```

沿 [TVM 0.20 的图优化实例](./tvm/03_graph_optimization.md)看，最容易混淆的是两次看上去都叫“融合”的变化。

1. `LegalizeOps` 给这三个操作分别补上实现。这时既能读到组织调用的 Relax 函数，又能打开三个 TensorIR 函数，看到各自的循环和数组访问。TensorIR 中这样的计算函数叫 `PrimFunc`。
2. 经过模式标注等准备，`FuseOps` 把三个操作编成一组。打开新组，里面仍然调用三个计算函数。
3. `FuseTIR` 把这组计算合到一个 `PrimFunc` 里。此时 Relax 主函数只需调用一次 `fused_matmul_add_relu`。

打开最后那个函数，里面还留着 `matmul_intermediate` 和 `T_add_intermediate` 两个局部缓冲区，各有 2×2 项。它们分别连接乘法和加法、加法和 ReLU。**函数边界已经合并，循环与临时存储仍有调整空间。** 例如让一个位置算完加法就立刻接着做 ReLU，有机会省去第二个中间数组。实际如何组织循环和存储，继续看 [TensorIR 调度](./tvm/05_schedule.md)。

在这个 CPU 例子里，TVM 把计算函数交给 LLVM 生成目标代码。[Relax 虚拟机](./tvm/07_runtime.md)执行的主程序中有这样一对调用和返回指令。这里把较长的调用折成两行。`%4` 是前面准备好的输出张量。

```text
call  fused_matmul_add_relu
      in: %0, %1, %2, %4  dst: %void
ret   %4
```

前三个参数是输入。计算函数把数写进第四个参数，自己无需再交出返回值，所以写着 `%void`。主程序随后把 `%4` 返回给调用者。对应到刚才 PyTorch 里的 `out=buf0`，这里的输出位置就是第四个实参。

TVM 也能把匹配的子图交给[外部后端](./tvm/06_implementation_selection.md)。这时要追踪子图如何划分、外部实现接受什么参数、运行时从哪里找到它。即使是同一个系统，图里的各段计算也可以有不同的去向。

### PyTorch 导出图与部署包

假设现在需要把模型交给另一台机器。对方拿到的是一份还可以继续变换的计算图，还是已经为目标准备好的实现？这会直接影响接收方需要安装什么、运行时还要做什么工作。

用 [`torch.export`](./pytorch-compiler/07_export_aot.md) 导出时，`ExportedProgram` 带着一份图、参数相关信息和输入约束。接收方可以继续编译它。例如 [AOTInductor](https://docs.pytorch.org/docs/2.7/torch.compiler_aot_inductor.html) 能提前生成可加载的部署包。包里的目标代码和依赖要与部署环境匹配。AOT 是“提前”的意思，两个名字里提前做的工作各不相同。AOTAutograd 可以在首次运行前向计算时就为反向计算准备图。AOTInductor 可以在部署之前把图编译成目标实现。

### TensorRT 推理引擎

另一个常见入口是 ONNX 模型。以 NVIDIA 的 [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html) 为例，可以用[解析器读入网络](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html)。构建器为支持的层或融合区域挑选实现，候选实现称为 tactic。两种实现即使算出一样的结果，也可能需要不同大小的临时空间。构建时给的空间上限很小，其中一种就可能被排除。

构建完成后，可以把引擎（engine）序列化保存。部署时由 TensorRT 运行时加载引擎，创建执行上下文，绑定本次输入输出并提交计算。如果网络输入中有运行时才能确定的维度，构建时需要至少一份[优化配置](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html#optimization-profiles)，给出最小、重点优化和最大尺寸。调用者仍要在执行时提供实际大小。

例如构建时允许批量大小在 1 到 8 之间，重点优化 4。传入 6 处于这个范围内。传入 16，原配置就覆盖不到了，要换一份能接收它的配置或重新构建。

## 内核编译与硬件映射

现在回到总图右侧的“生成新内核”。前面的 Triton 程序由 Inductor 生成，开发者也可以直接写一个内核，单独交给编译器。

刚才的加偏置和 ReLU 有个方便之处。给定矩阵和偏置，每个位置都能单独算完。把 ReLU 换成按行的 Softmax，事情就变了。即使只求一行里最左边的输出，也需要这一整行的最大值和指数和。把许多数合成一个最大值或总和，叫作**归约**。若这一行分给许多线程，线程之间就得交换局部结果。

### 同一个 Softmax 的四种写法

假设一行有 1000 个有限的浮点数。为了避免较大的正数在取指数时溢出，先从每个数中减去行最大值，再求指数，最后除以这一行的指数和。用不同工具实现，主要区别之一是**作者要亲自安排哪些事**。

- 用 [CUDA C++](../kernels/cuda/index.md)，可以让一个线程块负责一行，写出每个线程读哪几列，再用线程块归约把局部结果合起来。
- 用 [Triton](./triton/design/programming_models.md)，可以让一个程序实例负责一行，直接对一块数写 `tl.max` 和 `tl.sum`。这块数如何分给线程，是后面编译时要解决的事。
- 用 [TileLang](https://tilelang.com/get_started/overview.html)，可以显式声明片上缓冲区，用 [`T.copy` 和 `T.reduce_max`](https://github.com/tile-ai/tilelang/blob/main/docs/programming_guides/instructions.md) 等操作表达块搬运和归约。它使用了 TVM 的编译基础设施，写这样的内核可以直接从块程序开始。
- 用 [Ascend C](../kernels/ascend-c/index.md)，可以先安排各个核负责哪些行，再组织从全局内存到片上缓冲区的搬运、向量计算和写回。拆成多段时还要安排各段怎样共享整行的统计量。

这四项是可选的实现方式。选定其中一种以后，才有一条具体的编译路径可以往下追。

### Triton 的 GPU 后端

打开独立的 [Softmax 内核](../../../examples/triton/softmax/observe.py)。选 `STAGE=0`，让一个程序实例做完一行。这个例子每行有 1000 个存储位置，还可以用 `length` 指定有效长度。先取 `length=1000`。

作者用一块 1024 个位置的数据来覆盖这一行。最后 24 个位置不能去读下一行。加载时用 `j < length` 控制访问，为无效位置填上负无穷。这样它们既不会抬高最大值，减去有限的最大值再取指数也只贡献零。写回时再用 `j < 1000` 挡住越界的位置。

接下来沿 Triton 3.8.0 的 NVIDIA 后端追踪这 1024 个位置。这里的目标是 `sm_89`。在 NVIDIA GPU 上，32 个线程组成一个 warp。这个例子用一个线程块处理一行，每块选用 4 个 warp，共 128 个线程。

1. 在 [Triton 的块级表示 TTIR](../../../examples/triton/results/softmax/warps4_stage0/kernel.ttir) 里找 `tt.make_range` 和 `tt.reduce`。前者建立 0 到 1023 的下标，后者分别表示求最大值和求和。此时可以看出一整块数怎样变成一个数。
2. 在[面向 GPU 的表示 TTGIR](../../../examples/triton/results/softmax/warps4_stage0/kernel.ttgir) 顶部看 `#blocked`。一维布局中，`sizePerThread = [1]` 表示每个线程先分一个位置。一个 warp 有 32 个线程，4 个 warp 一共覆盖 128 个位置。要分完 1024 个位置，这种分法重复 8 次。因此线程 5 分到 5、133、261，直到 `5 + 7×128 = 901`。最后一组从 896 开始，线程 103 取第 999 列，线程 104 算出的列号已经是 1000。从它起，余下 24 个线程的这一次读取都被掩码挡住。
3. 每个线程先算出局部结果，再和其他线程合并。经 [LLVM IR](../../../examples/triton/results/softmax/warps4_stage0/kernel.llir) 到 [NVIDIA 的虚拟指令 PTX](../../../examples/triton/results/softmax/warps4_stage0/kernel.ptx)，能找到 `shfl.sync` 在 warp 内交换数值，也能看到多个 warp 借助共享内存交换数据时用到的 `bar.sync`。PTX 还要汇编成设备能加载的二进制。

选择多大的块、怎样分给线程、临时结果放在哪里，这些决定属于**调度**（scheduling）。把整行归约逐步写成局部计算、线程间交换和同步指令，这个逐渐落实实现细节的过程叫 **lowering**。两类工作经常交错进行。

改变分工就能看出调度的代价。若只用一个 warp，同样 1024 个位置，平均每个线程要负责 32 个位置。跨 warp 的交接省掉了，每个线程手里的工作却增加了。要判断哪个版本更快，还得回到[具体实现和测量](./triton/cases/softmax.md)。

### Triton 的昇腾后端

换目标时，仍可以用块、地址和掩码表达要算的内容。到分配工作时，刚才的 warp 和 PTX 就不能直接照搬了。

例如刚才那次带掩码的读取，连续有效的部分恰好是前 1000 个数。一种适合块搬运的做法是认出这个连续区间，只搬有效部分，再在片上补好余下的位置。要这样改写，编译器得先从地址表达式中认出连续性。若掩码改成只选偶数列，直接搬前 500 个数就会读错。

看 [Triton-Ascend 的后端](./triton/backends/npu.md)（版本 `2badfc89e70a`）。常规的 A2/A3 分支从 TTIR 生成一份叫 `ttadapter` 的适配结果，再调用目标编译工具生成内核二进制 `npubin`。例如选用 `bishengir-compile` 时，工具就从适配后的文件接手。适配过程中会分析指针和访问范围，尽量把逐元素地址恢复成结构化的视图和切片。若选择 `force_simt_only`，注册的阶段就会绕过 `ttadapter`。

这里还要分清两个经常同时出现的名字。

- **AscendNPU IR** 包含多种表示和变换。例如可以在 HFusion 中研究哪些张量计算适合组合，在 HIVM 中看到更具体的存储和搬运。实际文件里出现哪几种表示，取决于走了哪条编译路径。
- [CANN](https://www.hiascend.com/cann/document) 覆盖算子、编译和运行时等能力。它的图引擎 GE 能接收和优化模型图。前面沿 Triton 追踪的后端只收到了一个内核。拿到内核二进制之后，还需要驱动和运行时把它加载到设备并启动。

上面的连续区间解释了地址分析的用途。昇腾分支的依据是[后端源码和上游转换测试中的输入与预期](../../../examples/triton/results/npu_backend/report.json)。这里没有在昇腾设备上运行这个内核。前面那份 Softmax 的实际编译文件来自 NVIDIA 后端。

## MLIR、LLVM 与 StableHLO

读编译器源码时，常常会在不同项目里碰到同一个名字。比如 Triton 和昇腾的编译工具都在用 MLIR，TVM 和 Triton 都能用到 LLVM。沿着刚才的 Softmax 往下看，可以分清这两套工具各自帮编译器做了什么。

### MLIR 如何容纳多种表示

再打开刚才的 Softmax [TTIR 文件](../../../examples/triton/results/softmax/warps4_stage0/kernel.ttir)。在同一个函数中，比较下标、读入数据和求指数的操作有三个不同的前缀。

```text
arith.cmpi    比较列号和有效长度
tt.load       按比较结果读取数据
math.exp      对减去最大值的数求指数
```

这些前缀标出了操作属于哪个**方言**（dialect）。MLIR 提供共同的规则来表示操作、类型和它们之间传递的值。Triton 可以定义自己的块读取，同时沿用已有的比较和指数运算。这样既能表达一整块数据，又能让通用的分析和改写工具读懂各个操作怎样连接。

当下一层只接受特定操作时，编译器可以声明目标允许哪些操作，再提供改写规则去替换其余操作。例如把结构化计算改写成循环和访存。使用 MLIR 的[完整转换](https://mlir.llvm.org/docs/DialectConversion/)时，只要还剩一个目标不允许的操作，这一轮转换就不能成功。

这也解释了为什么只看名字容易猜错。Triton 里的 `tt.dot` 和 [Linalg 方言](./mlir/dialects/linalg/index.md)里的 `linalg.matmul` 都能描述矩阵乘法。若要认定前者被改写成了后者，需要找到对应的转换规则，并确认当前后端实际运行了它。[NVIDIA 后端的矩阵乘法实例](./triton/codegen/matrix.md)就能看到，已经选好矩阵指令布局时，操作的名字仍然叫 `tt.dot`。

### LLVM IR 能看出什么

沿着刚才的 Softmax 继续向下。打开 [LLVM IR](../../../examples/triton/results/softmax/warps4_stage0/kernel.llir) 的开头，去掉调试位置后，能看到下面几行。

```llvm
%11 = and i32 %10, 127
%12 = or disjoint i32 %11, 128
%13 = or disjoint i32 %11, 256
```

这里 `%10` 是线程在线程块内的横向编号。第一行保留低 7 位，得到 0 到 127 之间的数。128 和 256 用的是更高位，和这 7 位没有重叠，所以这里按位或的结果恰好等于相加。代入线程 5，就得到 5、133、261。之前布局里“每隔 128 个位置取一次”的安排，已经变成具体的整数运算了。

LLVM 可以继续优化这样的代码，再由目标后端选择指令。这里的目标是 NVIDIA GPU，前面 TVM 的目标是 CPU。MLIR 中还有一个叫 LLVM 的方言，使用它的编译器可以再将它[翻译成 LLVM IR](https://mlir.llvm.org/docs/TargetLLVMIR/)。有的后端直接把程序交给专用工具，走到这一步与否取决于目标。

### StableHLO 与模型交换

换一种需求。我们希望另一套编译器接手模型，自己决定矩阵乘法怎么做。如果只给它一串线程编号和地址计算，就得让它重新识别这些操作合起来在算什么。

[StableHLO](https://openxla.org/stablehlo/spec) 在较高层约定了张量操作的语义。拿前面的 `2×3 @ 3×2` 来说，[`stablehlo.dot_general`](https://openxla.org/stablehlo/spec#dot_general) 可以指定左侧的第 1 维和右侧的第 0 维一起归约（从 0 编号）。这两个维度长度都是 3，剩下的行和列组成 2×2 的结果。接收方知道要把哪一行与哪一列相乘，仍能自行选择分块和指令。StableHLO 用 MLIR 方言表达这些操作。

若希望某个昇腾后端接收这样的模型，需要确认入口能读入这份表示，相关操作、类型和形状都能转换，并且有后续代码生成路径。前面看到的 TTIR 入口只证明该后端能接收相应的 Triton 内核。两边都使用 MLIR，依然要有人实现这段转换。

## 从手里的文件找下一步

| 手里的线索 | 适合接着查的地方 |
|---|---|
| Python 里有运算，FX 图里没找到 | [Dynamo 捕获与图中断](./pytorch-compiler/02_capture.md) |
| 图上能合并，实际却分开调用 | [Inductor 调度与融合](./pytorch-compiler/inductor/05_scheduler.md) |
| Relax 中出现 `call_tir` | [TensorIR 函数](./tvm/04_tensor_ir.md) |
| 两个结果看似共用一块内存 | [调用程序与缓冲区复用](./pytorch-compiler/inductor/07_memory_runtime.md) |
| `tt.reduce` 只占一行，设备上却要同步 | [行归约与线程分工](./triton/cases/softmax.md) |
| 两种方言里都有相似操作 | [MLIR 转换与目标合法性](./mlir/compiler/conversion/index.md) |
| 手里已有设备二进制 | [内核的装载与启动](./triton/tuning_runtime/runtime.md) |

再看开头那一行 `torch.relu(x @ w + b)`。要解释矩阵乘法为什么单独调用，可以从图改写和实现选择查起。要解释偏置为什么每隔 4096 个位置从头读，就去看生成的内核。要知道这次运行究竟花了多少时间，还需要对实际提交的工作做测量。沿着同一段计算，在不同地方能得到不同的答案。

要把两套模型编译器放在一起看，可以继续读 [TVM 与 PyTorch Compiler 的系统对照](./compiler_comparison.md)。其他专题见[编译器目录](./index.md)和[知识库学习路线](../roadmap.md)。实践项目单列在[编译器能力与项目](./capabilities.md)。

## 复现两种返回方式

下载 [compare_returns.py](../../../examples/pytorch-compiler/inductor/stack/compare_returns.py)。在装有 PyTorch 2.7.1 CPU 版和 C++ 编译器的 Linux 环境里，进入脚本所在目录运行。

```sh
cache=$(mktemp -d)
logs=post_grad_graphs,output_code
TORCHINDUCTOR_CACHE_DIR="$cache" \
TORCH_LOGS="$logs" \
python compare_returns.py 2>run.log
```

脚本使用 FP32、单线程和两组输入，逐项对照编译前后的计算结果。在 `run.log` 中搜索 `AFTER POST GRAD` 可以看改写后的图，搜索 `def call` 可以看分配和调用。两次都从 `return` 往前找，就能数清究竟有几块空间留给了调用者。

[CPU 输出与代码节选](../../../examples/pytorch-compiler/inductor/stack/results/cpu.txt)保留了两份图、两段调用程序和生成的 C++ 函数。换版本、输入或目标后，函数名、融合方式和存储安排都可能改变。
