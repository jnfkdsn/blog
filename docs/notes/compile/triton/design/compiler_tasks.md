---
order: 20
title: 算子编译器的任务与编译过程
---

# 算子编译器的任务与编译过程

一段 Triton 程序已经写明了怎样读取、计算和保存一块数据。GPU 执行时，每个值却必须由具体线程持有，每次读取必须落实为访存指令，线程之间共享的结果也需要传递。**算子编译器负责把块级计算逐步变成这样的执行方案。**

理解这件事，需要把两组关系连起来。一组是系统中的分工：上层编译器或程序员给出什么，Triton 接着决定什么，目标工具链与运行时又接手什么。另一组是编译中的信息变化：计算先以什么形式存在，加入布局后多了什么，最后怎样成为各线程执行的指令。

下面先建立这两组关系，再用一次行求和编译观察它们。已有前置是[块级编程模型](./block_programming_model.md)中的 program、tile 和 grid，以及 MLIR 的 SSA、类型和 Pass。

## 1. 从算子语义到 kernel 实现

算子的语义规定输入与输出之间的关系。例如，矩阵 `X` 的逐行求和可以写成：

$$
y_r = \sum_{c=0}^{N-1} X_{r,c}.
$$

要执行这项计算，还需要决定怎样组织工作。一种方案让一个 program 完成一行；另一种方案把长行切成多段，各自产生局部和，再用后续计算合并。两者实现同一个数学运算，却需要不同的工作划分、中间存储和启动安排。采用浮点数时，还需要约定允许的累加误差。

这些决定形成了从高层计算到设备程序的几个层次：

| 层次 | 主要决定 | 交给下一层的内容 |
|---|---|---|
| 模型与图编译 | 算子关系、可见的中间结果、图级改写，以及选用库还是生成 kernel | 库调用或待实现的计算子图 |
| kernel 算法与程序生成 | 怎样分块，几个 kernel 完成计算，如何处理边界和跨块结果 | 块程序、循环、地址表达式和候选配置 |
| kernel 内部编译 | 元素的线程布局、通信、指令形式、片上空间与流水安排 | 面向目标的低层程序 |
| 目标工具链 | 指令选择与调度、物理寄存器分配、机器代码生成 | 可装载的设备二进制 |
| 宿主与运行时 | 准备输入输出、选择设备与 stream、装载代码、传参和启动 | GPU 上的一次实际执行 |

在已学的 Inductor 路径中，Inductor 可以完成前两层的工作，生成 Triton kernel，再交给 Triton 编译。手写 Triton 时，程序员承担算法划分与块程序的编写。TVM 的 TensorIR 与 Schedule 则把循环计算和调度选择显式表示出来，再逐步降低。各系统的接口边界不同，这些实现问题会落在不同组件中。

库调用提供另一条路径。图编译器选用 GEMM 库后，会按照库的接口准备参数；矩阵乘的具体实现由库提供。选用 Triton 模板时，模板生成块程序，再经过下面的编译过程。选择库、选择算法模板和编译模板生成的程序，分别使用不同层次的信息。

## 2. 编译输入已经包含哪些决定

Triton 接收的块程序包含算法选择。下面这个行求和函数，让 `program_id(0)` 决定行号，让一个 program 读取该行并完成求和。输入矩阵按行连续存储，`n` 是列数，输出 `y` 已由宿主分配。

```python
import triton
import triton.language as tl

@triton.jit
def row_sum(x, y, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(x + row * n + col, col < n, other=0.)
    tl.store(y + row, tl.sum(values, axis=0))
```

若输入有 `R` 行、1000 列，可以给它 `grid=(R,)`、`BLOCK=1024` 和 `num_warps=4`。这时已经确定：

- 一行对应一个 program，输出一个标量。
- program 表达 1024 个逻辑位置，前 1000 个读取输入，尾部填零。
- 四个 warp 共同执行一个 program。

编译器仍有大量工作需要完成。它要给这些逻辑位置分配线程，决定每线程的读取方式、局部加法和线程间合并方式，再将结果写回。块级编程保留了整块计算关系，使编译器能够统一考虑这些决定。[Triton 编程模型导论](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)

编译输入还包括**参数类型、特化信息、目标和选项**。指针参数的元素类型决定读取 `f32` 还是 `f16`；`BLOCK=1024` 让块形状在编译时确定；目标 `sm_89` 决定可用的 NVIDIA 指令；`num_warps=4` 给出参与计算的 warp 数。

运行时再传入 `x`、`y` 的实际地址和 `n` 的值。当前编译样例把 `n` 保留为 `i32` 参数，所以 IR 中仍会计算 `col < n`。对于同一份满足输入约束的编译产物，换一批输入数值后，设备会重新执行加载与求和。

## 3. 中间表示怎样逐步增加执行信息

编译器在合适的表示上作决定。认识整块的计算关系时，适合整理广播、消除重复表达式；认识元素的线程分布后，才有条件比较不同布局之间的通信；知道每线程持有哪些值后，才能生成局部指令。

下图采用 Triton 3.8.0 的 NVIDIA 编译路径。纵向箭头表示上一阶段的程序交给下一阶段，右侧标出该阶段掌握的信息与主要工作。

![从块程序经过 TTIR、TTGIR、线程局部表示与目标工具链，到宿主装载和启动；各阶段逐步增加执行信息](../images/kernel_compilation.svg)

### 3.1 TTIR：保存一个 program 的计算语义

前端读取 kernel 的 Python AST，处理编译时已知的参数，通过语言语义实现和 MLIR builder 创建 IR。得到的 TTIR 使用 Triton、Arith、SCF 等方言，表达一个 program 的地址、块值、计算和控制流。

在行求和中，前端能记录：产生 1024 个下标，计算地址与 mask，读取一块 `f32`，沿第 0 维相加，再保存一个标量。它把 `BLOCK` 的值写进块形状，而把运行时的 `n` 保留为函数参数。

已有编译结果中的三处关键表示如下，分别摘取类型和操作头：

```mlir
%col = tt.make_range {end = 1024 : i32, start = 0 : i32}
    : tensor<1024xi32>

%values_6 = tt.load %values_3, %values_5, %values
    : tensor<1024x!tt.ptr<f32>>

%1 = "tt.reduce"(%values_6) <{axis = 0 : i32}> ({
  // 归约 region 中使用 arith.addf 合并两个 f32。
  ...
}) : (tensor<1024xf32>) -> f32
```

`tt.load` 的指针块、mask 和填充值来自前面的 SSA 定义；结果是一块 `f32` 值。`tt.reduce` 的 region 记录两份值怎样合并。此时可以沿数据依赖读懂求和的含义，线程如何持有这 1024 个值则留待布局阶段决定。

TTIR 中的 `tensor<1024xf32>` 描述一个 program 内的逻辑块值。这个值随后可以分布在多个线程的寄存器中。它与模型输入张量之间的联系，由 `tt.load` 的地址表达式建立。

TTIR 阶段也会执行优化。固定版本的 NVIDIA 路径依次加入函数内联、规范化、Triton Combine、广播重排、CSE、符号清理和循环展开等 Pass。它们在块级关系仍清楚时简化程序，给后续布局与 lowering 提供更合适的输入。[`make_ttir`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L245)

### 3.2 TTGIR：给块值安排布局与片上实现

将 TTIR 转为 TTGIR 时，编译器给块类型加入布局编码，并记录目标、warp 数等配置。布局回答“某个逻辑元素由哪个线程、在线程内哪个位置持有”。随后，分析与变换会继续调整这些安排。

四个 warp 的行求和产物中可以看到：

```mlir
#blocked = #ttg.blocked<{
  sizePerThread = [1],
  threadsPerWarp = [32],
  warpsPerCTA = [4],
  order = [0]
}>
```

块类型也变成了 `tensor<1024xf32, #blocked>`。归约依然保留“沿哪个维度、用什么操作合并”的关系，同时拥有了推导线程间通信所需的分布信息。

这带来一组新的选择。Coalesce 根据地址信息调整访存布局；RemoveLayoutConversions 尝试减少布局之间的转换；矩阵相关变换为 `dot` 选择指令适用的形式；循环流水变换安排搬运与计算的先后。一个布局有利于读取，另一个布局可能更适合矩阵指令，优化需要比较准备数据和实际计算的总成本。

阶段中的变换因此经常互相创造条件。例如，矩阵操作换成适合目标指令的形式以后，操作数的布局要求发生了变化，就值得再次检查哪些布局转换可以消除。固定 pipeline 中确实多次运行 RemoveLayoutConversions。[`make_ttgir`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L261)

### 3.3 Lowering：把分布式块变成每线程的工作

有了布局，lowering 就能为每个线程建立局部值和操作。一个线程持有多个逻辑元素时，会为它们生成相应的地址计算、加载和算术。归约需要其他线程的值时，会生成线程间交换；跨 warp 的方案还可能使用共享内存暂存和屏障。

以行求和为例，lowering 可以先生成每线程的局部相加，再生成 warp 内的数据交换。如果有多个 warp 参与同一行，还需要把各 warp 的局部结果汇合。上层的一条 `tt.reduce` 由此展开成一组局部计算与通信指令。

Triton 的这段实现会安排所需的片上空间与同步，将操作转换为 LLVM 方言和目标相关操作，然后翻译成 LLVM IR。编译产物中的 `llir` 保存 LLVM IR 文本，函数里的值和指令已经接近单个线程的执行方式。LLVM 随后继续做低层优化，并由 NVPTX 后端生成 PTX。[`make_llir`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L367)

### 3.4 目标工具链：从 PTX 到设备二进制

PTX 表达 NVIDIA 的虚拟指令和寄存器。`ptxas` 根据目标架构继续完成机器级工作，包括物理寄存器分配、指令安排和编码，输出 cubin。设备实际执行的机器指令可以通过反汇编观察，通常称为 SASS。

因此，理解寄存器压力要接着观察下层。Triton 可以通过指令重排、重算或改变流水结构缩短值的活跃区间；最终分配了多少物理寄存器、是否发生 spill，要从目标工具链与设备侧证据确认。这样可以把上层的程序变化与下层的实际资源用量对应起来。[`make_ptx` 与 `make_cubin`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L480)

## 4. 分析、优化与自动调优怎样配合

分析取得可用的事实，优化据此改写程序。对访存来说，连续性和对齐信息有助于选择读取宽度；对片上存储来说，生命周期有助于判断两个临时值何时可以复用空间；对异步流水来说，依赖关系决定一次等待最早可以放在哪里。

事实首先影响**合法性**。消费者还需要一块数据时，提前覆盖相应空间会破坏计算。满足合法性以后，还要考虑**收益**：更深的流水可能隐藏访存等待，同时占用更多共享内存和寄存器；更少的搬运也可能增加重算。

对于较难仅凭静态估计判断的选择，可以编译多个候选，再测量实际执行时间。比如保持 `BLOCK=1024`，分别编译 `num_warps=1` 和 `num_warps=4`。每个候选都经历自己的分析、布局、lowering 和目标代码生成，测量再选出适合该输入与设备的配置。[`triton.Config`](https://triton-lang.org/main/python-api/generated/triton.Config.html) · [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html)

算法候选也需要具体实现。若想比较“整行一次归约”和“分段归约后再合并”，调用方需要提供两种 kernel 组织及相应的输出合并。调优器才能编译、执行并比较这些方案。候选空间决定能尝试哪些方法，编译器决定每种方法怎样落实，测量提供性能反馈。

## 5. Pipeline 在源码中怎样连接

这些阶段由编译入口串起来。NVIDIA 后端的 `add_stages` 注册阶段名称及处理函数，核心代码如下，摘自固定版本的普通 Triton 路径：

```python
stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
stages["ptx"] = lambda src, metadata: self.make_ptx(src, metadata, options, self.target.arch)
stages["cubin"] = lambda src, metadata: self.make_cubin(src, metadata, options, self.target.arch)
```

这里有两个输出通道。`src` 在每一步被转换成下一种程序表示；`metadata` 保存 warp 数、共享内存需求等编译信息，后续装载和启动会使用其中的字段。

编译入口先调用 `src.make_ir(...)` 创建初始 IR，再按注册顺序调用各阶段，把上一步的结果传给下一步。阶段结果被写入编译缓存；生成的 `CompiledKernel` 可以通过 `asm` 访问 `ttir`、`ttgir`、`llir`、`ptx`、`cubin` 等产物。观察脚本读取这些字段保存文件，便能对照同一个程序在各阶段的形态。[阶段注册](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L598) · [编译入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L226)

这也解释了阶段产物与单 Pass 输出的关系。`kernel.ttgir` 保存 `make_ttgir` 完成后的程序，其中已经经历多个 Pass。要判断某一次布局改写怎样发生，可以把观察范围缩小到对应 Pass 的前后 IR；章节中的机制实验会逐步采用这种观察方式。

[Pass 顺序与阶段交接](../frontend/pipelines.md)给出了真实后端的阶段表与四个局部检查点：初始布局、Coalesce、布局清理，以及完整阶段的结果。这里先建立各阶段负责什么的认识，后面再用这些检查点定位一次变换。

## 6. 一次配置改变怎样传到目标指令

现在回到第 2 节的行求和。采用 `BLOCK=1024`、`f32` 输入和目标 `sm_89`，分别编译一个 warp 和四个 warp 的版本。两者都保留运行时参数 `n`，可以用 `n=1000` 理解前 1000 个有效位置和尾部填零。

以下是配套脚本在 Triton 3.8.0 下得到的编译结果。[配置与结果记录](../../../../../examples/triton/results/compiler_tasks/summary.json) · [IR 与 PTX 摘录](../../../../../examples/triton/results/compiler_tasks/ir_and_ptx.txt)

| 观察位置 | `num_warps=1` | `num_warps=4` |
|---|---|---|
| TTIR 的块形状与归约 | `tensor<1024xf32>`，沿轴 0 求和 | 同样的块形状和求和语义 |
| TTGIR 的分布参数 | `threadsPerWarp=[32]`，`warpsPerCTA=[1]` | `threadsPerWarp=[32]`，`warpsPerCTA=[4]` |
| 由此布局推导的每线程逻辑位置数 | 32 个 | 8 个 |
| PTX 中的通信 | warp 内 `shfl.sync.bfly.b32` | warp 内 shuffle，加共享内存写入、屏障和读取 |
| 编译器报告的共享内存需求 | 0 字节 | 16 字节 |

一个 warp 的 32 条线程各自处理一部分元素，线程内先累加，再在同一个 warp 内交换结果。四个 warp 时，每个线程负责的元素变少，但是最终求和要汇合四个 warp 的结果；该产物为此安排了四个 `f32` 的共享空间。PTX 中相应出现 `st.shared::cta.b32`、`bar.sync` 和 `ld.shared.b32`。

这条变化链是：

```text
候选配置：1 个 warp → 4 个 warp
    ↓
TTIR 保留同一组块级计算关系
    ↓
TTGIR 改变元素的线程分布
    ↓
归约 lowering 增加跨 warp 合并
    ↓
目标代码出现共享内存通信，资源需求随之改变
```

四个 warp 提供更多线程，每线程的串行工作减少，也增加了跨 warp 通信与资源占用。哪种方案更快，需要在相同输入、预热和计时条件下测量。这里的编译对照已经解释了选择引起的结构变化，下一步性能实验就有了明确的观察对象。

## 7. 编译产物怎样被调用

得到 cubin 后，运行时还需要把它装入当前设备上下文，取得 kernel 函数句柄，再携带指针、标量、grid 和 stream 发起调用。Triton 的 `CompiledKernel._init_handles` 创建启动器，检查资源需求，并通过后端驱动装载二进制。之后调用启动器，把当前输入参数交给设备。[装载入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L448) · [JIT 调用入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/runtime/jit.py#L726)

在行求和里，宿主准备矩阵和长度为 `R` 的输出向量，启动时传入它们的地址以及 `n`。编译器记录的共享内存需求用于启动配置，每个 program 的共享空间由设备执行环境提供。kernel 运行后，将各行的结果写入宿主先前准备的输出存储。

代码缓存命中时，调用可以复用对应的编译产物；装载完成后还可以复用函数句柄。实际的加载、求和与写回仍随每次启动执行。CPU 后续需要使用结果时，通过相应的同步操作确认设备工作完成。

源码开发还会出现另一种“编译”：把 Triton 自己的 C++ 实现构建成 `triton-opt` 或 Python 使用的编译器扩展。它发生在准备和修改编译器时。用这些工具处理 `row_sum` 得到设备二进制，是 kernel 编译；把二进制装载后传入数据，是 kernel 执行。阶段 3 的局部修改任务会用这三层关系检查自己的改动是否真正生效。

## 8. 观察与理解检查

已有[行求和源码](../../../../../examples/triton/compile_kernels.py)提供了上面的两种配置。下面的命令从 blog 根目录运行，使用[版本基线](../guides/version_baseline.md)中的环境，产生六组编译产物：

```bash
export TRITON_CACHE_DIR="$PWD/examples/triton/.cache/compiler_tasks"
../artifacts/venvs/inductor-gpu/bin/python examples/triton/compile_kernels.py \
  --output examples/triton/runs/compiler_tasks
```

打开 `sum_one_warp/kernel.ttir` 与 `sum_four_warps/kernel.ttir`，找到块类型和 `tt.reduce`；再对照两份 `kernel.ttgir` 的 `warpsPerCTA`，以及两份 `kernel.ptx` 中的 `shfl`、`st.shared`、`bar.sync` 和 `ld.shared`。将这三层变化连起来解释。

集中回答以下问题：

1. 两个版本的 TTIR 都有一条求和归约，为什么目标指令会采用不同的通信方式？哪份产物最先明确了元素的线程分布？
2. 如果希望把一条很长的行拆给多个 program，再合并局部结果，需要改变哪些源程序或调用安排？这些改变会产生什么中间数据？
3. 把 `num_warps` 从 1 改为 4 后，PTX 已出现跨 warp 通信。要判断是否值得采用这个配置，还需要什么证据？

接下来学习 DSL 与编程模型的设计，比较不同系统把哪些实现决定交给作者、哪些留给编译器。随后进入块值、类型、地址与边界语义，建立阅读 TTIR 所需的语言基础。

### 版本与适用范围

本文采用固定的 Triton 3.8.0 NVIDIA 路径，观察目标为 `sm_89`、单 CTA program。表中的资源与指令来自实际编译，未在本篇重新测量 GPU 性能。其他目标和算法可能采用不同的阶段或通信方案；具体结论按对应产物核对。归约顺序和浮点误差在语义与归约章节继续展开。
