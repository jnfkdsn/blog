---
description: 对读可以回到输入、编译命令与工具版本的 LLVM IR、MLIR、Triton 及 Inductor 生成代码。
outline: [2, 3]
---

# 编译产物对读

一段程序有两条分支，出口到底需要几个值？可以去找编译器生成的 `phi`。几次矩阵乘被合到了一起，调用程序还会分别调三次矩阵库吗？可以去看生成的包装函数。

这里的链接直接打开保存的文本。每组都能回到输入和生成步骤。只想查一处变化，打开两份文件搜给出的函数名即可。想自己生成一遍，先从[实验中心](./index.md)下载对应程序，把新结果留在 `runs/`。

## LLVM IR 里的变量与地址

### 局部变量提升

输入是 [functions.c](../../../examples/traditional/comparisons/clang/functions.c)。先在 [Clang 14 的输出](../../../examples/traditional/results/original.ll)找 `@shadow` 和 `@update`，再看 [mem2reg 之后](../../../examples/traditional/results/promoted.ll)的两个出口。

```llvm
%x.addr.0 = phi i32 [ 7, %if.then ], [ %x, %entry ]
```

这行只出现在 `update`。它把原来藏在栈槽里的选择写成了沿边取值。`shadow` 里的内层声明即使执行了，也不会给外层变量产生新定义。[实验手册](../../../examples/traditional/README.md)列出关闭 `optnone` 和单独运行提升的命令。用[教学编译器](./traditional.md#reference)也能看到相同的选择关系。

### 再读一次能得到什么

编译 [loads.c](../../../examples/traditional/comparisons/llvm/loads.c)，对照 [GVN 之前](../../../examples/traditional/results/loads-before.ll)与[之后](../../../examples/traditional/results/loads-after.ll)。在 `@fell` 里第一次读取和第二次读取之间有一次写入。地址关系未知，两次 `load` 都还在。再找 `@neighbor` 和 `@same`，它们分别剩下零次和一次读取。

在 `examples/traditional` 执行 `python3 -m comparisons.llvm.check_loads` 可以重建这对文件并[核对结果与内存](../../../examples/traditional/results/loads.txt)。需要 Linux x86-64 和 LLVM 14。它还会编译并加载本地代码，请使用可信副本。

### 循环里的一次检查

- [add1.c](../../../examples/traditional/comparisons/loop_optimization/add1.c) → [add1.ll](../../../examples/traditional/comparisons/loop_optimization/results/add1.ll)。从 `vector.memcheck` 开始，先按冲突成立的方向走，再按另一条路走。哪一条会进入向量循环？
- [bias.c](../../../examples/traditional/comparisons/loop_optimization/bias.c) → [bias.ll](../../../examples/traditional/comparisons/loop_optimization/results/bias.ll)。两个函数只差输出参数上的 `restrict`。指针 p 本身没有变化，`*p` 却可能被循环里的写入改变。找到两处对 `%p` 的读取，看它们落在循环体内还是进入循环之前。

按[循环实验](../../../examples/traditional/comparisons/loop_optimization/README.md)给出的优化参数复现。测试含重叠的输入时，先核对自己调用的是哪个版本，遵守对应的地址约定。

## MLIR 中的值和存储

### 外观不同的同一条操作

打开 [objects.mlir](../../../examples/mlir/ir-construction/inputs/objects.mlir) 和[通用打印](../../../examples/mlir/ir-construction/results/objects-generic.mlir)。在 `@double` 里，同一个参数在加法中出现了两次。换回通用打印后，操作名字、实参和类型签名都能逐项对上。这里改变的是打印形式。

### 把选择展开为分支

在[原模块](../../../examples/mlir/ir-construction/results/choose.mlir)里，`@choose_increment` 已经显式跳转，`@choose_scf` 通过 `scf.yield` 交出结果。看[转换后的模块](../../../examples/mlir/ir-construction/results/choose-cf.mlir)，找两条 `cf.br` 如何把不同的实参交给同一个块参数。

```sh
cd examples/mlir/ir-construction
mlir-opt inputs/objects.mlir --mlir-print-op-generic
mlir-opt results/choose.mlir --convert-scf-to-cf
```

### 两条生成路径在哪里会合

这次输入是 [update.toy](../../../examples/mlir/ir-construction/inputs/update.toy)。这里的真分支给 x 加一，和上面 C 函数写入常数 7 的版本不同。沿一行读完一条路径，再沿一列比较同一层的文件。

| 从绑定树起步 | 构造出的 MLIR | 导出到 LLVM IR |
|---|---|---|
| 直接生成跳转 | [沿边传值](../../../examples/mlir/ir-construction/results/source-cf.mlir) | [找到 update 的 φ](../../../examples/mlir/ir-construction/results/source-cf.ll) |
| 先保留结构化选择 | [从区域交出值](../../../examples/mlir/ir-construction/results/source-scf.mlir) | [穿过额外的块找到 φ](../../../examples/mlir/ir-construction/results/source-scf.ll) |

两行都由 [unit.py](../../../examples/mlir/ir-construction/unit.py) 生成。沿 `@update` 的返回值向前读，比较真、假分支各自送来的数。块数不同本身不能说明错译。[MLIR 手册](../../../examples/mlir/ir-construction/README.md)给出 20.1.8 工具链和 CPU 调用步骤。

### 同时保留新旧张量

[输入](../../../examples/mlir/bufferization/storage.mlir)中的两个函数都要返回旧张量和新张量。[缓冲化结果](../../../examples/mlir/bufferization/results/storage.mlir)中都能找到 `memref.alloc`，只有更新一格的 `@one` 还有一次 `memref.copy`。改写全部元素时，复制来的旧内容都会被覆盖。[复现命令](../../../examples/mlir/bufferization/README.md)固定了函数边界的处理方式。

## Triton 的软件流水 {#gemm}

在 [GEMM 程序](../../../examples/triton/gemm_pipeline/observe.py)里固定计算块、输入形状和目标 sm_89。两份 TTIR 逐字节一致，可以从[共同的输入](../../../examples/triton/results/gemm_pipeline/tile32x64_s1/kernel.ttir)出发。

| 流水级数 | TTGIR 的异步搬运 | LLVM IR 中对应的内联汇编 | PTX 的搬运指令 |
|---|---|---|---|
| 1 | [0 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s1/kernel.ttgir) | [0 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s1/kernel.llir) | [0 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s1/kernel.ptx) |
| 3 | [6 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s3/kernel.ttgir) | [9 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s3/kernel.llir) | [9 处](../../../examples/triton/results/gemm_pipeline/tile32x64_s3/kernel.ptx) |

在三级流水的 TTGIR 里搜 `ttg.async_copy_global_to_local`。注意循环前和循环内都有搬运。到了 LLVM 和 PTX，按 `cp.async.cg.shared.global` 等搬运指令计数，提交组和等待不计入。上表能定位生成代码的变化。实际执行次数还取决于走过的分支与迭代次数。耗时要回到[独立的测量](../../../examples/triton/results/gemm_pipeline/device/README.md)。

[比较程序](../../../examples/triton/gemm_pipeline/compare.py)只读文件。[实验手册](../../../examples/triton/gemm_pipeline/README.md)分别给出离线编译、重放中间变换和设备验证的步骤。

## Inductor 的矩阵库调用 {#inductor}

[输入模型](../../../examples/pytorch-compiler/inductor/pre_grad/models.py)中有三个矩阵分支。[变换前](../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_small/before/output_code.py)能找到三次 `extern_kernels.mm`，[变换后](../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_small/after/output_code.py)出现一次 `extern_kernels.bmm`。顺着它的实参往上读，批量维度 3 是怎样组织起来的？

[调用点检查](../../../examples/pytorch-compiler/inductor/calls.py)用 Python 的语法树定位直接调用，不会执行两份生成代码。调用点减少，组织输入和拆分输出仍可能有代价。按[实验说明](../../../examples/pytorch-compiler/inductor/pre_grad/README.md)查输入规模、其他内核和测量条件，再讨论收益。

## 仓库怎样选取这些文件

进入语言统计的实验材料包括维护中的源码、可编译输入，以及上面有明确比较对象的部分输出。[仓库规则](https://github.com/jnfkdsn/blog/blob/main/.gitattributes)逐个列出输出文件。两份相同的 TTIR 只列一次。TTIR 与 TTGIR 用 MLIR 语法，LLIR 是文本 LLVM IR。PTX 保留原格式供阅读。日志、性能数据和其余批量结果仍可从[实验目录](https://github.com/jnfkdsn/blog/tree/main/examples)查到。

GitHub 按[语言识别规则](https://github.com/github-linguist/linguist/blob/main/docs/how-linguist-works.md)汇总文件字节。统计中包含工具生成的代码，比例不能用来推算手写代码量或课程篇幅。
