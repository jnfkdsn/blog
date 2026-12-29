---
title: Triton 编译器架构与运行时分派
description: 把转置输入向后移一个元素，追踪一条对齐承诺怎样影响 TTIR、线程布局、PTX 和实际启动。
keywords: Triton 编译器架构、编译流程、前端、对齐、特化、运行时分派、AxisInfo、PTX、CompiledKernel
updated: 2026-12-29
pageClass: compact-tables mlir-research
---

<script setup>
import Dispatch from './Dispatch.vue'
</script>

# Triton 编译器架构与运行时分派

给[第 66.4 节的转置](./layouts.md)分配 1025 个连续的 `f32`，首地址是 16 的倍数。先把数据放进前 1024 个位置，执行一次。接着把同样的数据放进后 1024 个位置，传入 `backing[1:]` 再执行一次。两次视图都是连续的，形状相同，甚至第一个数都相同。转置的答案当然也相同。

但第一次编译得到的 [PTX](../../../../../examples/mlir/research/results/normal.ptx) 有这样一条指令。

```ptx
@%p1 ld.global.v4.b32 { %r3, %r5, %r7, %r9 }, [ %rd1 + 0 ];
```

谓词成立时，一个线程从给定地址一次读四个 32 位数，共 16 字节。[PTX 的自然对齐规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#addresses-as-operands)要求起始地址是访问字节数的整数倍。对第一个视图，读第 0 到 3 项符合条件。对第二个视图，读同样四项就从原始首地址加 4 开始。**第一份可执行代码不能直接接收第二个视图。** 那么编译器凭什么在第一次生成宽加载，第二次又由谁负责改用另一份代码？

## 在编译入口区分三种信息

实验使用 Triton 3.8.0 的普通 Python 内核。要自己运行，请按[实验手册](../../../../../examples/mlir/research/README.md)解压 [MLIR 实验包](../../../../../examples/labs/index.md#mlir)，在 `examples/mlir/research` 运行 `python3 alignment.py`。[分派源码](../../../../../examples/mlir/research/alignment.py)还要导入同目录的 `tiles.py`。

为看清职责分界，我们直接构造 `ASTSource`，编译两个版本，再亲自写选择条件。这样可以精确知道给了编译器哪些承诺。这里只研究这一条入口，不从中推断默认 JIT 会为哪些实参建立缓存。

回到[源程序和编译入口](../../../../../examples/mlir/research/tiles.py)。内核只有一份。下面三种信息在前端走向了不同的地方。

| 来源 | 进入编译器后发生什么 | 启动时还传什么 |
|---|---|---|
| `TRANSPOSE: tl.constexpr` 取真 | 前端选择 `i + 32*j`，另一支不进入这份 TTIR | 不再传转置开关 |
| `valid_cols` 的类型是 `i32` | `j < valid_cols` 保留为比较，结果供 `tt.load` 做掩码 | 传当次有效列数 |
| 输入指针保证 16 字节对齐 | `normal` 给 `%src` 标上 `tt.divisibility = 16`，`fallback` 省略这条属性 | 都传真实地址，调用者要选对版本 |

[前端](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/code_generator.py#L1662)把 Python 表达式变成操作。`tt.addptr` 按所指元素移动，`tt.load` 规定掩码关闭时取这里给定的零。两个版本都要求输出指针按 16 字节对齐。将 [`normal` 的 TTIR](../../../../../examples/mlir/research/results/transpose.ttir) 中输入形参的对齐属性删掉，就与另一份 TTIR 逐字相同。实验在继续比较后端之前先断言这一点。

这里的属性没有生成一次运行时判断。它描述进入这份程序时已经成立的事实。编译器可以在很多地方依赖它。

## 一条形参属性怎样变成线程布局

现在固定一列 $j$。沿 $i$ 增大，输入地址为

$$
p(i,j)=p_0+4(i+32j).
$$

相邻两项相隔 4 字节。再把行号写成 $i=4q$，每组四项的起点为 $p_0+16q+128j$。只要知道 $p_0$ 是 16 的倍数，就同时知道**每一组**都对齐。去掉入口承诺，连续性仍然成立，却推不出这一结论。

这正是第 66 章前半部分拆开讨论的两类知识。[`LoadOp::getEffects`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/IR/Ops.cpp#L19-L26) 通过 MLIR 的效果接口报告一次全局内存读。需要检查读写次序的通用变换能利用这一点。它答不出哪些指针连续、连续段的起点有多大对齐。[`AxisInfo`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp) 沿着值的定义和使用传播这些领域事实。通用接口和专用分析可以同时描述一条操作，各有自己的使用者。

[`getNumElementsPerThread`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L162-L200) 把可整除的字节数换算成元素数，再与连续长度、每次 128 位的限制一起取小。对这里的 `f32`，16 字节可容纳 4 项，128 位也恰好是 4 项。缺少入口保证时，当前分析只能支持按单项读。这个数是给[布局选择](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp)的依据。后者还要考虑同方向的其他访问和整个线程块的分工。

| 观察位置 | [`normal`](../../../../../examples/mlir/research/results/normal.ttgir) | [`fallback`](../../../../../examples/mlir/research/results/fallback.ttgir) |
|---|---|---|
| 读布局的 `sizePerThread` | `[4,1]` | `[1,1]` |
| 一个 warp 沿两轴排列的线程数 | `[8,4]` | `[32,1]` |
| 写布局的 `sizePerThread` | `[1,4]` | `[1,4]` |
| PTX 中全局加载的静态指令 | 两条四项加载 | 八条单项加载 |

两边都有 128 个线程，每线程仍负责 $1024/128=8$ 项。表里数的是 PTX 文本中的指令。启动后，每个线程究竟发起哪几次读还要看谓词。输出地址和对齐承诺没有变，写端都保留两条四项存储。

**同一个数也会换一个线程来读。** 取有效列数 3，回看第 66.4 节的 `dst[34]`。它来自 `src[65]`，对应 $(i,j)=(1,2)$。在 `normal` 中是 warp 0 的 lane 16 读入。在 `fallback` 中，一个 warp 的 32 个 lane 刚好分完一列。前四列各给一个 warp，接着每四列重复一次。所以第 2 列归 warp 2，第 1 行归 lane 1。两版最后都交给 warp 0 的 lane 8 写出，通用版的这一项还得跨 warp 传递。

现在可以解释[上一节的管线次序](./pipelines.md)。在展开为机器指令之前，编译器还能同时看见整个指针张量、沿轴的连续性和目标线程数，适合选择布局。分布定下来以后，[NVIDIA 加载降级](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L125-L160)还要核对掩码。在同一列里连续取四行，`j < valid_cols` 对这四项同真同假，可以共用一个谓词。若掩码改为限制有效**行**，同组里可能有开有关。仅凭首地址对齐，再也推不出这一组可以共用一次带谓词的宽读。

## 谁保证每次启动都符合编译时的前提

[`fallback` 的 PTX](../../../../../examples/mlir/research/results/fallback.ptx) 里可以逐条数出八次单项加载。它同样能读对齐输入。于是我们可以让两份代码同时存在，调用时再选。

```python
# 输出及两份输入的类型、大小和存储由实验固定。
kernel = wide if src.data_ptr() % 16 == 0 else base
kernel[(1, 1, 1)](src, dst, cols)
```

这里的 `kernel` 已经是编译产物。[`CompiledKernel`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/compiler.py#L448-L516) 在首次使用时准备启动器和设备函数。调用时取当前流，连同网格、函数句柄、元数据与实参交给 [CUDA 启动器](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.py#L290-L336)。这次只启动一个线程块，四个 warp，动态共享内存为 4096 字节。若在 PTX 入口数出五个参数，末尾两个是[启动器附加的工作区指针](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.c#L1464-L1508)，与源码里的 `TRANSPOSE` 无关。

<Dispatch />

[设备记录](../../../../../examples/mlir/research/results/alignment.txt)包含三组实调。首地址对齐时分别走自动选择和强制使用通用版，偏移一项时只用通用版。每组把有效列数从 0 取到 32，每次核对全部 1024 个结果和输入。特意让对齐输入也跑通用版，才能在**同一个地址和同一份数据**上直接比较两份代码。没有让不合约的地址试跑宽加载。

回到第二次调用。若修改入口属性却不修改调用约束，失误发生在编译器和调用者之间。若只改 `valid_cols` 就得到错误的第 34 项，先查比较、掩码和填充值。若代码都正确，却想知道多一次布局交换是否划算，还要固定入口条件去[单独改变优化管线](./experiment.md)。把问题定位到具体的交界处，也就知道哪两份证据应该放在一起看。
