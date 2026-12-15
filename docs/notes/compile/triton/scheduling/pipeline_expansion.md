---
order: 50
title: 流水展开、尾部与等待
---

# 流水展开、尾部与等待

调度为原循环中的操作指定了阶段和执行次序。流水展开要将这份安排变成一个新程序：同一个循环体里，某些操作处理当前块，另一些处理未来块。原来的 SSA 值只描述同一原始迭代，编译器还必须区分不同迭代产生的版本。

流水展开要同时改变**操作所在的迭代位置与 SSA 值的连接**：起步先生成未来要用的数据；稳态循环取出正确版本并准备下一批；最后停止有效预取，完成剩余计算和等待。零次循环、单轮循环和最后几个输入块都必须满足原程序的语义。

## 1. 从带阶段的循环到可执行结构

### 1.1 从阶段坐标恢复原始迭代

设最大阶段为 S，某操作的阶段为 s，主循环当前推进到第 k 步。让最后阶段处理原来的第 k 轮，则阶段 s 的操作应处理：

```text
t = k + (S − s)
```

原归纳变量从 lower 开始、步长为 step 时，该操作实际使用 `lower + t*step`。早阶段负责更远的未来迭代，晚阶段消费此前准备的迭代；同一步内再按调度给出的操作顺序执行。

变换需要保留三条关系：每个有效原始操作实例仍执行所需的一次；每个使用连接到同一原始迭代要求的定义，或原程序规定的跨轮定义；带效果的操作只在原来允许的迭代和元素范围内发生。只保持结果类型与循环次数，无法保证这些关系。

### 1.2 跨阶段值成为版本队列

若一个值在阶段 s 产生，同一原始迭代的消费者位于阶段 u，且 u>s，那么该值要等待 `Δ=u-s` 次推进才被消费。按上一节的坐标，消费者当前处理的原始轮次为 `j=k+S-u`，生产者则正在生成 `j+Δ`。在简单的每轮一生产、一消费情形中，需要保存 Δ 个跨轮版本：

```text
循环入口：v[j]、v[j+1]、…、v[j+Δ-1]
本轮：    消费 v[j]，生成 v[j+Δ]
循环出口：v[j+1]、…、v[j+Δ]
```

这类似一个移位队列，`iter_args` 与 `yield` 完成队首交付和新版本入队。多个消费者共享同一值时，需要覆盖最远的使用阶段。原本就存在的循环递推还要按其初值和 yield 关系单独连接。源码用 `getDefiningOpAndDistance` 与跨阶段活跃信息区分这些情况。

保存的可以是数据，也可以是指向 shared 数据完成事件的 token。token 的版本数、shared 的轮转槽数和最终物理寄存器数各由自己的约束决定；前两者共同确保读到正确轮次的数据，寄存器数量再由目标工具链落实。

### 1.3 起步与收尾怎样保持执行域

主循环第一次就要消费此前生成的版本，所以起步代码先填入队列；接近最后一轮时，未来操作的迭代编号会越界，必须停止其有效工作。常见组织有两种：

| 组织 | 怎样收尾 | 主要取舍 |
|---|---|---|
| 单独剥离 epilogue | 缩短稳态循环，另外生成剩余消费步骤 | 稳态条件较少，增加代码版本与短循环处理 |
| 在统一循环中加谓词 | 保持最后阶段的循环范围，关闭越界的提前工作 | 动态和短循环结构统一，保留谓词与可能无有效数据的协议步骤 |

对于有 T 轮的原程序，阶段 s 的有效迭代满足 `0≤k+S-s<T`。起步与主循环分别落实这项条件，块内元素 mask 还要继续保留。异步操作被屏蔽有效读取时，commit/token 等协议步骤仍可能需要执行，才能维持等待对象的一致性。

### 1.4 三阶段矩阵循环采用哪种组织

[多缓冲章节](../memory/buffering.md)的三阶段矩阵例子，已有 A/B 各两个 shared 槽，写入和读取索引分别维护。缓冲构造后的循环仍描述一个原始迭代：

```text
stage 0：copy A(t)、copy B(t)、各自 commit
stage 2：wait → local_load A(t)/B(t) → dot(t)
```

输入是带 stage/cluster 的[buffered.mlir](../../../../../examples/triton/results/software_pipeline/stages3/buffered.mlir)，展开后是[expanded.mlir](../../../../../examples/triton/results/software_pipeline/stages3/expanded.mlir)。后者有以下结构：

```text
起步：准备块 0、1；分别保留 A/B 的提交 token
循环 t = 0…T-1：
    等待并读取块 t，更新 acc
    在刚读完的槽准备块 t+2，条件为 t+2<T
    轮转槽索引与 token
退出：排空剩余异步复制，释放输入槽，写回 acc
```

T 是原循环的 `tiles_count`。最后两轮通过谓词关闭未来输入的有效加载，继续执行当前块的 dot。因此这个实现用一个统一的循环承载稳态和收尾。

[SoftwarePipeliner.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp)配置展开器时，启用动态循环支持，设置 `peelEpilogue=false`，并用 `wrapInMaskOp` 为提前执行的操作生成谓词。后续清理将这些谓词落实到复制 mask 等操作上。

## 2. 起步：每个提前迭代都有自己的有效条件

### 2.1 第一块的复制

原循环的上界 `%arg3` 为 T。起步准备第 0 块之前，实际 IR 先检查 `T>0`：

```mlir
%12 = arith.cmpi sgt, %arg3, %c0_i32 : i32
%13 = tt.addptr %6, %9 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
%14 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
%15 = tt.splat %12 : i1 -> tensor<32x32xi1, #blocked>
%16 = ttg.async_copy_global_to_local %13, %14 mask %15 {contiguity = 8 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
%17 = ttg.async_commit_group tokens %16
```

`%13` 是 A 第 0 块的 global 地址，`%14` 是 A 的 slot 0 视图。标量条件 `%12` 被扩展成整块 mask `%15`；T=0 时，这批复制没有有效 global 读取。B 第 0 块使用同一个条件，提交 token 为 `%24`。

第二块采用 `T>1`，写入 slot 1。两份 A token 为 `%17、%34`，两份 B token 为 `%24、%42`。即使循环不足两轮，起步代码也能通过各自条件保持安全。

### 2.2 展开器怎样取得这些版本

[PipelineExpander.cpp 的 `emitPrologue`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/PipelineExpander.cpp#L296)维护 `valueMapping`：同一个原始 SSA 值对应多个迭代版本。对提前的第 i 轮，它先构造 `iv=lower+i*step`，再检查 `iv<upper`。复制操作时，根据 `i-stage(op)` 取出该操作应该使用的输入版本：

```cpp
auto it = valueMapping.find(newOperand->get());
if (it != valueMapping.end()) {
  Value replacement = it->second[i - stages[op]];
  newOperand->set(replacement);
}
```

原来只有一条 commit 的定义，现在可以产生“第 0 块的提交”“第 1 块的提交”。这些是不同的 SSA 值，随后分别成为主循环的初始参数。

这一步也处理原有循环携带状态的初值。如果起步阶段的某项更新被谓词关闭，而该状态最终会作为循环结果返回，展开器用 select 保留此前的有效值。矩阵主例的 dot 在最后阶段，起步不执行 dot，acc 因而仍从零矩阵开始。

## 3. 主循环：把当前块与未来块分开连接

### 3.1 七个携带值各负责什么

缓冲构造时已有 acc、写索引、读索引三个状态。展开后新增四个提交 token，形成七个 `iter_args`：

| 循环体参数 | 起始值 | 循环 t 开始时的含义 |
|---|---|---|
| `%arg5` | 零矩阵 | 之前各块的累加结果 |
| `%arg6` | 1 | 最近一次写槽索引 |
| `%arg7` | -1 | 最近一次读槽索引 |
| `%arg8` | `%17` | A[t] 的提交 token |
| `%arg9` | `%34` | A[t+1] 的提交 token |
| `%arg10` | `%24` | B[t] 的提交 token |
| `%arg11` | `%42` | B[t+1] 的提交 token |

两个索引在使用前递增并对 2 取模。第一轮读索引从 -1 变成 0；写索引从 1 绕回 0。它们选中同一个物理槽，但执行次序是先读旧块，再写未来块。

### 3.2 消费者使用的是当前版本

[展开后的实际片段](../../../../../examples/triton/results/software_pipeline/stages3/expanded.mlir)等待当前 A/B token，再读取当前槽 `%60`：

```mlir
%61 = ttg.async_wait %arg8, %arg10 {num = 2 : i32}
%62 = ttg.memdesc_index %10[%60] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
%63 = ttg.local_load %62 token %61 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
%64 = ttg.memdesc_index %11[%60] : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
%65 = ttg.local_load %64 token %61 : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
%66 = tt.dot %63, %65, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
```

`%63、%65` 是当前块的两个矩阵片段，`%arg5` 是旧 acc，`%66` 是新 acc。它们的相对轮次由循环参数保证。

在创建新循环时，`analyzeCrossStageValues` 找出跨阶段使用的值；`createKernelLoop` 按定义到最后使用的阶段距离，为它们准备足够的参数版本。clone 消费者时，代码按“原值、相隔阶段数”查对应参数：

```cpp
auto remap = loopArgMap.find(
    std::make_pair(operand->get(), useStage - stageDef->second));
assert(remap != loopArgMap.end());
nestedNewOp->setOperand(operand->getOperandNumber(),
                        newForOp.getRegionIterArgs()[remap->second]);
```

这里处理的就是版本选择。类型相同的两个 token 可以代表不同轮次，必须按产生轮次连接。

### 3.3 生产者使用偏移后的循环下标

stage 0 的原操作在主循环中使用 `t+(maxStage-0)`。本例 maxStage=2、step=1，所以 future tile 为 t+2。实际地址生成从这两条开始：

```mlir
%70 = arith.addi %arg4, %c2_i32 : i32
%71 = arith.muli %70, %c32_i32 : i32
```

`%arg4` 是主循环的 t，`%71` 是未来 K 块的起点。源码在 clone 时，对循环归纳变量单独加上 `(maxStage-stage(op))*step`，而其他输入按前面的版本映射处理。

新的 A/B 复制分别产生 token `%82、%90`。循环结尾保留新 acc，更新索引，并把 token 队列向前移动：

```mlir
scf.yield %66, %69, %60, %arg9, %82, %arg11, %90 : tensor<32x32xf32, #mma>, i32, i32, !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
```

A 的“下一块” `%arg9` 成为下轮的“当前块”，新提交 `%82` 成为下轮的“下一块”；B 同样移动。矩阵数据放在 shared 槽中，token 队列记录相应的完成关系。

## 4. 最后几轮怎样停止预取

### 4.1 统一循环中的未来条件

主循环仍执行 T 次，最后阶段的 dot 每次都对应一个有效原始迭代。提前两轮的复制需要额外条件 `t+2<T`。实际 IR 写成：

```mlir
%56 = arith.subi %arg3, %c2_i32 : i32
%57 = arith.cmpi slt, %arg4, %56 : i32
```

随后 `%57` 被扩展为 `%80`，用于未来 A/B 复制的 mask。T=5 时，主循环的行为是：

| t | 消费的块 | 未来块编号 | 未来读取条件 | 新的有效读取 |
|---:|---:|---:|---|---|
| 0 | 0 | 2 | 0<3 | A/B[2] |
| 1 | 1 | 3 | 1<3 | A/B[3] |
| 2 | 2 | 4 | 2<3 | A/B[4] |
| 3 | 3 | 5 | 3<3 为假 | 无 |
| 4 | 4 | 6 | 4<3 为假 | 无 |

最后两轮继续计算，未来 global 读取关闭。代码中的复制、提交和 token 传递仍可保留，以维持统一的流水协议。

### 4.2 零次、单轮与两轮

边界情况直接从起步谓词和循环上界推导：

| T | 起步有效读取 | 主循环 dot | 结果 |
|---:|---|---|---|
| 0 | 无 | 无 | 零矩阵初值 |
| 1 | A/B[0] | 只计算块 0 | 第一块乘积 |
| 2 | A/B[0]、A/B[1] | 块 0、1 | 两块乘积之和 |

因此起步代码可以在循环外存在，同时保护原来的零次语义。只在最终 store 上加 mask 无法保护这些提前的读取；每一批提前操作都需要自己的迭代有效条件。

输入尾块还有另一层条件：实验 K=65 时 T=3，最后一块作为迭代是有效的，但逻辑上只有一个 K 元素有效。本实验用已分配的补零区表示其余元素。一般有元素 mask 的 kernel，需要把块内有效性与这份迭代有效性共同落实到 load。

## 5. 等待数字怎样沿 token 算出来

### 5.1 从保守等待到允许未来组继续执行

缓冲构造的每条 wait 初始为 `num=0`。展开完成后，已经可以看到交错后的 commit 顺序，[`updateWaits`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp#L135)沿 token 的来源重新计算等待数。

在第一次消费前，提交顺序为：

```text
A0 → B0 → A1 → B1 → wait(A0,B0)
```

A0 之后有三个更新的组，B0 之后有两个。为了让两者都完成，wait 采用两条路径中的较小值 2：允许最后两个组仍在途，A0/B0 必须完成。这就是 `%61` 的 `num=2`。

### 5.2 初值与回边都要检查

后续 token 由循环参数传入，编译器需要同时检查起步传入和上一轮 yield 两种来源。`minNumInterleavedCommitOps` 遇到循环参数时，分别追踪这两条路径：

```cpp
Value incomingVal = forOp.getInitArgs()[arg.getArgNumber() - 1];
int min1 = minOverHistories(incomingVal, forOp, thisHistorySum);

// get the value assigned to the argument coming from the previous
// iteration
Operation *yieldOp = block->getTerminator();
Value prevVal = yieldOp->getOperand(arg.getArgNumber() - 1);
int min2 = minOverHistories(prevVal, yieldOp, thisHistorySum);
return std::min(std::min(min1, min2), minCommitNumber);
```

在每条路径上，它统计目标 commit 之后、wait 之前出现的提交组；遇到多个 token 继续取最小值。找不到可追踪的来源时使用 0，确保不会放过尚未完成的目标组。

同一算法得到二阶段主例的 wait 0、三阶段的 wait 2、四阶段的 wait 4。这些数来自每轮 A/B 两次 commit 与实际交错顺序；改变提交组织后应重新计算。

### 5.3 循环结束后的排空

循环退出还会执行一个没有 token 操作数的 wait，原生结果为：

```mlir
%44 = ttg.async_wait {num = 0 : i32}
ttg.local_dealloc %11 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
ttg.local_dealloc %10 : !ttg.memdesc<2x32x32xf16, #shared, #smem, mutable>
```

这个等待排空复制队列，输入槽结束生命周期，后面的输出布局转换可以复用对应 shared 区域。lowering 再把异步操作和共享依赖变为目标 wait 与屏障；其片上可见性要求见[多缓冲的等待协议](../memory/buffering.md#_5-等待复制与允许覆盖)。

## 6. 单独检查展开结果

[check_expansion.py](../../../../../examples/triton/software_pipeline/check_expansion.py)直接把保存的 `expanded.mlir` 作为 TTGIR 输入，继续生成 LLVM/PTX 并执行。这样检查的是这份展开结果，不需要先经过后面额外的 TTGIR prefetch 优化。

四种阶段配置各检查 20 组矩阵，包含 K=0、1、31、32、33、64、65、128、255、256，每个 K 两组输入。共 80 组与 FP64 参考一致，输出哨兵保持。对应[结果记录](../../../../../examples/triton/results/software_pipeline/expansion/report.json)与完整后端的另一组 80 次检查分别保存。

完整后端还会继续优化片段预取，最终 `ttgir.mlir` 可能携带更多片段与 token。理解当前展开时，以 `expanded.mlir` 的七个参数为对象；随后再用真实 Pass 差异解释新增状态。

## 7. 练习

1. 对三阶段的 `expanded.mlir`，把 T 依次取 0、1、2、5，列出每轮有效读取的块编号与 dot 消费编号。用[统一入口](../../../../../examples/triton/software_pipeline/README.md)中的 `check_expansion.py --stages 3 --check` 核对边界数值。
2. 对四阶段结果，预测起步要准备几块、每种输入要携带几个 token，以及稳态未来地址偏移。再查看对应的 `iter_args`、复制地址与 wait。
3. 推演题：若三阶段循环的未来地址从 t+2 改成 t+1，而槽轮转和 token 传递保持原样，取 T=5，指出哪一轮开始读到错误的块。解释为什么仅检查 tensor 类型与槽索引范围发现不了这处错误。

## 验证范围与衔接

源码固定为 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`，运行目标 sm_89。原生展开与完整后端分别保存，GPU 验证覆盖上述 80 组展开快照；本篇没有性能测量。其他目标可采用不同的 epilogue 与异步矩阵等待协议，本文的七状态结构对应这份同步 MMA 主例。

流水引入的输入槽、指针、token 与寄存器片段都会增加存活状态。接下来的[寄存器压力、占用与溢出](../memory/registers.md)将资源报告与具体的值存活区间联系起来，再进入 GEMM 与 Attention 的完整实现。
