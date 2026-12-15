---
order: 50
title: 依赖、屏障与异步完成
---

# 依赖、屏障与异步完成

shared memory 让一个线程能够读取另一个线程写下的值。布局给出了值由谁写、由谁读，分配给出了存放位置；同步则把这些访问安排成正确的先后关系。

一次 shared 交接需要保护两个时刻：**新数据写完之后才能读取，旧数据读完之后才能覆盖。** 后一条关系在空间复用和循环中尤其重要。即使 IR 里的读写顺序正确，不同 warp 也可能走到不同位置，较快的写者需要等待较慢的读者。

Triton 的 Membar 分析取得已分配的地址和操作的读写效果，查找尚未被同步点隔开的冲突访问，在需要的位置插入 `ttg.barrier local`。随后 lowering 将它变为目标屏障指令。异步复制还需要先等待复制组完成，再协调参与线程。

## 1. 同步分析的对象、状态与正确性

### 1.1 需要排序的是实际访问

设一个 shared 区域 S 存放输入数据，之后还要用同一区域存放新数据：

```text
写入 S 的旧值 ──→ 所有消费者读取旧值 ──→ 覆盖 S ──→ 读取新值
             写后读 RAW             读后写 WAR    写后读 RAW
```

第一条边保护数据准备完成，第二条边保护旧数据消费完成。两次写入同一区域还可能需要写后写 WAW 顺序。连续读取之间没有写入覆盖，相应的读读关系不产生这三类冲突。

屏障有执行成本：先到的线程要等待其他参与线程。优化机会包括证明访问区域不相交、利用已有同步点，以及把多个等待后的线程交接合并到同一位置。每一种删除或合并都需要保留实际依赖。

更一般地，把一次访问表示成“访问区域、读写种类、执行者”。两次访问的区域可能相交、至少一方写入，而且由可能独立前进的线程执行时，编译器要为它们建立先后关系。SSA 的定义使用关系只保证值的依赖；两个不同 memdesc 复用同一段 shared 地址时，还会产生额外的存储依赖。

正确性的要求是：每次消费所需的数据已经准备好，覆盖旧数据之前所有需要旧数据的访问已经结束。实现可以通过同线程程序顺序、warp 通信、CTA 屏障或专用异步协议满足要求。同步范围取决于参与者；只涉及一个 warp 的交接与跨 warp 的交接，可以采用不同机制。

### 1.2 用访问历史表示尚未保护的依赖

在一段直线程序中，分析器维护状态 `H=(R,W)`：R 保存自上一个有效同步点以来可能发生的读取，W 保存写入。每项还关联产生访问的操作，供目标后端判断具体操作对。

设当前操作的读写集合为 `r、w`，需要检查三个区域相交关系：

```text
W ⋈ r    或    R ⋈ w    或    W ⋈ w
```

这里 `⋈` 表示存在一对可能重叠的访问区域。没有未保护冲突时，状态更新为 `(R∪r,W∪w)`；遇到覆盖这些访问的同步点时，清除已保护的历史，再记录后面的新访问。

这种表示保留“可能有依赖”的信息。区域未知时将它视为可能重叠，会多保留一些同步；漏掉一次真实重叠则可能读到未完成或已覆盖的数据。更精确的别名、切片和线程分布分析，价值就在于减少前一种保守性。

### 1.3 分支合流与循环回边

两条路径汇合时，后面的操作可能接在任一路径之后，因此历史取并集：

```text
join((R₁, W₁), (R₂, W₂)) = (R₁ ∪ R₂, W₁ ∪ W₂)
```

按集合包含关系比较信息量，空历史是最小状态，并集是最小的共同上界。这就是这里需要的**数据流格**：它说明怎样合并可能性。取交集会丢掉仅发生在某一分支上的写入，使合流后的读取漏掉依赖。

循环头还接收回边：首轮之前的历史来自循环外，后续轮次的历史来自上一轮末尾。只扫描一次循环体，可能尚未看到这条输入。分析器用工作队列反复处理受影响区段，直到输出历史和已插入的同步点稳定。第 4 节会对照真实实现，解释状态合并与屏障插入怎样相互影响。

### 1.4 插在哪里，以及使用多大范围

一种简单策略是在每次交接前都同步；它易于检查，却可能让很多线程为互不相关的访问等待。更精细的策略按区域追踪依赖，在冲突真正出现时插入同步，并复用已有同步点。继续缩小到 warp 或线程，需要证明所有生产者、消费者都在该范围内。

Triton 的普通 shared 路径采用“访问历史 + 冲突检查 + 目标过滤”的做法。它能够复用已有屏障、排除部分不相交切片，但没有穷举所有屏障位置和执行调度来求最小等待时间。下文的三屏障例子展示直线 RAW/WAR 交接；分支和循环随后展示同一状态模型怎样扩展到控制流。

屏障位置还必须满足参与条件。若 CTA 内只有部分线程进入一个含 CTA 屏障的分支，其余线程走别的路径，地址冲突被识别出来也不足以保证程序正确。程序的控制流和同步协议必须使所需线程到达对应同步点；访问分析与这个条件一起约束可用变换。

## 2. 从完整 kernel 看到三个屏障

### 2.1 两种线程布局交换同一份数据

[input.mlir](../../../../../examples/triton/synchronization/input.mlir) 是完整的指针 kernel。每个 program 处理128个 FP32 元素，输入和输出都用 mask 保护尾部。它把输入 x 写入512字节 shared，通过另一布局读取为旧值，然后把 shared 覆盖为7，读出新值；最后分别保存两个输出。

两种线程布局是：

```mlir
#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
```

A布局中，warp编号为w、lane编号为l的线程持有元素 `32w+l`。B布局中，lane l的四个槽持有 `4l+r`，`r=0..3`；128元素已经被一个warp覆盖，其余warp持有副本。

例如元素35由A布局的 **warp1/lane3** 写入；B布局中各warp的 **lane8/槽3** 要读取它。warp0的消费者需要等warp1的生产者写完；下一次覆盖35之前，写者又要等其他warp完成旧值读取。

去掉global指针准备和输出部分，原程序中的shared操作如下：

```mlir
%shared = ttg.local_alloc %v : (tensor<128xf32, #a>) -> !ttg.memdesc<128xf32, #s, #smem, mutable>
%u = ttg.local_load %shared : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
%seven = arith.constant dense<7.0> : tensor<128xf32, #a>
ttg.local_store %seven, %shared : tensor<128xf32, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
%w = ttg.local_load %shared : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
```

`local_alloc %v` 包含初始化写入，所以第一条 `local_load` 已经有一个需要保护的生产者。

### 2.2 实际插入的位置

原生同步分析得到的 [after.mlir](../../../../../examples/triton/results/synchronization/raw_war/after.mlir) 中，printer 将shared引用命名为 `%10`：

```mlir
%10 = ttg.local_alloc %9 {allocation.offset = 0 : i32} : (tensor<128xf32, #blocked>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
ttg.barrier local
%11 = ttg.local_load %10 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
%cst_0 = arith.constant dense<7.000000e+00> : tensor<128xf32, #blocked>
ttg.barrier local
ttg.local_store %cst_0, %10 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
ttg.barrier local
%12 = ttg.local_load %10 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
```

三个屏障分别对应初始化写入→读取旧值、读取旧值→覆盖、覆盖→读取新值。第二个屏障前的常量只是寄存器里的待写值，真正改变shared的是后面的store。

sm_89 的真实 PTX 中，选取shared访存与屏障得到：

```ptx
st.shared::cta.b32 [ %r2 + 0 ], %r3;
bar.sync 	0;
ld.shared.v4.b32 	{%r5, %r6, %r7, %r8}, [%r23];
bar.sync 	0;
st.shared::cta.b32 [ %r2 + 0 ], %r4;
bar.sync 	0;
ld.shared.v4.b32 	{%r9, %r10, %r11, %r12}, [%r23];
```

地址计算及global输出指令保留在[完整PTX](../../../../../examples/triton/results/synchronization/raw_war/kernel.ptx)中。每线程写一个值、按B布局读四个值，和前面的持有关系一致；三条 `bar.sync 0` 实现三个CTA同步点。

## 3. 分析器怎样决定插入位置

### 3.1 从操作效果取得访问区域

[MembarAnalysis::update](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Membar.cpp#L275) 通过 `MemoryEffectOpInterface` 取得操作的Read/Write效果。对效果关联的memdesc，它查询所有可能来源，取得对应分配区间，再建立访问切片。

这样，`local_load`、`local_store` 和初始化分配都成为具体区域上的读写。`AllocationSlice` 还可以利用直接subslice信息排除不相交访问，见[别名与区域分析](./alias_liveness.md)。

分析状态保存自上次同步以来的两组访问：`syncReadSlices` 与 `syncWriteSlices`。这些是编译器记录的访问历史；运行程序没有维护同名集合。

### 3.2 检查RAW、WAR、WAW

[BlockInfo::isIntersected](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Analysis/Membar.h#L131) 的检查顺序如下：

```cpp
return /*RAW*/ isIntersected(syncWriteSlices, other.syncReadSlices,
                             /*lhsIsRead=*/false, /*rhsIsRead=*/true,
                             filter, sliceFilter, allocation) ||
       /*WAR*/
       isIntersected(syncReadSlices, other.syncWriteSlices,
                     /*lhsIsRead=*/true, /*rhsIsRead=*/false, filter,
                     sliceFilter, allocation) ||
       /*WAW*/
       isIntersected(syncWriteSlices, other.syncWriteSlices,
                     /*lhsIsRead=*/false, /*rhsIsRead=*/false, filter,
                     sliceFilter, allocation);
```

`other` 是当前操作的访问。每项先比较区域，再由目标相关filter判断特定操作对是否已具备所需顺序。普通访问冲突时，`update` 在当前操作之前插入屏障并清空历史，然后把当前访问加入新状态。

以S表示本例的shared区间，逐步推演为：

| 当前操作 | 进入时记录 | 判断 | 操作之后记录 |
|---|---|---|---|
| 初始化写S | 空 | 记录写入 | W={S} |
| 读旧值 | W={S} | RAW，先屏障再读 | R={S} |
| 覆盖S | R={S} | WAR，先屏障再写 | W={S} |
| 读新值 | W={S} | RAW，先屏障再读 | R={S} |

`sync()` 清空旧集合，当前操作仍要被记录。这正是连续三次交接都得到保护的原因。

### 3.3 连续读取与已有屏障

删除中间的覆盖store，程序变为“初始化→读→读”。第一次读需要RAW屏障；第二次读只遇到读取历史，分析保留 **1条** 屏障。两个输出都得到x。

若在原程序第一次读取前手动加入 `ttg.barrier local`，分析遇到这个现成同步点会清空历史。第一次读直接通过，整个程序仍是 **3条** 屏障：一条已有，两条补入。

| 变体 | 同步分析后 | PTX中 | 输出 |
|---|---:|---:|---|
| 原程序 | 3 | 3 | x、7 |
| 删除覆盖，只读两次 | 1 | 1 | x、x |
| 第一次读前已有屏障 | 3 | 3 | x、7 |

这组对照展示了依据访问历史保留和复用同步点的过程。

## 4. 分配复用与循环回边

### 4.1 不同buffer使用相同地址

前一篇[分配实验](../memory/allocation.md)让A/C在不同时段共用偏移0。两者是不同的 `local_alloc`，但同步分析得到相同的物理地址范围，于是在“读A→写C”之间加入WAR保护。

因此，依赖判断要使用分配结果。仅按SSA引用比较，会漏掉空间复用引入的交接。

隐式scratch也按类似方式参与。布局转换通常在内部先写shared再读；转换内部的同步保护写读交接，分析还要保护进入转换前的旧使用及转换之后的覆盖。warp内同步转换与CTA同步转换清空的依赖范围不同，具体通信路径见[布局转换篇](../layouts/conversions.md)。

### 4.2 末轮的写入成为下一轮的历史

[loop.mlir](../../../../../examples/triton/synchronization/loop.mlir) 先将x写入S，循环每轮读取S再用y覆盖，返回最后一轮读出的值。原生结果中的循环体为：

```mlir
%1 = scf.for %arg3 = %c0 to %arg2 step %c1 iter_args(%arg4 = %cst) -> (tensor<128xf32, #blocked1>) {
  ttg.barrier local
  %2 = ttg.local_load %0 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
  ttg.barrier local
  ttg.local_store %arg1, %0 : tensor<128xf32, #blocked> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
  scf.yield %2 : tensor<128xf32, #blocked1>
}
```

第一道屏障在首轮保护初始化写入，在后续轮次保护上一轮的覆盖。第二道屏障保护本轮消费完成。静态IR里有两条屏障，执行多轮时它们随循环重复执行。

若在循环外初始化之后先放一道屏障，首轮入口的历史就是空的。只看首轮，循环体第一条 load 前似乎无需屏障；但末尾 store 的历史会沿回边回来，后续轮次仍然需要它。

[loop_backedge.mlir](../../../../../examples/triton/synchronization/loop_backedge.mlir)只增加这道循环外屏障。[原生输出](../../../../../examples/triton/results/synchronization/control_flow/loop_backedge_after.mlir)仍在循环体中保留上述两道屏障，加上循环外的一道，共三条静态屏障。这使“首轮已经同步”与“后续轮仍有 RAW”能够分开观察。

零轮时返回初始全零tensor；一轮时返回x；两轮及以上返回y。这些值由程序的读写顺序决定，屏障负责让参与线程共同遵守该顺序。

### 4.3 分支写入怎样汇合

设分支条件在 CTA 内一致。一条路径将 x 写入 S，另一条将 y 写入 S，汇合后通过另一线程布局读取 S。两条路径互斥，写入之间无需排序；汇合后的读取需要等待所选路径的生产者。

[branch.mlir](../../../../../examples/triton/synchronization/branch.mlir)经过原生分析后，[输出](../../../../../examples/triton/results/synchronization/control_flow/branch_after.mlir)的关键顺序为：

```text
if cond: 写入 x 到 S
else:    写入 y 到 S
         ↓ 两条写历史取并集
CTA 屏障
读取 S
```

实际结果只有一道屏障，位于 `scf.if` 之后。状态中可以同时保存两条 store 的来源，而运行时只执行其中一条。保守合并记录的是可能经过的路径。

### 4.4 工作队列怎样处理会改变程序的分析

[MembarOrFenceAnalysis::resolve](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Membar.cpp#L104)将普通 block 和嵌套 region 划成 **virtual block**：从区段入口开始，扫描到终结操作或 region 分支。`visitTerminator` 取得后继，包括循环体、循环后的位置和回边。

每次扫描从保存的输入历史开始，`update` 检查访问并可能插入屏障。输出改变时，关键交接是：

```cpp
outputBlockInfoMap[block] = inputBlockInfo;
// Update the successors
for (VirtualBlock successor : successors) {
  inputBlockInfoMap[successor].join(outputBlockInfoMap[block]);
  blockList.emplace_back(successor);
}
```

后继输入使用 `join` 累积可能的历史，当前输出则被重新计算的结果覆盖。这一区别有实际原因：输入历史增加，可能触发一道新屏障；屏障会清掉前面的历史，因此输出反而可能变少。源码也明确注明传递函数并非单调，不能把整个过程直接当成固定程序上的单调数据流求解。

这里能够稳定下来的依据来自两部分：有限程序中的访问来源决定了可积累的信息；插入的屏障保留下来，后续扫描会在该位置清空相应历史。当输入和同步位置稳定后，重新扫描得到相同输出，工作队列便停止向后传播。这个过程构造安全的保守安排，并不承诺得到屏障最少的程序。

## 5. 异步复制：先等完成，再交给其他线程

异步交接包含两个可以分别检查的条件。第一，负责搬运或计算的引擎已经完成对目标数据的访问；第二，消费者线程与生产者之间建立了匹配范围的顺序。一个线程发出了异步请求，说明工作已经提交；消费者能够读取它，还需要完成证据与线程交接。

在 `cp.async` 路径中，wait 提供该线程复制组的完成保证，随后 CTA 屏障组织跨线程消费。TMA/WGMMA 可以把完成通知接到不同的 barrier 或 group 上，但仍要逐项说明“哪个工作完成了、谁可以依赖这个完成、旧槽什么时候可覆盖”。这样可以沿同一组问题理解不同指令协议。

### 5.1 commit、wait与CTA屏障

普通初始化写入由线程执行。把它换成 `async_copy_global_to_local` 后，复制请求发出时线程可以继续前进。需要先把请求提交为复制组，再等待所需组完成。

异步变体的实际IR片段如下：

```mlir
%9 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
%10 = ttg.async_copy_global_to_local %8, %9 mask %6 other %cst : tensor<128x!tt.ptr<f32>, #blocked> -> <128xf32, #shared, #smem, mutable>
%11 = ttg.async_commit_group
%12 = ttg.async_wait {num = 0 : i32}
ttg.barrier local
%13 = ttg.local_load %9 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
```

`async_commit_group` 关闭当前提交的一组请求；`async_wait num=0` 等待当前线程此前提交的复制组全部完成。之后的CTA屏障让消费者能够依赖其他线程也已经完成等待。

PTX相应部分为：

```ptx
cp.async.ca.shared.global [ %r1 + 0 ], [ %rd1 + 0 ], 0x4, %r2;
cp.async.commit_group;
cp.async.wait_group 	0;
bar.sync 	0;
ld.shared.v4.b32 	{%r4, %r5, %r6, %r7}, [%r22];
```

这段包含每线程复制、线程自己的复制组等待，以及CTA范围的交接。`cp.async.wait_group N` 允许最多N个较新的组尚未完成；N为0时等待全部已有组。[PTX语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group)

降低中，[AsyncWaitOpConversion](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L1807) 将num传给NVVM的wait-group操作；CTA屏障则经过单独的Barrier转换。两项工作有各自的指令来源。

### 5.2 两个wait共用一个线程交接点

如果程序连续写了 `wait num=1` 和 `wait num=0`，在两者之间没有访存，线程交接可以放在后一个wait之后。原生结果是：

```mlir
%12 = ttg.async_wait {num = 1 : i32}
%13 = ttg.async_wait {num = 0 : i32}
ttg.barrier local
%14 = ttg.local_load %9 : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #blocked1>
```

[Membar.cpp 的 hasSyncPointBeforeMemoryEffect](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Membar.cpp#L261) 从当前wait向后查找：

```cpp
for (Operation *next = op->getNextNode(); next; next = next->getNextNode()) {
  if (containsLocalBarrier(next) ||
      next->hasTrait<mlir::OpTrait::MemWaitOpTrait>())
    return true;

  if (isa<RegionBranchOpInterface>(next) || !isMemoryEffectFree(next))
    return false;
}
```

后面直接出现另一个wait或已有屏障，就把交接留给后面的同步点；遇到访存效果或嵌套控制流，则在当前wait之后安排屏障。普通整数加法没有内存效果，查找可以越过它。

实验把一条global load放在两个wait之间，当前实现会保留两道交接屏障。整个kernel的屏障数由3变为4；改放整数加法，则仍为3。这里采用的是按操作效果停止扫描的规则，global load也会使它停止。

### 5.3 异步完成与后续覆盖

复制完成之后，S还会被其他线程读取。第一次读取与随后覆盖之间的WAR屏障仍然需要保留。wait解决数据到达，后面的屏障分别保护交接和消费完成。

双缓冲把S扩展为两个交替使用的槽位。每个槽仍要满足“生产完成→消费→可以覆盖”的顺序；槽位轮换与跨迭代等待在[数据搬运与多缓冲协议](../memory/buffering.md)继续展开。

## 6. 实验结果与局部修改

[观察入口](../../../../../examples/triton/synchronization/README.md) 提供六组完整kernel和循环分析。实际在RTX 4060 Laptop上检查长度1、17、128、129、257，每组比较两个输出，并检查尾部16个哨兵元素；六组共30项全部通过。原生IR、LLVM/PTX和结果保存在[结果目录](../../../../../examples/triton/results/synchronization/report.json)。

1. 使用 `--separate-with arithmetic`，预测两次wait之间换成整数加法后，`separated_waits` 的屏障位置和数量，再核对 `after.mlir`。从上面的扫描函数说明原因。
2. 在输入中将B布局的 `sizePerThread` 改为 `[1]`，使两端采用相同线程分布。对照原生屏障和GPU结果，再读 [NVIDIA::canSkipBarSync](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/TritonGPUToLLVM.cpp#L296)：当前filter是否检查了普通load/store的逐线程索引？使用 `--input` 和独立 `--out` 保存修改结果。
3. 对照 `loop_backedge.mlir`，说明循环外的一道屏障为何不能承担循环体第一道屏障的全部工作。使用 `python examples/triton/synchronization/observe_control_flow.py` 核对静态结果；该脚本只调用原生分析，无需 GPU。

## 7. 同步的范围

以上CTA交接针对单个program内部的shared使用。不同program之间的全局协作，需要kernel边界或匹配作用域的通信协议。CTA屏障要求参与线程满足相应的到达条件，发散控制流中的屏障需要单独检查。

本篇对应Triton 3.8.0的普通shared与sm_89 `cp.async` 路径。相同线程分布可能在语义上允许更细的优化，但当前NVIDIA Membar filter主要处理特定barrier/TMA操作对；具体保留结果以实际分析为准。循环案例只有原生静态分析证据，六组指针kernel另有设备数值验证，均未测量性能。

TMA、WGMMA等路径还涉及异步proxy与特定完成对象。普通shared写交给另一类引擎读取时，需要按指令契约建立顺序；`fence.proxy`、完成通知和槽位释放分别处理相应关系。目标相关插入见 [ProxyFenceInsertion.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonNvidiaGPU/Transforms/ProxyFenceInsertion.cpp)，这些协议在现代后端与流水章节展开。
