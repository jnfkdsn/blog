---
order: 20
title: Hopper 与 Blackwell 的矩阵流水
---

# Hopper 与 Blackwell 的矩阵流水

矩阵编译已经确定一个 CTA 计算哪块输出、每轮沿 K 轴前进多少。接下来，硬件矩阵指令会决定另一组问题：A/B 从哪里读取，部分和放在哪里，计算结束后谁可以使用结果。

**Hopper 的 WGMMA 将四个 warp 组织为矩阵计算单元，累加值分布在这些线程的寄存器里；Blackwell SM100 的 tcgen05 路径把累加值放进 Tensor Memory（TMEM）。** 两条路径都需要让搬运、计算和消费按依赖交接。存储位置的变化也为编译器带来新的优化：部分和可以跨 K 轮保留在 TMEM，普通线程只在后处理时取回。

本章沿同一份 GEMM 追踪指令选择、累加器改写和流水。首先看硬件契约如何进入 IR，然后看一个真正改变循环内数据传递的 Pass。

## 1. 矩阵指令改变了哪些交接

### 1.1 输入、部分和与使用者

一轮矩阵乘执行 `C ← A_tile × B_tile + C`。A/B 可以准备好后交给矩阵单元，C 则必须保留到下一轮或最终输出。

| 路径 | 本例 A/B 的供数方式 | 部分和 C | 普通线程使用新 C 的时点 |
|---|---|---|---|
| MMA v2 | shared 取回寄存器片段，作为 MMA 参数 | 线程寄存器 | 同步 MMA 产生结果后 |
| Hopper WGMMA | shared 中的矩阵，由描述符定位 | 四个 warp 的寄存器片段 | 等待依赖的 WGMMA group 完成后 |
| SM100 tcgen05 | shared 中的矩阵，由描述符定位 | TMEM 中的累加块 | MMA 完成，再用 TMEM load 取回 |

WGMMA 的一个 warp-group 由四个连续 warp 组成。当前 64×64 FP32 输出包含4096个值，分布到128个线程，平均每线程32个累加值。shared 描述符使矩阵单元能直接消费指定布局的输入，减少了向普通寄存器供给矩阵片段的工作；寄存器里的部分和仍占用资源。[WGMMA 的指令契约](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions)说明这种协作与异步完成方式。

SM100 将累加块独立存放到 TMEM。编译器除了安排 shared，还要安排 TMEM 的容量、地址、活跃区间，以及 TMEM 与线程局部值之间的传递。

### 1.2 两类完成事件

```mermaid
flowchart LR
    G[Global 中的 A/B] -->|TMA| S[Shared 输入槽]
    S -->|输入完成事件| M[矩阵操作]
    M --> H[Hopper 寄存器累加器]
    M --> B[SM100 TMEM 累加器]
    H -->|WGMMA wait| E[后处理与输出]
    B -->|MMA 完成后 TMEM load| E
    M -->|输入消费完成| R[允许复用 Shared 槽]
```

输入完成事件保证矩阵操作能够读取 tile；矩阵完成事件保证新部分和可用，也确定输入槽何时可以被覆盖。流水通过错开这些事件，让下一块搬运与当前计算重叠。每次等待保护的是某批数据和某次使用。

## 2. 同一个 Dot 怎样选择不同实现

### 2.1 编译输入

完整[实验程序](../../../../../examples/triton/modern_matrix/observe.py)计算 `A[64,128] × B[128,64]`，每轮读取 K 轴的32个元素，使用FP16输入、FP32累加：

```python
    ad=tl.make_tensor_descriptor(a,[BM,K],[K,1],[BM,32])
    bd=tl.make_tensor_descriptor(b,[K,BN],[BN,1],[32,BN])
    acc=tl.full((BM,BN),0,tl.float32)
    for k in range(0,K,32):
        av=ad.load([0,k]);bv=bd.load([k,0])
        acc=tl.dot(av,bv,acc)
```

观察版本取 `BM=BN=64、K=128、num_warps=4`；实验还提供循环内缩放开关，默认关闭。前端表达了四轮累加，后端负责选择每轮的目标指令。

### 2.2 先选候选，再检查 Dot 的形状和类型

[`getMMAVersionSafe`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L43)按目标建立有序候选列表，再逐个调用 `supportMMA`。固定版本的几个分支为：

| capability | 候选顺序 | 当前 FP16 64×64 Dot 的结果 |
|---|---|---|
| 89 | v2 | `tt.dot`，MMA v2 encoding |
| 90 | v3、v2 | `ttng.warp_group_dot` |
| 100 | v5、v2 | `ttng.tc_gen5_mma` |
| 120 | v2 | `tt.dot`，MMA v2 encoding |

SM100 的 v5 候选还受整数类型等条件限制。对当前FP16程序，相关 [`supportMMA`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1165)检查包括：二维结果、4或8个warp、K不小于目标原生粒度，以及每CTA的M/N分别满足64/8的倍数要求。

因此 `BM=32` 时，SM100也会退回v2。架构提供候选，具体运算决定哪条规则可以使用。sm_120的单独分支也说明，课程里的“Blackwell TMEM路径”对应SM100类目标；读源码时应保留具体capability。

### 2.3 Operand 改写把硬件存储要求带入 IR

`getSharedMemoryMMAOperand` 从输入值取得形状、内存顺序和类型，构造 `NVMMASharedEncoding` 与 local allocation。当前 A 为64×32 FP16，每行64B；B为32×64 FP16，每行128B，分别得到64B和128B swizzle。

[`BlockedToMMA`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L541)把Hopper结果转换为MMA v3线程布局，再创建 `warp_group_dot`。[Pass后IR](../../../../../examples/triton/results/modern_matrix/sm90_s1/mma.mlir)包含：

```mlir
      %19 = ttng.warp_group_dot %15, %17, %18 {inputPrecision = 0 : i32} : !ttg.memdesc<64x32xf16, #shared, #smem> * !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<64x64xf32, #mma>
```

`%15/%17` 是shared输入，`%18`是已有部分和；结果类型仍是分布在线程上的tensor。后续descriptor布局传播会把输入搬运的shared排列与这里的矩阵消费要求对齐。

## 3. Hopper：Shared 供数与寄存器累加

### 3.1 从逻辑 Dot 到两条 WGMMA

当前每轮K=32，而实际指令为 `wgmma.mma_async...m64n64k16`。后端沿K拆成两条矩阵指令，更新同一组累加寄存器。`WGMMA.cpp`根据指令形状遍历M/N/K片段，构造shared描述符，打包累加值，生成矩阵操作，再提交group。

[完整PTX](../../../../../examples/triton/results/modern_matrix/sm90_s1/kernel.ptx)中，每条WGMMA有32个累加寄存器操作数；两个shared描述符定位A/B。它们对应一轮的两个K=16片段，下一轮继续更新同一个64×64逻辑部分和。

### 3.2 一阶段程序的两个等待

一阶段版本先分别等待A/B的TMA，随后执行矩阵操作并等待其完成。[实际TTGIR](../../../../../examples/triton/results/modern_matrix/sm90_s1/ttgir.mlir)的矩阵交接为：

```mlir
      %20 = ttng.warp_group_dot %16, %18, %arg4 {inputPrecision = 0 : i32, isAsync = true} : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> * !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> tensor<64x64xf32, #mma>
      %21:3 = ttng.warp_group_dot_wait %20, %16, %18 {pendings = 0 : i32} : tensor<64x64xf32, #mma>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
      scf.yield %21#0 : tensor<64x64xf32, #mma>
```

wait同时携带结果与两个shared对象，保留它们和异步计算的依赖。`pendings=0`等待已提交组全部完成，yield把已可用的部分和送入下一轮。

PTX中相应出现：

```ptx
wgmma.fence.sync.aligned;
```

以及矩阵操作后的：

```ptx
wgmma.commit_group.sync.aligned;
```

```ptx
wgmma.wait_group.sync.aligned 0;
```

fence建立矩阵操作所需的寄存器访问顺序，commit形成可等待的group，wait控制异步结果的使用。输入TMA的mbarrier另行完成global→shared交接。

### 3.3 三阶段流水推迟哪些等待

将 `num_stages` 改为3，[流水IR](../../../../../examples/triton/results/modern_matrix/sm90_s3/ttgir.mlir)为A/B各建立三个槽；循环内的 `warp_group_dot_wait` 变成 `pendings=1`，循环后再等待0。

这允许较新的group继续在途，较旧的输入槽在消费完成后进入下一次搬运。循环结束时，最终结果必须等所有相关矩阵工作完成。对应PTX也保留循环内 `wait_group 1` 与末尾 `wait_group 0`。

代价是更多shared空间和更长的部分状态活跃区间。当前shared从16384B增加到24600B；三阶段中两组输入槽占 `3*(64*32+32*64)*2=24576B`，三个8B的TMA barrier再占24B。资源变化要和可隐藏的延迟一起比较。

## 4. SM100：把部分和保留在 TMEM

这里可以先把矩阵形状拿掉，考察一个循环状态：

```text
C[t+1] = F(C[t], A[t], B[t])
C[0]   = C_init
```

如果更新工作都在矩阵单元中完成，普通线程只在循环之后使用最终状态，那么每轮把状态取回线程、下一轮再送回矩阵单元，就形成了可消除的往返。编译器可以让同一块 TMEM 在第 $t$ 轮完成后保存 $C_{t+1}$，用访问依赖连接下一轮，最后只取回一次。这与把中间数组留在片上、延后写回属于同一种存储驻留优化。

正确性要沿状态的整个生命期检查：第一次使用得到正确初值；相邻两轮按更新依赖交接；循环中的每个观察者都能取得它需要的版本；退出时交出最终状态。循环执行零次时，输出还要保持 $C_{init}$。如果循环内有普通线程计算需要 $C_{t+1}$，就要在那个位置保留读回；如果它又改了状态，还要把新值交还给后续矩阵操作。

驻留节省了状态搬运，也延长了 TMEM 的占用时间。对独立计算的多个输出块，提前分配过多累加块会增加同时活跃的容量；对同一输出块的 K 轴递推，保留这一份状态通常更自然。下面的改写依次处理状态的初始表示、首轮初始化、存储生命期和循环内使用者。

### 4.1 AccelerateMatmul 先建立直接的存储语义

[`BlockedToMMAv5`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L630)准备shared A/B后，为C创建TMEM编码和分配，再生成MMA与TMEM load。

[初次改写](../../../../../examples/triton/results/modern_matrix/sm100_s1/mma.mlir)在每轮循环内包含：

```mlir
      %result, %token = ttng.tmem_alloc %18 : (tensor<64x64xf32, #linear>) -> (!ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %19 = ttng.tc_gen5_mma %15, %17, %result[%token], %true, %true : !ttg.memdesc<64x32xf16, #shared, #smem>, !ttg.memdesc<32x64xf16, #shared1, #smem>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_1, %token_2 = ttng.tmem_load %result[%19] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
```

读作三步：把旧C写入TMEM分配；MMA更新该位置；把新C读回线程布局。`%token → %19 → %token_2`记录这块可变存储的访问顺序。此时循环仍把tensor部分和传给下一轮。

该表示已经明确TMEM语义，但每轮取回、下一轮再写回的往返还有消除空间。

### 4.2 累加初值转换为 useD 条件

[`OptimizeAccumulatorInit`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/OptimizeAccumulatorInit.cpp#L173)沿累加值寻找零初始化。当前循环初值为零，因此[改写后](../../../../../examples/triton/results/modern_matrix/sm100_s1/init.mlir)携带一个初始false、后续true的标志。

`tc_gen5_mma`的useD参数表示是否使用TMEM中已有C。第一轮false，矩阵指令直接建立首块乘积；之后true，继续累加。这把“首轮从零开始”的条件交给矩阵操作表达。当前最终产物仍有一次循环前零写入，是否进一步去掉它要看其余使用与后续清理。

### 4.3 HoistTMEMAlloc 怎样消除循环内往返

外提分配时，原本随每轮生成的存储对象变成了所有迭代共同修改的对象。只移动alloc还不够：编译器必须把访问依赖作为循环状态传递，并保留原来的初始化。

[`hoistTMEMAlloc`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/HoistTMEMAlloc.cpp#L570)依次执行：

1. 循环前克隆分配并去掉源值。
2. 给循环增加TMEM依赖token，将最后一次使用传到下一轮。
3. 在原位置用tmem_store保留初始化。
4. 通过后续模式合并load/store，移动仅用于下一轮传递的读回。

其中 `RotateTMEMLoadInLoop` 先检查结果只用于循环yield：

```cpp
    if (!forOp || !forOp.isDefinedOutsideOfLoop(load.getSrc()) ||
        !load.getResult().hasOneUse()) {
      return failure();
    }
    OpOperand &use = *load.getResult().use_begin();
    auto yield = dyn_cast<scf::YieldOp>(use.getOwner());
    if (!yield)
      return failure();
```

之后还检查token使用，确认移动没有跨越冲突写入，并安排循环初值。与load/store forwarding组合后，普通线程不再为传递部分和每轮往返一次。

[实际最终结构](../../../../../examples/triton/results/modern_matrix/sm100_s1/hoisted.mlir)在循环前分配并初始化：

```mlir
    %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %2 = ttng.tmem_store %cst_0, %result[%token], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
```

循环携带useD与token，每轮直接更新同一个TMEM对象：

```mlir
      %19 = ttng.tc_gen5_mma %16, %18, %result[%arg5], %arg4, %true : !ttg.memdesc<64x32xf16, #shared, #smem>, !ttg.memdesc<32x64xf16, #shared1, #smem>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
      scf.yield %true, %19 : i1, !ttg.async.token
```

循环结束后才取回结果：

```mlir
    %result_1, %token_2 = ttng.tmem_load %result[%3#1] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
```

四轮之间传递的是“同一存储的最新访问状态”；部分和本身一直留在TMEM。省下的是循环内C的TMEM读回与重新写入，代价是这块TMEM从循环开始一直活跃到最终消费。

### 4.4 每轮使用部分和时，读回仍然需要

打开实验的 `--scale`，每轮执行 `acc=dot(...,acc)*0.5`。乘0.5需要普通线程取得本轮C，新C还要用于下一轮。

[该变体](../../../../../examples/triton/results/modern_matrix/scaled/sm100_s1/hoisted.mlir)仍把分配移到循环外，但循环内保留：

```mlir
      %result_4, %token_5 = ttng.tmem_load %result[%19] : !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x64xf32, #linear>
      %20 = arith.mulf %result_4, %cst_1 : tensor<64x64xf32, #linear>
      %21 = ttng.tmem_store %20, %result[%token_5], %true : tensor<64x64xf32, #linear> -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
```

因此“分配可以外提”与“数据一直留在TMEM”是两个判断。这里load结果用于乘法，已经不满足前面只传给yield的条件。

## 5. 从 TMEM IR 到目标完成协议

### 5.1 Token 在后续 Lowering 中成为实际顺序

前面的token是IR依赖。最终阶段将它落实为目标指令、barrier和等待。在[一阶段TTGIR](../../../../../examples/triton/results/modern_matrix/sm100_s1/ttgir.mlir)中，每轮MMA附带完成barrier；wait之后才能进入会复用输入槽的后续工作。

[PTX](../../../../../examples/triton/results/modern_matrix/sm100_s1/kernel.ptx)依次包含TMEM分配、初值写入、TMA与输入等待、`tcgen05.mma`、`tcgen05.commit...mbarrier`、完成等待，最后TMEM读取与释放。

`MMAv5.cpp`按矩阵形状拆分指令，并将完成通知提交给对应barrier；`TensorMemoryToLLVM.cpp`将TMEM的分配/读取/写入/释放转换为目标操作。普通线程读取TMEM后，还有 `tcgen05.wait::ld` 约束该访问完成。

### 5.2 元数据里的64是列数

当前64×64FP32结果在逻辑上占16384B。产物的 `tmem_size=64` 使用TMEM列作为资源单位，对应目标 `tcgen05.alloc ... 64`，而shared元数据使用字节。这两项不能直接相加。

线程最终需要C进行普通运算或写回时，TMEM load会生成线程片段，寄存器仍参与后处理。TMEM改变的是矩阵部分和的主要驻留位置，以及何时把值交回普通线程。

### 5.3 三阶段流水增加输入槽与完成状态

SM100三阶段版本为A/B各分配三个shared槽，并维护TMA到达和MMA完成两组barrier。输入到达后发起当前MMA；旧MMA完成后，对应槽才能进入新搬运。循环最后等待剩余MMA，再取出TMEM结果。

| 当前编译配置 | shared/CTA（B） | TMEM列数 | descriptor scratch/CTA（B） |
|---|---:|---:|---:|
| sm_89，一阶段 | 8192 | 0 | 0 |
| sm_90a，一阶段 | 16384 | 0 | 256 |
| sm_90a，三阶段 | 24600 | 0 | 256 |
| sm_100a，一阶段 | 8200 | 64 | 256 |
| sm_100a，三阶段 | 24624 | 64 | 256 |
| sm_120a，一阶段 | 8192 | 0 | 256 |

表中资源来自完整编译器。shared还可能包含重排、读写转换与内部scratch，并经历活跃区间复用；不同指令路径带来的差异应回到具体分配分析。这里能观察资源结构，性能比较还需要相应设备与相同工作负载。

## 6. 观察与练习

从工作区根目录运行：

```bash
python blog/examples/triton/modern_matrix/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

[实验说明](../../../../../examples/triton/modern_matrix/README.md)列出TTIR、MMA选择、初始化、外提以及最终代码检查点。[报告](../../../../../examples/triton/results/modern_matrix/report.json)记录目标指令、资源和sm_89数值结果。

1. 使用 `--bm 32 --out .../runs/mma32`。先按 `supportMMA` 推断sm_90与sm_100的候选，检查 `mma.mlir` 的结果编码和操作名。A/B仍可通过descriptor访问，矩阵指令是否还与主例相同？
2. 使用 `--scale --out .../runs/mma_scaled`。在 `init.mlir` 与 `hoisted.mlir` 中找到循环，分别标记分配、读回、乘法和写回的位置。解释为什么读回不能只留在循环结束后。

## 7. 源码范围与设备验证

固定NVIDIA流程在矩阵选择之后继续安排初始化优化、TMEM外提、LHS promotion、流水与分工。后面再次运行hoist的 `post-pipeline=true` 分支，处理变换后出现的条件分配及读写转发，必要时下沉分配缩短生命周期；两次调用服务于不同的IR形态。

本章实际展开的是当前FP16、单CTA路径。固定 `BlockedToMMAv5` 将 `useTwoCTAs` 设为false；指令系统中的跨CTA能力需要其他路径与约束。官方PTX资料用于核对硬件契约，具体Pass选择以Triton 3.8.0固定源码为准。

sm_89完成主例、BM32和循环缩放的数值/保护区检查。sm_90a、sm_100a、sm_120a完成离线LLVM/PTX/cubin编译，未在对应设备执行或测量。warp专职分工将在下一篇沿分区IR与同步继续展开。
