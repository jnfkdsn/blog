---
order: 40
title: LLVM、目标代码与二进制生成
---

# LLVM、目标代码与二进制生成

TTGIR 已经决定了块值怎样分到线程、片上数据怎样交换、哪些矩阵指令适合当前计算。接下来还要把这些决定落实为每个线程执行的指令，并为指令选择真实寄存器、编码成设备二进制。

NVIDIA 路径将这部分工作交给三层实现：**Triton 的 lowering 生成 LLVM 表示，LLVM 优化线程内程序并生成 PTX，ptxas 完成目标机器代码生成。** 同一条块表达式会经过这几层，但各层处理的对象和能够作出的选择不同。

## 1. 工具链的输入、输出与职责

```mermaid
flowchart LR
    A["TTGIR<br/>块值与执行布局"] -->|"Triton lowering"| B["MLIR LLVM / NVVM<br/>线程值与目标操作"]
    B -->|"translateModuleToLLVMIR"| C["LLVM IR<br/>标量、指针、控制流"]
    C -->|"LLVM 优化 + NVPTX codegen"| D["PTX<br/>目标虚拟指令"]
    D -->|"ptxas"| E["cubin<br/>机器指令与资源信息"]
    E -->|"CUDA driver 装载"| F["可启动的函数句柄"]
```

LLVM dialect 中的 `llvm.fadd、llvm.getelementptr` 仍是 MLIR Operation。翻译器把它们变成 LLVM 的内存对象，后续 LLVM Pass 在该对象上运行。Triton 保存的 `kernel.llir` 是经过 LLVM 优化的文本结果。

PTX 用虚拟寄存器、地址空间和目标操作描述线程程序。ptxas 将它编译为具体架构的 cubin，里面包含机器指令、参数布局和资源信息；`cuobjdump` 可以反汇编出 SASS。[LLVM NVPTX 文档](https://llvm.org/docs/NVPTXUsage.html)和 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)分别说明这两层接口。

| 层次 | 已经明确的决定 | 仍在处理的工作 |
|---|---|---|
| TTGIR | 逻辑元素的线程分工、shared 编码、矩阵路径 | 展开局部值、形成通信和目标操作 |
| LLVM IR | 每线程值、地址、分支、intrinsic/inline asm | 化简表达式与控制流、消除冗余、目标指令选择 |
| PTX | 指令族、虚拟寄存器、访存空间、谓词 | 物理寄存器分配、机器调度、编码与可能的 spill |
| cubin | 实际机器指令与资源需求 | 驱动装载、打包参数和提交执行 |

这几层有不同的优化自由度。Triton 仍知道逻辑 tile、线程所有者和矩阵片段，因此适合决定数据分布与通信。LLVM 面对每线程程序，可以利用 SSA、类型和副作用信息整理算术与控制流；目标操作的语义则通过 intrinsic 或 asm 接口保留。ptxas 已经知道具体机器指令和资源约束，能够继续安排物理寄存器与指令。

这种分工让通用优化复用 LLVM，又让矩阵、掩码和异步协议保持目标所需的形式。代价是信息逐层减少：到了标量 LLVM IR，再恢复整块 tensor 的布局关系会很困难。所以高层的布局协调通常先完成，后端再化简它留下的局部表达式。

### 1.1 LLVM 优化依靠哪些事实

一条地址公式经过布局展开，常常会先拆出 lane、warp 和局部槽位，再把它们组合回元素下标。生成每一步时，各个 lowering 只需保证自己的转换正确；后续 LLVM 优化能够跨过这些局部步骤，发现整个表达式中可以消去的工作。

这类优化处理的是 **SSA 值之间的关系**。每个值都有唯一的定义，编译器可以顺着操作数找到它怎样产生，再根据整数位宽、常量、取值范围和操作语义证明替换成立。几个常用的事实来源是：

| 信息 | 能推出的性质 | 可以支持的变换 |
|---|---|---|
| 常量 `256 = 2^8` | 整数乘法可写成左移 8 位 | `mul x, 256 → shl x, 8` |
| `and x, 254` | 结果只可能使用第 1–7 位 | 与高位字段合并时检查是否有进位 |
| `shl x, 8` | 低 8 位一定是 0 | 与只使用低 8 位的值相加可变为按位或 |
| 整数返回值的 `range` 属性 | 值位于给定区间 | 推导高位为 0、判断操作是否会溢出 |
| 两条纯计算具有相同操作和操作数 | 两个 SSA 值相等 | 共用一次计算结果 |

这里的相等要按 LLVM IR 的语义理解。普通 `i32 add/mul` 保留结果的低 32 位，所以 `x * 256` 与 `x << 8` 在发生回绕时仍相等。`nuw` 和 `nsw` 分别承诺无无符号溢出、无有符号溢出；编译器保留或添加这些标记时，还要证明对应条件。`or disjoint` 则承诺两侧没有同时为 1 的位。违反这些承诺会产生 LLVM 的 poison 值，因此标记本身也是变换合法性的一部分。[整数与位运算语义](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/docs/LangRef.rst)

优化规则同时考虑表达形式和成本。消除重复的取余、移位与组合，能够减少生成地址的工作；把乘二的幂统一成移位，则便于后续规则继续分析位关系。一次 `add → or` 的价值主要在于显露无进位的位域组合，最终指令数和执行成本要继续看目标代码。更复杂的常量乘法如何展开，往往留给目标后端根据可用指令选择。

### 1.2 局部规则怎样组成一条优化链

InstCombine 负责组合和简化局部表达式。例如，先把乘法变成移位，移位又暴露出低位为零，随后就可能把加法变成按位或。它用工作列表反复访问受到变化影响的指令，让一条规则的结果成为下一条规则的输入。

完整 O3 还会安排公共子表达式消除、控制流简化、循环优化等 Pass。不同 Pass 可以共用基础的化简与分析接口，因此同一个零加法可能在较早的清理中就已经消失。要解释一次真实编译，既要知道某项规则能够做什么，也要观察它运行之前还剩下什么。

下面以一个逐元素乘加 kernel 的地址计算为主线，先推导规则，再对照独立 InstCombine 和实际 O3 流水。正文与实验统一使用 Triton 3.8.0 对应的 LLVM commit `5f07f818`，工具和源码的对应关系见[版本基线](../guides/version_baseline.md)。

## 2. 块表达式成为线程内程序

### 2.1 输入 kernel 与局部份额

[实验代码](../../../../../examples/triton/target_toolchain/observe.py)计算 `y[i]=x[i]×scale+bias`，scale、bias、n 是运行参数，BLOCK 是编译常量：

```python
@triton.jit
def affine(x,y,scale,bias,n,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(x+i,i<n,other=0)
    result=value*scale+bias
    tl.store(y+i,result,i<n)

```

固定 `BLOCK=256、num_warps=4`，完整 TTGIR 的布局为：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
```

128 个线程各处理两个相邻元素。CTA 内线程 t 负责的局部索引是 `2t、2t+1`，加上 `program_id×256` 后得到全局位置。Triton 的 LLVM lowering 按这一布局产生两组加载、乘加和写回。

[LLVM dialect 结果](../../../../../examples/triton/results/target_toolchain/fusion_on/llvm_dialect.mlir)中的算术部分为：

```mlir
    %41 = llvm.fmul %37, %arg2 : f32
    %42 = llvm.fmul %40, %arg2 : f32
    %43 = llvm.fadd %41, %arg3 : f32
    %44 = llvm.fadd %42, %arg3 : f32
```

`%37、%40` 是该线程加载的两个值，`%arg2、%arg3` 是 scale、bias。这里已经从一项块乘加变成两组标量计算。加载、写回则由 lowering 生成带谓词的 inline asm，使尾部的无效位置停止访问。

### 2.2 LLVM 翻译保留计算关系

固定后端 [`make_llir`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L367)先执行 shared 分配、TritonGPU conversion、目标操作 lowering 和清理，再调用：

```python
        llvm_mod = llvm.to_module(mod, context)
```

Python 绑定内部使用 `mlir::translateModuleToLLVMIR`。它把 MLIR 模块翻译成 LLVM 模块；后端随后设置目标数据布局，按需链接外部设备函数，并运行 LLVM O3。源码入口分别在 [llvm.cc](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/llvm.cc#L631)和 `make_llir` 的后半段。

DataLayout 规定不同地址空间指针的宽度与对齐。本例全局指针与部分片上地址空间采用不同表示，后端在附加 DataLayout 前设置 `nvptx-short-ptr`。这是 LLVM 做类型布局和地址变换的目标依据。若程序调用设备数学函数，后端还会按外部依赖链接 libdevice，使定义进入可优化模块；纯乘加主例没有用到这条路径。聚合值清理、地址化简和函数内联是否发生，要继续检查实际输入中的结构。

实验在真实调用边界保存了翻译后的 [before_o3.llir](../../../../../examples/triton/results/target_toolchain/fusion_on/before_o3.llir) 和优化后的 [after_o3.llir](../../../../../examples/triton/results/target_toolchain/fusion_on/after_o3.llir)。它们使用相同编译调用，便于辨认 LLVM 这一步实际改变的内容。

## 3. InstCombine 怎样证明地址化简成立

### 3.1 布局展开留下的索引关系

布局 lowering 使用通用的维度与位映射构造地址，所以刚翻译的 LLVM IR 带有 lane、warp 的拆分与重新组合。[真实输入](../../../../../examples/triton/results/target_toolchain/fusion_on/before_o3.llir)中，`%8` 是 program ID，`%10` 是 CTA 内线程编号：

```llvm
  %8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %9 = mul i32 %8, 256, !dbg !12
  %10 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %11 = and i32 %10, 127, !dbg !13
  %12 = urem i32 %11, 32, !dbg !13
  %13 = udiv i32 %10, 32, !dbg !13
  %14 = shl i32 %12, 0, !dbg !13
  %15 = or i32 0, %14, !dbg !13
  %16 = shl i32 %13, 5, !dbg !13
  %17 = or i32 %15, %16, !dbg !13
  %18 = and i32 %17, 127, !dbg !13
  %19 = shl i32 %18, 1, !dbg !13
  %20 = or disjoint i32 %19, 0, !dbg !13
  %21 = xor i32 0, %20, !dbg !13
  %22 = xor i32 %21, 0, !dbg !13
  %23 = xor i32 %21, 1, !dbg !13
  %24 = add i32 %22, 0, !dbg !13
  %25 = add i32 %23, 0, !dbg !13
  %26 = add i32 %9, %24, !dbg !12
  %27 = add i32 %9, %25, !dbg !12
```

这些指令描述三组关系。第一组生成 program 起点 `256×pid`；第二组从线程编号拆出 lane、warp，再恢复 CTA 内位置；第三组给每个线程分配偶、奇两个相邻元素。`!dbg` 是调试位置，不参与索引计算。

设线程编号为 `t`。删去加零、或零和移零后，局部索引可以按位推导：

```text
lane      = (t & 127) % 32 = t & 31
warp_part = (t / 32) << 5  = t & ~31       // 无符号除法
combined  = lane | warp_part = t
even      = (combined & 127) << 1 = (t << 1) & 254
odd       = even ^ 1 = even | 1           // even 的最低位是 0
```

其中 `~31` 表示 32 位掩码 `0xffffffe0`。`lane` 取低 5 位，`warp_part` 取剩余高位，两者合起来正好恢复 `t`。实际 CTA 有 128 个线程，因而两个全局下标就是 `256×pid + 2t` 和 `256×pid + 2t+1`。

通用 lowering 分别构造出来的公式，在 SSA 中重新接到了一起。InstCombine 就沿着这些关系逐步消去中间计算。

### 3.2 常量乘除怎样化成位操作

对固定宽度整数，乘 $2^k$ 可以用左移 $k$ 位表示；无符号除以 $2^k$ 可以用逻辑右移表示；无符号模 $2^k$ 则只保留低 $k$ 位。这些规则不需要知道运行时 `pid` 或 `t` 的具体数值。

固定 LLVM 的 [`visitMul`](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/lib/Transforms/InstCombine/InstCombineMulDivRem.cpp#L248)先匹配常量乘数，再尝试求精确的二进制对数。入口摘录为：

```cpp
    if (match(&I, m_Mul(m_Value(NewOp), m_Constant(C1)))) {
      // Replace X*(2^C) with X << C, where C is either a scalar or a vector.
      if (Constant *NewCst = ConstantExpr::getExactLogBase2(C1)) {
        BinaryOperator *Shl = BinaryOperator::CreateShl(NewOp, NewCst);
```

`m_Value(NewOp)` 取得被乘的值，`m_Constant(C1)` 取得常量。常量为 256 时，`getExactLogBase2` 得到 8，于是创建 `shl pid, 8`。后面的源码根据原乘法的标记处理 `nuw/nsw`，再返回新指令。常量为 255 时，这个精确对数条件失败，乘法留给其他规则或后端处理。

取余的对应判断在 [`visitURem`](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/lib/Transforms/InstCombine/InstCombineMulDivRem.cpp#L2441)：

```cpp
  if (isKnownToBeAPowerOfTwo(Op1, /*OrZero*/ true, &I)) {
    // This may increase instruction count, we don't enforce that Y is a
    // constant.
    Constant *N1 = Constant::getAllOnesValue(Ty);
    Value *Add = Builder.CreateAdd(Op1, N1);
    return BinaryOperator::CreateAnd(Op0, Add);
  }
```

全 1 常量在模整数运算中相当于减一，所以除数 32 生成掩码 31，`urem x, 32` 变成 `and x, 31`。这条通用规则也能处理分析已经证明为二的幂的变量除数；本例的常量 32 直接满足条件。`OrZero` 涉及原除零路径的未定义行为，下面的对照始终使用正的常量。

除法、反向移位和相邻位运算的组合规则继续整理剩下的表达式。推导得到的 `(t << 1) & 254` 同时保留了线程份额，也暴露出偶数偏移的最低位为 0。

### 3.3 已知位怎样证明加法没有进位

一般的加法会产生进位。若两个操作数在每一位上都不会同时为 1，就有：

$$
a \mathbin{\&} b = 0 \quad\Longrightarrow\quad a+b = a\mathbin{|}b.
$$

LLVM 的 KnownBits 分析用两组掩码表示一个值：`Zero` 标出确定为 0 的位，`One` 标出确定为 1 的位，其余位暂时未知。它可以顺着 `and`、移位和其他定义计算这些事实。例如，将任意值左移 8 位，结果低 8 位必然为 0；与 254 相与，结果第 8 位及以上必然为 0。

在当前索引中，两侧可能为 1 的位是分开的：

```text
                    高 24 位          低 8 位
base = pid << 8     ?????????…        00000000
local = (t<<1)&254  000000000…        ???????0
```

因此每一位至少有一侧确定为 0。固定源码的 [`visitAdd`](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/lib/Transforms/InstCombine/InstCombineAddSub.cpp#L1767)正是查询这个条件：

```cpp
  // A+B --> A|B iff A and B have no bits set in common.
  WithCache<const Value *> LHSCache(LHS), RHSCache(RHS);
  if (haveNoCommonBitsSet(LHSCache, RHSCache, SQ.getWithInstruction(&I)))
    return BinaryOperator::CreateDisjointOr(LHS, RHS);
```

[`haveNoCommonBitsSet`](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/lib/Analysis/ValueTracking.cpp#L238)先处理一些可直接识别的关系，再使用两侧的 KnownBits。其[位掩码判断](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/include/llvm/Support/KnownBits.h#L340)为：

```cpp
  static bool haveNoCommonBitsSet(const KnownBits &LHS, const KnownBits &RHS) {
    return (LHS.Zero | RHS.Zero).isAllOnes();
  }
```

两份已知零掩码的并集覆盖全部位，就能保证原加法没有进位。于是 `base + local` 改成 `or disjoint base, local`。奇数偏移多占用最低位，但仍局限在低 8 位，因此与 `base` 合并时也满足条件。

这里需要的是位信息，而不是数值大小比较。即使两个数都很小，它们也可能在同一位上为 1。后面的步长 128 对照会展示条件怎样失效。

### 3.4 一条改写怎样带出下一条

一条规则创建新指令后，InstCombine 更新原值的所有使用者，并把新指令及受影响的使用者放回工作列表。固定 [`run()`](https://github.com/llvm/llvm-project/blob/5f07f818b51b786b0a87b4e514882600ecba112f/llvm/lib/Transforms/InstCombine/InstructionCombining.cpp#L5906)中的关键动作分别是：

```cpp
        I->replaceAllUsesWith(Result);
```

以及新指令插入后：

```cpp
        Worklist.pushUsersToWorkList(*Result);
        Worklist.push(Result);

        eraseInstFromFunction(*I);
```

这让消费者能够立即利用生产者的新形式。`mul → shl` 暴露已知零位，后续 `add → or` 使用这些事实；原来只为旧表达式服务的指令失去使用者后，再被清理掉。规则沿 SSA 连接协作，无需为整段布局公式写一个巨大的专用匹配。

对真实 `before_o3.llir` 单独运行 `opt -passes=instcombine -verify-each`，得到的地址部分如下：

```llvm
  %8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %9 = shl i32 %8, 8, !dbg !12
  %10 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %11 = shl nuw nsw i32 %10, 1, !dbg !13
  %12 = and i32 %11, 254, !dbg !13
  %13 = or disjoint i32 %12, 1, !dbg !13
  %14 = or disjoint i32 %9, %12, !dbg !12
  %15 = or disjoint i32 %9, %13, !dbg !12
```

现在 `%12、%13` 是局部偶、奇偏移，`%14、%15` 是两个全局下标。乘除、取余和多次零运算已经变成移位、掩码与位域合并。`shl` 上的无溢出标记还利用了 `tid.x` intrinsic 声明中的 `range(i32 0, 1024)`：线程编号在 `[0,1024)` 内，左移一位仍落在有符号和无符号 `i32` 的范围内。

[完整单项 Pass 结果](../../../../../examples/triton/results/target_toolchain/instcombine/after_instcombine.llir)中还可以看到 `<1 x float>` 包装被整理成标量 bitcast。地址和局部值表示一起变得紧凑，后续代码生成接收的仍是相同的计算与访存关系。

## 4. 从真实流水归因到条件对照

### 4.1 完整 O3 中各项变化发生在哪里

单独运行 InstCombine 已说明这些规则能够共同完成地址化简。实际 Triton 编译还会先执行其他 Pass。固定后端在 [`llvm.optimize_module`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/llvm.cc#L775)中构造 O3 流水，并在向量优化入口加入自己的结构清理和 InstCombine。设置 `LLVM_IR_ENABLE_DUMP=1` 后，能够记录实际执行的 Pass 输出。

这次重新编译的 `before_o3.llir` 与原参考输入的 SHA-256 完全一致。按首次发生相关变化的位置，得到下面的过程：

| 实际执行的 Pass | 地址表达式发生的变化 |
|---|---|
| EarlyCSE | `shl x,0`、与零的或/异或、`add x,0` 被清理；乘除和最终加法仍保留 |
| IPSCCP | 在两条移位上补出 `nuw/nsw` 事实 |
| InstCombine | 乘除化为位操作，lane/warp 关系被合并，两个全局地址加法改为 `or disjoint` |
| Reassociate | 重组奇数下标的或运算，使两条路径出现相同的 `base | local` 子表达式 |
| GVN | 消除重复的 `base | local`，奇数下标复用偶数下标再置最低位 |

这些是实际流水中的相关节点，中间还执行了其他 Pass。[流水报告](../../../../../examples/triton/results/target_toolchain/attribution/pipeline/report.json)链接到五份真实函数快照。

其中 Reassociate 后有如下三条指令：

```llvm
  %13 = or disjoint i32 %12, %9, !dbg !12
  %14 = or disjoint i32 %12, %9, !dbg !13
  %15 = or disjoint i32 %14, 1, !dbg !12
```

`%13` 和 `%14` 的操作、操作数完全相同，只是调试位置不同。GVN 将它们归为同一个值，变成：

```llvm
  %13 = or disjoint i32 %12, %9, !dbg !12
  %14 = or disjoint i32 %13, 1, !dbg !12
```

这解释了独立 InstCombine 与完整 O3 输出之间剩下的差别：前者完成局部关系化简，后续重结合与公共值消除又把两个输出之间的共享计算显露出来。归因应落到相应的前后快照上。

### 4.2 化简后的索引怎样成为 PTX

原完整编译的 [PTX](../../../../../examples/triton/results/target_toolchain/fusion_on/kernel.ptx)保留了如下地址计算：

```ptx
	shl.b32 	%r7, %r6, 8;
	shl.b32 	%r11, %r10, 1;
	and.b32 	%r13, %r11, 254;
	or.b32 	%r14, %r13, %r7;
	or.b32 	%r15, %r14, 1;
```

`%r6` 为 program ID，`%r10` 为线程编号；最后 `%r14、%r15` 是两个元素下标。它们再转换为 `float` 的字节地址：

```ptx
	mul.wide.s32 	%rd7, %r14, 4;
	add.s64 	%rd1, %rd5, %rd7;
	add.s64 	%rd2, %rd1, 4;
```

`%rd5` 是输入基址。`getelementptr` 中每个元素占 4 字节的信息，在目标代码中变成乘 4；第二个元素与第一个相邻，所以第二个地址直接加 4。至此，布局规定的两个元素已经落实为本线程使用的两个地址。

### 4.3 改变步长后，哪些规则还能成立

[地址对照脚本](../../../../../examples/triton/target_toolchain/attribute_addresses.py)固定刚才的整份 LLVM 输入，只改变 `%9 = mul i32 %8, 256` 中的常量。每线程份额和其他表达式保持原样：

```text
base  = pid × STRIDE
local = (t << 1) & 254
index = base + local
```

这组变体研究 program 起点间隔对地址优化的影响，执行方式为单项 Pass、PTX 离线生成和地址切片的 CPU 核对。

| STRIDE | `base` 的 InstCombine 结果 | `base + local` 的结果 | 离线 PTX 的主要组合 |
|---|---|---|---|
| 256 | `shl pid, 8` | `or disjoint` | `shl` 后接 `or.b32` |
| 128 | `shl pid, 7` | 保留 `add` | `shl` 后接 `add.s32` |
| 255 | 保留 `mul pid, 255` | 保留 `add` | 后端选择 `mad.lo.s32` |

先看 128。它仍是二的幂，所以乘法可以变成移位；但 `base` 只保证低 7 位为零，`local` 可能使用第 7 位。取 `pid=1、t=64`，两侧都是 128：

```text
128 + 128 = 256
128 | 128 = 128
```

这一对输入已经说明加法必须保留。KnownBits 的判断也会在第 7 位失去“至少一侧确定为零”的保证。真实输出为：

```llvm
  %9 = shl i32 %8, 7, !dbg !12
  %12 = and i32 %11, 254, !dbg !13
  %14 = add i32 %9, %12, !dbg !12
```

再看 255。它没有精确的整数二进制对数，且乘积的低位可能与 `local` 重叠，因而 InstCombine 保留乘法和加法。NVPTX 代码生成随后选择一条整数乘加指令：

```ptx
	mad.lo.s32 	%r13, %r6, 255, %r12;
	add.s32 	%r14, %r13, 1;
```

第一条计算 `pid×255+local` 的低 32 位，满足原整数表达式的回绕语义。第二条求相邻元素的下标；`pid×255` 的奇偶性随 `pid` 改变，当前下标的最低位可能已经为 1，因此加一继续使用 `add`。通用规则选择了便于分析的 IR，目标后端再利用具体指令实现它。由此也能看出，LLVM IR 中保留一次乘法，并不妨碍后端把它与消费者合并。

三组输入、InstCombine 输出和 PTX 分别保存在 [stride256](../../../../../examples/triton/results/target_toolchain/attribution/stride256/after_instcombine.llir)、[stride128](../../../../../examples/triton/results/target_toolchain/attribution/stride128/after_instcombine.llir)、[stride255](../../../../../examples/triton/results/target_toolchain/attribution/stride255/after_instcombine.llir)。脚本还将前后 IR 的纯整数地址切片提取成主机函数，对每组 1408 个 `(pid,t)` 检查两个下标，包含 `i32` 回绕附近的输入。每组结果都符合自己的步长公式；这些数值核对与上面的位运算证明相互配合。[报告](../../../../../examples/triton/results/target_toolchain/attribution/report.json)

### 4.4 目标操作怎样限制通用优化的范围

同一份 LLVM IR 中，地址与浮点运算是可供优化的表达式；global load/store 已表示为 inline asm。LLVM 能整理 asm 的输入地址、寄存器值和周围控制流，asm 文本里的谓词与访存形式由较早的 lowering 给定。

矩阵与异步操作也可能通过 intrinsic 或 inline asm 表达。intrinsic 把目标操作作为 LLVM 认识的接口；inline asm 则固定一段目标指令文本，并通过输入、输出、约束和副作用标记告诉 LLVM 如何与周围程序交接。这样可以表达普通 LLVM 操作未直接覆盖的掩码访存或精确指令形式，同时将文本内部的实现交给后续目标工具。

本例的加载带有 `sideeffect` 标记。地址公式可以持续化简，加载的目标指令文本则继续保留。更早的 Coalesce、矩阵片段和同步决定，就通过这些接口影响最终代码。下一节的浮点乘加仍是普通 LLVM 运算，目标后端可以根据选项继续改变它的实现。

## 5. 同一 LLVM 算术如何生成两种 PTX

### 5.1 乘加收缩由目标代码生成选项控制

实验只改变 `enable_fp_fusion`。两种配置的 LLVM O3 结果都保留独立乘法、加法：

```llvm
  %25 = fmul float %2, %22, !dbg !17
  %26 = fmul float %2, %24, !dbg !17
  %27 = fadd float %3, %25, !dbg !17
  %28 = fadd float %3, %26, !dbg !17
```

[`make_ptx`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L480)将该选项交给 LLVM 目标代码生成：

```python
        ret = llvm.translate_to_asm(src, triple, proc, features, flags, opt.enable_fp_fusion, False, canonicalize_gep)
```

C++ 的 [`createTargetMachine`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/llvm.cc#L131)据此设置：

```cpp
  if (enable_fp_fusion)
    opt.AllowFPOpFusion = llvm::FPOpFusion::Fast;
```

允许收缩时，相依的乘法与加法在生成 PTX 时合成：

```ptx
	fma.rn.f32 	%r4, %r8, %r1, %r9;
	fma.rn.f32 	%r5, %r8, %r3, %r9;
```

关闭时，保存两阶段舍入的形式：

```ptx
	mul.rn.f32 	%r16, %r8, %r1;
	mul.rn.f32 	%r17, %r8, %r3;
	add.rn.f32 	%r4, %r9, %r16;
	add.rn.f32 	%r5, %r9, %r17;
```

差异首次出现在 PTX，说明本例的收缩发生在 LLVM 目标代码生成这一步。完整产物分别在 [fusion_on](../../../../../examples/triton/results/target_toolchain/fusion_on/kernel.ptx) 和 [fusion_off](../../../../../examples/triton/results/target_toolchain/fusion_off/kernel.ptx)。

### 5.2 编译选项必须贯穿后续工具

ptxas 也具有乘加收缩能力。为了让关闭选项的语义延续到最终机器代码，Triton 在 [`make_cubin`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L512)中同步生成参数：

```python
            fmad = [] if opt.enable_fp_fusion else ["--fmad=false"]
```

于是启用版本的 SASS 有两条 `FFMA`，关闭版本有两条 `FMUL` 和两条 `FADD`。同一项数值约束穿过 LLVM 和厂商汇编器，最终作用于设备执行。

取 `x=1+2^-23、scale=1-2^-23、bias=-1`，精确乘加结果为 `-2^-46`。分步计算会先把乘积舍入为 1，再减 1 得到 0；FMA 在组合运算后舍入，保留小差值。GPU 实测两种结果分别为 `-1.42108547e-14` 和 0。数值契约和显式 FMA 的区别见[数学函数与浮点变换](../semantics/math_functions.md)。

## 6. ptxas 生成机器代码与资源信息

### 6.1 PTX 声明与物理寄存器

启用收缩的 PTX 声明 `%r<16>`、`%rd<8>` 和谓词寄存器。这些名字描述虚拟值，生存期互不重叠的值可以使用同一个物理寄存器。ptxas 根据目标架构、依赖和活跃区间完成分配与机器调度。

本例 `ptxas -v` 的实际摘要为：

```text
ptxas info    : Function properties for affine
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 0 barriers, 400 bytes cmem[0]
```

两种配置的资源与指令对应关系为：

| 配置 | 每线程主要算术 | 物理寄存器/线程 | spill | 动态 shared |
|---|---|---:|---:|---:|
| 收缩开启 | 2 条 FFMA | 12 | 0 | 0 B |
| 收缩关闭 | 2 条 FMUL + 2 条 FADD | 10 | 0 | 0 B |

算术指令更少的版本用了更多寄存器，最终分配同时受指令安排和活跃区间影响。这里核对的是资源与结果；设备速度需要另外计时。更复杂的寄存器上限与 spill 对照见[寄存器压力](../memory/registers.md)。

### 6.2 目标与工具版本一起决定可接受的程序

产物头部为 `.version 8.8、.target sm_89、.address_size 64`，实际汇编器为 ptxas 12.9.86。架构选择规定可用硬件能力，PTX 版本规定可用语法和指令契约，汇编器需要同时支持二者。

固定后端由 `get_ptx_version_from_options` 取得指定版本，或从 ptxas 版本推导默认值；`get_features` 给 LLVM 设置相应目标特征。`make_cubin` 把 `--gpu-name=sm_89`、精度选项和 PTX 文件交给外部 ptxas。工具拒绝输入时，后端读取日志并将编译失败原因带回调用方。

成功生成 cubin 后，`CompiledKernel` 已持有二进制字节。实验此时观察到 `module is None`：驱动模块与函数句柄仍待首次启动初始化。装载与参数传递由[下一篇](../tuning_runtime/runtime.md)展开。

## 7. 对照练习

### 7.1 改变 program 起点间隔

保持每个 program 的局部下标为 `0..255`，将起点间隔分别改成 512 和 64。先判断：乘法会变成什么？起点与局部偏移还能用 `or disjoint` 合并吗？对不能合并的一组，给出一对会产生进位的 `(pid,t)`。

从工作区根目录运行，结果保存在本地 `runs/`：

```bash
python3 blog/examples/triton/target_toolchain/attribute_addresses.py \
  --strides 512 64 \
  --out blog/examples/triton/target_toolchain/runs/strides512_64
```

对照各目录的 `before.llir`、`after_instcombine.llir` 和 `kernel.ptx`，沿着两个全局下标检查预测。脚本用配套 LLVM 工具完成离线转换，并在 CPU 上执行提取出的地址函数。

### 7.2 改变完整 kernel 的块大小

将原 Triton kernel 的 `BLOCK` 从 256 改为 128，保持 `num_warps=4`。先预测每线程处理几个元素，以及 LLVM 和 PTX 中应保留几组加载、乘加与写回。再用已安装 Triton 3.8.0 的 Python 运行：

```bash
python blog/examples/triton/target_toolchain/observe.py \
  --block 128 --out blog/examples/triton/target_toolchain/runs/block128
```

比较这次完整编译与上一题只改 LLVM 常量的实验：哪些布局信息也跟着改变了？若 GPU 可用，追加 `--check` 核对 n=129 的尾部与输出哨兵。

[实验说明](../../../../../examples/triton/target_toolchain/README.md)还给出原始三组对照和实际 O3 Pass 快照的复现入口。

## 8. 观察范围

本例固定 NVIDIA sm_89、Triton 3.8.0 与 LLVM `5f07f818b51b786b0a87b4e514882600ecba112f`；AMD 使用另一套目标生成与链接路径，见[AMD 后端](../backends/amd.md)。本篇深入归因的是整数索引的局部化简，以及它与实际 O3、目标指令选择的衔接。循环变换和别名相关优化需要各自的输入与分析。

步长 128/255 的对照保留了每个 program 原有的 256 个元素，因此不同 program 的区间可能重叠。这些变体只用于离线编译和纯整数地址切片核对；完整设备程序的工作分配应连同布局、网格和存储范围一起设计。`verify-each` 检查 IR 结构，CPU 切片检查指定输入的地址结果，位运算推导说明改写的通用条件。

本次新增取证全部在 CPU 上完成，包含实际 O3 Pass 追踪、单项 InstCombine、NVPTX 代码生成及地址切片执行。第 5、6 节沿用已有 GPU 数值、SASS 和资源记录，本轮没有重新测量设备耗时。

`before_o3.llir` 和 `llvm_dialect.mlir` 由观察脚本在当前进程临时截取真实接口输入，正常阶段产物继续来自 `CompiledKernel.asm`。脚本运行结束恢复接口，不改上游或安装包。复现时通过编译配置保存目标与数值选项；只改 PTX 头部无法为硬件增加能力。
