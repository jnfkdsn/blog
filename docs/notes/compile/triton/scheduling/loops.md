---
order: 30
title: 分块、循环变换与计算位置
---

# 分块、循环变换与计算位置

一个 Triton program 常常沿 K 方向循环：读取一块输入，更新累加器，再读取下一块。作者给出块的大小与循环，编译器接着整理循环里的工作：两份状态是否始终相同，一次读取能否在循环外完成，多轮计算能否放进同一个循环体，内外两层循环能否连成一条连续的迭代序列。

这些变换共同处理三件事：**计算执行几次、值跨轮怎样传递、读写发生在什么时刻。** 它们减少重复计算和循环控制，也为后面的软件流水提供结构；与此同时，展开和合并可能增加同时存活的值。理解一次变换，需要同时追踪执行顺序与状态。

## 1. 迭代、依赖与计算位置

### 1.1 把循环看成有先后约束的操作实例

循环体中的一条语句会执行多次。讨论变换时，需要区分“静态的 add 操作”和“第 i 轮执行的这次 add”。设 `U(i)` 产生的数据由 `V(i+d)` 使用，d 是这条依赖跨越的迭代距离。d=0 是同轮依赖，d>0 是循环携带依赖；多重循环可以用一个距离向量记录各维变化。

编译器为这些操作实例选择执行次序。若用 `θ(U,i)` 表示变换后的位置，那么生产消费依赖要求：

```text
θ(U, i) < θ(V, i+d)
```

多维位置按执行顺序作字典序比较。内存也产生约束：一个 load 仍应读到原来那次写入的值；对外可见的 store、原子操作和其他效果需要保留要求的顺序。浮点归约的合并次序还受数值契约约束，不能仅凭数学结合律任意改树。

这给不同变换提供了共同检查方法。展开把 `i=qU+r` 的连续 U 轮放进同一个循环体，仍按 r 传递递推状态。重排改变实例的先后，需要重新检查依赖。LICM 将每轮相同的计算合并到循环前，还必须检查零次循环与原有执行条件。

### 1.2 合法的变化还需要比较成本

改变计算位置，会同时改变执行次数和数据保留时间。将一个值移到循环外，省下重复计算，却让它在更多迭代之间存活。展开可能暴露独立指令、减少分支，也可能增加代码和寄存器需求。合并嵌套循环可以延续流水，同时增加组边界判断。

可以从三类距离判断机会：生产到消费之间有多少可插入工作，决定延迟隐藏的空间；同一数据两次使用相隔多少迭代，影响缓存或显式缓冲复用；值从定义到末次使用间有多少其他活跃值，影响寄存器压力。它们分别对应不同资源，不能只用“循环数变少”评价变换。

### 1.3 块算法与跨轮状态

矩阵乘的 `BM×BN` 输出块通常由 Triton 源程序或上层模板决定。一个 program 保留这块输出的累加器，每轮处理 `BK` 个归约位置。扩大 BN 能让同一块 A 参与更多列的乘法，也增加累加器数量；改变 BK 会改变每轮输入大小与循环次数。这类算法配置交给作者和搜索机制选择，后续编译在选定的程序上进行。[编程模型与编译边界](../design/programming_models.md)解释了它与 TensorIR 显式循环调度的分工。

在 IR 中，跨轮状态用 `scf.for` 的 `iter_args` 表示。下面这段来自[循环状态实验](../../../../../examples/triton/loop_optimizations/cse_equal.mlir)：`%p`、`%q` 都从 0 开始，每轮加 `%step`，最后写到两个输出位置。

```mlir
%pair:2 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %c0, %q = %c0) -> (i32, i32) : i32 {
  %pn = arith.addi %p, %step : i32
  %qn = arith.addi %q, %step : i32
  scf.yield %pn, %qn : i32, i32
}
```

`scf.yield` 按位置提供下一轮的 `%p`、`%q`；最后一轮提供循环的两个结果。循环执行零次时，结果就是初值。这个协议让编译器能够逐项追踪状态。[SCF 的 `for` 定义](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-scfforop)给出了对应语义。

接下来四项变换针对不同的重复：

| 变换 | 取得的信息 | 改变的工作 |
|---|---|---|
| Loop-aware CSE | 初值与每轮更新是否等价 | 合并重复状态和计算 |
| LICM | 操作数是否不变，移动是否安全 | 把循环不变量提到循环外 |
| Loop unroll | 展开因子、循环界限与状态交接 | 一个循环体承载多轮计算 |
| Nested-loop fusion | 内外循环、准备/收尾及执行条件 | 把嵌套迭代组织成连续循环 |

## 2. Loop-aware CSE：合并等价的递推状态

### 2.1 相同初值与相同更新

普通 CSE 容易识别两次 `a+b`。上面的两个加法却分别读取 `%p` 和 `%q`，仅比较 SSA 名称会把它们看成不同表达式。Loop-aware CSE 向循环边界多看一步：

1. 第一次进入循环时，两个参数都取 `%c0`，所以相等。
2. 假设某轮开始时相等，两边都加同一个 `%step`，结束时仍相等。
3. 因而每轮只需保留一份状态，两个循环结果也可以引用它。

运行 `--triton-loop-aware-cse` 后，[实际 IR](../../../../../examples/triton/results/loop_optimizations/cse_equal/after.ttir)的循环只剩一个参数：

```mlir
%0 = scf.for %arg3 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg4 = %c0_i32) -> (i32)  : i32 {
  %2 = arith.addi %arg4, %arg2 : i32
  scf.yield %2 : i32
}
%1 = tt.addptr %arg0, %c1_i32 : !tt.ptr<i32>, i32
 tt.store %arg0, %0 : !tt.ptr<i32>
 tt.store %1, %0 : !tt.ptr<i32>
```

这里 `%arg1` 是 n，`%arg2` 是 step；两条 store 共同使用 `%0`。当 `n=3, step=2` 时，两边仍得到 6。减少的是重复加法和携带状态，输出的两个存储位置仍然存在。

### 2.2 源码如何沿递推关系比较

[LoopAwareCSE.cpp 的 `areIterArgsEqual`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/LoopAwareCSE.cpp#L27)先比较初值，再比较对应的 yield：

```cpp
if (loop.getInitArgs()[i] != loop.getInitArgs()[j])
  return false;
if (llvm::is_contained(argStack, std::make_pair(i, j)))
  return true;

// First, assume the arguments are equal. This is how recursion is broken.
argStack.push_back({i, j});
bool result =
    areEqualInLoop(loop.getYieldedValues()[i], loop.getYieldedValues()[j]);
argStack.pop_back();
return result;
```

`argStack` 保存当前正在证明相等的参数对。比较 `%pn` 与 `%qn` 时，两边都是加法，右操作数相同；比较左操作数又回到 `%p` 与 `%q`。此时用当前假设结束递归，完成“若本轮相等，更新后仍相等”的检查。

这是一种对递归状态关系的等价检查：先提出候选关系，再检查初值满足它、更新保持它。递归回到已经在检查的参数对时，可以暂用该假设；沿途发现不同常量、不同操作或不同更新，就使整个候选失败。初值条件把这个循环论证接到真实执行的第一轮，因此不是任意假定两份状态相等。对于多组相互依赖的 `iter_args`，栈中可以同时存在多个待证明的参数对。

`areEqualInLoop` 还检查类型、操作与对应结果，要求参与比较的定义没有内存效果，并跳过带 region 的定义。它根据表达式结构证明等价。Pass 先运行普通 CSE，统一循环外已有的等价定义；合并循环参数后再做 CSE 与 `scf.for` 清理，移除重复的加法、参数和结果。

两个变体显示这项证明需要两端都成立：

| 输入文件 | 改动 | Pass 后的状态数 | `n=3, step=2` 的输出 |
|---|---|---:|---|
| [cse_equal](../../../../../examples/triton/loop_optimizations/cse_equal.mlir) | 初值与更新都相同 | 1 | 6、6 |
| [cse_initial](../../../../../examples/triton/loop_optimizations/cse_initial.mlir) | q 从 1 开始 | 2 | 6、7 |
| [cse_update](../../../../../examples/triton/loop_optimizations/cse_update.mlir) | q 每轮加 step+1 | 2 | 6、9 |

这份递推每轮都在变化，因此加法留在循环内。下一项变换处理每轮保持不变的计算。

## 3. LICM：外提计算并保护原有执行条件

### 3.1 从重复读取到一次读取

LICM 是 Loop-Invariant Code Motion，即循环不变量外提。若计算的输入不随迭代变化，且提前执行安全，就可以在循环外算一次，循环内复用结果。对 load 还需要检查内存内容：地址不变时，循环内的 store 仍可能改变该地址的值。

[repeat_read 输入](../../../../../examples/triton/loop_optimizations/licm_read.mlir)在每轮读取同一位置，把值乘 2 后累加。`%enabled` 是所有轮次共用的读取条件：

```mlir
%result = scf.for %i = %c0 to %n step %c1 iter_args(%sum = %c0) -> i32 : i32 {
  %v = tt.load %x, %enabled, %c0 : !tt.ptr<i32>
  %twice = arith.muli %v, %c2 : i32
  %next = arith.addi %sum, %twice : i32
  scf.yield %next : i32
}
```

固定版本的 Triton LICM 检查整个循环的内存效果。该循环只有读取，输入指针、mask 和 `other=0` 都在循环外定义，于是 load 可以提出；乘法随后也满足外提条件。[改写结果](../../../../../examples/triton/results/loop_optimizations/licm_read/after.ttir)是：

```mlir
%0 = arith.cmpi slt, %c0_i32, %arg2 : i32
%1 = arith.andi %0, %arg3 : i1
%2 = tt.load %arg0, %1, %c0_i32 : !tt.ptr<i32>
%3 = arith.muli %2, %c2_i32 : i32
%4 = scf.for %arg4 = %c0_i32 to %arg2 step %c1_i32 iter_args(%arg5 = %c0_i32) -> (i32)  : i32 {
  %5 = arith.addi %arg5, %3 : i32
  scf.yield %5 : i32
}
```

这里 `%arg0` 是 x，`%arg2` 是 n，`%arg3` 是 enabled。循环体只剩累加，load 和乘法各执行一次。

新增的 `%0`、`%1` 保留了原程序的访问条件。原来 `n=0` 时根本不进入循环；外提后，load 的 mask 变为 `(0<n) && enabled`。这样零次循环仍没有有效读取，结果仍是初值 0。

### 3.2 内存效果与移动规则

[LoopInvariantCodeMotion.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp)通过 MLIR 的循环外提工具检查操作数来源，并为不同操作提供移动条件。普通操作使用：

```cpp
if (!isa<LoadOp>(op))
  return isSpeculatable(op) && isMemoryEffectFree(op);
```

`isSpeculatable` 表示提前执行不会引入原来没有的非法行为；`isMemoryEffectFree` 检查内存效果。

这两个条件处理不同风险。例如，纯整数除法可以没有内存效果，但除数为零时可能产生未定义行为。若它原本只在非零分支执行，无条件外提就改变了执行域。反过来，一次地址合法的写入也有可见效果，不能因为“执行不会崩溃”就移到零次循环之外。[MLIR 的副作用与推测执行模型](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)分别描述这两类条件。

load 则采用另一组条件：

```cpp
return isMemoryEffectFreeOrOnlyRead(op) &&
       isLoopMemoryEffectFreeOrOnlyRead[loopLike];
```

后一个值来自整个循环的递归内存效果检查：已知效果全部为 Read 才通过。真正移动 load 前，代码用循环下界与上界生成比较，再与原 mask 合并：

```cpp
Value newMask = getPredMask(rewriter, loadOp.getPtr().getType(),
                            loadOp.getMask(), cond);
loadOp.getMaskMutable().assign(newMask);
```

[写入变体](../../../../../examples/triton/loop_optimizations/licm_write.mlir)在每轮末尾将 x 增加 1。初始 x=3、n=3、enabled=true 时，依次累加 `2×3、2×4、2×5`，结果为 24。如果沿用第一次读取的 3，结果会变成 18。实际 Pass 保留循环内 load，整个循环的写效果使上面的检查失败。

这项策略比较保守：即使某条 store 写的是另一块存储，只要循环包含写效果，这条 load 外提路径也会停止。它用容易验证的全循环条件换取较简单的正确性判断。

外提减少重复计算与读取，但会延长结果的存活时间。一个标量很便宜；一整块 tensor 长期保留在寄存器中，则可能增加资源压力。

## 4. Loop unroll：主循环与尾循环怎样接续

循环展开把连续多轮计算复制到一个循环体中，减少循环控制，并让后端看到更多可调度的指令。复制后的状态仍按原顺序传递。展开因子越大，代码体积和同时活跃的输入通常也越大。

[sum_indices](../../../../../examples/triton/loop_optimizations/unroll.mlir)从 5 开始，累加 `0…n-1`，循环带有 `tt.loop_unroll_factor = 2`。`--triton-loop-unroll` 计算能够组成完整二轮组的范围，把剩余一轮放进尾循环。

当 n=5 时，主循环处理 `(0,1)`、`(2,3)`，尾循环处理 4。状态依次为：

| 执行位置 | 累加过程 | 结果 |
|---|---|---:|
| 第一组 | `(5+0)+1` | 6 |
| 第二组 | `(6+2)+3` | 11 |
| 尾循环 | `11+4` | 15 |

[实际 IR](../../../../../examples/triton/results/loop_optimizations/unroll/after.ttir)中，`%7` 是主循环上界，`%8` 是扩大后的步长。下面是主循环与紧接的尾循环：

```mlir
%9 = scf.for %arg2 = %c0_i32 to %7 step %8 iter_args(%arg3 = %c5_i32) -> (i32)  : i32 {
  %11 = arith.addi %arg3, %arg2 : i32
  %c1_i32_1 = arith.constant 1 : i32
  %12 = arith.muli %c1_i32, %c1_i32_1 : i32
  %13 = arith.addi %arg2, %12 : i32
  %14 = arith.addi %11, %13 : i32
  scf.yield %14 : i32
}
%10 = scf.for %arg2 = %7 to %arg1 step %c1_i32 iter_args(%arg3 = %9) -> (i32)  : i32 {
  %11 = arith.addi %arg3, %arg2 : i32
  scf.yield %11 : i32
} {tt.num_stages = 1 : i32}
```

主循环的第二次加法读取第一次的 `%11`；尾循环从主循环结果 `%9` 开始。因此展开保留了顺序依赖。n=0 时，两段都执行零次，结果仍为 5。

[LoopUnroll.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/LoopUnroll.cpp)读取循环的展开属性，因子大于 1 时调用 MLIR 的 `loopUnrollByFactor`。它还把产生的尾循环标为单阶段：

```cpp
auto resultLoops = loopUnrollByFactor(loop, unrollFactor);
// Do not pipeline the epilog loop.
if (succeeded(resultLoops) && resultLoops->epilogueLoopOp) {
  (*resultLoops->epilogueLoopOp)
      ->setAttr(pipelineStagesAttrName,
                mlir::IntegerAttr::get(IntegerType::get(ctx, 32), 1));
}
```

Triton DSL 中，`tl.range(..., loop_unroll_factor=2)` 可以表达这个选择。`tl.static_range` 则在前端生成代码时展开，具体交接见[控制流与 SSA](../frontend/ttir_control.md)。

## 5. 嵌套循环合并：保留每层的准备与收尾

### 5.1 为什么要把两层连接起来

内外两层循环往往会让后续软件流水只围绕内层构造。在内层结束、外层进入下一轮时，搬运与计算的重叠还需要重新建立。把可合并的嵌套循环组织成一条连续迭代序列，可以给流水 Pass 更大的调度范围。

这要求编译器知道内层每组的起点和终点：外层准备只做一次，内层计算按原顺序完成，外层收尾也只做一次。[nested 输入](../../../../../examples/triton/loop_optimizations/flatten.mlir)用整数累加把这些位置区分开：

```mlir
%r = scf.for %i = %c0 to %ni step %c1 iter_args(%total = %c0) -> i32 : i32 {
  %start = arith.addi %total, %c100 : i32
  %base = arith.muli %i, %c10 : i32
  %inner = scf.for %j = %c0 to %nj step %c1 iter_args(%s = %start) -> i32 : i32 {
    %value = arith.addi %base, %j : i32
    %next = arith.addi %s, %value : i32
    scf.yield %next : i32
  }
  %finish = arith.addi %inner, %c1000 : i32
  scf.yield %finish : i32
} {tt.flatten}
```

外层先加 100，内层每轮加 `10*i+j`，收尾再加 1000。当 ni=2、nj=3 时：

| 合并后的迭代位置 | 原来的 `(i,j)` | 本次计算 |
|---|---|---|
| 0 | (0,0) | 准备加 100，再加 0 |
| 1 | (0,1) | 加 1 |
| 2 | (0,2) | 加 2，收尾加 1000 |
| 3 | (1,0) | 准备加 100，再加 10 |
| 4 | (1,1) | 加 11 |
| 5 | (1,2) | 加 12，收尾加 1000 |

结果为 2236。合并后的循环维护“当前组内位置”和内外层状态，在组内位置为 0 时执行准备，在最后一个位置执行收尾。

### 5.2 实际状态与零次内层

`--tritongpu-fuse-nested-loops --canonicalize --cse` 的[输出](../../../../../examples/triton/results/loop_optimizations/flatten/after.ttir)先检查 nj 是否为 0。非零分支建立一个七状态循环；这些参数在产物中的对应关系是：

| 参数 | 保存的内容 |
|---|---|
| `%arg4` | 当前组内位置，最后一轮后归零 |
| `%arg5` | 外层 i，初始为 -1，在组开始时递增 |
| `%arg6` | 已完成外层组的 total |
| `%arg7` | 内层 j |
| `%arg8` | 内层当前累加值 |
| `%arg9`、`%arg10` | 本组准备阶段产生的 start 与 base |

准备阶段的 `scf.if` 由“组内位置为 0”控制；产生的 `%7#1` 是 base，`%7#2` 是本轮进入内层的累加值。真实计算片段如下：

```mlir
%8 = arith.addi %7#1, %6 : i32
%9 = arith.addi %7#2, %8 : i32
%10 = arith.addi %6, %c1_i32 : i32
%11 = arith.subi %2, %c1_i32 : i32
%12 = arith.cmpi eq, %arg4, %11 : i32
%13 = scf.if %12 -> (i32) {
  %16 = arith.addi %9, %c1000_i32 : i32
  scf.yield %16 : i32
} else {
  scf.yield %arg6 : i32
}
```

`%6` 是本轮 j，`%2` 是组长。前两条算出 `inner_sum + base + j`；`%12` 识别组尾，只有组尾才加 1000 并更新 total。

nj=0 时，原程序仍会在每个外层迭代执行准备与收尾，结果为 `1100*ni`。若简单把总次数设为 `ni*nj`，这些工作会全部消失。实际 Pass 为零次内层保留单独分支：

```mlir
%2 = scf.for %arg3 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg4 = %c0_i32) -> (i32)  : i32 {
  %3 = arith.addi %arg4, %c1100_i32 : i32
  scf.yield %3 : i32
} {tt.flatten}
```

### 5.3 选择条件与成本

固定源码的 [FuseNestedLoops.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/FuseNestedLoops.cpp#L1043)在普通路径选择带 `tt.flatten` 的一层外循环加一层内循环：

```cpp
return nest.nodes.size() == 2 && nest.root->children.size() == 1 &&
       nest.root->loop->hasAttr(kFlattenAttr);
```

Triton 的 `tl.range(..., flatten=True)` 提供这项提示。Pass 还整理循环不变量，把仅在收尾使用的廉价计算后移，并处理内层可能为空的分支，再构造合并循环。源码的 `ttg.always-fuse` 是另一条更强的选择入口。

得到的连续循环为后续调度创造机会，同时新增了组边界判断与携带状态。这个例子从内外各一个累加器变为七个循环参数，清楚展示了结构展开的成本。最终资源和吞吐需要结合具体 kernel 检查。

从一般结构看，完美嵌套可以主要靠迭代编号映射连接；带准备和收尾的非完美嵌套还需要一个小状态机，判断何时进入新组、何时提交外层结果。内层很短时，这些判断和额外状态所占比例可能较高；内层较长且原来反复排空、重启流水时，连续调度的机会更大。是否合并应同时考虑这两部分，而不是只数循环层数。

## 6. 观察与练习

[实验入口](../../../../../examples/triton/loop_optimizations/README.md)提供七个输入及统一运行方法；[参考结果](../../../../../examples/triton/results/loop_optimizations/report.json)记录参数与数值。每组的 `before.ttir`、`after.ttir` 是单个目标 Pass 的前后结果，`before/`、`after/` 中保存继续完整编译得到的 TTGIR、LLVM IR 与 PTX。

1. 在 `cse_equal.mlir` 中把 q 的初值改为 1。运行该组，核对循环携带参数、两条 store 的操作数；再解释初值相同而更新不同的变体为什么保留两个状态。
2. 对 `unroll` 使用 `--unroll-factor 3`。先写出 n=5 时主循环与尾循环各处理哪些 i、传递什么累加值，再对照 IR 与数值检查。运行方法与前题共用实验入口。
3. 推演题：把 `licm_read` 的 n 设为 0；把 `flatten` 的 ni 设为 2、nj 设为 0。分别指出原程序保留的访问和计算，以及变换后负责保留它们的条件。

## 验证范围与衔接

材料固定为 Triton 3.8.0、提交 `c01b6774b1865984607d89d89d3a10833de92037`。七组原生 Pass 的前后 IR 通过 verifier；RTX 4060 Laptop（sm_89）检查了 168 组完整 kernel 输出，覆盖零次、短循环、两种 mask、不同初值/更新及写入变体；展开因子 3 另外核对 12 组。后续完整编译可能继续简化这些程序，Pass 的直接效果以保存的前后 IR 为依据。这里没有性能测量。

循环整理完成后，搬运与计算仍可能顺序等待。下一步的[多缓冲与片上复用](../memory/buffering.md)处理不同轮次的数据存在哪里，[流水调度](./pipeline_schedule.md)再决定它们何时开始执行。累加器初始化与 select/if 的专项规则仍保留为后续扩展，当前四项机制对应的条件与真实产物已分别展开。
