---
order: 60
title: 规范化、组合改写与冗余消除
---

# 规范化、组合改写与冗余消除

前端为每个表达式生成正确的操作，得到的 IR 仍可能包含重复索引、绕行的地址计算和可折叠的形状操作。基础优化把这些结构整理成更直接的形式，为布局和目标实现提供清楚的输入。一个改写的核心是它的等价条件，而不是最终少了几条操作。

## 1. 三类简化各自使用的信息

常量折叠在输入已知时计算结果；规范化将一种局部结构变成约定的简单形式；CSE 复用具有相同输入和语义的已有计算。它们经常交替创造机会，例如折叠后两个地址表达式变得相同，再由 CSE 合并。

操作存在内存效果时，复用还依赖相关状态是否保持。浮点表达式的结合、收缩和精度改变，则需要遵守数值约定。通用驱动负责寻找机会，具体规则给出语义证明。

### 1.1 同一段 IR 中的连续机会

下面这份完整 TTIR 把三种机会放在一起，返回两个应当相同的指针：

```mlir
tt.func @cleanup(%p: !tt.ptr<f32>) -> (!tt.ptr<f32>,!tt.ptr<f32>) {
  %a=arith.constant 2 : i32
  %b=arith.constant 3 : i32
  %five=arith.constant 5 : i32
  %zero=arith.constant 0 : i32
  %sum=arith.addi %a,%b : i32
  %q=tt.addptr %p,%sum : !tt.ptr<f32>,i32
  %r=tt.addptr %p,%five : !tt.ptr<f32>,i32
  %s=tt.addptr %r,%zero : !tt.ptr<f32>,i32
  tt.return %q,%s : !tt.ptr<f32>,!tt.ptr<f32>
}
```

固定原生工具运行 `--canonicalize` 后，`2+3` 折叠为5，偏移零的 `%s` 被替换，留下：

```mlir
%c5_i32 = arith.constant 5 : i32
%0 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
%1 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
tt.return %0, %1 : !tt.ptr<f32>, !tt.ptr<f32>
```

接着运行 `--cse`：

```mlir
%c5_i32 = arith.constant 5 : i32
%0 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
tt.return %0, %0 : !tt.ptr<f32>, !tt.ptr<f32>
```

折叠先使两条 addptr 的操作数完全相同，CSE 再复用已有结果。三个原生[检查点](../../../../../examples/triton/results/canonicalization/cleanup/cse.mlir)分别有3、2、1条 addptr。地址计算没有读写指向的存储，复用这个指针值保持地址不变；对 load 的复用还要检查上一章的内存状态条件。

局部规范形式的价值是减少后续模式要识别的写法。若地址加零、重复广播和常量算术都保留下来，每个访存优化都要再处理这些表面差异。基础整理把结构集中起来，让专门变换使用更简单的输入。

## 2. 地址合并中的整数溢出

直觉上，`addptr(addptr(p,a),b)` 可以写成 `addptr(p,a+b)`。但如果 a、b 是窄整数，合并后的整数加法可能先溢出，而两次指针偏移经过扩展后的结果不同。

以 i32 为例，a=2147483647、b=1。先以 64 位地址计算两次偏移得到前进 2147483648 个元素；若先执行 i32 加法，结果回绕为负数，再扩展就朝相反方向偏移。因此需要证明合并加法不会溢出，或者采用与指针计算相容的宽度。

[Combine.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/Combine.cpp)的 `isAddPtrOffsetCombinable` 先检查类型相同；64 位偏移可走对应路径，较窄的常量偏移通过 `sadd_ov` 检查有符号溢出。未知的窄整数没有得到这项证明时，保留原结构。

### 2.1 把数学等式还原为有限位宽运算

先看可合并的实际输入：

```mlir
tt.func @positive(%p: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %a=arith.constant 10 : i32
  %b=arith.constant 15 : i32
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %r : !tt.ptr<f32>
}
```

运行 `--triton-combine` 得到：

```mlir
tt.func @positive(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %c25_i32 = arith.constant 25 : i32
  %0 = tt.addptr %arg0, %c25_i32 : !tt.ptr<f32>, i32
  tt.return %0 : !tt.ptr<f32>
}
```

从“先前进10个元素，再前进15个元素”改为直接前进25个元素，省掉一层依赖。下面的溢出检查决定哪些偏移可以这样合并。

合并前，两个偏移分别参与指针计算；合并后，多了一次在偏移类型中的 `a+b`。这次新运算正是证明的重点。

| a、b 的信息 | 当前 helper 的决定 | 依据 |
|---|---|---|
| 类型不同 | 拒绝 | 需要额外定义公共类型及扩展语义 |
| 相同 64 位类型 | 允许对应合并路径 | 与该指针偏移路径采用的宽度一致 |
| 相同窄类型，常量且和可表示 | 允许 | 可直接检查有符号加法没有溢出 |
| 相同窄类型，常量和溢出 | 拒绝 | 新加法改变偏移数值 |
| 相同窄类型，至少一个未知 | 保留 | 此 helper 没有获得范围证明 |

源码用 `getDefiningOp` 追溯常量，也识别 splat 的标量常量和 dense splat 常量。这一步让块中每个位置的相同偏移也能使用同一项证明。`sadd_ov` 返回加法结果并报告溢出，规则采用报告作为是否改写的条件。

若希望支持未知窄整数，可以引入范围分析，证明 a∈[0,7]、b∈[0,15] 时和属于 [0,22]。这是一种有依据的扩展方向；直接删除常量条件则会让溢出反例进入改写。

提取常量的 helper 之后，实际判断是：

```cpp
if (first.getType() == second.getType()) {
  // Whether bitwidth of element type is equal to pointer
  if (getElementTypeOrSelf(first.getType()).getIntOrFloatBitWidth() == 64)
    return true;

  // first + second does not overflow
  auto firstVal = GetConstantIntValue(first);
  auto secondVal = GetConstantIntValue(second);
  if (firstVal && secondVal) {
    bool overflow = false;
    auto resVal = firstVal->sadd_ov(*secondVal, overflow);
    return !overflow;
  }
}
return false;
```

10与15得到可表示的25，接受；`2147483647` 与1的有符号和溢出，拒绝；动态 i32 取得不到两份常量，走到最后的 false。动态 i64 则在前面的宽度判断返回 true。实际[七组结果](../../../../../examples/triton/results/canonicalization/offsets/after.mlir)分别触发这些路径：

| 输入偏移 | Combine 后 addptr 数量 | 变化 |
|---|---:|---|
| i32：10、15 | 1 | 偏移成为25 |
| i32：-10、3 | 1 | 偏移成为-7 |
| i32：最大值、1 | 2 | 保留两次偏移 |
| i32：1；i64：2 | 2 | 类型不同，保留 |
| 动态 i32、i32 | 2 | 未证明新整数加法安全 |
| 动态 i64、i64 | 1 | 创建 i64 加法与一个 addptr |
| i32：10、15，同时返回中间指针 | 2 | 结果分别直接偏移10和25，中间结果继续有使用者 |

### 2.2 将规则接到 PatternRewriter

匹配负责从两层 addptr 中取得 p、a、b，helper 负责回答合并是否成立，改写负责生成加法与新 addptr，再替换外层结果。实际规则声明位于 [`Combine.td`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/Combine.td#L17)：

```tablegen
def CombineAddPtrPattern : Pat<
        (TT_AddPtrOp:$src (TT_AddPtrOp $ptr, $idx0), $idx1),
        (TT_AddPtrOp:$dest $ptr, (Arith_AddIOp $idx0, $idx1, DefOverflow)),
        [(Constraint<CPred<"isAddPtrOffsetCombinable($0, $1)">> $idx0, $idx1)],
        [(CopyDiscardableAttrs $src, $dest)]>;
```

第一行匹配两层指针偏移，第二行描述替代结果，第三行调用合法性判断，最后一行处理可保留的属性。TableGen 生成 C++ Pattern，Combine Pass 将它加入 `RewritePatternSet`，再交给 `applyPatternsGreedily`。规则的工作过程是：

```text
root: addptr(inner, b)
  inner 的定义必须为 addptr(p, a)
  检查偏移是否可合并
  创建 sum = a+b
  创建 result = addptr(p, sum)
  用 result 替换 root 的 uses
```

原 inner 若还有别的使用者会继续存在；只有所有 uses 都消失且操作可删除时，后续清理才移除它。结构收益因此也取决于共享关系。

## 3. 广播与归约的组合

矩阵乘可以写成广播后的逐元素乘再沿公共维归约。识别这种结构可以将其改为 dot，为矩阵指令提供入口。但需要核对广播轴、形状、合并算术和精度条件。

规则从广播轴和归约轴重建索引对应，检查合并体的算术形式，再决定是否将归约替换成 dot。源码中的 `CombineBroadcastMulReducePattern` 将这些结构关系作为匹配依据；它替换归约结果，中间乘积若还有其他使用者则继续保留。

### 3.1 从下标关系识别 dot

设 X[M,K]、Y[K,N]，广播后相乘得到 T[M,K,N]：`T[m,k,n]=X[m,k]*Y[k,n]`。沿轴 1 求和得到 `C[m,n]=Σk T[m,k,n]`。这条等式给出可识别为矩阵乘的原因。

若归约轴改为 0，结果成为 `[K,N]`，已经是另一项计算；若中间 T 还要返回，dot 只替代最终归约也无法直接消去 T 的所有生成成本。匹配应从 shape、broadcast 轴和合并 region 取得事实，再决定替换范围。

真实规则还检查所支持的元素类型与合并形式。数学关系找到候选，有限精度语义和实现契约决定当前编译器能否采用它。

### 3.2 真实的结构恢复

固定上游测试中的一个 FP32 例子先构造 `32×16×32` 的乘积块，再沿中间维归约：

```mlir
%0 = tt.expand_dims %arg0 {axis = 2 : i32} : tensor<32x16xf32> -> tensor<32x16x1xf32>
%1 = tt.broadcast %0 : tensor<32x16x1xf32> -> tensor<32x16x32xf32>
%2 = tt.expand_dims %arg1 {axis = 0 : i32} : tensor<16x32xf32> -> tensor<1x16x32xf32>
%3 = tt.broadcast %2 : tensor<1x16x32xf32> -> tensor<32x16x32xf32>
%4 = arith.mulf %1, %3 : tensor<32x16x32xf32>
%5 = "tt.reduce"(%4) <{axis = 1 : i32}> ({
^bb0(%arg2: f32, %arg3: f32):
  %6 = arith.addf %arg2, %arg3 : f32
  tt.reduce.return %6 : f32
}) : (tensor<32x16x32xf32>) -> tensor<32x32xf32>
tt.return %5 : tensor<32x32xf32>
```

实际 `--triton-combine` 输出把这段块运算恢复为一个 dot：

```mlir
%cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32>
%0 = tt.dot %arg0, %arg1, %cst : tensor<32x16xf32> * tensor<16x32xf32> -> tensor<32x32xf32>
tt.return %0 : tensor<32x32xf32>
```

dot 的第三个输入是零累加器，对应原式中只计算乘积之和。输入仍是原来的两个矩阵，输出仍是 `32×32`。编译器现在可以直接看到矩阵乘结构，后续选择布局与矩阵实现；原来的广播块是逻辑值，并未在此阶段分配一个全局中间数组。

### 3.3 哪些条件控制这条规则

匹配按以下结构逐层向输入追溯：

| 检查 | 使用的信息 | 条件的含义 |
|---|---|---|
| 三维输入、axis=1 | reduce 的类型与属性 | 归约公共维 K，保留 M/N |
| 合并体仅为浮点加法和 return | Region 内操作与元素位宽 | 确认求和形式，helper 接受不超过32位的加法 |
| reduce 输入来自 mulf | 定义操作 | 确认逐元素乘积 |
| 两个乘数来自 broadcast，再追到 expand_dims | use-def 链 | 取得未广播的两份矩阵 |
| 左侧只沿轴2广播，右侧只沿轴0广播 | 源/目标形状与增加维度的轴 | 确保分别对应 `X[m,k]` 与 `Y[k,n]` |
| M/N 至少16 | 广播后形状 | 满足当前规则选择这条路径的尺寸门槛 |

最后一项实际写作：

```cpp
if (broadcastLhsShape[2] < 16 || broadcastRhsShape[0] < 16)
  return failure();
```

这些条件既包含数学对应，也包含当前实现的接受范围。例如 M 改为8仍是矩阵乘，但此规则保留广播乘归约。另一个反例让 K=1 的输入同时广播到 K=16：归约会把同一个乘积加16次，直接对原矩阵做 dot 只有一次，因此必须拒绝额外的 K 维广播。

[配套输入](../../../../../examples/triton/canonicalization/broadcast_reduce.mlir)包含上述正例、额外广播、错误归约轴以及 M=8 四个函数。只有正例改写成 dot，其余保留原结构。创建 DotOp 时源码指定 `InputPrecision::IEEE`；进一步采用哪种目标指令由后续路径决定。

## 4. 为什么需要反复运行整理 Pass

一个 Combine 规则产生的新形式可能暴露新的常量和重复值。后续布局或流水也会创建新的地址计算，因此 canonicalize、CSE 在 pipeline 中多次出现。每次面对的 IR 与可用事实不同。

选择规则时优先考虑稳定、常见且可清楚证明的形式。复杂专用规则需要额外维护和回归，应以实际程序、收益和覆盖边界支持其价值。

## 5. 单 Pass 与局部修改任务

在 blog 根目录运行 `python examples/triton/canonicalization/observe.py`，固定 `triton-opt` 会保存本篇三组输入的实际检查点和逐函数操作数量。默认输出到 `examples/triton/runs/canonicalization/`，完整参考见[结果记录](../../../../../examples/triton/results/canonicalization/report.json)。指针用例只构造和比较 IR，没有解引用巨大或负偏移地址。

已有 [fold_offset.mlir](../../../../../examples/triton/fold_offset.mlir)展示加零被 canonicalizer 消去。进一步使用[局部修改任务](../guides/local_changes.md)的 T1：在隔离的源码副本中补全指针偏移合并判断，覆盖普通常量、负数、溢出和类型不一致。

先运行原始规则观察结果，再只改变一项证明条件。通过配套结构检查器和上游 FileCheck 测试检查应发生和应拒绝的变化；对地址差异用整数模型推演。只测 a=1、b=2 无法揭示溢出反例。

完成后解释三点：规则省去了什么；它依赖哪些已知事实；如果放宽匹配，哪个反例首先破坏语义。

另一个局部观察任务：复制 `broadcast_reduce.mlir`，只保留 M=8 的 `small_m` 函数，将 M 改为16，并同步所有受影响的类型。先沿条件表预测是否改写，再通过 `observe.py --input 修改后的.mlir --output 自己的目录` 核对。

### 验证范围

正文对应 Triton 3.8.0 的原生 canonicalizer、CSE 和 Combine，共12个函数及一个尺寸变体通过解析和变换检查；地址反例用有限位宽整数模型核对，矩阵对应以可精确表示的小整数数据验证索引关系。尚无这些规则的 GPU 性能测量，浮点归约树与矩阵目标实现的误差在后续数值/矩阵篇展开。
