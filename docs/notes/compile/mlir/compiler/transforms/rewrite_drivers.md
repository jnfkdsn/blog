---
order: 4
title: 改写驱动：规则如何协作与收敛
updated: 2026-11-24
---

# 改写驱动：规则如何协作与收敛

[上一章](./rewriting)已经把一次加零消除拆成匹配、替换和驱动调用，并解释了修改通知的作用。本篇继续研究：多条规则共同工作时，怎样决定下一步处理谁，怎样解释最终输出，又怎样保证处理能停下来。

这里逐步扩展 `twice`，比较真实运行结果。规则都由同一套 Pattern 接口表达；变化的是规则集合和驱动配置。可以先读前四节理解协作过程，其余各节在需要选择策略或排查行为时查阅。

## 1. 从一次修改扩展到一组规则

在上一章输入的基础上，再增加一处加零，让 `%r` 的两个输入分别来自 `%a` 和 `%b`：

<!-- mlir-example: rewriting-input -->
```text
module {
  func.func @twice(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %a = arith.addi %x, %zero : i32
    %b = arith.addi %x, %zero : i32
    %r = arith.addi %a, %b : i32
    return %r : i32
  }
}
```

这一轮准备三条规则：

| 规则 | 匹配与改写 | 为后续创造的机会 |
|---|---|---|
| A：RemoveAddZero | `addi(x, 0) → x` | `%r` 的两个输入可能变成同一个 Value |
| B：DoubleToMul | `addi(x, x) → muli(x, 2)` | 新建一个可以继续处理的乘法 |
| C：MulTwoToShift | `muli(x, 2) → shli(x, 1)` | 本组规则不再处理这个移位 |

三条规则都处理标量 signless i32，要求无 overflow flags，并通过常量操作识别零、二和一。在固定宽度回绕语义下，这些改写保持计算结果，适合用来观察多条规则如何接力。目标机器上选择乘法还是移位，还要结合指令成本。

如果先访问 `%r`，它的输入还是两个不同 Value，B 不匹配。处理 A 之后，`%r` 的输入改变，原先的结论就过时了。即使原始 IR 按定义顺序访问，能及时处理 `%r`，B 新建的乘法也不一定属于原先收集的操作列表，C 仍可能错过它。

因此，要完成整组改写，除了规则本身，还需要保存待处理对象，并在 IR 变化后更新这份记录。这个待处理集合通常称为 **worklist**。上一章解释的修改通知，在这里用于维护工作表，让刚刚出现的机会能够继续被处理。

加零规则 `RemoveAddZero` 的完整定义见[上一章的实现附录](./rewriting#完整实现与复现)。下文补上另外两条规则，并让它们作用于同一个函数。

## 2. 创建新操作后，怎样把控制权交回 driver

第二条规则把两个相同输入的加法变成乘法：

<!-- cpp-example: double -->
```cpp
struct DoubleToMul : OpRewritePattern<arith::AddIOp> {
  explicit DoubleToMul(MLIRContext *context, unsigned benefit = 1)
      : OpRewritePattern(context, benefit) {
    setDebugName("DoubleToMul");
  }
  LogicalResult matchAndRewrite(arith::AddIOp op,
                               PatternRewriter &rewriter) const override {
    if (!op.getType().isSignlessInteger(32) ||
        op.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        op.getLhs() != op.getRhs())
      return failure();
    llvm::errs() << "APPLY DoubleToMul\n";
    auto two = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 2, 32);
    auto mul = rewriter.create<arith::MulIOp>(op.getLoc(), op.getLhs(), two);
    rewriter.replaceOp(op, mul.getResult());
    return success();
  }
};
```

`op.getLhs() == op.getRhs()` 检查两个 operand 是否引用同一个 Value。输入分别为 `%a` 和 `%b` 时检查失败；加零消除让它们都指向 `%x` 后，检查才会成功。因此 A 对 use 的修改直接创造了 B 的匹配条件。

常用 driver 在尝试规则时把 rewriter 的插入点设到 root 之前，本例据此插入常量和乘法。若规则改变插入点，仍需自己保证所需输入在那里可用。新乘法使用 `%x` 和新常量，没有使用旧加法的结果，因此可以在转接旧结果的使用后删除旧加法。

第三条规则消费刚创建的乘法：

<!-- cpp-example: shift -->
```cpp
struct MulTwoToShift : OpRewritePattern<arith::MulIOp> {
  explicit MulTwoToShift(MLIRContext *context) : OpRewritePattern(context, 1) {
    setDebugName("MulTwoToShift");
  }
  LogicalResult matchAndRewrite(arith::MulIOp op,
                               PatternRewriter &rewriter) const override {
    if (!op.getType().isSignlessInteger(32) ||
        op.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        !isIntegerConstant(op.getRhs(), 2))
      return failure();
    llvm::errs() << "APPLY MulTwoToShift\n";
    auto one = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, 32);
    rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, op.getLhs(), one);
    return success();
  }
};
```

`replaceOpWithNewOp` 将前一段的两步合成一次调用：创建新的移位操作，用其结果替换旧乘法的结果，再删除旧乘法。

A、B、C 的代码都没有自己维护循环，也没有递归调用其他 Pattern。每条规则完成局部修改并返回，是否继续应用另一条规则由 driver 决定。

## 3. 将规则交给 Greedy driver

用 `RewritePatternSet` 收集规则实例：

<!-- cpp-example: population -->
```cpp
patterns.add<RemoveAddZero, DoubleToMul, MulTwoToShift>(&context);
```

这里的 `patterns` 是 `RewritePatternSet`，构造时已关联当前 Context。随后通过 `FrozenRewritePatternSet frozen(std::move(patterns))` 固定这组规则，供 driver 查询和应用。本例的集合中包含显式加入的 A、B、C，待处理 IR 会在应用规则时继续变化。

为了明确观察 A、B、C 的作用，本篇主例采用以下配置：

<!-- cpp-example: driver -->
```cpp
GreedyRewriteConfig config;
config.fold = false;
config.cseConstants = false;
config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
```

在 LLVM 20.1.8 中，Greedy driver 的 folding 和常量 CSE 默认启用；这里显式关闭它们及 Region 简化，减少其他机制对主例的影响。简单的死代码清理仍然存在，稍后会看到它删除无用常量。

应用规则时传入函数 `fn`：

<!-- cpp-example: apply -->
```cpp
result = applyPatternsGreedily(fn, frozen, config, &changed);
llvm::errs() << "converged=" << succeeded(result)
             << " changed=" << changed << "\n";
```

这个入口把 `fn` 的各 Region 作为处理范围，要求容器满足相应隔离约束。本例因此对函数 body 内的操作尝试 A、B、C，`func.func` 作为容器保留。

本地版本还保留了旧接口 `applyPatternsAndFoldGreedily`，其包装会开启 folding。本文使用 `applyPatternsGreedily` 并显式配置行为，具体接口以固定版本头文件为准。

## 4. 沿一次真实运行追踪 worklist

对本篇输入，`greedy` 模式打印的成功轨迹是：

```text
APPLY RemoveAddZero
APPLY RemoveAddZero
APPLY DoubleToMul
APPLY MulTwoToShift
converged=1 changed=1
```

可以据此还原以下数据变化：

| 修改 | 发生的变化 | 需要 driver 获知的信息 |
|---|---|---|
| A 替换第一条加零 | `%r` 的一个输入改成 `%x` | 使用旧结果的操作发生修改 |
| A 替换第二条加零 | `%r` 的两个输入都成为 `%x` | 原先不匹配 B 的位置现在可能匹配 |
| B 替换 `%r` | 创建 `muli(x, 2)` | 新操作需要进入后续处理范围 |
| C 替换乘法 | 创建 `shli(x, 1)` | 旧乘法被删除，新操作与其依赖可能需要处理 |

表中每一步都使后续操作获得新的匹配机会。Greedy 先按初始遍历顺序准备 worklist；改写开始后，再通过通知把符合处理范围和 strictness 条件的操作加入工作表。实际处理顺序由初始顺序、修改通知和配置共同决定。

例如 `GreedyPatternRewriteDriver.cpp` 的 `notifyOperationInserted` 和 `notifyOperationModified` 都会走到 `addToWorklist(op)`。删除操作时，driver 还会维护工作表和相关记录，并考虑受影响的生产者；转接 use 时，对相应用户的修改通知也会影响后续处理。

因此，worklist 会随 IR 修改而更新：已有操作可以重新入队，新操作也可以进入处理范围。Driver 利用这些通知集中处理受影响的部分。

最终输出是：

<!-- mlir-example: rewriting-greedy-output -->
```text
module {
  func.func @twice(%arg0: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.shli %arg0, %c1_i32 : i32
    return %0 : i32
  }
}
```

A/B/C 没有显式删除原来的零常量和乘法使用过的常量 2。它们失去用途后，由 Greedy driver 的简单 DCE 清理。解释这份输出时，要同时识别“Pattern 替换了操作”和“driver 清理了无用操作”这两类行为。

## 5. 同一组规则换成 Walk driver 会发生什么

现在保持规则集合不变，改用 `walkAndApplyPatterns(fn, frozen)`。这个 driver 做一次后序遍历，不重新访问被修改或新替换出的操作，也不做 folding 与 DCE。

本例原有操作按序被处理，A 改变了 `%r` 的输入，因此走到原来的 `%r` 时 B 能成功；但 B 新创建的乘法不会在同一轮被继续匹配，C 没有应用。

实际输出为：

<!-- mlir-example: rewriting-walk-output -->
```text
module {
  func.func @twice(%arg0: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.muli %arg0, %c2_i32 : i32
    return %0 : i32
  }
}
```

输出仍是有效 IR，计算停在乘法，无用零常量也被保留。这对应 Walk 的处理方式：一次后序遍历，保留 folding 和 DCE 之外的原有内容。使用 Walk 时，规则的删除范围应局限于当前匹配 root 及其子结构，以保持遍历有效。

驱动的选择取决于规则的需求：一次局部遍历可用 Walk；需要继续处理修改后或新建的操作时，可用 Greedy。后续的 Dialect Conversion 会进一步按目标合法性组织转换，并处理类型变化。

## 6. 原地更新同样需要通知

不一定每次都创建替代 Operation。有时只需改变原操作的 operands 或属性。例如将 `addi(0, x)` 规范到 `addi(x, 0)`，让只检查 RHS 的 A 接着处理：

<!-- cpp-example: inplace -->
```cpp
struct MoveZeroToRhs : OpRewritePattern<arith::AddIOp> {
  explicit MoveZeroToRhs(MLIRContext *context) : OpRewritePattern(context, 1) {
    setDebugName("MoveZeroToRhs");
  }
  LogicalResult matchAndRewrite(arith::AddIOp op,
                               PatternRewriter &rewriter) const override {
    if (!op.getType().isSignlessInteger(32) ||
        op.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        !isIntegerConstant(op.getLhs(), 0) || isIntegerConstant(op.getRhs(), 0))
      return failure();
    Value lhs = op.getLhs(), rhs = op.getRhs();
    llvm::errs() << "APPLY MoveZeroToRhs\n";
    rewriter.modifyOpInPlace(op, [&] { op->setOperands(ValueRange{rhs, lhs}); });
    return success();
  }
};
```

`modifyOpInPlace` 把修改包在 start/finalize 通知之间。底层的 `setOperands` 仍然负责重接 use-list；外层通知使 driver 知道这个 root 已改变。直接调用 `setOperands` 而不通知，就可能漏掉重新处理它的机会。

这条规则通过匹配条件保证进展：只有左侧为零、右侧非零时才交换。交换后条件失效，因此同一个状态只处理一次。如果允许无条件交换，左右输入就可能反复调换，使 driver 持续收到修改通知。

配套例子的输入是：

<!-- mlir-example: rewriting-left-zero -->
```text
module {
  func.func @twice(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %r = arith.addi %zero, %x : i32
    return %r : i32
  }
}
```

实际成功轨迹为 `MoveZeroToRhs → RemoveAddZero`，最终函数直接返回 `%x`。第一次修改保留了原 Operation 身份，第二次才将它替换并删除。

`modifyOpInPlace` 依次发送 start 通知、执行修改函数、发送 finalize 通知。这套基础接口由调用者负责保存和恢复需要撤销的状态，`cancelOpModification` 本身仅提供取消通知。因此普通 Greedy Pattern 应先完成匹配检查，确认可改写后再修改 IR，并返回 success。

## 7. Benefit 与候选规则的选择

给同一个 root 再增加一种方案：直接把 `addi(x, x)` 改成 `shli(x, 1)`，命名为 `DoubleToShift`。它与 B 都能匹配这个加法。

<!-- mlir-example: rewriting-double-input -->
```text
module {
  func.func @twice(%x: i32) -> i32 {
    %r = arith.addi %x, %x : i32
    return %r : i32
  }
}
```

只提供这两条竞争规则、关闭 folding，实际对照结果为：

| 配置 | 命中的规则 | 输出中的计算 |
|---|---|---|
| DoubleToMul benefit=2，DoubleToShift benefit=1 | DoubleToMul | `muli(x, 2)` |
| DoubleToMul benefit=1，DoubleToShift benefit=2 | DoubleToShift | `shli(x, 1)` |

在常用默认策略下，driver 对当前 root 优先尝试 benefit 更高的候选；高 benefit 候选不匹配时，再尝试较低的候选。Benefit 由规则作者在构造 Pattern 实例时设置，可以反映目标相关的偏好。

这种优先级作用于当前 root。Greedy 选择当前可用的高优先级方案后，继续处理修改带来的新机会，通常沿选定路径推进。若需要先对整个函数执行 B、再执行 C，应把两组规则分阶段调用。若要按性能选择方案，则需要另外的成本估计或测量。

每条规则都应在自己的匹配条件下保持语义。这样，即使同一 benefit 的候选选择顺序发生变化，改写结果仍然正确。

## 8. Fold、canonicalize 与自定义 Pattern 的交界

还有一种容易误判的现象：规则集合为空，IR 仍然可能变化。

在同一主例上，配套程序的 `empty` 模式关闭 folding，`fold-only` 模式开启 folding；两者都不加入 A/B/C，也关闭常量 CSE 和 Region 简化。实测如下：

| 模式 | 自定义 Pattern 成功记录 | 结果 |
|---|---|---|
| empty | 无 | 当前主例保持原样，`converged=1 changed=0` |
| fold-only | 无 | 加零折叠，函数剩下 `addi(x, x)`，`converged=1 changed=1` |

fold-only 的实际输出为：

<!-- mlir-example: rewriting-fold-output -->
```text
module {
  func.func @twice(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    return %0 : i32
  }
}
```

这里的加零由操作自己的 fold hook 处理，无用常量随后被清理。要区分这条路径与规则 A，可同时观察输出 IR 和 Pattern 的 `APPLY` 日志。

三者的关系可以这样区分：

| 机制 | 提供什么 | 谁应用它 |
|---|---|---|
| Op 的 fold hook | 受限制的局部折叠，返回已有 Value 或常量 Attribute，也可支持 root 原地折叠 | Builder、Greedy driver 等调用者 |
| RewritePattern | 可以创建新操作、匹配较大结构的改写规则 | 选定的 Pattern driver |
| canonicalize Pass | 汇集注册方言/操作的 canonicalization patterns，并配置通用规范化过程 | PassManager 调度，内部使用 Greedy driver |

fold hook 使用已有 Value、常量 Attribute 或 root 的原地修改来表达折叠。返回常量 Attribute 时，调用者负责按方言设施创建常量操作。需要创建其他新操作时，可以使用 RewritePattern。要让自定义 Pattern 由 `canonicalize` 使用，还需通过 Op 或方言的 canonicalization 入口注册，具体接入随操作定义展开。

Greedy 的死代码清理独立于 folding 开关：即使规则集合为空，可删除的死操作仍可能被清理。`changed=true` 汇总整次驱动对 IR 的修改；某条 Pattern 是否成功应用，则看它自己的执行记录。

## 9. 停下来、没有变化与收敛失败

对当前 A/B/C，可以提出一个终止理由：先看剩余加法数量，再看剩余乘法数量，组成字典序度量。A 减少加法；B 虽增加乘法，但减少加法；C 在加法数量不变时减少乘法。没有规则重新制造加法，度量会下降，因此这组规则没有加法/乘法之间的往返循环。

现在把 C 换成反向规则 `muli(x, 2) → addi(x, x)`，就得到：

```text
addi(x, x) → muli(x, 2) → addi(x, x) → muli(x, 2) → ...
```

两条规则各自保持算术语义，却反复撤销对方的结果。检查一组规则时，既要确认每次改写的正确性，也要确认连续应用能够停止。

配套程序的 `cycle` 模式只运行这两条规则，并同时设置 `maxIterations=2` 和 `maxNumRewrites=4`。本地执行记录了八次交替改写，然后返回：

```text
converged=0 changed=1
```

一次外层 iteration 包含工作表处理、Region 简化等阶段，其中可以应用多次 Pattern。这个反例会在处理工作表时不断制造新候选，因此同时限制外层迭代次数和每轮改写次数，才能及时停止循环。

达到上限后，driver 返回失败，并保留此前已经完成的修改。本例此时的 IR 仍通过 verifier，还带有尚未清理的死常量。上限帮助工具退出异常循环；要解决这个循环，需要调整相互撤销的规则。

`setHasBoundedRewriteRecursion()` 用于声明某条规则能安全地重复应用。例如，每次剥离一轮循环，剩余可剥离次数持续下降，就给出了终止依据。这个依据由规则作者保证；多条规则组合时，还需要检查它们是否会重新创造对方刚消除的状态。

最后区分三个层次的返回语义：

| 层次 | success / failure 的含义 |
|---|---|
| 单条 Pattern | 已完成一次改写 / 当前规则不匹配 |
| Greedy driver | 在配置范围内完成收敛 / 未能在限制内完成收敛 |
| Pass | 由 Pass 的整体契约决定是否失败；可按需求将 driver failure 转为 `signalPassFailure()` |

当所有候选都已处理，且没有规则可继续应用时，Greedy 到达不动点。若任务还要求消除某类操作，则需检查这一目标；后续的 Dialect Conversion 用 legality 契约表达并检查这类要求。

## 10. 用有限的源码路径解释一次改写

源码不必从头读到尾。围绕“规则 B 创建乘法，规则 C 为什么接着执行”，选择下面这条路径：

1. `PatternApplicator` 选择候选、设置插入点并调用 `matchAndRewrite`。
2. B 通过 rewriter 创建乘法、替换旧加法，进入 `RewriterBase` 的修改方法。
3. Greedy driver 收到插入、修改或删除通知，维护 worklist。
4. 工作表取出新乘法，为这个 root 尝试相应类型的规则。

需要解释“为什么没有改”时，先定位是哪一种情况：root 类型未进入候选、匹配条件不满足、操作不在 driver 范围内、被其他机制提前处理，或者达到停止上限。然后再查看 debug name、成功轨迹和 `notifyMatchFailure` 提供的原因。

支持 LLVM 调试日志的工具可以使用 `-debug-only=greedy-rewriter` 查看驱动过程，具体取决于构建配置和命令行支持。本章工具使用 `APPLY ...` 日志记录成功规则，再用输出 IR 核对变化。

DRR、PDL/PDLL 提供了声明式的规则表达方式。这些规则同样交给 driver 应用，并遵循相应的修改协议和合法性条件。

## 把这些机制带回一个 Pass

现在可以把执行过程连起来：Pass 准备规则集合与范围，driver 选择 root 和候选规则，Pattern 完成局部改写，rewriter 把修改通知回 driver。Driver 再按照配置决定是否继续处理，并把收敛结果交还 Pass。

接下来[实现并测试一个小 Pass](../../tutorials/first_pass)把这些调用放入 `runOnOperation()`，补上注册、构建和正反例测试。优先掌握能够实现这一闭环的部分，其他驱动配置可在实验中按需回查。

## 依据与复现

本章使用 LLVM 20.1.8。配套 [rewriting-demo](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/docs/rewriting) 提供文中的规则、输入和驱动配置。切换 Greedy、Walk 与 folding 模式，可以对照成功规则日志和输出 IR，观察新操作是否继续被处理、无用常量何时被清理。

固定版本源码入口：

- [PatternMatch.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/PatternMatch.h) / [PatternMatch.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/PatternMatch.cpp)：Pattern、替换/删除通知、原地修改协议。
- [PatternApplicator.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Rewrite/PatternApplicator.cpp)：候选选择、benefit 与匹配调用。
- [GreedyPatternRewriteDriver.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h) / [实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp)：范围、配置、worklist、修改通知与停止条件。
- [WalkPatternRewriteDriver.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/WalkPatternRewriteDriver.h)：单轮遍历与不重新访问的契约。
- [Canonicalizer.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Canonicalizer.cpp)：汇集方言/操作规则并调用 driver。

概念说明见 [Pattern Rewriting](https://mlir.llvm.org/docs/PatternRewriter/) 与 [Operation Canonicalization](https://mlir.llvm.org/docs/Canonicalization/)；本章的接口与默认配置对应上面的 LLVM 20.1.8 源码。
