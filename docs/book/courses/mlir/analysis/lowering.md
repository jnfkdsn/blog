---
title: 展开限幅前后，哪一层能消除比较
description: 对照 my 方言的上界接口、最小值传递与 MLIR 整数范围优化，解释同一结论的不同来源。
keywords: IntegerRangeAnalysis、InferIntRangeInterface、int-range-optimizations、阶段顺序、降低、规范化
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 展开限幅前后，哪一层能消除比较

把 `my.clamp` 降成 `arith.maxsi` 和 `arith.minsi`，原先那个带上界接口的对象就消失了。比较会不会也从此失去优化机会？

回到[两个条件执行函数](../../../../../examples/mlir/scalar-compiler/dialect/inputs/join.mlir)。只改变其中一个因素，先检查比较在哪一步消失，再看最终会执行什么。

## 同一份展开结果，三种分析能力

[第 19 章保存的展开结果](../../../../../examples/mlir/scalar-compiler/dialect/results/join.mlir)里，`@limited` 的跳过路径使用外层限幅结果，进入路径再做一次限幅。把 SSA 名换回熟悉的写法，外层计算是

```mlir
%nonlow = arith.maxsi %x, %minus4 : i32
%p = arith.minsi %nonlow, %twenty : i32
```

第一条只能告诉我们下界。即便把它的结果完全当作任意整数，第二条仍保证上界为 20。这正是只懂最小值也能恢复证明的原因。区域内的上界 7 同理。

| 输入和操作 | `@join` | `@limited` |
| --- | --- | --- |
| 原操作，`--my-use-bound` 只查直接定义 | 保留 | 保留 |
| 原操作，本章的稀疏传播和替换 | 保留 | 替换 |
| 展开后，只用 `--canonicalize` | 保留 | 保留 |
| 展开后，稀疏传播但忽略 `minsi` | 保留 | 保留 |
| 展开后，启用 `--course-min=facts` 并替换 | 保留 | 替换 |
| 展开后，`--int-range-optimizations` | 保留 | 直接返回 1 |

表里的“保留”指仍有那条比较。两种替换都只改出一位真值。最后一行[实际生成的函数](../../../../../examples/mlir/scalar-compiler/analysis/results/integer.mlir)更短。可以从 `analysis` 目录对同一输入重跑后面几行。

```sh
file=../dialect/results/join.mlir
for rule in ignore facts
do
  ../runs/analysis/course-opt "$file" --course-min="$rule" --course-solve --course-replace
done
"$LLVM/bin/mlir-opt" "$file" --canonicalize
"$LLVM/bin/mlir-opt" "$file" --int-range-optimizations
```

## 通用整数范围分析怎样得到真值

跟进 [`IntRangeOptimizationsPass`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/Transforms/IntRangeOptimizations.cpp#L472-L495)，首先会见到熟悉的 `DataFlowSolver`。这里加载了死代码分析和 `IntegerRangeAnalysis`。后者在[访问操作](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/IntegerRangeAnalysis.cpp#L63-L106)时寻找 `InferIntRangeInterface`，把输入范围交给具体操作推导输出范围。

第 23 章还专门加载了 `SparseConstantPropagation`，这里却没有。范围分析怎样让分支分析读到一个常量？[`IntegerValueRangeLattice::onUpdate`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/IntegerRangeAnalysis.cpp#L40-L61) 在范围变化时，主动查找同一值的 `Lattice<ConstantValue>`。范围能确定唯一整数，就把这个整数合进去，否则合入未知常量，并在变化时通知订阅者。这条从范围到常量的联系是实现明确建立的。我们自己的 `Forward` 只更新 `Fact`，没有做这一步。

对本例，沿有符号范围手算一遍即可。[最大值与最小值的规则](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/InferIntRangeInterfaceImpls.cpp#L187-L213)把任意 `i32` 先限制到 $[-4,2^{31}-1]$，再限制到 $[-4,20]$。进入区域后是 $[-4,7]$，跳过是 $[-4,20]$。同时覆盖两者的区间仍是 $[-4,20]$。

本章工具的结论附在比较的**左操作数**上，还要自己找右侧常量和谓词。这里可以再往前走一步。[`CmpIOp::inferResultRanges`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/InferIntRangeInterfaceImpls.cpp#L294-L309) 用左右范围和谓词计算比较结果。最大可能的左值 20 仍小于最小可能的右值 100，因而 **`i1` 结果自身**的无符号范围缩到 $[1,1]$。扩展到 `i32` 也只可能是 1。

求解之后，Pass 把范围信息交给[常量物化等模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/Transforms/IntRangeOptimizations.cpp#L100-L166)，用贪心驱动执行改写。一个只剩单个整数的范围可以直接供常量替换使用。原先的计算若不再使用且没有其他必须保留的效果，也可以被清理。仅从最后的 `return 1` 看不出究竟先替换了哪个中间值。上面的手算解释了结果为何成立，表中只记录每个 Pass 结束时看到的 IR。

## 提前展开既可能失去证据，也可能增加证据

再做两个方向相反的对照。

**撤下接口。** [`my.opaque_clamp`](../../../../../examples/mlir/scalar-compiler/dialect/inputs/bounds.mlir) 的语义保持不变。换用 `--my-model=off`，高层分析不再从它取得上界。[重新安装准确模型](../../../../../examples/mlir/scalar-compiler/analysis/results/model.txt)，上界 99 的 `@known` 通过，100 的 `@border` 仍然保留。两份程序展开后交给同样的整数范围优化和规范化，得到[逐字相同的 IR](../../../../../examples/mlir/scalar-compiler/analysis/results/converged.mlir)。只看最后结果，甚至察觉不到上层曾经错失一次机会。

**固定条件为真。** 把 `@join` 的保护条件换成常真，跳过路径在具体执行中消失了。第 24 章用的 `my.scope` 仍向分析提供两个可能的后继。展开成 `scf.if`，条件信息可以排除一条边。[这一次反而是展开以后才证明成功](../../../../../examples/mlir/scalar-compiler/analysis/results/fixed.txt)。前一组差别在算术操作提供什么事实，这一组差别在控制流模型让哪些事实参与合流。

优化若还要为选版本、分配存储或决定是否复制一段计算提供依据，就必须在这些决定发生之前得到结论。最后两份标量代码相同，也不能说明在中间任何位置都能作出相同的选择。这组记录没有测量哪一套管线更快。

最后还有一个工程问题。`--my-expand` 碰巧把这些输入里需要处理的操作都展开了。再加入一种它不认识的 `my` 操作，工具正常退出能保证输出满足下游的要求吗？第 27 章从这里进入转换目标的合法性。
