---
title: MLIR 区域结果的常量传播与合流位置
description: 在 MLIR 20.1.8 上比较四份 scf.if，让结果先合流再取最低位，或先取位再合流。沿接口追到前驱与返回操作数。
keywords: MLIR SCCP、scf.if、scf.yield、RegionBranchOpInterface、DeadCodeAnalysis、SparseConstantPropagation、DataFlowSolver
---

# MLIR 区域结果的常量传播与合流位置

两个分支分别得到 7 和 9。选择哪一边由调用者决定。整个函数只返回所选整数的最低位，因此总应返回 1。把这个问题交给刚才的常量域，合流放在哪里很重要。

## 两种等价写法的中间结果

在 [`regions.mlir`](../../../../../examples/program-analysis/sparse/regions.mlir) 的 `odd` 里，`%a`、`%b`、`%one` 是 7、9、1 三个 `i32` 常量。`scf.yield` 把所选分支算出的值交给外层 `scf.if` 的结果 `%x`。

```mlir
%x = scf.if %c -> i32 {
  scf.yield %a : i32
} else {
  scf.yield %b : i32
}
%r = arith.andi %x, %one : i32
```

把按位与移到每个分支末尾，得到同文件的 `inside`。

```mlir
%x = scf.if %c -> i32 {
  %p = arith.andi %a, %one : i32
  scf.yield %p : i32
} else {
  %q = arith.andi %b, %one : i32
  scf.yield %q : i32
}
```

两种写法都只在选中的一路做一次按位与，操作纯且总有定义。后一种写法有两条静态的按位与指令，选中的输入与前一种逐次相同。

记取最低位的常量传递为 $g$。第一种先做 $7\sqcup9=\top$，接着 $g(\top)=\top$，因为任意整数的最低位既可能是 0 也可能是 1。第二种先做 $g(7)=g(9)=1$，最后 $1\sqcup1=1$。这就是[第 5 章的分配律](../paths/distributivity.md)在一段区域程序上的检验。

## 从区域出口找到结果的来源

在普通 CFG 里，φ 写明了入边和实参的对应。这里从 `%x` 往回找，直接定义它的是 `scf.if`。分析还得知道哪些区域可能执行，哪些终结操作把哪个数送回结果位置。

在 MLIR 20.1.8 的 [SCCP.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/SCCP.cpp) 中，`DataFlowSolver` 同时加载 `DeadCodeAnalysis` 和 `SparseConstantPropagation`。可以沿这两个问题分开读。

- [DeadCodeAnalysis.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L382-L439) 的区域分支和终结操作访问逻辑，通过控制流接口记录可到达的后继和已知前驱。
- [SparseAnalysis.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L251-L305) 的 `visitRegionSuccessors` 读前驱状态。若来自区域终结操作，就通过其接口取得发往这个后继的操作数，并按位置传给目标格子。这里的两条 `yield` 都送到第一个结果。常量分析再用[自己的格和折叠规则](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/ConstantPropagationAnalysis.cpp)处理普通运算。

这是控制来源和值来源在区域接口上的对应。MLIR 可以直接利用区域语义，无需先把这段程序改写成教学语言的 φ 图。若还不熟悉这条结果是怎样定义的，可以先对照[区域的返回值](../../mlir/representation/region-results.md)。

## 四个函数的实际输出

在实验目录执行 `mlir-opt --sccp regions.mlir`，本次用 20.1.8，只运行这一项变换。

| 函数 | 两路数据 | [输出 IR](../../../../../examples/program-analysis/sparse/results/regions.mlir) 中返回什么 |
|---|---|---|
| `same` | 7、7 | 常量 1 |
| `odd` | 7、9 | 仍有 `arith.andi` |
| `mixed` | 7、8 | 仍有 `arith.andi` |
| `inside` | 两路各先取位 | 常量 1 |

`mixed` 确实可能返回两个不同的数。`odd` 的真实结果却唯一。对照 `inside`，说明同一版本对这两种等价写法给出了不同的优化结果。仅从最后的 IR 无法还原内部所有中间状态，也不能断言别的变换序列没有办法继续化简。

还有第三种选择。用[已知位](../machine/masks.md)保存 `%x` 的最低位为 1，更高位可以未知。这样即使合流位置不动，也能在这个抽象域里证明原式的结果。
