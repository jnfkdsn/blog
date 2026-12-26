---
title: 在 MLIR 中传播区域结果并改写按位与
description: 用 MLIR 的稀疏数据流接口分析 scf.if 与 scf.for，对照 SCCP、改写后 IR 和运行结果。
keywords: MLIR、SparseForwardDataFlowAnalysis、DataFlowSolver、SCCP、区域控制流、IRRewriter
---

# 在 MLIR 中传播区域结果并改写按位与

下面两个区域分别交出 7 和 9。取低位的指令在 `scf.if` **外面**。如果分析只访问各区域里的算术指令，即使每条常量都认识，也还没算出 `%s` 的性质。

```mlir
%s = scf.if %cond -> i32 {
  scf.yield %a : i32
} else {
  scf.yield %b : i32
}
%bit = arith.andi %s, %one : i32
return %bit : i32
```

[完整输入](../../../../../examples/program-analysis/project/framework/low.mlir)中 `%one` 为 1。这里换成了无溢出标志的 `i32` 加法，循环只从 7 开始。模 $2^{32}$ 加法仍然满足刚证明的最低位公式。循环上下界选在计数能正常结束的范围内。所有输入和中间值都有定义，这个约定对后面的常量替换很重要。

## 只运行一次 SCCP

先用 MLIR 20.1.8 的 `mlir-opt --sccp` 处理六个函数，不额外做规范化。再对**原输入**运行下面的分析。表中记录最终供 `return` 使用的值。

<script setup>
import '../analysis-tables.css'
</script>

<div class="pa-results">

| 函数 | 来源 | SCCP | 低位分析 |
| --- | --- | --- | --- |
| same | 7 或 7 | 1 | 1 |
| odd | 7 或 9 | 按位与 | 1 |
| mixed | 7 或 8 | 按位与 | 按位与 |
| dead | 恒真，只取 7 | 1 | 1 |
| step1 | 从 7 每轮加 1 | 按位与 | 按位与 |
| step2 | 从 7 每轮加 2 | 按位与 | 1 |

</div>

可以并排打开 [SCCP 输出](../../../../../examples/program-analysis/project/results/low-sccp.mlir)与[低位改写输出](../../../../../examples/program-analysis/project/results/low-mode3.mlir)。`odd` 和 `step2` 是新增机会。仅凭输出无法断言其他优化组合也做不到这两项。

## 让框架负责沿控制流传值

[实现](../../../../../examples/program-analysis/project/framework/merge_facts.cpp)中，`State` 是附着在 SSA 值上的 `Lattice<Fact>`。先只读 `residues` 字段。用两个二进制位分别表示余数 0 和 1 是否可能出现。于是数字 1 代表只能是偶数，2 代表只能是奇数，3 代表两者都有。合流直接按位或。**编码 2 表示集合 $\{1\}$，因此应替换为常量 1。**

```cpp
DataFlowSolver solver;
solver.load<dataflow::DeadCodeAnalysis>();
solver.load<dataflow::SparseConstantPropagation>();
solver.load<Analysis>(mode);
if (failed(solver.initializeAndRun(module))) return failure();
```

前两项提供控制流可执行性与常量信息。第三项继承 [SparseForwardDataFlowAnalysis](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlow/SparseAnalysis.h)。框架根据控制流接口把实参事实送给块参数，把可执行的区域出口送给相应的接收值。因而 `dead` 中不可达的 8 不参与合流。这个求解器里加载的常量分析提供事实，实验没有先运行一遍改写 IR 的 `--sccp` 流程。

顺着 `step2` 看一次。初值 7 送到循环体的 `%x`。`visitOperation` 处理 `arith.addi`，枚举两个余数集合中的每一对，按异或得到 `%next` 仍只能是奇数。`scf.yield` 将这个结果送回下一轮，也能交给循环结果。加上零轮退出的一条路，出口依然只有奇数。把步长换成 1，回边便会给 `%x` 增加偶数的可能性。代码里找不到一个手写的 `while` 来展开这两种循环，重新访问由求解器调度。

`setToEntryState` 对无约束参数给出 3。尚未收到任何信息的格元素则从 0 起步。若把入口参数也设成 0，某个确实可能来自任意整数的分支就会在合流时被忽略。若一开始全设为 3，后面再并入奇数也缩不回来。

## 先收齐改写，再改变 IR

`plan` 在求解结束后才用 `lookupState` 读取 `andi` 左操作数的状态。还要检查运算确为 `i32`、右操作数为字面量 1、余数集合为单元素。找不到状态或仍为空都保留原指令。

函数返回一批待修改的操作。此时求解器已销毁。`IRRewriter` 在原位置构造同宽常量，替换所有对原结果的使用，移除按位与。这里没有删除生成 `%s` 的整个循环。即使返回值已知，删除循环仍须另证循环中的所有可观察行为都能省掉。

[运行记录](../../../../../examples/program-analysis/project/results/framework.txt)中，原版、SCCP 版与低位版各执行 72 个输入。四个条件函数各试真假，两个循环各试 0 到 31 轮。三版都与直接算术结果一致。这个测试能发现把编码 2 当成返回值 2 的错误。覆盖任意合法轮数的依据仍然是上节的归纳和这里的值传递。

移植到别的整数操作之前，先检查 [Arith 语义](https://mlir.llvm.org/docs/Dialects/ArithOps/)中的溢出、未定义输入与 poison 条件。这里只实现这批有定义的程序。[数据流教程](https://mlir.llvm.org/docs/Tutorials/DataFlowAnalysis/)适合了解框架分工，复现实验时请用手册指定版本的头文件。
