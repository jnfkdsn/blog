---
title: 可执行边和块参数怎样配对
description: 同一条常真分支换一种跳法，沿 CFGEdge 的键和后继编号查出精度差异。
keywords: CFGEdge、Executable、BranchOpInterface、SuccessorOperands、可执行边、块参数
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import EdgeKeys from './EdgeKeys.vue'
</script>

# 可执行边和块参数怎样配对

沿用上一章的三个格状态，从这里起让中间那个状态表示一个新的保证，**按有符号 i32 解释，值严格小于 100**。下文把它记为 $B$，工具打印 `below`。它和整除性使用同一个三层结构，因为“有这项保证的值”同样是所有 i32 的子集。关掉 `--course-multiple` 就选中了这个实验。

这一章暂时只靠两条规则。常量 7 一定属于 $B$。一个把结果限制到闭区间 $[-4,20]$ 的限幅操作也一定属于 $B$。难处在于，到了新的块、区域或者函数里，哪些值真能带着保证到达正在查询的位置？

## 在前驱处选实参

[`@blocks`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/paths.mlir) 的中段如下。入口算出 `%p`，条件为真再限幅一次，条件为假原样传下去。

```mlir
%p = my.clamp %x bounds(-4, 20) : i32
cf.cond_br %c, ^take, ^skip
^take:
  %a = my.clamp %p bounds(-4, 7) : i32
  cf.br ^end(%a : i32)
^skip:
  cf.br ^end(%p : i32)
^end(%r: i32):
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
```

`%r` 没有定义操作。在这里调用 `getDefiningOp()` 得不到 `my.clamp`。去看 [`visitBlock`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp#L214-L250) 如何为非入口块取数。下面是按本例简化的伪代码。

```text
对到达 end 的每一个后继位置
    P = 这个位置所属的前驱块
    如果 (P, end) 尚未标为可执行，跳过
    values = P 的终结操作交给这个后继位置的实参
    把 values[0] 的事实合入 r
```

其中有两个下标。先用 `getSuccessorIndex()` 确定分支的哪一个目标位置，再用块参数的序号确定这一组里的哪一项。`BranchOpInterface` 返回的 `SuccessorOperands` 还允许某些参数由分支操作内部产生。该位置找不到直接转发的操作数时，这个基类会把相应的格置于保守入口状态。不能把后一个实参左移来填这个位置。

这里两条边都可能执行，两条都传来 $B$，于是 $B\sqcup B=B$。对每个实际转交的值，`getLatticeElementFor` 还登记从值的格到后继块入口的依赖。如果实参后来失去保证，`%r` 要重新合流。另一类通知来自边本身，尚未可执行的边一旦变为可执行，后继块也要重看。

## 条件相同，为什么一种跳法多算了一项

把条件固定成真。真侧传 7，假侧传任意 `%x`。第一次仍经过两个中间块。第二次让两个目标位置都直接指向 `^end`，只靠两份实参区分选择。

```mlir
%c = arith.constant true
%a = arith.constant 7 : i32
cf.cond_br %c, ^end(%a : i32), ^end(%x : i32)
```

<EdgeKeys />

两种写法的具体计算都只会选中 7。在分别有中间块的 `@dead` 中，通向 `^skip` 的边没有被标成可执行。来自 `^skip` 的贡献不会进入合流。但在 `@parallel` 中，两个目标位置的起点和终点完全相同。

看 [`CFGEdge` 的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/DataFlow/DeadCodeAnalysis.h#L145-L163)。这个版本用**一对块**标识边。[分支分析](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/DeadCodeAnalysis.cpp#L368-L380)根据常真条件只标记了一个目标块。到 `visitBlock` 枚举两个后继位置时，查到的却是同一项 `Executable`。于是两组实参都参与合流，得到 $B\sqcup\top=\top$。

[运行记录](../../../../../examples/mlir/scalar-compiler/analysis/results/paths.txt)中 `dead` 是 `proved`，`parallel` 是 `keep`。前者说明常量信息可以帮助排除一条路径。后者说明即使精确知道条件，还要有地方保存“究竟选中了第几个目标”这个区别。这里保留下来的是一次冗余比较，执行结果仍正确。

想让表示更精细，可以让记录活性的键也带上后继位置。还得先看[选择后继的接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/ControlFlowInterfaces.td#L85-L92)。这里的 `getSuccessorForOperands` 只返回 `Block *`，由块名已经无法倒推出选中了哪个位置。从选择后继起就需要能取得这个编号，随后标记可执行、订阅变化、合并实参的代码也要对边的身份有一致的理解。
