---
order: 40
title: 多块区域与多路选择
updated: 2026-12-15
pageClass: compact-tables mlir-intro
---

# 多块区域与多路选择

[`scf.if`](../../../../../book/courses/mlir/representation/region-results.md) 把选择本身和每一侧交出的值写在一起。若把一次选择的真侧再分成两条路，外层的使用者可能仍然只关心一个整数。能否把内部控制流整个装起来，给外面只留一个结果？

这里有两种不同的结构。一种让区域内部自己安排跳转，另一种把选择哪个区域这件事交给外层操作。

## 一个区域里有几条出路

下面的 `scf.execute_region` 只拥有一个区域，内部却有三个块。运行到这条操作时，总是先进入这个区域的入口块。

<!-- mlir-example: local-cfg -->
```text
func.func @local(
    %flag: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %r = scf.execute_region -> i32 {
    cf.cond_br %flag, ^yes, ^no
  ^yes:
    %a = arith.addi %x, %one : i32
    scf.yield %a : i32
  ^no:
    %b = arith.subi %x, %one : i32
    scf.yield %b : i32
  }
  return %r : i32
}
```

这一层既没有操作数，也没有入口块参数。`%flag`、`%x` 和 `%one` 在外面已经可用，可以直接捕获。到底加一还是减一，由区域内部的 `cf.cond_br` 决定。这里说区域执行一次，指一次进入。若内部有回边，各个块仍然可以执行多次。

两个出口都能提供一个 `i32`。外层的 `return` 只需拿到 `%r`。把它[转换为 CF](../../../../../../examples/mlir/ir-construction/results/regions-cf.mlir)，原来两条 `yield` 都变成了指向同一个块的 `cf.br`。下面只保留出口，值和块改回易读的名字。

```text
^yes:
  %a = arith.addi %x, %one : i32
  cf.br ^continue(%a : i32)
^no:
  %b = arith.subi %x, %one : i32
  cf.br ^continue(%b : i32)
^continue(%r: i32):
  return %r : i32
```

在 LLVM 20.1.8 中，这份程序能通过验证并转成 CF。如果把[原始输入](../../../../../../examples/mlir/ir-construction/inputs/regions.mlir)直接交给负责把张量计算落实到存储的 One-Shot Bufferization，并打开函数边界处理，则会碰到一条不同的[诊断](../../../../../../examples/mlir/ir-construction/results/diagnostics.txt)。

```text
op without unique scf.yield is not supported
```

这项处理要求能找到唯一的 `scf.yield`。原本两条路虽然只走一条，程序里却确实有两处 `yield`。如果后续处理有这种要求，可以考虑在区域内部先合流，让最后一个块统一交出结果。一个表示能表达什么，以及某个变换能接受哪些输入，需要分别检查。

## 由整数标签选择区域

这次规则很明确。标签为 0 时原样交出 x，为 2 时交出两倍，其余情况减一。把每种情况放进自己的区域，外层 `scf.index_switch` 就能直接说明选择的依据。

<!-- mlir-example: by-tag -->
```text
func.func @by_tag(
    %tag: index, %x: i32) -> i32 {
  %r = scf.index_switch %tag -> i32
  case 0 {
    scf.yield %x : i32
  }
  case 2 {
    %twice = arith.addi %x, %x : i32
    scf.yield %twice : i32
  }
  default {
    %one = arith.constant 1 : i32
    %v = arith.subi %x, %one : i32
    scf.yield %v : i32
  }
  return %r : i32
}
```

选中一个区域，交出结果就结束这次选择。没有继续落入下一项的执行路径。展开后由 `cf.switch` 分派，各个出口依旧带着值跳向共同的块。

## 一个能通过验证的错误结果

输入 x 为 7。先看标签 0，命中第一项，返回 7。再给标签加上 $2^{32}$。在这次 64 位 `index` 的实验里，新标签完全能表示，而且不等于 0 或 2，应该走默认分支，返回 6。

[实际生成的 CF](../../../../../../examples/mlir/ir-construction/results/regions-cf.mlir) 在分派前多了一行。

```text
%0 = arith.index_cast %arg0 : index to i32
cf.switch %0 : i32, [
  default: ^bb3,
  0: ^bb1,
  2: ^bb2
]
```

当 `index` 从 64 位缩到 32 位，`4294967296` 的低 32 位全是零。于是这次又走了第一项。[本机结果](../../../../../../examples/mlir/ir-construction/results/switch.txt)确实是 7。对照用的 −1、0、1、2、3 都没暴露这个区别。

两个分支的传值、汇合块的类型都可以完全正确，分派本身仍然走错了路。这里的限制出在 [LLVM 20.1.8 的转换实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp#L643-L700)。如果不能证明标签落在能安全转换的范围内，就需要保留足够位宽的比较和分支。换版本或目标后应重新看实际的转换结果。

[回到区域与选择](../../../../../book/courses/mlir/representation/region-results.md)　[SCF 定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)　[缓冲化接口实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.cpp)　[原工程中的扩展实验](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/26-ir-maintenance)
