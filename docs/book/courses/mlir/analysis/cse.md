---
title: 公共子表达式消除怎样找到可复用的定义
description: 沿支配树跟踪候选表，区分结构相同、已有结果可用和引入新计算。
keywords: CSE、公共子表达式消除、ScopedHashTable、支配树、OperationEquivalence
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

# 公共子表达式消除怎样找到可复用的定义

一个函数用条件分派到两个块。两个块做的事完全一样。

```mlir
cf.cond_br %c, ^left, ^right
^left:
  %a = arith.divsi %x, %d : i32
  return %a : i32
^right:
  %b = arith.divsi %x, %d : i32
  return %b : i32
```

把 [`@siblings`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/reuse.mlir) 交给 `mlir-opt --cse`，两条除法都留下了。沿右边进入 `^right`，从没有执行过 `%a` 的定义。直接把右侧的返回值改成 `%a`，连 SSA 的检查都过不去。

不妨再数一下。程序里写了两次除法，可是选定一条路径，每次调用只做一次。即使把除法提到入口，减少的也是静态指令数。在这个两边都必须执行除法的例子里，这样重排另有理由可以成立。公共子表达式消除（CSE）在这里寻找的是**已经算过、可以直接取用的结果**。

## 一个定义怎样进入两个分支

在同一份文件的 `@dominating` 中，只把第一条除法移到分支前。现在走右边会执行两次除法。下面省略了从 `i32` 取低位作为条件的操作。

```mlir
%a = arith.divsi %x, %d : i32
cf.cond_br %c, ^left, ^right
^left:
  return %a : i32
^right:
  %b = arith.divsi %x, %d : i32
  return %b : i32
```

给出 `%a` 的操作支配右块。对于原程序所有行为有定义的执行，第二次除法接收同样的两个整数，得到相同的商，且没有别的效果要保留。因此 `return %b` 可以直接改成 `return %a`。[实际输出](../../../../../examples/mlir/scalar-compiler/analysis/results/reuse.mlir)里右块已经只剩一条返回。

这里没有从外部获得 `%d` 非零的证明。沿任何抵达第二次除法的有效执行，第一次除法早就用过同一个除数。删除后一次求值不会让原来没走到除法的路径突然做除法。稍后把除法向循环外移时，这个理由就用不上了。

## 表的作用域对应支配树

第 22 章曾经拿两个位置去问一次支配关系。在一整段程序里，难道每遇到一个操作，都要重新找出所有长得像它的前辈，再逐个查询？

在具有 SSA 支配的多块区域里，[`simplifyRegion`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp#L309-L363) 沿支配树向下访问。每进一个节点，给已知表达式表开一层作用域。处理完这棵子树后再退出这一层。只看这两例的除法，假设先访问左侧。

| 访问位置 | `@siblings` 中可见的除法 | `@dominating` 中可见的除法 |
| --- | --- | --- |
| 入口处理完 | 无 | `%a` |
| 左块处理完，尚未退出 | `%a` | `%a` |
| 退出左块，进入右块 | 无 | `%a` |
| 在右块查询 `%b` | 未命中，登记 `%b` | 命中，复用 `%a` |

左边退出后，只有登记在左块那一层的记录消失。若换成先访问右块，两个例子的结论不变。表中保留父节点的定义、隔开兄弟节点的定义，这个性质来自支配树。沿 CFG 任取一次深度优先遍历就没有这样的保证。一个块可能从另一个入口绕过它的搜索树父节点到达。

## 什么算同一个表达式

[表的键](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp#L32-L55)借助 `OperationEquivalence`。在这两条有符号除法上，可以把键理解成操作种类、类型、相关属性和依次排列的 SSA 操作数。源码位置不同允许合并。结果的 SSA 身份本来就不同，不能要求两个新结果是同一个值。哈希只是筛选，命中后仍要判等。

把第二条除法换成 `arith.divui`，同样的位串可能给出不同的商。换成 `arith.divsi %d, %x`，操作种类相同，操作数顺序却变了。换成整数加法，交换两个操作数又会怎样？

[三组输入](../../../../../examples/mlir/scalar-compiler/analysis/inputs/equality.mlir)都同时返回两个结果，确保两条表达式都有用途。只运行一次 `--cse`，检查[输出中的定义和返回值](../../../../../examples/mlir/scalar-compiler/analysis/results/equality.mlir)。

| 两个返回值的来源 | 剩下的运算 | 两个返回位置 |
| --- | --- | --- |
| $x+y$ 与 $y+x$ | 一条 `addi` | 共用同一个结果 |
| $x/y$ 与 $y/x$ | 两条 `divsi` | 分别使用两个结果 |
| $(x+y)+z$ 与 $x+(y+z)$ | 四条 `addi` | 分别使用两个结果 |

回看 [`addi` 的 ODS 定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L223)，它声明了 `Commutative`。这个 Trait 在这里有两个使用者。[计算哈希时](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L685-L695)，操作数的哈希值相加，交换顺序不影响总和。[检查等价时](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L845-L864)，这条调用路径提供了[按可交换方式比较两组输入的函数](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/OperationSupport.cpp#L886-L901)。若只改判等却让交换后的表达式跑到另一个哈希桶，表里即使有候选也可能找不到。

最后一行的两条外层加法接到的输入分别是 `{x+y, z}` 和 `{x, y+z}`。把其中一对左右交换，仍然对不上另一对。即使这些没有溢出标志的加法在模 $2^{32}$ 下满足结合律，也需要重新组织表达式树才用得上。这一步超出了此次结构判等的范围。

这个推导用的是普通 SSA 区域和没有内存效果的整数运算。若两次操作都从 `%p[0]` 取值，定义还在，表达式也完全相同，**内存里被读取的内容**却可能变过。
