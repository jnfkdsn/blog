---
title: 操作折叠、常量物化与规范化
description: 从 x + 0 和 2 + 3 的不同返回结果理解 fold 可以表达的变化。
keywords: fold、OpFoldResult、createOrFold、materializeConstant、canonicalize、folding
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 操作折叠、常量物化与规范化

把刚写好的 `RemoveZero` 完全拿掉，用原装的 `mlir-opt` 也能得到 `x+x`。

```sh
"$LLVM/bin/mlir-opt" inputs/twice.mlir --canonicalize
```

在这次运行中，`arith.addi` 的定义已经包含了关于零的知识。

## fold 返回一个现成的值

打开 [AddIOp::fold](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L306-L331)。开头两行足以解释第一个加法。

```cpp
if (matchPattern(adaptor.getRhs(), m_Zero()))
  return getLhs();
```

`adaptor` 提供折叠时已知的常量属性。右侧是零，即使左侧仍是未知的形参，也可以直接给出左侧原有的 `Value`。调用者拿到的是应该交给使用者的值。操作自己的 `fold` 没有遍历使用链，也没有在这里删除自身。

若改成两个已知常量 2 和 3，结果 5 可能还没有对应的 SSA 定义。`OpFoldResult` 还能表示一个属性，例如带 `i32` 类型的整数 5。属性能描述答案，`return` 的输入槽却需要 `Value`。调用方可以寻找已有常量，或者请方言用 `materializeConstant` 把属性变成生成这个值的操作。这个步骤叫常量物化。

## 哪些动作适合放进折叠

| 目标 | 折叠钩子可以交出的东西 |
|---|---|
| `x + 0` 改用 `x` | 已有值 |
| `2 + 3` 得到 5 | 常量属性 |
| 仅改变根自身的表示 | 原地更新，按接口约定报告改变 |
| 把 `x+x` 改成尚不存在的乘法和常量 | 需要构造新操作，可交给改写模式 |

对单结果的这种 `fold`，空结果表示无法折叠。也可以原地修改根并返回自己的结果。多结果形式把状态和结果列表分开。返回成功、列表为空表示原地修改。若要用其他值替换，就要填齐结果列表，每个旧结果都要有对应项，不能只折叠其中一个。无论哪种，折叠钩子都不能自己随意插入一串新操作。这个限制使得构造器在 `createOrFold` 时也能尝试折叠。调用者若拿到一个已有值，就不能假定新请求的那条操作还留在块里。参见[折叠与物化约定](https://mlir.llvm.org/docs/Canonicalization/)。

## 规范化驱动如何结合模式与折叠 {#规范化是怎样用到这些知识的}

`canonicalize` 运行的是一轮由驱动组织的工作。它可以收集已加载方言及其操作提供的规范化模式，使用折叠，还能清理平凡死操作。第一个加法交还了 `x`，零常量失去了最后一个使用，驱动随后可以清掉它。第二个加法仍然读两次形参，右边不再是已知的零。

这也带来一个工程上的约束。正常输入应该在不做这次整理时依然有定义。如果下一步只接受某种较窄的语法，管线就应当明确建立并检查这项条件。靠碰巧运行了哪些规范化模式，很难给下一步一个可靠的输入约定。下一节会让两种机制直接竞争这条加法。
