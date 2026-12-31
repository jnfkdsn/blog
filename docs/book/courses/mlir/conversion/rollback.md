---
title: 候选失败后的回退与延迟替换
description: 跟到子操作合法化失败的位置，再看重写器怎样恢复旧根并尝试下一条规则。
keywords: rollback、resetState、applyRewrites、legalizePatternResult、转换回退、回滚、递归改写
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import TrialLog from './TrialLog.vue'
</script>

# 候选失败后的回退与延迟替换

在 `--course-path=try` 下，第一条模式有意这样写。

```cpp
rw.replaceOpWithNewOp<my::OpaqueClampOp>(
    op, a.getInput(), rw.getI32IntegerAttr(op.getMinimum()),
    rw.getI32IntegerAttr(op.getMaximum()));
if (logSteps) llvm::errs() << "try limit -> opaque_clamp\n";
return success();
```

`success()` 的确执行了。它表示模式已把原根的替换交给重写器。新建的操作能否在目标里存活，还得单独检查。

<TrialLog />

## 模式返回成功后，新操作仍可能无法合法化 {#失败发生在返回之后}

跟进 [legalizeWithPattern 一带](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2123-L2238)。尝试之前，驱动器记下当前的重写状态。模式返回成功后，还要检查这次改动涉及的操作。遇到新建的 `my.opaque_clamp`，目标明确拒绝它，又找不到继续展开它的模式。子问题失败，使得父候选也失败。

[resetState](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L1195-L1218) 根据先前记下的重写数撤销之后的变更，并恢复忽略、已替换等记录。这个过程不需要为每条候选完整复制整个模块。下一条 `LowerLimit` 才能重新从原来的 `my.limit` 出发。

把选择换成 `blocked`，只注册第一条模式。这次[失败后的 IR](../../../../../examples/mlir/scalar-compiler/conversion/results/rolled-back.mlir)里有 `my.limit` 和 `my.as_int`，没有 `my.opaque_clamp`。最终诊断点名的是无法合法化的根 `my.limit`。只读最后一行错误，很难知道它的模式其实匹配过。

## 为什么保留原来的使用点

在这版驱动器中，新操作可以先插入块。替换记录则先让值映射知道新去向。旧使用点的统一更新、旧操作的清理可以等到[应用改写](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp#L1109-L1144)时再做。如果刚才的尝试失败，这些暂未改写的使用点也就无需逐个改回来。

这揭示了直接遍历 IR 时的一处陷阱。眼前能看见新操作，不代表它一定会留下。沿旧操作读取 operand，也不必然得到当前应使用的表示。创建、替换和移动要经过转换重写器，直接擦除旧根或私自改一条使用边，都会破坏它据以恢复的记录。

## 模式递归限制与 IR 回退的范围 {#回退有边界}

如果规则把 `A` 变成 `B`，另一条又把 `B` 变回 `A`，回退本身不能保证尝试会停止。驱动器对同一递归链上重复应用的模式做了限制。只有确有界限时才应声明有界递归，例如每次都严格减少一个非负的嵌套层数。这个声明不会替作者检查下降量。

这里观察到的是候选失败后的局部重试。它没有承诺穷举整份模块的所有组合。尤其第 30 章的物化失败发生在 `applyRewrites` 之后，不能凭一次 `blocked` 的结果就认定任何失败都会恢复最初的 IR。
