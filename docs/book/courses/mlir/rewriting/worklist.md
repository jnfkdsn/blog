---
title: 贪心改写的工作表与重复匹配
description: 重放两条加法的四次尝试，解释两个修改通知和一次重新处理的关系。
keywords: worklist、applyPatternsGreedily、notifyOperationModified、平凡死代码删除
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

<script setup>
import DriverSteps from './DriverSteps.vue'
</script>

# 贪心改写的工作表与重复匹配

现在解释[上一章的四次尝试](./attribution.md)。运行的是 `course-pattern`，折叠、常量合并和区域简化已关闭。为了跟踪对象身份，给三条定义起固定名字。后面即使打印的结果编号变化，也仍用这些名字。

```mlir
%z = arith.constant 0 : i32
%a = arith.addi %x, %z : i32
%r = arith.addi %a, %a : i32
return %r : i32
```

## 内层工作表如何改变

工作表保存还准备处理的操作。下图按 20.1.8 本次单线程调试记录重放，左端为下一项。每完成一次模式尝试才更新计数。

<DriverSteps />

本次先取到 `return`，它没有对应模式。随后处理 `%r`，右输入 `%a` 还不是零常量。第一次尝试失败。等到处理 `%a`，第二次尝试成功。替换不是只改了 `%a` 自己，`%r` 的两个输入槽都被改写。

调试记录里有两条 `Modified: 'arith.addi'`，携带相同的操作地址。回到第九章的[使用链](./uses.md)就能预料这个现象。[修改通知](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp#L684-L710)会让使用者再进工作表。第一次改槽时已经排入 `%r`，改第二个槽不会让表里同时排着两个 `%r`。等驱动重新取出它，看到的已经是 `%x + %x`。第三次尝试仍然失败。

可以把 `course-pattern` 换成带有额外监听的 `course-track`，观察两次通知时左右输入是否已经是块参数。[这次记录](../../../../../examples/mlir/scalar-compiler/results/notifications.txt)依次为 `0,1` 和 `1,1`，即先改右输入。这和第九章看到的使用链顺序一致。即便另一次构造让左输入排在前面，最终也要改完两个槽。

最后取到零常量。它原来只供 `%a` 使用，现在可以直接删除。这一步改变了 IR，却没有调用 `RemoveZero`，因此不计入模式尝试次数。

## 内层清空之后还有一次尝试

到这里表空了，计数是三次。区域驱动知道这一轮改过程序，还会建立新一轮工作表。此时只剩 `return` 和定义 `%r` 的加法。第四次尝试发生在这里。第二轮没有再改变 IR，驱动结束。

用 `--debug-only=greedy-rewriter` 对照时，可先找 `Processing operation`，再看这一次有没有进入模式、有没有折叠或平凡删除。打印器可以在改写后重新给值编号。用同一次跟踪里的操作地址辨认仍存在的那条加法更可靠，地址不能跨运行比较。

## 和数据流工作表有什么联系

两者都利用“修改可能使一些旧判断失效”，从受影响的对象开始重查。数据流求解常把事实放在有序域中，证明每个位置的状态只沿一个方向变化。这里连被处理的操作集合都可能变。删除旧根、创建新根，再把它们变回去，每次通知都可以完全正确，驱动却始终有工作可做。

所以不能因为算法用了工作表，就借用另一项分析的收敛证明。下一节让一个真的模式集合在同一根上反复改写，看看驱动怎样返回。
