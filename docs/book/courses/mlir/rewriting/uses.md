---
title: SSA 使用链与操作数替换
description: 沿同一个加法的两个输入槽找到两次使用，再给结果接上第二个使用者。
keywords: OpOperand、getUses、getUsers、RAUW、uses 与 users
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

<script setup>
import UseSlots from './UseSlots.vue'
</script>

# SSA 使用链与操作数替换

把 `%a` 送给一次调用和一条分支，肉眼能看出有两处需要改。换成下面这个函数，应该改几处？

```mlir
func.func @twice(%x: i32) -> i32 {
  %z = arith.constant 0 : i32
  %a = arith.addi %x, %z : i32
  %r = arith.addi %a, %a : i32
  return %r : i32
}
```

从 `%a` 沿着数据流走，下一条操作只有一条。若只改掉它的左输入，再删掉定义 `%a` 的加法，右输入依然指向刚刚删除的对象。

## 使用链上的每一项都有位置

一个值由操作结果或块参数定义。一次使用（use）对应某个操作的某个操作数槽。在 C++ 里，这个槽是 `OpOperand`，能回答三件事。`get()` 给出当前引用的值，`getOwner()` 给出使用者，`getOperandNumber()` 给出从 0 开始的槽号。

<UseSlots />

点选一个使用位置，让它改读 `%x`。正在改变的是两条反向链的成员。加法本身留在原处，另一个槽仍然可以读 `%a`。接入第二个使用者后，即使加法的两处都改完，返回操作也可能还需要旧定义。

[对象查询工具](../../../../../examples/mlir/scalar-compiler/src/objects.cpp)里有这样一段遍历。

```cpp
mod->walk([](arith::AddIOp add) {
  for (OpOperand &slot : add.getResult().getUses())
    llvm::outs() << slot.getOwner()->getName()
                 << "[" << slot.getOperandNumber() << "]\n";
});
```

对[原函数](../../../../../examples/mlir/scalar-compiler/inputs/twice.mlir)执行 `runs/build/objects uses inputs/twice.mlir`。第一条加法贡献 `arith.addi[1]` 与 `arith.addi[0]`，第二条贡献 `func.return[0]`。程序没有按槽号排序。改变构造或替换的先后，也可能改变使用链的次序。不能用它判断哪条语句先执行。

`getUsers()` 沿这些使用取得各自的 owner。同一操作可以出现两次。想判断“只有一个使用者”时，要先决定是在问 `hasOneUse()`，还是想知道所有槽是否属于同一个操作。后一种性质在这里成立，前一种不成立。

## 替换全部使用点前要检查哪些条件 {#替换所有使用之前}

把每个指向旧值的槽改指新值，通常称作 RAUW（replace all uses with）。它保留使用者的身份，连同操作数位置上的要求也一起保留了。试着倒过来做，把 `%x` 的所有使用换成 `%a`。第一条加法的左输入也在 `%x` 的使用链上。结果 `%a` 就依赖自己，在这里连支配关系都不成立。

真正要做的是从 `%a` 到 `%x`。在这个函数里，`%x` 是入口参数，先于这两次使用可用，类型也相同。若新值本身刚刚创建，还得检查它自己的输入有没有落在待替换的集合里。这个判断要在改链以前完成。

读取使用链时，循环体若改动当前槽，槽就会从原来的链上摘下来。手写循环接着递增旧迭代器可能走错。下一节用改写器一次性交付替换结果，连同旧操作的删除一起处理。关于槽与迭代器的实现，可对读 [Value.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Value.h) 和 [UseDefLists.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/UseDefLists.h)。
