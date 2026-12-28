---
title: 插入操作、转移所有权与改接 SSA 使用
description: 逐步构造常量 8，解释转交给块、替换一个操作数和删除旧定义为什么是三件事。
keywords: 所有权转移、MlirOperationState、InsertOwnedOperationBefore、SSA 使用、detach、插入点
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import HandleMap from './HandleMap.vue'
</script>

# 插入操作、转移所有权与改接 SSA 使用

要让加法改用 8，不能把 `%d` 当成一个可以写入的整数变量。它是常量操作产生的 SSA 值。可以修改定义，也可以只改一次使用。假设以后还会有人使用原来的 7，这次只改加法的第二个操作数。

## 构造一条尚未插入块的常量

[`edit.c`](../../../../../examples/mlir/tools/edit.c) 从函数的区域找到入口块，再从块的第一条操作开始向后遍历到 `arith.addi`。这里固定输入只有一个函数、一条加法。构造常量时，让它和加法使用同一上下文里的 i32。

```c
MlirOperationState s = mlirOperationStateGet(
    S("arith.constant"), mlirOperationGetLocation(add));
mlirOperationStateAddResults(&s, 1, &i32);
mlirOperationStateAddAttributes(&s, 1, &value);
MlirOperation c = mlirOperationCreate(&s);
```

`S` 把字符串转成 `MlirStringRef`。命名属性 `value` 携带 i32 的整数 8。结果类型和属性一起描述要造的操作。`MlirOperationState` 是构造时使用的描述，创建成功后得到的 c 才是操作。现在若决定放弃这次编辑，调用者应当销毁 c。此时把模块打印出来，还看不到它。

## 插入与改接之间可以停下来

```c
mlirBlockInsertOwnedOperationBefore(mlirOperationGetBlock(add), add, c);
mlirOperationSetOperand(add, 1, mlirOperationGetResult(c, 0));
```

第一行把 c 放在加法前面。块接管了 c，调用者还可以借用句柄。第二行取 c 的第零个结果，放入加法的第二个操作数位置，编号为 1。加法会使用这个值，块仍负责管理常量。

<HandleMap />

停在两行之间。程序里多了常量 8，答案依然是 24。此时运行死代码清理，新建的常量可能先被删掉。继续拿旧 c 执行第二行就不再可靠。这解释了为什么编辑工具通常要先完成局部修改，再把程序交给有权重写子树的管线。

还可以把第一行的位置选错。若把 c 放到加法**之后**，所有权依旧转移成功，改接后却违反同一块内的支配要求。前一节的两种关系之外，还得满足[新定义对使用位置可见](../rewriting/replace.md)的条件。

## 从块中取出和销毁操作

若在接入加法前调用 `mlirOperationRemoveFromParent(c)`，c 会离开原块，所有权回到调用者。这时可以把它移到另一个合适的位置，也可以销毁它。取出操作没有自动给原使用者安排替代值。想移动一个已有用途的定义，须规划好移动后所有使用是否还成立。

在本例的第二行之后，原常量 7 已经用不到了。C 程序把清理留给 `canonicalize`，Python 程序则会显式检查使用再删除。若有一个额外的使用者，第一次改接仍然可以做，最后这次删除要重新判断。
