---
title: 合流块参数与前驱边的同步修改
description: 把一个合流值拆成两个形参，逐边核对哪一项可以传给新槽。
keywords: BlockArgument、cf.br、successor operands、block signature、CFG
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 合流块参数与前驱边的同步修改

克隆区域时，映射表里还能记录块和操作。原因在[普通控制流](../../../../../examples/mlir/scalar-compiler/results/cf-0-input.mlir)里看得很清楚。分支除了读取 SSA 值，还要指向一个后继块。若把整张图复制到另一个函数，跳转仍指向旧块肯定不对。即便后继已经选对，也得对上它接受的参数。

## 给同一个值留两个入口

合流块原来只接收 `%v`，随后计算 `%v + %v`。假设希望把这两个用途分开处理。第一步先不改变计算结果，令每条边把原先的值传两遍。

```mlir
// 真侧
cf.br ^join(%a, %a : i32, i32)
// 假侧
cf.br ^join(%x, %x : i32, i32)
^join(%left: i32, %right: i32):
  %r = arith.addi %left, %right : i32
  return %r : i32
```

`%right` 的供值者是谁？不能把真侧的 `%a` 拿到假侧用。把两条边的新实参一律写作入口形参 `%x` 又如何？验证能过，加零的测试也会过。将增量换成 1，真侧就会得到 $(x+1)+x$，比预期少 1。可见相同的块参数槽在不同边上要取的值可以来自不同的定义。

## 在终结操作上找到对应的实参

[split 的实现](../../../../../examples/mlir/scalar-compiler/src/objects.cpp)预先确认有两个前驱，各以只传一个参数的 `cf.br` 结束。`join` 是合流块，`v` 是原形参。新加的形参暂时还没有来自各条边的实参。

```cpp
auto second = join.addArgument(v.getType(), v.getLoc());
for (cf::BranchOp br : incoming) {
  Value actual = br.getDestOperands().front();
  br.getDestOperandsMutable().append(actual);
}
add.getRhsMutable().set(second);
```

这里先取出 `Value` 再扩展操作数数组。扩展时底层槽可能移动，不能指望事先保存的槽引用一直有效。最后才把加法的右输入接到新参数。工具单独拥有这份模块，在整组动作完成后运行验证。中途那份边和块还没对齐的 IR 不适合交给其他分析或遍历。

```sh
runs/build/objects split results/cf-0-input.mlir
runs/build/objects missing results/cf-0-input.mlir
```

第二次故意只补一条边。诊断会告诉你某条分支给后继 0 提供了一个操作数，而目标块需要两个。这个 0 是**该分支所列的第几个后继**，跟它是合流块的第几个前驱无关。随书检查也让加零、加一的完整版本各接受 50 次 CPU 调用。

## 当同一前驱有两条边

```mlir
cf.cond_br %c, ^join(%x : i32), ^join(%y : i32)
```

目标相同，左右两组实参却不同。若算法先把前驱块去重，再按块找一次实参，就会漏掉一条边。应记录终结操作及后继编号，再查这条边对应的实参范围。对于 `cf.cond_br` 还要维护两组操作数的分界。随书程序只接受 `cf.br`，特意避开了这个额外条件。

同样的思想也适用于克隆。处理循环的回边时，不能等到逐条复制分支才决定所有目标块。可以先建立新块与块参数的对应，再重建操作和边。对照 [Region::cloneInto](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/Region.cpp)，观察它怎样让前向跳转也能查到新块。
