---
title: 切片别名与保守复制
description: 对照相交和分离的窗口，分清写入补丁与保护旧读分别产生的复制。
keywords: tensor.extract_slice、tensor.insert_slice、子集、别名分析、保守性、memref.copy
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 切片别名与保守复制

[`@window`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/windows.mlir) 保存 X 的后四格，更新前四格，最后还需要原来第 4 格的值。坐标从 0 开始。

```mlir
%old = tensor.extract_slice %x[4] [4] [1]
     : tensor<8xi32> to tensor<4xi32>
%y = tensor.insert_slice %p into %x[0] [4] [1]
     : tensor<4xi32> into tensor<8xi32>
%v = tensor.extract %old[%i] : tensor<4xi32>
```

其中 `%i=0`，函数同时返回 Y 和 v。假设 X 可写，P 来自独立存储。若 X 初始是 `[0,1,2,3,4,5,6,7]`，P 的四项全是 9，结果应为 `[9,9,9,9,4,5,6,7]` 和 4。

## 手工判断与工具选择

将 `%old` 直接表示为 X 的后半段。更新写集合是 $[0,4)$，实际那一次读只访问 $\{4\}$。两者不相交，即使把后半段全读完也无妨。对这个程序，不用为旧读保存副本。

再看 20.1.8 [实际选择的方案](../../../../../examples/mlir/tensor-compiler/buffers/results/window-4.mlir)。按数据流重新命名后，主要操作如下。

```text
tail = X[4:8]
save = alloc(4)
copy tail -> save
head = X[0:4]
copy P -> head
v = load save[0]
return X, v
```

第二次复制在做源程序明确要求的更新。第一次复制却是为了让旧读绕开将被写入的那块分配。把两次都归为“没有原地执行”会漏掉一个事实，Y 确实沿用了 X。

## 为什么提取这一侧会得到 false

[诊断](../../../../../examples/mlir/tensor-compiler/buffers/results/window-4-trace.mlir)中，`insert_slice` 的目的使用标成 `true`，提取切片的来源标成 `false`。若再把切片接回同一存储，就把末尾的读与已经接受的写连在了一起。提取操作自身并没有写内存，它可能**引入一条别名关系**。

[子集检查](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L509-L589)可以根据参与访问的操作和可用接口排除部分冲突。沿 `areNonConflictingSubsets` 的三个分支走一遍，就能看出手算的分离条件为什么没用上。

- 前两种情形要求读取方本身是一次子集插入。例如把补丁放回整张表时，目的表中被完全覆盖的部分无需读取。这里 `READ: 0` 标在取标量的 `tensor.extract` 上，进不了这个分支。
- 最后一种情形允许写入方是子集插入，`insert_slice` 满足这一点。接下来还要证明读者使用的缓冲与补丁来源等价，并确认补丁与插入位置的对应关系。这里读的是 `%old`，补丁却来自独立的 `%p`，等价这一关已经过不去。

第 38 章手算的是两个窗口的交集。这几条规则检查的是操作的角色和已知的缓冲关系。本例走完它们仍不能排除冲突。换一组操作，即使几何区域相同，工具能用的证据也可能不同。

## 只改变窗口起点

把提取起点改为 0，其他不变。此时 v 需要旧的 0，更新后原地再读却会得到 9。[另一份输出](../../../../../examples/mlir/tensor-compiler/buffers/results/window-0.mlir)仍然是两次复制，这次确实需要某种保护。

是否非得保存四格？只要没有中间事件改变行为，这个直线程序还可以在覆盖前先把那一个标量读出来。比较两个起点以后就能区分三层问题。旧值到底需要什么保护，当前分析证明到了哪里，以及专门为这段程序设计的变换还能做什么。
