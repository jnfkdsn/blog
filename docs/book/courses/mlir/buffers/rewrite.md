---
title: 从操作数的缓冲生成逐元素循环
description: 跟踪冲突处理、getBuffer 与结果替换，检查实际加载和写回指向谁。
keywords: bufferize、getBuffer、replaceOpWithBufferizedValues、scf.buildLoopNest、memref.dim、冲突副本
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 从操作数的缓冲生成逐元素循环

在[`AddOneModel::bufferize`](../../../../../examples/mlir/tensor-compiler/buffers/model.cpp)里搜索 `alloc` 或 `copy`，找不到为 `@witness` 复制输入的语句。可是在[结果](../../../../../examples/mlir/tensor-compiler/buffers/results/top-down.mlir)中，循环前明明有一次分配和一次复制。是谁插入的？

## 先决定使用哪个版本

沿[模块缓冲化入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp#L607-L641)看，分析和按分析结果解决冲突的工作先于逐操作的最终重写。对 `@witness`，标量读需要入口版本。默认冲突处理可以在张量层引入一份带有原内容的独立张量，把加一的操作数接到它上面。末尾的 `extract` 仍沿用入口。

```text
@step          X ────────────→ add_one ─→ 新表

@witness       X ─→ 复制得到 T ─→ add_one ─→ 新表
               └────────────────→ extract ─→ 旧数
```

因此，不管在哪个函数，重写只需找**眼前这个操作数**所对应的缓冲。

```cpp
auto input = cast<my::AddOneOp>(op).getInput();
FailureOr<Value> buf = getBuffer(b, input, options);
if (failed(buf)) return failure();
```

`b` 是重写器。`getBuffer` 给出表示存储的 SSA 值，可能需要在尚未全部完成的转换边界上接入适配操作。不要越过复制去查原函数的第一个参数，否则前面的分析即使正确也保护不了旧值。

## 从尺寸构造循环

```cpp
Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
Value step = b.create<arith::ConstantIndexOp>(loc, 1);
Value m = b.createOrFold<memref::DimOp>(loc, *buf, lo);
Value n = b.createOrFold<memref::DimOp>(loc, *buf, step);
```

`lo` 和 `step` 的数值恰好也是第 0 轴和第 1 轴的编号。`memref.dim` 取得这两条轴各自的长度。能由类型读到 2 时，`createOrFold` 可以直接给出常量。剩下的工作是生成两层循环，把坐标交给循环体。

```cpp
scf::buildLoopNest(b, loc, {lo, lo}, {m, n}, {step, step},
  [&](OpBuilder &body, Location l, ValueRange ij) {
    Value x = body.create<memref::LoadOp>(l, *buf, ij);
    Value y = body.create<arith::AddFOp>(l, x, one);
    body.create<memref::StoreOp>(l, y, *buf, ij);
  });
replaceOpWithBufferizedValues(b, op, *buf);
```

这里的 `one` 是浮点 1。C++ 回调在构造 IR 时填入循环体，`ij` 是两个归纳变量的 SSA 值。运行时才会执行四次浮点加法。最后一行把旧结果的使用接到生成的缓冲表示上，并移除旧操作。正是这行返回同一个 `*buf`，兑现了上一节的等价关系。

## 只看三处操作数就能核对实现

打开[实际输出](../../../../../examples/mlir/tensor-compiler/buffers/results/top-down.mlir)。在 `@step` 内找 `load`、`store`、`return`，三者都使用 `%arg0`。在 `@witness` 中，两条循环内存操作改用 `%alloc`，返回的新表也来自它。循环后的标量加载仍从 `%arg0` 读取。

[本机调用](../../../../../examples/mlir/tensor-compiler/buffers/results/choices.txt)给出旧数 2。若只检查新表第一格是 3，就算忘记保护旧值也可能通过。下一份函数会提出更难的选择，两项操作同时希望沿用同一份输入。
