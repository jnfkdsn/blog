---
title: 从展开参数到 C 包装函数的调用约定
description: 推导矩阵双返回函数的两种签名，追踪结果描述符写入的位置和宿主负责的存储。
keywords: C ABI、llvm.emit_c_interface、_mlir_ciface、C wrapper、结构体返回、FFI
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Signature from './Signature.vue'
</script>

# 从展开参数到 C 包装函数的调用约定

```c
Pair out;
_mlir_ciface_both(&out, &A, &B, &D, &bias);
```

这两行来自随书的 [C 调用者](../../../../../examples/mlir/tensor-compiler/buffers/client.c)。数学上输入只有四项，调用里出现五个地址。继续翻到[生成的 LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll)，又能找到接收 26 项输入的 `@both`。它们怎样对应？

## 从第 34 章的标量接口走到矩阵

交付整数时，一项参数往往就对应一个整数。交付动态视图时，接收方还需要知道如何定位元素。`@both` 的入口把每个有明确阶数 r 的描述符展开为 $3+2r$ 项。前两项是指针，第三项是偏移，再来 r 个尺寸、r 个步长。A、B、D 各 7 项，列偏置向量 5 项，共 $7+7+7+5=26$ 项。矩阵大小从两行变成两千行，这个数也不变。

输出采用另一种安排。LLVM 函数在这里返回一个聚合值，两个矩阵描述符按 C、Z 的顺序装在其中。`@last` 的输入相同，只返回 Z 的一个描述符。这是 LLVM IR 上的签名。由哪些寄存器或栈位置运送这些值，还要经过目标平台的调用约定处理。

<Signature />

## 让包装函数完成拆装

[请求 C 包装](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp#L118-L176)后，找到 `@_mlir_ciface_both`。它加载后四个指针指向的描述符，按字段取出实参。在 `base.ll` 的第 306 行，`%36` 接收内部调用的双结果，下一行把这个整体存入第一个指针 `%0` 指向的位置。包装函数本身返回 `void`。

```c
typedef struct {
  int32_t *allocated, *aligned;
  int64_t offset, sizes[2], strides[2];
} Matrix;
typedef struct { Matrix c, z; } Pair;
```

`Pair out` 只准备了放两份描述符的空间。宿主没有为两个矩阵的所有元素准备数组。元素存储由 `both` 在运行中申请，各自的地址会通过 `out.c` 和 `out.z` 回来。若把普通的 `int32_t *` 填到需要 `Matrix *` 的位置，包装函数就会把开头的数据误当描述符读取，接下来的访问不再有保证。

向量的尺寸、步长各只有一项。把矩阵描述符拿来假扮向量，哪怕只用第一条尺寸，向量的步长字段也会读到矩阵第二条尺寸的位置。连接成功只能说明找到了函数名。字段类型、排列、参数顺序和存储寿命需要双方另行核对。
