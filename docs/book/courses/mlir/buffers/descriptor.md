---
title: LLVM 方言中的 MemRef 描述符与 DataLayout
description: 从矩阵访问需要的字段推导结构体，区分数据布局、指针宽度和 index 的转换选项。
keywords: LLVMTypeConverter、MemRefDescriptor、DataLayout、index-bitwidth、数据布局、指针宽度
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# LLVM 方言中的 MemRef 描述符与 DataLayout

第 38 章用五类信息描述一块矩阵。现在从接收方倒推一次。一个单独编译的函数拿到一块动态二维数组，要能检查形状、读取元素，必要时还要归还自己取得的分配。给它一个 `ptr` 还差多少信息？

## 五个字段，七个标量

在本机这条转换路径中，[`LLVMTypeConverter`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/LLVMCommon/TypeConverter.cpp#L486-L543)给有明确阶数、可用步长表示的二维 MemRef 构造如下类型。

```mlir
!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
```

同一个类型到了 [LLVM IR](../../../../../examples/mlir/tensor-compiler/buffers/results/views.ll) 中写成 `{ ptr, ptr, i64, [2 x i64], [2 x i64] }`。把 `@at` 中的 `insertvalue` 按字段位置排好，就能把传入的七个标量重新放回去。

| 字段路径 | 放入的值 | 本例 D |
|---|---|---|
| 0 | 分配指针 allocated | d |
| 1 | 数据指针 aligned | d |
| 2 | 元素偏移 offset | 2 |
| 3,0 与 3,1 | 两个尺寸 | 2、3 |
| 4,0 与 4,1 | 两条元素步长 | 8、2 |

偏移和步长的单位由访问操作解释。描述符里没有“每格 4 字节”这个字段。也没有整次分配的字节数、可写标志或第 41 章的所有权位。描述符能让函数算出一个地址，却不能担保外部调用者确实准备了足够的存储。

## 指针是 64 位，索引就一定是 64 位吗

目标的数据布局规定指针及各种值的尺寸、对齐等信息。MLIR 在转换时还要给 `index` 选择一个具体的整数类型。看[默认选项](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/LLVMCommon/LoweringOptions.cpp#L15-L21)和[索引类型转换](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/LLVMCommon/TypeConverter.cpp#L278-L294)。本实验的默认结果是 `i64`。用一个只做加一的函数隔离这个选择，避免同时引入矩阵的传参差异。

```mlir
func.func @width(%x: index) -> index {
  %one = arith.constant 1 : index
  %y = arith.addi %x, %one : index
  return %y : index
}
```

[默认转换](../../../../../examples/mlir/tensor-compiler/buffers/results/scalar.ll)得到 `i64 @width(i64 …)`。[另一份转换](../../../../../examples/mlir/tensor-compiler/buffers/results/narrow.ll)在模块中明确写入 `e-p:64:64-i64:64-n8:16:32:64-S128`。其中 `p:64:64` 指定默认地址空间的指针大小与 ABI 对齐均为 64 位。同时给函数、算术和控制流转换指定 `index-bitwidth=32`，现在是 `i32 @width(i32 …)`。后一份只用于核对转换结果，没有交给 64 位索引的宿主接口执行。

若要把这个选择用到矩阵上，光检查两个尺寸能不能装进 32 位还不够。比如 65536 行、每行 65536 个连续元素，最后一行的起点编号是 $65535\times65536$，已经超出有符号 32 位范围。还要检查偏移、步长乘积、求和、分配大小和调用双方的字段布局。目标指针足够宽，并不能恢复计算地址前已经丢掉的位。
