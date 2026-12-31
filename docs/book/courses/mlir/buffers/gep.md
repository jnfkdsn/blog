---
title: 从 memref.load 到 getelementptr 与 load
description: 沿真实字段编号重算两段指针偏移，解释类型、对齐和元素尺寸分别在哪一步起作用。
keywords: GEP、llvm.getelementptr、llvm.extractvalue、指针、字节地址、对齐
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Gep from './Gep.vue'
</script>

# 从 memref.load 到 getelementptr 与 load

```mlir
%v = memref.load %x[%i, %j] : memref<?x?xi32, strided<[?, ?], offset: ?>>
```

在 [`@at` 的 LLVM 方言](../../../../../examples/mlir/tensor-compiler/buffers/results/views.mlir)里，这行代码变成了几次字段提取、两次整数乘法、一次整数加法、两次指针运算和一次加载。先遮住加载，顺着两次 `getelementptr` 找它的位置。

## 用偏移量定位视图原点 {#先移动到视图原点}

```mlir
%8 = llvm.extractvalue %7[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
%9 = llvm.extractvalue %7[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
%10 = llvm.getelementptr %8[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
```

`%8` 是 aligned，`%9` 是 offset。`!llvm.ptr` 本身没有写所指的元素类型，末尾的 `i32` 给这次地址运算指定单位。用本机的 4 字节元素，偏移 2 使 `%10` 指向距数据指针 8 字节的地方。这一步尚未读取数组。

## 用坐标与步长计算元素地址 {#再施加坐标}

两条步长从字段 `[4,0]` 与 `[4,1]` 取出。第二个 GEP 用的是 $i\,s_0+j\,s_1$。将这部分切换到[翻译后的拼写](../../../../../examples/mlir/tensor-compiler/buffers/results/views.ll)，`%19` 对应前面的 `%10`，`%7` 和 `%8` 这回是两个坐标。

```llvm
%21 = mul i64 %7, %20
%23 = mul i64 %8, %22
%24 = add i64 %21, %23
%25 = getelementptr i32, ptr %19, i64 %24
%26 = load i32, ptr %25, align 4
```

<Gep />

对位置 $(1,2)$，第二次前移 $1\times8+2\times2=12$ 个元素，增加 48 字节。合计前移 56 字节，正好是第 38 章数组的第 14 格。换成四字节以外的元素，元素编号依旧成立，字节地址则随元素的布局变化。

`align 4` 向 LLVM 声明这次加载可以依赖四字节对齐。它不会替调用者修正一个未对齐地址。两次 GEP 也没用到尺寸字段，整个 `@at` 没有额外做越界判断。有效坐标和存储是调用前提。

[生成地址的实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/LLVMCommon/Pattern.cpp#L61-L129)可以利用静态布局省去一些步骤。例如静态单位步长无需运行时乘法，静态零偏移也不用先移到原点。认出“基址加各维贡献”比搜索是否恰好出现两个 GEP 更可靠。
