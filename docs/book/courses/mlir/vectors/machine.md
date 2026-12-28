---
title: 掩码访存在两种 x86 目标上的指令选择
description: 沿一条带掩码的传送走到测试与分支，再用同一份 LLVM IR 生成带掩码寄存器的代码。
keywords: LLVM Dialect、masked.load、masked.store、AVX-512VL、movmskps、SIMD、目标特性
updated: 2026-12-28
pageClass: compact-tables mlir-vectors
---

# 掩码访存在两种 x86 目标上的指令选择

同样给长度 11，masked 的块起点会取 0、4、8。最后还剩三项。要求很简单，第四个位置不访问内存。在指令集不提供四路掩码加载时，这个保证由谁来实现？

## 从传送到带条件的内存操作

在[向量化结果](../../../../../examples/mlir/tensor-compiler/vectors/results/masked.mlir)里，`vector.create_mask` 把剩余有效长度变成四个布尔值。最后一轮是 $(1,1,1,0)$。[LLVM 方言](../../../../../examples/mlir/tensor-compiler/vectors/results/masked-llvm.mlir)里，`llvm.intr.masked.load` 和 `llvm.intr.masked.store` 共用 `%69`。读操作还多收了一份四个零。

[翻译结果](../../../../../examples/mlir/tensor-compiler/vectors/results/masked-in.ll)把读操作写成

```llvm
%67 = call <4 x float> @llvm.masked.load.v4f32.p0(
  ptr %66, i32 4, <4 x i1> %62, <4 x float> zeroinitializer)
```

`i32 4` 是字节对齐要求，向量长度 4 写在类型里。根据[掩码访存约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/llvm/docs/LangRef.rst#L25891-L25985)，第 t 位为真就从对应地址取数，为假就取最后一个向量参数中的对应元素。写操作在假位置不写入。若最后一个地址根本不可读，先无条件加载再做 `select` 会破坏这个保证。

## 把四个布尔值变成四个控制位

沿[通用 x86-64 汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/masked.s)找包装函数的 `pcmpgtd`。四个整数比较生成全一或全零的四个 32 位字段。`movmskps` 从每个字段取最高位，把四个位放进同一个通用寄存器。最后一块得到二进制 `0111`，最低位对应第一个元素。

接下来在各条分支上找 `testb`。立即数 1、2、4、8 各自只检查一个位置。对第四项的测试失败时，程序绕开了相对地址 12 处的标量读取。有效项经 `movss` 等加载，配合重排拼进向量。算术仍然成组做。写回又按位选择要执行的标量存储。

这里的代价不只发生在最后三项。回看循环回边，前两个完整块也进入了同一套检查。长度刚好是四的倍数，运行时的掩码会全为真，机器代码却没有单独走一条无掩码的主循环。

## 固定优化后的 IR，只改目标特性

把同一份 [masked.ll](../../../../../examples/mlir/tensor-compiler/vectors/results/masked.ll) 再交给 `llc`。保留前面的所有选项，只增加 `-mattr=+avx512f,+avx512vl`。[新汇编](../../../../../examples/mlir/tensor-compiler/vectors/results/vl.s)中可以连续读到

```asm
vpcmpgtd %xmm0, %xmm2, %k1
vmovups  (%rcx,%rsi,4), %xmm2 {%k1} {z}
vaddps   %xmm1, %xmm2, %xmm2
vaddps   %xmm2, %xmm2, %xmm2
vmovups  %xmm2, (%rdx,%rsi,4) {%k1}
```

比较结果直接进掩码寄存器。加载带 `{z}`，无效位置得到零。存储使用同一掩码，禁用位置保持原有内存内容。AVX-512VL 允许这类操作使用较短的向量。这里数据仍在 128 位的 XMM 寄存器中，每轮还是四项。

同一条 LLVM 操作在两个目标上保留了相同的内存访问条件，落实条件的指令却很不同。这个对照只生成了第二份汇编，后面的计时只有第一种目标。
