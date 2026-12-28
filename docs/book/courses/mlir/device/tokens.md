---
title: 异步令牌、执行流与宿主等待
description: 沿一次交换的依赖链追到 mgpu 调用，解释提交、流内顺序和主机可读的区别。
keywords: gpu.async.token、gpu.wait、stream、gpu.memcpy、异步依赖、主机同步
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 异步令牌、执行流与宿主等待

从设备中的槽回到宿主。即使四个线程的交换完全正确，若宿主在结果传输完成前就读取 y，程序仍然缺少一条必要的先后关系。这次生产者是设备到主机的复制，消费者是启动区域以外的代码。

## 一次分配为何有两个结果

```mlir
%start = gpu.wait async
%dx, %allocated_x = gpu.alloc async [%start] (%n) : memref<?xf32>
%dy, %allocated_y = gpu.alloc async [%allocated_x] (%n) : memref<?xf32>
%copied_in = gpu.memcpy async [%allocated_y] %dx, %host_x
  : memref<?xf32>, memref<?xf32>
```

`%dx` 描述后续操作应访问哪一份设备存储。`%allocated_x` 是一个 `!gpu.async.token`，交给需要依赖这次工作的操作。在 IR 中得到代表一次工作的令牌，并不说明此刻宿主已经等到工作结束。`async` 表示允许宿主继续提交。某个运行库仍可能在实现时阻塞。

`gpu.wait async` 没有传入依赖，提供这条链的起点。输入复制只直接引用第二个分配的令牌，沿着它还能追到第一个分配。把整个[抽离结果](../../../../../examples/mlir/tensor-compiler/device/results/exchange-outlined.mlir)缩成令牌的生产与消费次序，可以看到

```text
开始 → 分配 dx → 分配 dy → 输入复制 → 核函数 → 输出复制
                                                ↓
宿主继续 ← wait ← 释放 dy ← 释放 dx ←────────────┘
```

这条链选了一个容易验证的顺序。例如释放 dx 只要求它的最后一次读取已经结束，这里把它推迟到了回传之后。若为重叠而放开两项操作的顺序，必须保证每个对象的最后使用仍在释放之前。

## 一条令牌链怎样变成一个流

打开[宿主 LLVM IR](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ll)，先找 `%34 = call ptr @mgpuStreamCreate()`。沿这个值往下读，两次 `mgpuMemcpy` 和中间的 `mgpuLaunchKernel` 都带同一个流。设备按流内顺序执行这些请求。这里没有为每个令牌单独建立一个事件对象。

再看[运行库](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp#L239-L263)。这版两次分配都走普通设备存储，使用 `cuMemAlloc`。释放用 `cuMemFree`，传入的流参数在这个函数里没有被使用。复制才把流传给 `cuMemcpyAsync`。因此不能见到整排 `async` 就断言分配、内核、搬运一定重叠。这个例子本身还用一条依赖链把它们排了序。

## 哪个点以后宿主可以读取

最后的 `gpu.wait [%freed_y]` 没有 `async`。在[这条转换路径](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L874-L937)中，宿主对流执行 `mgpuStreamSynchronize`，销毁流，再解除两份主机存储的注册。调用者在无错误返回后检查结果。即使具体驱动在更早的地方已经阻塞，也不需要靠那次偶然的等待来论证接口。

试着只把输出复制移到另一个流。若没有传递核函数完成的依赖，光等新流只能保证那次复制已经结束，无法保证它复制时读到的是写完的结果。反过来，核函数中的工作组屏障再多，也无法让宿主等到一项尚未提交的回传。
