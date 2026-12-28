---
title: 从 memref 形参到启动参数指针数组
description: 顺着一个设备指针和一个填充值读 LLVM IR，复算两版参数表的十四项与十一项。
keywords: GPU ABI、参数打包、memref 描述符、mgpuLaunchKernel、kernelParams、裸指针
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import Pack from './Pack.vue'
</script>

# 从 memref 形参到启动参数指针数组

抽离之前，最外层调用者只看见 x 和 y。抽离之后，核函数有六个普通形参。到了原版[宿主 LLVM IR](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ll)，`mgpuLaunchKernel` 的最后一个整数是 14。沿途发生了两次调用，参数又是在哪一步展开的？

## 宿主函数接口与设备启动接口 {#两次调用-两个接口}

C++ 代码调用 `_mlir_ciface_exchange(&a, &b)`，a 和 b 是宿主数组的描述符。可以在文件末尾找到这个包装函数，它取出字段，转给宿主函数 `@exchange`。这一步沿用[第 44 章的约定](../buffers/abi.md)。

宿主函数在设备上另行分配 dx 和 dy，准备好输入，接着发起第二次调用。这次要与 PTX 的 `.entry` 对上。默认转换把一维 memref 展开成五个字段。对这份从起点使用、没有额外对齐偏移的分配，前两个字段里的地址相等，仍占两个位置。

<Pack />

按零起始编号，原版由 $1+5+3+5=14$ 项组成。下沉后为 $1+5+5=11$。这两个数都没有计入网格尺寸、流、要启动的函数句柄等信息。它们是启动机制自己要用的参数。

## 一项指针为什么要存两次

[原版](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ll)中 `%37` 是设备分配返回的地址。`%42` 在宿主栈上留出一份结构体，`%43` 给 14 个指针留出连续空间。只抄出 dx 第一个字段的四步。

```llvm
%46 = getelementptr inbounds nuw %0, ptr %42, i32 0, i32 1
store ptr %37, ptr %46, align 8
%47 = getelementptr ptr, ptr %43, i32 1
store ptr %46, ptr %47, align 8
```

第一行定位字段，第二行把**设备地址**存到该字段。后两行填的是指针数组的 1 号位置，存入**这个字段在主机上的地址**。驱动取出 `params[1]` 后，还要从它指向的主机内存读出参数值。若把 `%37` 直接塞进数组，驱动会把一份设备数据的地址误作宿主参数存放处。

这种间接性让同一个数组能传整数、浮点数和设备指针。每个数组元素都是地址，目标入口决定该从那里复制几字节。对照 [`cuLaunchKernel` 的参数约定](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-driver-api/group__CUDA__EXEC.html)与 [MLIR 的打包实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Target/LLVMIR/Dialect/GPU/SelectObjectAttr.cpp)。

## 到 PTX 一端反查

[原版 PTX](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ptx)按次序声明了 14 个 `.param`。全局加载取的是 `param_2` 中的对齐指针，填充值来自 `param_6`，输出指针取自 `param_10`。有些字段虽在签名里，却没有出现在实际的加载指令中。连续布局已经给出了足够多的信息。

[下沉版](../../../../../examples/mlir/tensor-compiler/device/results/sink.ptx)的 6 号位置恰好成了 dy 的第一个指针字段，输出数据地址在 7 号位置。再看取余运算。原版需要读入除数，PTX 中有 `rem`。下沉版知道除数是 4，生成了按位与 3。一次改变同时影响了参数接口和常量可见性。仅靠这两份汇编还不能判断运行时间。
