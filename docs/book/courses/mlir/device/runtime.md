---
title: 宿主目标文件的链接与 CUDA 驱动调用
description: 沿未解析符号找到运行库，分开核对上下文、模块装载、函数查找、启动与同步。
keywords: 宿主桩、链接、未定义符号、CUDA Driver API、JIT、mgpu、上下文
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 宿主目标文件的链接与 CUDA 驱动调用

只把宿主 LLVM IR 交给 `llc`，可以得到一个 x86-64 目标文件。这个文件已经带着核函数的内容。为什么还不能直接把它链接到一个只调用 `_mlir_ciface_exchange` 的普通 C++ 程序中？

## 从未定义符号定位缺少的实现

```sh
llc -mtriple=x86_64-pc-linux-gnu -relocation-model=pic \
    -filetype=obj results/exchange.ll -o exchange.o
nm -u exchange.o
```

在[外部引用清单](../../../../../examples/mlir/tensor-compiler/device/results/exchange-imports.txt)中可以找到 `mgpuModuleLoadJIT`、`mgpuLaunchKernel` 与 `mgpuStreamSynchronize`，还有分配、主机注册、复制和回收函数。设备入口 `exchange_kernel` 并不在这个未定义符号列表中。宿主要用设备模块的查找机制取得它。

实验将同版本 [CudaRuntimeWrappers.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp) 编译成宿主对象，与 `exchange.o`、[C++ 调用者](../../../../../examples/mlir/tensor-compiler/device/host.cpp)一起链接，并提供 CUDA Driver API 的 `libcuda`。这一步解决了静态链接时的函数引用。到另一台机器运行时，动态加载器还得能找到可用的驱动库，接下来才轮得到设备模块装载。

## 把一次真实启动拆开读

1. 调用者初始化驱动，取得设备 0，保留并压入它的主上下文。包装库中部分函数会临时切换上下文再恢复，另一些直接使用当前上下文。外层保持同一上下文，直到调用和核对完成。
2. 宿主生成的代码注册数组、建立流、分配和排入输入复制。`mgpuModuleLoadJIT` 把嵌入的 PTX 和优化选项交给 `cuModuleLoadDataEx`。得到模块以后，`cuModuleGetFunction` 才能按名字取得这次的设备函数。
3. `mgpuLaunchKernel` 传入网格、组宽、流、指针数组和**动态**共享字节数。这里该数为 0。每组那 16 字节已经作为静态共享存储出现在设备代码中。
4. 这版[生成结果](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ll)接下来调用 `mgpuModuleUnload`，然后安排输出复制与释放，最后同步和解除注册。程序依靠成功返回的整条路径来交付结果。不能把卸载操作当成一般的回传完成通知。

驱动启动接口接收的是参数指针数组。MLIR 包装层还收到了字段总数。[这版 CUDA 实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp#L151-L197)没有把最后的计数再传给驱动，也不会替调用者逐一验证字段。错用一版参数表不能指望运行库总能报出清楚的“参数数量错误”。

## 怎样区分链接、装载和启动阶段的问题 {#选择下一条检查}

若 `nm` 中出现 `mgpuLaunchKernel`，应先问你检查的是尚待链接的目标文件还是最终程序。若驱动拒绝装载，读 JIT 诊断，核对实际传入的镜像。装载成功却查不到名称，就去比对 PTX 的 `.entry` 与宿主用的字符串。能启动而末项不对，再回到全局坐标、打包字段和尾部生产者。

还有一种情况是提交时没有报错，后续同步才报告异步失败。本版包装库对多种驱动失败只把消息写到标准错误。随书脚本同时检查进程退出状态和标准错误，并在调用者中核对返回的数据。只看到进程退出码为零，证据还不够。
