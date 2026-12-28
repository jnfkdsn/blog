---
title: 设备分配、主机注册与双向复制
description: 从宿主描述符追到每次四十字节的传输，区分地址可用、内容就绪和结果回收。
keywords: gpu.alloc、gpu.memcpy、gpu.host_register、memref、H2D、D2H、数据搬运
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

<script setup>
import Route from './Route.vue'
</script>

# 设备分配、主机注册与双向复制

长度为 10 时，最后一组要补两个零。向设备复制输入数组时，需要多传两个元素吗？要回答这个问题，先沿[交换程序](../../../../../examples/mlir/tensor-compiler/device/exchange.mlir)列出这次调用中的所有数组。

## 复制两端各自持有什么

宿主提供的 `host_x` 与 `host_y` 已经存在。两个描述符都从偏移 0 开始，步长为 1，长度相等。网格规模和设备分配取决于 x 的长度。函数不检查 y 是否同长，调用者必须保证这一点。非空时，先把描述符转换为未定阶表示，交给 `gpu.host_register`。

在本例的 [CUDA 包装函数](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp#L282-L332)中，注册利用形状、元素字节数和起始地址识别一段连续主机内存。`memref.cast` 只改变描述数组的方式，注册也不会为我们产生一个已经装有输入的独立设备数组。两份设备存储由后面的 `gpu.alloc` 得到。

```mlir
%dx, %allocated_x = gpu.alloc async [%start] (%n) : memref<?xf32>
%dy, %allocated_y = gpu.alloc async [%allocated_x] (%n) : memref<?xf32>
%copied_in = gpu.memcpy async [%allocated_y] %dx, %host_x
  : memref<?xf32>, memref<?xf32>
```

注意 `gpu.memcpy` 把目的写在前面。刚分配的 dy 还没有可用的结果。本例省去向 dy 的初始复制，依靠的是上章的覆盖证明。若调用者要求保留某些位置，核函数只写其余位置，再把整段 dy 传回来，就会破坏那些原值。

<Route />

## 设备内部多出了两个位置

网格需要十二个线程，但 dx、dy 各只有十项。线程用 `scf.if` 选择读取或常量。无有效输入的线程根本不执行 `memref.load`。如果先无条件读出 `dx[10]`，再用 `arith.select` 选零，对越界访问的补救已经太晚。

第三组的槽在生产阶段结束后装着 $[9,10,0,0]$。从数据的来路看，9 和 10 取自 dx，两个线程用同一个填充值 0 补位。原版核函数通过[启动参数](./parameters.md#到-ptx-一端反查)接收这个标量。把常量下沉到核函数内部，连这个参数也可以省去，数组复制的长度却不变。其中只有一个零通过读邻居成为有效的输出。最后一组的两个无效位置从未在 dx、dy 中占有对应的元素。

## 回传后谁还有权读取

两个方向各一次复制，每次 $10\times4=40$ 字节。输入方向没有为尾部额外传一段补齐的数组。输出方向的 40 字节包含最后一个有效结果 0。这只计算两个数组的有效载荷，核函数的标量参数、描述符字段与总线额外开销另计。

`gpu.memcpy ... %host_y, %dy` 发出回传。程序把设备分配的释放排到复制之后，宿主等待完成后才解除注册并返回。宿主仍拥有原来两份数组。第 56 章将逐条检查哪些操作已经排入同一条执行流，哪些条件还需要显式等待。

如果把输入换成某个大矩阵的一列，十个元素之间相隔一个行距。此时从首地址复制 40 个连续字节就取错了对象中的位置。第 44 章能用跨步描述符调用 CPU 函数，并不保证这条连续复制路径也支持同样的视图。可以在主机先打包，也可以改变传输与核函数，二者需要各自重新核对地址。
