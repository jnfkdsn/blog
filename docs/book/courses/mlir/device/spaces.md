---
title: 全局、工作组与线程私有存储的身份
description: 从同一个槽号追到三个不同的分配对象，沿 GPU 和 NVVM 表示找到十六字节的共享区。
keywords: gpu.address_space、workgroup、private、global、共享内存、NVVM、地址空间
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 全局、工作组与线程私有存储的身份

在分组交换中，三个组都会执行 `tile[1] = v`。长度 10 时，三次写入的值依次是 2、6 和 10。它们会不会互相覆盖？

判断两次访问能否冲突，先要给地址补上**哪一个对象**。下标相同，分配对象不同，访问就能彼此独立。下标表达式不同，代入不同线程的编号后反而可能相遇。

## 一条声明产生多少个实例

[启动头](../../../../../examples/mlir/tensor-compiler/device/exchange.mlir)在 `threads` 之后声明

```mlir
workgroup(%tile: memref<4xf32, #gpu.address_space<workgroup>>)
```

这是随工作组产生的一份存储。组 b 内的所有线程都能访问它，别的组拿到各自的实例。我们用 $S_b[t]$ 标记第 b 组第 t 槽。组内线程 t 写 $S_b[t]$，线程 $(t+3)\bmod4$ 可能读它。于是同一条声明同时满足两种要求。组与组相互隔离，组内线程能够通信。

| 位置 | 本例中怎样确定对象 | 可以依赖它到什么时候 |
|---|---|---|
| 设备全局输入、输出 | 宿主发起的两次设备分配 | 相关使用结束并释放之前，可跨多个组或启动 |
| 工作组存储 | 此次启动、组号、声明 | 当前组执行期间 |
| 线程私有存储 | 再加上组内线程号 | 该线程执行期间 |

若把这四个槽改成每个线程私有的一份，线程 1 会在自己的数组里读槽 2，线程 2 却在另一份数组里写槽 2。无论等多久，线程 1 的槽都没有因此获得一个值。若把所有组改为共用一份全局四项数组，另一个组反而也能覆盖本组的槽。

单个线程算出的 `%v` 是 SSA 值。这里用它选出输入或零，随后才写入共享对象。它在机器上可能由寄存器保存。声明 `private` 存储与要求使用某个物理寄存器是两件不同的事。

## 从工作组参数追到共享区

打开[核函数抽离结果](../../../../../examples/mlir/tensor-compiler/device/results/exchange-outlined.mlir)。`gpu.func` 的普通形参表结束以后，才出现 `workgroup(%arg6: ...)`。在[转为 NVVM 的结果](../../../../../examples/mlir/tensor-compiler/device/results/nvvm.mlir)中搜索 `__wg_exchange_kernel_0`。这个名字出现在 `llvm.mlir.global` 上，看起来像一个人人都能访问的全局变量。继续核对它的地址空间。

```text
gpu.func       workgroup，4 个 f32
LLVM 方言      addr_space = 3，array<4 x f32>
地址计算       !llvm.ptr<3> 上按 f32 做 getelementptr
PTX            .shared .align 4 .b8 __wg_exchange_kernel_0[16]
```

这里的 3 属于这个 NVVM 目标的映射。[PTX](../../../../../examples/mlir/tensor-compiler/device/results/exchange.ptx)里真正访问这块存储的是 `st.shared.f32` 与 `ld.shared.f32`。以字节数复算，每组 $4\times 4=16$ 字节。

三组各有十六字节的语义实例，并不要求设备在某一时刻同时为三组保留四十八字节。不同组可以先后驻留。程序可以依赖的是本组的存储身份和寿命，不能假定三个组同时开始，或下一组能看到上一组留下的内容。

## 地址空间与分配来源

还有两处信息容易读漏。原程序的 `%dx` 和 `%dy` 只写了 `memref<?xf32>`，看类型无法与宿主的两个数组区分。它们来自 `gpu.alloc`，在这条路径上由 CUDA 运行库得到设备地址。相反，写出一个带地址空间的类型本身也没有完成分配或复制。下一节沿同一个位置查它何时才有值。
