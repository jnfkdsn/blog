---
title: 从 NVGPU 异步拷贝到 PTX 等待组
description: 追踪三轮提交、四次屏障与最后一次清空，检查目标指令保留了哪些依赖。
keywords: 异步复制、NVGPU、cp.async、commit_group、wait_group、异步拷贝、NVVM
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# 从 NVGPU 异步拷贝到 PTX 等待组

现在把三行、两块缓冲区的安排写到设备 IR。打开[三行程序](../../../../../examples/mlir/tensor-compiler/device/stages.mlir)。它是一份独立的设备模块，假定只启动一个四线程工作组。它读写分开的两个连续数组，各有 12 个自然对齐的 f32。这里取消尾部，专门检验复用。上一节的 S 在程序里落实为长度 8 的共享数组。

## 一名线程发出两次四字节传输

令 t 为组内线程号。先从全局 t 搬到共享 t，再从全局 $4+t$ 搬到共享 $4+t$。每次都只搬一个 f32。第一条指令末尾的 1 数的是元素，稍后看到的 4 数的是字节。

```mlir
%a = nvgpu.device_async_copy %x[%t], %s[%t], 1
    : memref<12xf32> to memref<8xf32, 3>
%g0 = nvgpu.device_async_create_group %a
%b = nvgpu.device_async_copy %x[%i1], %s[%i1], 1
    : memref<12xf32> to memref<8xf32, 3>
%g1 = nvgpu.device_async_create_group %b
nvgpu.device_async_wait %g0 {numGroups = 1 : i32}
gpu.barrier
```

`nvgpu.device_async_copy` 在这里按源、目的排列，与前面 `gpu.memcpy` 顺序相反。`create_group` 把拷贝提交成组。这个“组”是一个线程提交的拷贝集合，和四线程工作组属于两个维度。

## 指令里看不见令牌名

对照[转换模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L718-L759)与 [NVVM 输出](../../../../../examples/mlir/tensor-compiler/device/results/stages-nvvm.mlir)。第一轮的等待变为 `nvvm.cp.async.wait.group 1`，不再带 `%g0`。在 [PTX 等待组的语义](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all)中，立即数 1 表示最多允许最新的一组继续在途。前面提交了两组，于是本线程的第一组必须已经完成。

这还只保证发起拷贝的线程等到了自己的那一份。若线程 1 要从线程 2 负责的共享槽读取，就需要让所有写者分别完成等待，再共同越过 `gpu.barrier`。单独放一道组内屏障不能代替对异步拷贝完成的确认。反过来，单个线程的 `wait_group 0` 也不能通知它其他线程已经完成。

## 令牌所指的组一定在完成范围内吗

把第一个 `wait` 改成等待 `%g1`，保留 `numGroups = 1`。按 [NVGPU 的定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/NVGPU/IR/NVGPU.td#L480-L503)，要等到所指的组完成。按目标的计数规则，最新一组却还可能在途。怎样才能检查这两件事是否相容？

设当前线程已经提交 J 组，从 0 开始编号，所等的令牌对应组 g。若只依靠这条计数等待，必须有

$$
g < J-p .
$$

因为只有编号 $0,\ldots,J-p-1$ 落在保证完成的前缀中。原程序三次的 $(J,p)$ 分别是 $(2,1)$、$(3,1)$、$(3,0)$，保证完成的最后一组依次是 0、1、2，恰好覆盖相应令牌。把第一次的 g 从 0 改成 1，条件就不再成立。

[随书对照](../../../../../examples/mlir/tensor-compiler/device/results/waits.txt)里，这个改动通过了 `--verify-each`，NVVM 和 PTX 都逐字相同。固定版转换只读取 `numGroups`，没有用令牌编号重算等待量。第一次消费仍然只读第 0 行，所以这个实验揭示的是对令牌的承诺失去了依据，不能据此断言输出一定改变。

再独立改一次，把**最后一次**等待的 p 从 0 改成 1。汇编器仍然接受，这次马上要读的第 2 行也落到了保证范围之外。两个变体都只作静态对照。做流水变换时，即便 SSA 引用全都合法，只要移动了一次提交、合并了两个拷贝组或改变了收尾次序，就要重新核对这个不等式。

## 三次消费，四处屏障

从[设备汇编](../../../../../examples/mlir/tensor-compiler/device/results/stages.ptx)里只抽出拷贝提交、等待、工作组同步与读共享存储，就能复原程序。

| 位置 | 每线程发生的事 | 本次 `bar.sync` 保护的关系 |
|---|---|---|
| 前两次提交之后 | `wait_group 1`，随后读第 0 行 | 各线程的第 0 行写完，邻居才能读 |
| 第 0 行读完之后 | 同步，再把第 2 行搬入前四格 | 保护第 0 行的最后读取 |
| 第三次提交之后 | `wait_group 1`，随后读第 1 行 | 第 1 行可供邻居使用 |
| 末尾 | `wait_group 0`，随后读第 2 行 | 最后一组也要完成 |

第二道屏障没有配一条新的等待指令。它解决的是读者是否离开旧位置。后四格不再被覆盖，因此无需为它们再设一道专门的复用屏障。

[依赖模型](../../../../../examples/mlir/tensor-compiler/device/models.py)把某个槽的写者和另一个读者分开，建立先后关系图。在三行双缓冲上分别删掉发布边、复用边，或始终允许一组在途。[结果](../../../../../examples/mlir/tensor-compiler/device/results/models.txt)中最后一种仅失去了第 2 行的就绪依据。模型说明缺哪条证明，不能给出设备会读到的具体错误值。

这一段已生成 PTX 并用 `ptxas` 离线组装。下一章真正交给宿主调用的仍是带尾部的单轮交换。两者都含 `bar.sync`，只有这里还需要检查 `cp.async` 的提交和等待。
