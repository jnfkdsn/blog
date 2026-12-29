---
title: TVM 的字节码与编译型 VM 怎样返回一个元组
description: 从字节码的 ret 和 LLVM 中的返回槽反推构建端与虚拟机共享的约定。
keywords: TVM、Relax VM、VMCodeGen、VMTIRCodeGen、返回槽、PackedFunc
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import ReturnFile from './ReturnFile.vue'
</script>

# TVM 的字节码与编译型 VM 怎样返回一个元组

在[第 4 章](../boundaries/control.md)，我们沿着一条消失的调用事件，在 LLVM 里找到了 `matmul`。还有一个容易忽略的变化。字节码末尾有 `ret %9`。编译型的 `__vmtir__main` 却返回一个 `i32`。调用者最终解包的两张矩阵从哪里出来？

下面固定 Apache TVM 0.20.0，沿同一个双输出 `main` 查证。控制程序从[构建分支](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/vm_build.py#L51-L80)开始分开。`bytecode` 进入 `VMCodeGen`，`compiled` 进入 `VMTIRCodeGen`。

## 字节码把结果位置写在返回指令里

[字节码末尾](../../../../../examples/compiler-architecture/boundaries/results/pair-bytecode.txt)的两条指令可以压缩成

```text
%9 = make_tuple(%4, %8)
ret %9
```

这里的寄存器是 VM 为一次函数执行准备的编号槽。`%4` 里是乘积的张量对象，`%8` 里是激活结果。组装元组只需让它持有两个对象。读 [RunLoop 的 Ret 分支](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L820-L849)，它按指令里的结果编号读当前帧。如果正在从内部调用返回，还要把这个值交回调用者的帧。函数体和解释器之间通过 `ret` 的操作数达成一致。

## 编译型入口在生成函数体以前就选好了返回槽

[编译端](https://github.com/apache/tvm/blob/v0.20.0/src/relax/backend/vm/codegen_vm_tir.cc#L152-L198)从 0 开始为每个形参申请一个寄存器。接着调用一次 `NewRegister()`，记住 `ret_reg`，然后才开始生成函数体。三个形参占 0、1、2，**槽 3 已经保留给返回值**。中间计算此后需要多少个临时槽都不会改变这个约定。

从[同次构建的 LLVM](../../../../../examples/compiler-architecture/boundaries/results/pair-compiled.ll)末尾反向找 `vm.builtin.make_tuple` 与 `vm.builtin.copy`。`%r` 是寄存器表的句柄。按[辅助函数的参数定义](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/builtin.cc#L614-L655)，`SetPackedArg` 的第二个参数是源槽，`MoveFromPackedReturn` 的第二个参数是目的槽。于是第 2205–2257 行附近的一串调用可以还原成

```text
取 r[5]、r[9] 作为两个参数
make_tuple 的结果移入 r[10]
取 r[10] 作为一个参数
copy 的结果移入 r[3]
```

[这里的 copy](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/builtin.cc#L408-L410)把收到的值赋给返回值。它没有逐项搬运两张矩阵。`i32` 表示调用状态，成功时供应用解包的对象已经在寄存器表里。

<ReturnFile />

## 运行时必须知道同一条约定

看[创建 VM 闭包的代码](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L621-L661)。遇到 `kVMFunc`，它调用 `InvokeBytecode`。遇到 `kVMTIRFunc`，它从导入模块中查找 `__vmtir__main`，按函数记录的容量建立寄存器表，放入实参，再把 VM 上下文、寄存器表、常量表和函数表传给编译入口。返回后读取 `reg_file[finfo.num_args]`，恰好是槽 3。

两边都交付 $(C,Y)$。字节码里编号 3 曾经装过存储对象，编译型版本把 3 留给了整个结果。比较不同表示，要对齐同一个逻辑值与它的使用关系。照抄编号，连返回位置都可能找错。

试想把“在生成函数体之前保留返回槽”挪到函数体之后，只改编译器。矩阵算术仍可能完全正确，运行时从 3 号位置取出的却未必是元组。**控制代码可以单独生成，双方共同遵守的调用约定仍要一起维护。**
