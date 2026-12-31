---
title: JIT 装载与 AOT 链接中的运行库依赖
description: 从同一份 LLVM 方言分别执行探针和原生程序，追踪 memrefCopy 与 llvm.memcpy 的来源。
keywords: mlir-runner、JIT、AOT、llc、符号解析、memrefCopy、运行库
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# JIT 装载与 AOT 链接中的运行库依赖

## 用同一个返回值对照 JIT 和 AOT 入口 {#先约定一个能在两条路径上相认的结果}

[`@probe`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/probe.mlir)不接收参数。它在模块中准备常量张量，调用 `@both`，返回 C 与 Z 在位置 $(1,0)$ 的和。把数值从头算一遍。

$$
C[1,0]=8+3\times 2+4\times 1=18,\qquad
Z[1,0]=18+10=28.
$$

因此两条路径都应该给出 46。这里相加是为了让只接收标量结果的运行入口能观察两份输出。把 18 和 28 对调仍会得到 46，所以还要保留上一节的直接调用。

以下命令从[实验包](../../../../../examples/labs/index.md#mlir)解压后的 `examples/mlir/tensor-compiler/buffers` 目录执行。`LLVM` 指向[手册](../../../../../examples/mlir/tensor-compiler/buffers/README.md)中的本机工具链。

```sh
"$LLVM/bin/mlir-runner" results/llvm.mlir -e probe -entry-point-result=i32 \
  -shared-libs="$LLVM/lib/libmlir_c_runner_utils.so"
```

这条路径由运行工具在当前进程中从 LLVM 方言生成可执行代码并找到入口，调用时需要的外部实现可以来自装入的共享库。另一条路径提前生成目标文件，把它与我们的 C 程序链接。

```sh
mkdir -p runs
"$LLVM/bin/mlir-translate" --mlir-to-llvmir results/llvm.mlir |
  "$LLVM/bin/llc" -O0 -relocation-model=pic -filetype=obj -o runs/base.o
cc -std=c11 client.c runs/base.o -L"$LLVM/lib" -Wl,-rpath,"$LLVM/lib" \
  -lmlir_c_runner_utils -o runs/client
runs/client
```

[AOT 记录](../../../../../examples/mlir/tensor-compiler/buffers/results/entry.txt)里除了 `probe=46` 还有 `C[1,2]=15 Z[1,2]=19`。后两个数来自 C 直接构造的带间距输入，已经通过另一条调用边界。JIT 运行的是无参入口，没有逐个接收 C 调用者构造的描述符。

## 两个 copy 只有一个需要这项外部实现

把第二条路径的 `-lmlir_c_runner_utils` 去掉，目标文件可以生成，链接器却找不到 `memrefCopy`。回查 [`@both` 的两个复制点](../../../../../examples/mlir/tensor-compiler/buffers/results/base.ll)。

1. 从 D 到 C 的源视图允许动态偏移和步长。按连续字节从第一个元素复制六项，会把间隙也带进来。这份程序传递元素大小和两边的视图信息，调用[运行库里的 `memrefCopy`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/ExecutionEngine/CRunnerUtils.cpp#L74-L133)。即便这次实际传入紧凑 D，函数签名仍允许非连续视图。
2. 从 C 到 Z 的两块空间都按紧凑布局新建，这次转换能确定整段连续，生成 `llvm.memcpy` 内建调用。后端还可继续决定采用指令序列或库调用。

链接参数里的 `-L` 供链接器寻找库，`-rpath` 让生成的本机程序在装载时也能找到它。补上库能解决符号问题。若程序已运行，却把 D 的间隙当成数据，下一步应去看传入的描述符。
