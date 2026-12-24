---
title: 从 Linalg 收缩到带初值的循环
description: 对读手写的 linalg.generic 与实际生成的 scf.for，沿着同一格累加器追踪初始化、读取和回写。
keywords: MLIR、Linalg、linalg.generic、indexing_maps、iterator_types、归约初值、scf.for、循环生成、lowering
---

# 从 Linalg 收缩到带初值的循环

读一份收缩程序时，一个很实用的办法是找出**第一个乘积会加到什么数上**。仅看求和公式，这个数好像理所当然是 0。仅看乘加指令，又只能看到一个名字为 `old` 的参数。

本节对照[手写的 MLIR 输入](../../../../../examples/tensor-algebra/contractions/contraction.mlir)和[实际生成的循环](../../../../../examples/tensor-algebra/contractions/results/loops.mlir)。所需语法都在下面解释。另一份 [PyTorch CPU 记录](../../../../../examples/tensor-algebra/contractions/results/library.txt)用来核对数值。两份程序各自从指标公式出发。

## 一次区域调用看到四个标量

MLIR 的 Linalg 方言可以把一整个有规则的数组计算写成一条操作。`linalg.generic` 的一部分规定怎样取数，另一部分规定取到数以后做什么。先看后者，`i32` 表示 32 位整数。

```mlir
^bb0(%x: i32, %z: i32, %weight: i32, %old: i32):
  %pair = arith.muli %x, %z : i32
  %term = arith.muli %pair, %weight : i32
  %new = arith.addi %old, %term : i32
  linalg.yield %new : i32
```

每处理一个贡献点，区域收到三份输入元素和**当前输出元素**。`muli` 做整数乘法，`addi` 做整数加法，最后交出这一格的新值。这里没有任何指令说 `old` 的第一次取值是多少。

四个参数来自前后有序的三份输入和一份输出。外层的 `indexing_maps` 按这个顺序列出四张映射。例如 `affine_map<(i,k,j) -> (j,k)>` 要把第二个输入读成 $B_{jk}$。`iterator_types` 按**域的顺序**列出 `parallel, parallel, reduction`，分别对应 $i,k,j$。这些属性表达上节已经检查过的迭代语义。它们没有要求运行时启动多少线程。参见 [Linalg 的结构化操作定义](https://mlir.llvm.org/docs/Dialects/Linalg/#linalggeneric-linalggenericop)。

## 初值来自另一条操作

向上找 `outs` 指向的缓冲区 `%y`。在 `generic` 之前有

```mlir
%y = memref.alloca() : memref<2x2xi32>
%seed = arith.constant 10 : i32
linalg.fill ins(%seed : i32) outs(%y : memref<2x2xi32>)
```

`alloca` 给四个整数留出空间。真正把它们置成 10 的是 `fill`。删除这条操作，第一次取旧值就没有在程序中建立相应初值。也不能把区域里的 `%old` 直接改成 10，那样每次更新都会丢掉前面已经加过的项。

## 在生成的循环里找回三元组

实验用 MLIR 20.1.8 的 `--convert-linalg-to-loops --canonicalize`。打开 [loops.mlir](../../../../../examples/tensor-algebra/contractions/results/loops.mlir)，先找到两层循环把 `%c10_i32` 写入 `%alloca`。后面的三层循环上界依次为 2、2、3，均从 0 起，不含上界。三个循环变量 `%arg0, %arg1, %arg2` 分别是 $i,k,j$。

取这段内层循环的实际读写指令。`%0, %1, %2` 在函数开头分别指向 $A,B,w$。

```mlir
%3 = memref.load %0[%arg0, %arg2] : memref<2x3xi32>
%4 = memref.load %1[%arg2, %arg1] : memref<3x2xi32>
%5 = memref.load %2[%arg2] : memref<3xi32>
%6 = memref.load %alloca[%arg0, %arg1] : memref<2x2xi32>
%7 = arith.muli %3, %4 : i32
%8 = arith.muli %7, %5 : i32
%9 = arith.addi %6, %8 : i32
memref.store %9, %alloca[%arg0, %arg1] : memref<2x2xi32>
```

当三个变量取 $(0,1,2)$，`%6` 从 $(0,1)$ 取到前一次写回的 16。随后算出 $3\times1\times5=15$，把 31 写回原处。这里即使带 `parallel` 的轴也生成了普通循环。

最后两层循环按行打印。[进一步转换后的 IR](../../../../../examples/tensor-algebra/contractions/results/llvm.mlir)经 `mlir-runner` 执行，[输出四个整数](../../../../../examples/tensor-algebra/contractions/results/runner.txt) 18、31、13、18。小输入避免了整数溢出。拿它们与 `einsum` 的 8、21、3、8 比较，差值恰好每格 10。空归约的预测可用[标量程序](../../../../../examples/tensor-algebra/contractions/results/terms.txt)对照，固定尺寸的这份 MLIR 没有运行空轴。
