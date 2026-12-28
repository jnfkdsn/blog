---
title: scf.parallel 的层次映射与启动范围
description: 看映射属性怎样选择 block 和 thread，再从循环上下界推回启动尺寸与归纳变量。
keywords: 线程映射、并行循环、scf.parallel、gpu-map-parallel-loops、convert-parallel-loops-to-gpu、gpu.launch、Affine
updated: 2026-12-28
pageClass: compact-tables mlir-device
---

# scf.parallel 的层次映射与启动范围

先把交换去掉，只保留同样的输出编号。十个位置各算 $y_i=2(x_i+1)$，输入与输出互不重叠。此时每个位置只和自己有关，可以单独研究编译器如何确定线程号。后面用显式启动写交换，那里还会增加通信。

[输入程序](../../../../../examples/mlir/tensor-compiler/device/parallel.mlir)把十二个候选位置分成两层。下列节选省去了常量的定义和乘加的具体语句。

```mlir
scf.parallel (%b) = (%c0) to (%c3) step (%c1) {
  scf.parallel (%t) = (%c0) to (%c4) step (%c1) {
    %base = arith.muli %b, %c4 : index
    %i = arith.addi %base, %t : index
    %valid = arith.cmpi ult, %i, %c10 : index
    scf.if %valid {
      // 读 x[i]，计算并写 y[i]
    }
    scf.reduce
  }
  scf.reduce
}
```

`scf.parallel` 允许这些迭代并行执行。没有归约操作数，两个空的 `scf.reduce` 结束各层。这里的 3 和 4 已经由写输入的人选定。换成一层十次迭代，下面的映射器没有理由自动猜出四项一组。

## 第一遍给循环维命名

```sh
mlir-opt parallel.mlir --gpu-map-parallel-loops
```

[结果](../../../../../examples/mlir/tensor-compiler/device/results/mapped.mlir)里两层循环都还在。读到内层收尾会先遇见 `processor = thread_x`，再到外层收尾才看到 `block_x`。把属性配回它所修饰的循环，便是组号接管 b，线程号接管 t。两个属性里的 `map` 与 `bound` 在本例都是恒等映射。

[这一版的映射器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/GPU/Transforms/ParallelLoopMapper.cpp#L107-L145)沿直接嵌套的并行循环逐层分配资源，已经带有映射的循环另有处理。它不读取每个乘加的意义来判定独立性。假如把循环体改成原地读取左邻居，即使属性相同，源程序的并行承诺也要重新证明。

## 第二遍求出线程数，再还原循环变量

追加 `--convert-parallel-loops-to-gpu`，打开[启动区域](../../../../../examples/mlir/tensor-compiler/device/results/parallel-launch.mlir)。开头的两个仿射映射分别含有 `ceildiv` 与乘加。为什么要同时保留两个方向？

对下界 L、开上界 U、正步长 S 的非空循环，迭代号 q 从 0 开始。满足 $L+qS<U$ 的非负整数恰有 $\lceil(U-L)/S\rceil$ 个。这个数交给启动处。进入主体之后，原来的使用者还需要 $L+qS$，因此要把设备编号转换回循环坐标。

| 原循环 | 启动的 x 维长度 | 第 q 个执行者用到的坐标 |
|---|---:|---|
| 外层 0 到 3，步长 1 | 3 | q |
| 内层 0 到 4，步长 1 | 4 | q |
| 另取 2 到 11，步长 3 | 3 | 2、5、8 |

最后一行是手算。把 11 当线程数会多做，把 q 直接拿来寻址会读错。当前生成物中 `%0`、`%1` 在启动前算范围，`%2`、`%3` 在启动体里还原坐标。两边都退化成很简单的数，恰好便于看清所在的位置。

## 总迭代数与有效数据量

映射过程忠实地保留了 $3\times4$。它无权根据某一次写的条件把第三组裁成两个线程。`i < 10` 仍然留在启动体内。下一节把组内资源再加两个，就会看见另一种条件。

这个小输入只用来查映射。它还没有为宿主数组安排设备分配和复制。即使 `gpu.launch` 已经合法，目标设备能不能访问传给它的地址，仍需单独落实。
