---
title: Transform 方言中的调度程序与被变换程序
description: 从一份矩阵程序和一份调度文件开始，读懂两种 SSA 值、解释入口和变换结果。
keywords: Transform Dialect、payload IR、transform.named_sequence、transform-interpreter、句柄、调度语言
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# Transform 方言中的调度程序与被变换程序

在[第 47 章的输入](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir)里找不到 2×3 这个块形。输入确实有一个 2，但那是最终结果乘二的系数。块高 2 和块宽 3 在[另一个文件](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/product.mlir)里。把两份文件同时交给 `mlir-opt`，就能得到我们读过的两层分块循环。

```sh
mlir-opt inputs/product.mlir \
  --transform-preload-library=transform-library-paths=schedules/product.mlir \
  --transform-interpreter --canonicalize --cse
```

试着把块高改成 1。期望改变的是循环的步长与切片形状，最后一步的系数仍然是 2。若改的是乘二的系数，同一个调度却可以生成另一个函数的实现。这两个改动分别落在了两份有不同含义的程序中。

## 调度程序与被变换程序的分工 {#哪一份-ir-在运行}

矩阵程序是被变换的 IR，也称 payload IR。它的 `%p` 是一张乘法结果张量。执行编译好的矩阵程序时，才会产生具体矩阵数据。

Transform 程序在编译时由解释器执行。下面的 `%consumer` 也是 SSA 值，类型却是 `!transform.any_op`。它是一个操作句柄，可以关联被变换程序中的零个、一个或多个操作。

```mlir
%consumer = transform.structured.match ops{["linalg.generic"]} in %root
  : (!transform.any_op) -> !transform.any_op
```

这里 `%root` 关联输入模块，匹配范围包含模块内部。在 `@product` 中，匹配结果是执行乘二的那一条 `linalg.generic`。句柄让解释器找到**操作本身**，并不持有这条操作将来算出的 15 个整数。Transform 也可以用值句柄指向被变换程序的 SSA 值，或用参数传递整数属性等信息。接下来只需要操作句柄。

## 分块后如何继续操作新循环与局部计算 {#一条变换能交出三种继续工作的位置}

```mlir
%tiled, %outer, %inner =
    transform.structured.tile_using_for %consumer tile_sizes [2, 3]
    : (!transform.any_op) ->
      (!transform.any_op, !transform.any_op, !transform.any_op)
```

沿[第 47 章的分块驱动](./interface.md)想象结果。原先整张量的一次乘二被换成了两层循环和一次局部乘二。`%tiled` 指向局部乘二，`%outer` 和 `%inner` 分别指向新生成的两层循环。下一条变换若想把乘法放进最内层，不必再按名称寻找“第几个 `scf.for`”，可以直接用 `%inner`。

用 $P$ 表示当前的被变换程序，$H$ 表示各个有效句柄到其中对象序列的关联。匹配通常只扩充 H。分块既改动 P，又交出新的关联，并使一些旧关联失效。理解调度程序需要同时读这两份状态。

## 从哪一条语句开始解释

这份脚本在带 `transform.with_named_sequence` 的模块中定义 `@__transform_main`。上面的命令先装入调度库，再用解释器的默认入口，拿输入模块作为根。`transform.yield` 结束本次调度，命令输出的是改写后的矩阵程序。

经过缓冲化、后端转换和链接，宿主沿用[第 44 章的描述符传参方式](../buffers/abi.md)调用 `@product`。这里的初值 5 已经写在函数里，输入只有 A、B。[`product_case`](../../../../../examples/mlir/tensor-compiler/scheduling/runtime.py) 调用 `_mlir_ciface_product` 时依次传入三个指针，第一个指向接收 Y 的描述符，后两个指向 A、B 的描述符。第 44 章的 `@both` 和 `@last` 还要从调用者接收初值矩阵和偏置，使用的是[另两个入口](../../../../../examples/mlir/tensor-compiler/buffers/native.py)。

参数上的 `transform.readonly` 约束的是入口对这个**句柄**的使用。它并未冻结整份输入模块。脚本可以保留根句柄，同时替换其中的子操作。这也是下一次匹配能够看见刚生成的循环的原因。

把调度单独写出来，改变的是选择对象和组合变换的办法。`tile_using_for` 底下仍要有能执行分块的模型。后面会让相同的驱动分别接收 C++ 调用和调度指令，再对照两份生成结果。
