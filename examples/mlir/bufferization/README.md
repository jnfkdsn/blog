# 同时返回更新前后的张量

同一课程的[构造实验](../ir-construction/README.md)还会观察控制流与源码。这里只用当前目录中的输入和 `mlir-opt`。


[storage.mlir](./storage.mlir) 中，`@one` 只更新第一格，`@all` 用同一个值填满四格。两者都要把旧张量交还调用者。若旧值为 `[2, 3, 5, 7]`，填入 9，读者可以先写出每个函数的两个返回值，再判断新结果需要哪些旧元素。

从本目录执行，参考工具链为 LLVM 20.1.8。

```sh
mkdir -p runs
mlir-opt storage.mlir --one-shot-bufferize='bufferize-function-boundaries' > runs/storage.mlir
diff -u results/storage.mlir runs/storage.mlir
```

[参考输出](./results/storage.mlir) 中，两处都出现了 `memref.alloc`。`@one` 还出现了 `memref.copy`，它先复制整个张量，再写第一格。`@all` 直接填满新存储。比较时先区分“要保留哪些值”和“这次转换选择复制多少元素”。不同版本可能选择不同的实现。该实验只检查转换结果，见[张量值与存储效果](../../../docs/notes/compile/mlir/core/effects.md)。
