---
title: 分析顺序怎样改变原地选择与复制代价
description: 同一份输入供加一与填充使用，对照正向和逆向分析的决定、返回值与输入残留。
keywords: 贪心算法、analysis-heuristic、top-down、bottom-up、顺序敏感性、复制次数、使用者
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

<script setup>
import Order from './Order.vue'
</script>

# 分析顺序怎样改变原地选择与复制代价

[`@fork`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/add.mlir)接收一块可写的工作空间。调用者保证计算后不再需要它原来的内容，也不依赖其中留下的数。函数要交付两个张量。

```mlir
%a = my.add_one %x : tensor<2x2xf32>
%b = linalg.fill ins(%v : f32)
     outs(%x : tensor<2x2xf32>) -> tensor<2x2xf32>
return %a, %b : tensor<2x2xf32>, tensor<2x2xf32>
```

A 需要原始 X 中的四个数，B 只需要 X 的形状。假定输入按行是 `[2,4,6,8]`，填充值为 20。若两条操作都直接写 X，加一得到的 `[3,5,7,9]` 会在返回前被全部覆盖。

## 先给加一选择空间

沿[正向记录](../../../../../examples/mlir/tensor-compiler/buffers/results/top-down-trace.mlir)看。假定加一就地写 X。后面的 `fill` 不需要读 X 的元素，因而不会读错版本。现在 A 与 X 共用缓冲。

轮到 `fill` 时，若也接受就地写，末尾对 A 的读取会见到四个 20。于是目的使用被标为 `false`。B 虽然要另外申请空间，`fill` 不用读初值，直接填入 20 即可。对照[生成的循环与填充](../../../../../examples/mlir/tensor-compiler/buffers/results/top-down.mlir)，到这里分配一次、复制零次。

## 先给填充选择空间

换成[逆向分析](../../../../../examples/mlir/tensor-compiler/buffers/results/bottom-up-trace.mlir)。先为 `fill` 保留 X。此时加一还没有和 X 确定复用关系。从顺序看，原输入要参加的读取发生在 `fill` 之前。接受这次写入没有破坏一个已决定保留在 X 上的旧结果。

再考虑加一。若把 A 也安放到 X，刚才已经接受的填充就会覆盖 A，`return` 仍会读错。于是为加一准备新空间，且这次得先复制四个初值。[逆向结果](../../../../../examples/mlir/tensor-compiler/buffers/results/bottom-up.mlir)有一次分配、一次复制。

<Order />

[访问次序选项](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L1134-L1175)只改变分析先考虑谁。执行时两版仍先做加一，再做填充。在两份诊断中，冲突的写都是 `fill`，读都是对 A 的返回。被标 `false` 的使用却换了位置。冲突标记指出哪些事件不允许共用，它没有规定必须牺牲哪一边。

## 输出相同，工作空间内容不同，仍然等价吗 {#这两份实现真的相同吗}

[实调结果](../../../../../examples/mlir/tensor-compiler/buffers/results/choices.txt)中，A、B 分别完全相同，传入的工作空间却在一版留下 `[3,5,7,9]`，另一版留下四个 20。两种实现符合本节的调用约定。若调用者要求 X 保持原样，这两种方案都不可交付。若要求 X 最后必须装着 A，也不能靠“这次正好采用正向分析”来实现接口。

还有一个没有结清的问题。返回值中的一个沿用了调用者传入的空间。函数返回以后，这个地址该由谁去释放？把释放的规则加进来，两版的复制数还会各增加一次。
