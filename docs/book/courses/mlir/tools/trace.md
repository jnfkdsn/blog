---
title: 逐 Pass 转储与语义分歧的定位
description: 追踪返回值的定义链，分清触发改写的前缀、引入错误的规则和清理死代码的后缀。
keywords: IR dump、PassManager、canonicalize、定义使用链、调试
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import TracePass from './TracePass.vue'
</script>

# 逐 Pass 转储与语义分歧的定位

第二条管线中有三次 `canonicalize`。若按 Pass 名整理记录，就会把三次处在不同位置的执行混在一起。先保留它们的次序和每次操作的范围。

```sh
runs/build/opt2 report.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(canonicalize,my-mix,canonicalize,my-expand,canonicalize)' \
  --dump-pass-pipeline --mlir-print-ir-after-all -o runs/out.mlir 2>runs/trace.txt
```

管线以 `builtin.module` 为根。这里把最终 IR 单独写出，管线与转储在标准错误流里。关闭多线程便于顺读。若遇到的恰好是只在并发时出现的故障，先检查关掉线程是否改变现象。[Pass 管理器的打印选项](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/PassManagement.md)还允许只看某个 Pass 前后，以及在嵌套执行时打印外层模块。

## 沿 return 反查，别按行号比较

第一次规范化消掉了 `%a + 0`。现在第二次移动的输入直接来自第一次移动。这时候由返回值倒推，仍然是先到 25，再退到 24。

```mlir
%0 = "my.advance"(%c17_i32) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
%1 = "my.advance"(%0) {count = -1 : i32, step = 1 : i32} : (i32) -> i32
return %1 : i32
```

看[合并之后](../../../../../examples/mlir/tools/results/mixed.mlir)。两行移动都还在，返回的 SSA 名称甚至没有变。

```mlir
%0 = "my.advance"(%c17_i32) {count = 2 : i32, step = 4 : i32} : (i32) -> i32
%1 = "my.advance"(%c17_i32) {count = 1 : i32, step = 1 : i32} : (i32) -> i32
return %1 : i32
```

决定结果的是第二行的第一个操作数。它已经越过 `%0`，直接从 17 起步。返回值只依赖 $17+1\times1$。第一行即使仍然算出 25，也没人取这个值。

<TracePass />

接下来的规范化删掉第一行，`my-expand` 写出 `17 + 1`，最后一次折叠才让常量 18 第一次直接出现在这个函数体里。把“第一次看见 18”当成引入错误的地方，会把人带到常量折叠实现里。

## 删除一个 Pass 的两种解释

先去掉 `my-mix`，得到 24。再把它放回，单独去掉它前面的第一次规范化，结果也恢复成 24。哪一个该修？

`my-mix` 只看外层移动的输入是否直接由另一条移动定义。加零还在时，这个输入由 `arith.addi` 定义，合并没有发生。后来的规范化虽会消掉加零，管线却不会回头再运行一次 `my-mix`。相邻性解释了为什么第一次规范化是触发条件。上面的逐步求值进一步指出，第一次真正改变答案的是合并。

这次能够给每个中间程序单独求值，依靠的是它们仍然给出了完整的 `@lookup`。若某步同时改了函数签名和调用约定，比较两边之前还要恢复各自的调用者。若故障藏在分析缓存里，仅从文本重新启动后半条管线也可能恢复正常。**定位前缀要说明哪些状态随 IR 一起带到了下一步。**
