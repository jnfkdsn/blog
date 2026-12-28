---
title: 资源句柄与常量数据的交付
description: 让同一份张量常量带着或缺少资源往返，比较打印结果与 C++ 读取结果。
keywords: dense_resource、AsmResourceBlob、资源句柄、外部资源、DenseResourceElementsAttr
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

# 资源句柄与常量数据的交付

若一百次移动都从同一张表取步幅，反复在 IR 里打印整张表会淹没真正想读的代码。下面改用一个独立的两项步幅表来观察数据怎样跟着模块走。第 59 章的整数属性仍然直接编码，无需读取这张表。

```mlir
%t = arith.constant dense_resource<steps> : tensor<2xi32>
```

`tensor<2xi32>` 说明应有两个 32 位整数。`steps` 是资源键。仅从这一行，既读不出第一项是多少，也不能把它解释为同名的磁盘路径。

## 资源键、对齐信息与常量数据 {#数据在哪里}

打开[完整文件](../../../../../examples/mlir/tools/table.mlir)，在模块之后还有一段元数据。

```text
{-#
  dialect_resources: {
    builtin: {
      steps: "0x040000000400000001000000"
    }
  }
#-}
```

按四字节分为三组。第一组 `04 00 00 00` 描述数据的对齐要求，见[文本解析器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/AsmParser/Parser.cpp)对 blob 的读取。后八个字节才是数据。在实验的小端机器上，按 i32 依次读出 4 和 1。若把第一组也算成元素，就多了一项。

字节码中的资源有自己的索引和数据节。写入器可以集中处理块的大小和对齐，让 IR 内的多处使用共享同一资源。文本中用十六进制字符串展示数据的办法也就不用原样保留。

## 让真正的使用者读取

从文件删去整个 `{-# … #-}` 部分，保留函数。将完整和删减后的版本都经 `--emit-bytecode` 写出，再由 20.1.8 读回。[实验](../../../../../examples/mlir/tools/results/versions.txt)有一项容易忽略的结果。

| 输入 | 能再打印 `dense_resource<steps>` | 读回文本带有数据 | 取表结果 |
|---|---|---|---|
| 保留资源 | 能 | 有 | 4、1 |
| 只保留键 | 能 | 无 | 消费者拒绝，缺少数据 |

[读取程序](../../../../../examples/mlir/tools/resource.cpp)从 `@steps` 的返回值找到常量，检查类型和项数，再调用 `tryGetAsArrayRef()`。它取得的是可选的数组视图。缺数据时得到空的可选值，此时连“表的第一项为零”也无从推出。成功时也只应在数据的生存期内借用这个视图。[对应实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/BuiltinAttributes.cpp)会去查资源句柄能否取得 blob。

有些系统另有加载器负责填入资源。那样，键、数据来源和加载时机共同组成接口。只要该接口保证消费之前能取得正确数据，就可以推迟装载。这个实验没有额外加载器，所以消费者明确拒绝缺数据的制品。

## 与重放管线的元数据对读

第 59 章的 `runs/snapshot.mlir` 在 `external_resources` 下用 `mlir_reproducer` 记录管线信息，重放工具知道如何解释它。这里的数据由内建方言的资源机制管理。资源位于主体之外、由谁解释、是否需要单独传文件，是三个不同的选择。本节的完整版本只交付一个文件，就包含了表本身。

若把失败程序从日志复制出来，只截取 `module { … }`，丢掉的可能是重放设置，也可能是计算输入。后者即使还能通过一次打印往返，也不再是同一个实验。
