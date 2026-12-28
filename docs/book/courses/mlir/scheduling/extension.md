---
title: 把一次分块实现为 Transform 扩展操作
description: 让直接 Pass 与自定义调度操作共用同一段分块代码，明确各自处理的选择和失败。
keywords: Transform 扩展、ODS、TransformOpInterface、scf::tileUsingSCF、TransformRewriter、直接 Pass
updated: 2026-12-28
pageClass: compact-tables mlir-scheduling
---

# 把一次分块实现为 Transform 扩展操作

第 47 章为 `my.add_one` 写的模型解决了“一个新算子如何参与分块”。这次反过来，使用已经支持分块的 Linalg 算子，希望把一项有明确适用范围的**编译决定**交给调度作者复用。

[`@product`](../../../../../examples/mlir/tensor-compiler/scheduling/inputs/product.mlir) 的乘二和[第 37 章](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)的加偏置有一个共同点。两者都是二维并行的整数映射，每个迭代产生对应位置的一个结果。我们要给这样的操作生成两层串行块循环，留下可以继续变换的局部操作和内层循环。若调度选中了矩阵乘法，希望它能报告“不适用”。

## 先让 C++ 调用者写清楚承诺

[`tile.cpp`](../../../../../examples/mlir/tensor-compiler/scheduling/tile.cpp) 的 `accepts` 限制了这份实现的范围。目标须为支持分块的 `linalg.generic`，使用纯张量语义，只有一个目的操作数，恰有两个并行轴，结果映射是恒等。操作数为普通 i32 张量，各索引映射为投影置换。区域再限制到常量、整数加乘和返回。

为什么偏置也能参加？偏置的映射 $(i,j)\mapsto j$ 丢了行号，但它只是输入。多个点可重复读取同一列。若写映射也丢了行号，两个行块就可能更新同一位置。这里特意对结果加了更窄的限制。

这些检查只划出我们愿意处理的片段。仍假设形状相容、循环算术可表示、并行声明真实可信。块大小也必须适合所选索引位宽和循环界。把不认识的操作交给别的策略，比猜测它没有副作用安全。

```cpp
rw.setInsertionPoint(op);
scf::SCFTilingOptions options;
options.setTileSizes({rw.getIndexAttr(rows), rw.getIndexAttr(cols)});
auto t = scf::tileUsingSCF(rw, cast<TilingInterface>(op), options);
```

这几行是两个入口共用的核心。紧接着检查是否真的得到两层循环、局部操作和一份替代结果。然后执行

```cpp
rw.replaceOp(op, t->mergeResult.replacements);
return Handles{t->tiledOps.back(), t->loops.back().getOperation()};
```

旧程序外面的使用者收到合并后的完整张量。**调度作者**拿到局部操作和内层循环，可以继续改它们。两行代码把两类使用者分开了。

## 用直接 Pass 选择目标

`--course-direct` 遍历模块，先把所有 `linalg.generic` 收集起来并检查。只要列表为空或有一个超出约定，就报告失败。先收集再改写，避免把新生成的局部 `generic` 又当成待分块的原操作。这里通过检查的区域不含嵌套的 `generic`，替换一个目标也不会顺手删除另一个嵌套目标。

通过以后，对每个目标调用 `tile`，块形固定为 $2\times3$。在第 37 章的模块里，这条命令一次处理两个函数。对于总是这样编译的工程，固定 Pass 已经很直接。

## 把同一个动作交给脚本选择

[调度操作的 ODS](../../../../../examples/mlir/tensor-compiler/scheduling/Schedule.td) 定义了 `transform.course.tile_map`，接收一个操作句柄和两个 i64 属性，交出两个操作句柄。它注册在 Transform 方言中。被编译的矩阵程序里不会出现这条指令。

```mlir
%local, %inner = transform.course.tile_map %consumer [2, 3]
  : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
```

[`Extension::init`](../../../../../examples/mlir/tensor-compiler/scheduling/tile.cpp) 注册操作并声明可能生成的方言。[`schedule-opt`](../../../../../examples/mlir/tensor-compiler/scheduling/driver.cpp) 把扩展加入注册表，还装入 Linalg 的分块模型。少了前一项，工具不认识调度指令。少了后一项，能读脚本也找不到执行分块所需的接口。

这次选择目标的职责落在脚本上。[单函数版](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/strict.mlir)在模块中直接匹配，[双函数版](../../../../../examples/mlir/tensor-compiler/scheduling/schedules/maps.mlir)先逐函数缩小范围，两者调用同一条指令。扩展内部只接收**一个关联对象**。换掉脚本就能改变选择范围和块形。若要让同一条指令接受新的运算类别，则要重新检查其前提并修改实现。

到这里还缺两项约定。调用者怎样得知原句柄已经失效？生成过程中途出错，能不能接着执行别的指令？这两项约定决定了这个小变换能否放进更长的程序里。
