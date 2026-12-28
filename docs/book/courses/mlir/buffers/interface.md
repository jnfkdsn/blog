---
title: BufferizableOpInterface 的读写与别名契约
description: 为一个操作数填写三项查询，区分可能别名、视图等价、一定别名和可写性。
keywords: BufferizableOpInterface、ExternalModel、getAliasingValues、BufferRelation、isWritable、bufferizesToMemoryRead
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# BufferizableOpInterface 的读写与别名契约

先把上一节两份函数都遮住。只告诉你，`my.add_one` 的实现会对一块工作缓冲逐格读、加、写，再把这块缓冲交给结果。只凭这些信息，就能写出[外部模型](../../../../../examples/mlir/tensor-compiler/buffers/model.cpp)的大部分内容。

## 查询针对一次使用

```cpp
struct AddOneModel
    : BufferizableOpInterface::ExternalModel<AddOneModel, my::AddOneOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const { return true; }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const { return true; }
  // 结果关系与改写见下文
};
```

`OpOperand &` 指出是哪一个操作数位置。这里只有一个位置，答案固定。遇到 `linalg.generic`，输入、目的和未读取的目的可能各有不同答案。

第一个 `true` 表示这次使用需要原有数据。想象把它填错。分析决定另找缓冲时，就可能把它当成 `fill` 这样的完整覆盖，省掉初值复制。随后生成的循环第一步却要从新缓冲读取。

第二个 `true` 表示若接受原地方案，该实现会写入这个操作数对应的存储。若漏报，`@witness` 中需要保护的读就可能失去与写配对的依据。不能把“已经由分析决定给我一份副本”提前当作接口的回答。分析还在等这个回答。

## 结果和输入使用相同视图

```cpp
AliasingValueList getAliasingValues(Operation *op, OpOperand &,
                                    const AnalysisState &) const {
  return {{op->getResult(0), BufferRelation::Equivalent, true}};
}
```

把这行返回值按[接口定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td#L224-L302)读成三个问题。

1. 哪个值与这次使用有关？这里只有第 0 个结果。
2. 若两者别名，坐标关系是什么？`Equivalent` 承诺相同的缓冲视图。本实现直接交还工作缓冲。只交还其中的一列，通常就不能作出这个承诺。
3. 关系在运行时是否一定成立？这里的 `true` 对应 [`isDefinite`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h#L52-L64)。例如按条件从两份候选缓冲中选一份，每一项单独看都可能没被选中。

后两问彼此独立。一个固定子视图可以肯定来自给定缓冲，却未必与整张表等价。一个有条件的选择可以在选择该输入时完全沿用它的视图，却不能保证每次都选它。

尤其要注意，这里描述的是原地关系。若冲突处理把该次使用换成复制得到的张量，结果与**复制后提供给操作的缓冲**一致。不能从 `true` 推出返回值一定指向函数入口的地址。

## 谁允许向这块空间写入

`bufferizesToMemoryWrite` 描述操作打算做什么。`isWritable` 回答给定值对应的缓冲是否允许被写。常量可能落在只读空间。函数入口参数的权限要看边界模型和属性。不能由一个想写数据的消费者自行批准。

[本版默认实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td#L436-L462)对操作结果默认允许写入，对块参数保守处理，具体模型可重写。`my.add_one` 沿用默认的结果规则。若别名集合里还关联着不可写的输入，分析仍需检查那条限制。

在前几章，操作可以为自己声明接口。本章选择在驱动中用 `attachInterface` 附加模型。这样同一份 [My 方言](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)在不需要缓冲化的工具中仍可单独使用。
