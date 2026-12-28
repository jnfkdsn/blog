---
title: BufferizableOpInterface 的读写与别名契约
description: 从操作数的读写与别名查询出发，辨别函数参数的写入权限与实际访问。
keywords: BufferizableOpInterface、ExternalModel、getAliasingValues、BufferRelation、isWritable、bufferizesToMemoryRead、bufferizesToMemoryWrite、bufferization.writable、bufferization.access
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

[上一节](./model.md)的 `@step` 只有一个加一操作，输入 `%x` 没写任何权限属性。它也是块参数。既然[通用接口的 isWritable](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td#L436-L462)默认对块参数采取保守处理，为什么这里能直接写入？

要找到给出许可的模型，先找参数属于谁。`%x` 是 `func.func` 的入口参数。开启函数边界缓冲化以后，MLIR 20.1.8 的 [FuncOp 模型](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp#L472-L492)会先查这个参数上的 `bufferization.writable`。若没有显式设置，默认允许写入。本版源码把这项覆盖开关标作测试用途。宿主传进来的存储能否改动，仍要由调用双方约定。

保持 `my.add_one` 的模型和分析次序不变，只改参数上的属性。分别省略 `bufferization.writable`、显式设为 `true` 和设为 `false`。[实验记录](../../../../../examples/mlir/tensor-compiler/buffers/results/permissions.txt)里的 `access` 描述入口参数，分配与复制都数到 One-Shot 结束为止。

| 函数与权限 | `access` | 分配 / 复制 |
|---|---|---|
| `@step` 省略或设为 `true` | `read-write` | 0 / 0 |
| `@step` 设为 `false` | `read` | 1 / 1 |
| `@witness` 三种设置 | `read` | 1 / 1 |

把后两行放在一起看。`@step` 设成只读以后，原输入不能写。`@witness` 即使允许写入，后面还有一次读取需要 X 的旧首项。两条路径都把 X 复制到工作缓冲，在副本上加一。加法确实写了数据，入口的 X 却只被读取。

这里有三个不同的判断。`isWritable` 查的是**这块存储是否允许写入**。`bufferizesToMemoryWrite` 报告**若采用原地方案，这次使用会不会写入**。对于这里没有预先指定 `bufferization.access` 的两个函数，[分析模式](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp#L211-L264)再把**按所选方案对入口参数的读写**标回 IR。这是静态分析的摘要。看到 `read`，无法倒推出入口原本禁止写入。

再看 `my.add_one` 的**结果**。通用接口默认允许写操作结果，`my.add_one` 沿用这一点。如果结果和只读入口参数共享存储，分析还得遵守入口的限制。

本章在驱动中用 `attachInterface` 附加模型。这样同一份 [My 方言](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)在不需要缓冲化的工具中仍可单独使用。
