---
order: 60
title: 效果的对象、资源与阶段
updated: 2026-11-24
---

# 效果的对象、资源与阶段

[效果与别名](./alias_effects)说明了结果使用与内存效果的关系。本章继续细化写入事实：写哪个对象、哪类资源、覆盖多大范围，以及效果之间的顺序。

从 memref.copy 的读取 src、写入 dst 出发，下面分别解释 Resource 和 stage 怎样向分析器提供信息。

## 1. Copy 的两个效果实例

```text
memref.copy %src, %dst : memref<4xi32> to memref<4xi32>
```

固定接口查询得到：

```text
read  resource=<Default> stage=0 full=1
write resource=<Default> stage=0 full=1
```

Read 关联 src operand，Write 关联 dst operand，默认 Resource 表示通用内存。full=1 表示效果覆盖各自对象的完整范围。

这里的范围指被访问的存储区域；memref.copy 自身是一个没有 body Region 的操作。

若分析要判断copy与另一条store能否交换，还需要查询src/dst与store目标是否alias。效果接口提供访问对象，别名/访问分析继续判断它们是否可能相互影响。

## 2. Resource 区分哪类状态

同一函数中还有memref.alloca。固定查询得到Allocate，Resource为AutomaticAllocationScope，stage=0，full=1。这个资源描述分配发生在自动分配作用域内，与普通读写的默认资源不同。

Resource是编译器建模中的状态类别。项目也可以定义例如统计计数器、特定外部状态等资源，让效果消费者知道操作影响的不一定是某个显式memref值。固定探针构造了名为TeachingCounter的Resource及其Write实例，展示这种协议对象。

这只是效果模型；给Resource起一个新名字，不会创建硬件内存空间，也不会自动证明它与所有其他状态互不影响。任何利用资源区分来放宽排序的分析，都必须遵守生产者与消费者共同的语义约定。

## 3. Stage 表达操作内部的效果顺序

设某个领域操作的契约是先完整读取输入，再写输出，可以用stage0的Read与stage1的Write表达先后。探针单独构造这两个EffectInstance，并读回0和1，说明接口如何携带这项顺序。

固定版本 memref.copy 的两个效果均为 stage0，因此这项查询只提供同阶段的读写信息。

Stage 用于描述同一操作内部效果的相对阶段。跨操作的执行顺序和设备同步则由控制流及相应同步语义规定。

## 4. Full Effect 与优化结论的距离

假设一个操作完整覆盖dst，之前写入dst的内容可能不再需要。但要删除旧写入，还必须确认期间没有可观察读取、没有其他alias逃逸路径，并且新操作在相关执行路径上确实发生。

完整 Read 描述访问覆盖范围；某个结果具体依赖哪些字节，还需要分析计算和索引关系。

One-Shot 使用 `BufferizableOpInterface` 查询 tensor operands 的读写和结果别名。为自定义操作接入分析时，应实现消费者实际需要的这套协议。

## 5. 查询事实与实现优化分别验证

下面查询 memref.copy/alloca 的效果，并用自定义资源与阶段实例展示接口返回的信息。调度分析需要继续结合访问范围和执行依赖，决定这些操作可以怎样重排。

当项目确实需要这项优化时，应先选择一个受限场景，把效果、alias、支配与控制条件合在一起，给出允许和拒绝的输入；再通过语义检查与必要执行证据验证。沿这个任务深入，比先背完整接口参数更容易理解。

## 依据与实践

固定来源：[效果实例与Resource](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/SideEffectInterfaces.h)、[ODS效果描述](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/SideEffectInterfaceBase.td)、[MemRef实际声明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td)。

[26 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/26-ir-maintenance)把真实操作查询与synthetic protocol输出分开。有限练习：对一个只读单元素的操作查询效果，比较它与copy的对象/覆盖信息，再说明还缺哪项事实才能决定是否跨store移动。
