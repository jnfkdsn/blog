---
order: 3
title: 分析结果的缓存与失效
updated: 2026-11-24
---

# 分析结果的缓存与失效

上一章的分析给了优化一个判断依据，但编译器还会继续修改 IR。删掉一条分支后，哪些 Block 支配哪些 Block 可能改变；增加一次使用后，某个值原先的“最后使用位置”也可能改变。分析结果因此总是关于某一份 IR 状态的结论。

如果每个 Pass 都重新计算全部事实，会浪费时间；如果一直保留旧结论，又可能让优化依据失效。本章用一个容易核对的统计过程说明 MLIR 的处理方式：需要时计算，允许时复用，修改后按有效性约定丢弃并重算。

## 1. 连续查询同一个函数

先把复杂的支配树换成一个简单分析：统计函数本身及其内部所有操作的数量。对[前文分支函数](./dominance_liveness)，这个数是 9：函数一个、常量一个、三条算术操作、if 一个、两个 yield、return 一个。

第一次统计遍历整个函数，得到 9。紧接着另一个只读 Pass 也需要这个数，若 IR 完全没变，它可以复用同一份结果。此时分析对象可理解为：

```text
当前函数 IR
    ↓ 第一次查询
OperationCount { count = 9 }
    ↓ 后续查询
读取已有 count，不再遍历
```

MLIR 的分析通常是独立 C++ 类，由 AnalysisManager 针对所分析的 Operation 按需构造并缓存。Pass 通过 `getAnalysis<OperationCount>()` 请求它。分析本身读取 IR，不承担改写职责。

最小的数据部分如下；计数函数 walk 时包含传入的根操作：

```cpp
struct OperationCount {
  explicit OperationCount(Operation *op) : count(countOperations(op)) {}
  unsigned count;
};
```

构造函数把当时的操作数量存入 `count`。后续 IR 变化后，这个整数仍保留旧值，因此缓存可能过期。

## 2. 修改 IR 后的重新计算

现在安排四个 Pass：两个报告 Pass、一个在 return 前增加死常量的修改 Pass、再一个报告 Pass。

```text
report → report → insert constant → report
```

报告 Pass 只读取分析，并说明全部分析保持有效；修改 Pass 增加一个操作，没有承诺保留 OperationCount。固定版本的实际轨迹是：

<!-- analysis-output: cache -->
```text
build OperationCount=9
report cached=9 fresh=9 stale=0
report cached=9 fresh=9 stale=0
build OperationCount=10
report cached=10 fresh=10 stale=0
```

为观察过程，实验在构造分析时打印 `build`，报告时同时打印缓存值 `cached` 和临时重新遍历得到的 `fresh`。正式消费者通常只需要缓存结果；额外遍历是这里的对照手段。

两次初始 report 之间没有第二条 build，说明结果确实被复用。插入常量以后，第三次 report 重新触发构造，结果变为 10。

AnalysisManager 根据 Pass 的保留声明使旧分析失效，下一次查询再重新计算 count。

## 3. 保留声明与正确性责任

报告 Pass 只读 IR，因此结束时可以调用：

```cpp
markAllAnalysesPreserved();
```

修改 Pass 默认不应做这项承诺。如果它只改变某种与特定分析无关的内容，可以精确保留已经证明仍然有效的分析：

```cpp
markAnalysesPreserved<SomeAnalysis>();
```

保留声明承诺现有对象仍能正确回答查询。例如插入常量会改变操作计数，却可能保留某些支配关系；应分别核对每项分析受此次修改影响的部分。

把插入常量的 Pass 故意改成保留 OperationCount，实际输出变为：

<!-- analysis-output: stale -->
```text
build OperationCount=9
report cached=9 fresh=9 stale=0
report cached=9 fresh=9 stale=0
report cached=9 fresh=10 stale=1
```

错误的保留声明让报告继续返回 9，而函数已有 10 个操作。IR verifier 检查结构，分析对象中的 count 则需要由正确的失效机制更新。

过期结论可能直到下一个变换才造成错误，例如旧支配关系导致使用不可用的值，旧别名关系导致删除必要读取。

## 4. 单个 Pass 内部的过期结果

Pass 之间的失效管理没有解决一个 Pass 自己内部的所有问题：

```cpp
auto &info = getAnalysis<SomeAnalysis>();
// 利用 info 判断候选。
// 修改 IR。
// 再利用 info 判断下一个候选：此时必须确认它仍然有效。
```

同一个 Pass 修改 IR 后再次调用 `getAnalysis`，可能取得仍在缓存中的旧对象。需要及时重新分析时，应使用适当的更新或重建方式，并明确结论的有效期。

一种简单策略是先基于未变的 IR 收集候选，再按已证明相互兼容的条件实施修改。另一种策略是修改后显式维护所用分析，或在合适的位置清理并重新计算。选择取决于分析提供的更新能力、成本，以及后续判断是否依赖修改后的状态。

旧结论的影响取决于分析方向。删除 use 后仍认为值活跃通常偏保守；新增 use 后仍认为值已死则可能导致错误删除。应根据修改检查具体事实是否仍然安全。

## 5. 分析之间的依赖

分析可能依赖其他分析。例如函数摘要先查询调用图，再汇总被调函数的行为；调用图失效时，依赖它的摘要也需要更新或重算。

MLIR 允许分析构造时接收 `AnalysisManager &`，查询依赖；也允许通过 `isInvalidated` 钩子明确失效条件。下面是说明依赖关系的示意结构，省略实际摘要计算：

```cpp
struct SummaryAnalysis {
  SummaryAnalysis(Operation *op, AnalysisManager &am) {
    auto &calls = am.getAnalysis<CallGraph>();
    // 基于 calls 和 op 构造摘要。
  }

  bool isInvalidated(const AnalysisManager::PreservedAnalyses &pa) {
    return !pa.isPreserved<SummaryAnalysis>() ||
           !pa.isPreserved<CallGraph>();
  }
};
```

这里同时要求摘要本身可以保留，且其依赖的调用图仍然有效，把分析依赖写入失效协议。

具体项目可能有更精细的条件，例如某类属性修改不影响分析。应从分析实际使用的信息推导保留规则，先保证正确，再考虑减少重算。

## 6. 分析范围与 Pass 层次

Module 调用图与函数活跃性具有不同范围。函数 Pass 按并行执行约定访问局部 IR，父级已有分析则通过相应缓存接口查询。

工程上可以由较外层的 Pass 建立跨函数事实，再让较内层的消费者在协议允许的范围内使用；若跨函数变换改变这些事实，则由合适层次安排失效和重算。[Pass 组织](../transforms/passes)中的嵌套关系在这里影响了分析可见性与并发安全。

因此，写优化时除了确定 `runOnOperation` 的 IR 范围，还要确定依赖事实的范围、生命周期和修改责任。分析缓存属于编译器正确性的一部分。

## 阅读自查

1. 最后一次 report 返回 9 时，为什么 verifier 没有报错？
2. 同一个 Pass 先取得分析，再修改 IR，再 `getAnalysis`，为什么不保证拿到新结论？
3. 一个分析基于 CallGraph 计算摘要，只保留摘要自己是否充分？

下一篇[数据流传播与收敛](./dataflow)会进入分析内部，解释某些事实如何通过传播计算出来；本篇解决的则是这些事实被计算以后如何保持可用。

## 实现依据与实践

主例在 LLVM/MLIR 20.1.8 上实际运行，正确与错误保留模式都保存在[分析实验](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/12-analysis)。失效机制依据 [AnalysisManager.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Pass/AnalysisManager.h)；官方 [Pass Infrastructure](https://mlir.llvm.org/docs/PassManagement/#analysis-management)提供查询、保留和依赖的接口说明。实验关闭多线程以使日志顺序稳定，没有用共享可变全局计数器冒充真实分析状态。
