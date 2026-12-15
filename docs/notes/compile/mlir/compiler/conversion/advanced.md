---
order: 5
title: 复杂转换路径与框架行为
updated: 2026-11-24
---

# 复杂转换路径与框架行为

更大的转换工程还需要处理三类情况：部分区域留给后续阶段，一个源值展开为多个目标值，以及多条局部规则组成的合法化路径。

本篇按这三类情况组织参考内容。Analysis conversion 与递归合法性使用可运行对照；复数拆分用于说明表示设计，完整的 1:N 实现见 [pair 转换](./one_to_many)。

## 1. 不改变输入的可转换性检查

假设希望先了解“当前规则能处理哪些操作”，再决定是否启用某条 pipeline。直接运行转换后再观察，会失去原来的输入表示。

`applyAnalysisConversion` 可以分析可合法化的操作，并在结束后保留原 IR。框架仍会尝试转换过程，但不会把这些改写作为最终输入修改提交。配套程序使用：

<!-- range-source: analysis -->
```cpp
DenseSet<Operation *> legalizable;
ConversionConfig config;
config.legalizableOps = &legalizable;
LogicalResult result = applyAnalysisConversion(module, target, std::move(patterns), config);
module.walk([&](my::LimitOp op) {
  llvm::errs() << "limit_legalizable=" << legalizable.contains(op.getOperation()) << "\n";
});
return result;
```

对上一章的 limit 输入，报告为：

```text
limit_legalizable=1
```

同时打印出的函数仍包含 `my.limit` 和 range 类型。一个输出说明规则可用于该操作，另一个输出说明输入未被正式改写。两者需要一起观察。

可合法化集合记录原有操作中哪些具有可用转换路径。例如加入当前规则无法处理的 `my.clamp` 后，limit 仍可进入集合，而 full conversion 会因剩余 clamp 失败。集合适合逐项检查覆盖情况，完整目标则由 full conversion 检查。

用这项检查可以定位缺少转换规则的源操作；规则保持语义的条件和完整 pipeline 的行为，再通过推导及执行测试检查。

## 2. 递归合法性与编译边界

第一章将 func 本身声明为合法时，仍然继续处理函数体。如果当前阶段明确把整个函数当作另一组件负责的区域，可以进一步设置递归合法性：

```cpp
target.addLegalOp<func::FuncOp>();
target.markOpRecursivelyLegal<func::FuncOp>();
```

此时函数及其内部都被当前目标视为可接受，即使内部包含原本标为非法的 limit。配套 recursive 模式会成功，并保留原始计算。

递归合法性将父操作及其内部区域划为当前阶段保留的部分。设置时应明确这部分由哪个后续阶段处理，确保该阶段需要完成的转换仍在检查范围内。

动态递归合法性还可以仅为某些实例设置这种边界。使用前应回答：被保留的子树下一步由谁处理，它需要遵守什么接口？没有这个后续责任，局部成功并没有构成一条完整编译链。

## 3. 一个源值展开为多个目标值

前面的 range→i32 是 1:1 映射。若用两个标量分别保存复数的实部和虚部，类型映射可设计为：

```text
源值 z : complex<f32>
          ↓
目标值组 [real : f32, imag : f32]
```

类型层面产生两个类型，还只是第一步。沿使用链看，变化包括：

| 位置 | 需要维护的对应 |
|---|---|
| 生产者 | 一个旧结果对应两个新结果 |
| 消费者 | 原来的一个 operand 现在对应一个值组，需知道 real/imag 的顺序 |
| Block 参数 | 一个参数可能拆成两个，后续参数的位置也会变化 |
| 函数与调用 | 参数、返回值与每个调用点按同一规则展开 |
| 旧边界 | 若仍需要复数表示，必须有合法的重建或桥接方式 |

假设原操作的两个 operand 分别为复数 z 和标量 s，转换后对应的值组长度为 2 和 1。消费者需要按组读取：前两项表示 z，后一项表示 s。

固定版本的 `OpConversionPattern` 提供 `OneToNOpAdaptor`，用于保留每个原 operand 对应的 ValueRange。标准调用转换代码也会记录每个原结果展开的数量，再建立替换映射。编写自定义规则时，应先画出这种分组与顺序，再选择匹配的 API。

1:0 映射适用于转换后无需运行时值的源类型。使用它之前，需要把源值携带的静态信息或语义责任转移到其他表示，并更新其使用者。

实现复数的 1:N 转换时，需要配套设计生产者、消费者和函数等边界。后面的 pair 工程展示了这套配合方式。

## 4. 转换路径与新操作的合法化

一条规则可以先生成中间操作，再由另一条规则继续处理：

```text
源操作 A → 中间表示 B → 当前目标 C
```

框架会考虑规则产生的操作能否继续合法化。第一章“漏掉 constant 的许可”就是最小例子：源 clamp 的规则看似已经完成替换，但新常量没有通向合法目标的路径，整个候选转换仍不能成立。

若其他规则可以把 B 继续转成合法操作，路径就能延续；否则需要补齐目标声明或后续规则。Benefit 调整候选优先级，最终状态仍须满足目标要求。

实际定位时建议区分三种失败位置：

1. **匹配前提不成立**：形状、属性或支持范围不满足规则要求。
2. **新操作无法合法化**：规则成功创建了中间表示，但没有后续路径。
3. **类型边界无法落实**：新旧使用关系要求 materialization，却缺少实现。

排查时分别检查输入和匹配条件、目标及后续规则、仍使用旧表示的对象。即使诊断都落在同一个源操作上，这几类原因也需要不同修复。

## 5. 改写可见性、回退与版本

ConversionPatternRewriter 管理一次转换尝试中的创建、替换、删除和区域参数变化。部分修改先被记录，待转换路径确定后再提交。

本系列的固定版本会把部分替换关系暂存在转换映射中，以便恢复失败路径。因此，中途打印时可能同时看到新旧操作。新消费者通过 adaptor 取得当前映射后的输入，再通过 rewriter 提交修改。

回退由 rewriter 跟踪的 IR 修改组成。文件写入、外部容器更新等 C++ 副作用需要调用者自行管理，宜放在确认成功之后；直接修改 IR 时也要遵守框架的提交和恢复协议。

本系列使用 LLVM 20.1.8 的 ConversionConfig。移植新版文档中的 rollback/no-rollback 配置时，应先核对目标版本的公开接口。

## 6. 进入下一模块的边界

学完主线后，近期应能解释并完成一个有限转换：选择新表示，转换生产者与使用者，处理必要边界，区分源验证、合法化与语义正确性。analysis、递归合法性和 1:N 用于解决更具体的工作，不增加为所有读者的即时结业任务。

下一步可以阅读[后续章节目录](../../chapter_plan)，进入 Tensor/Linalg 与编译流程导读。那时同一套判断会用于更有算法含义的对象：形状、迭代空间、张量结果与存储。

## 实现与深入入口

[配套工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/08-type-conversion)提供 analysis、recursive 与主线失败对照。1:N 示例在本篇仅作表示推演，未宣称已构建完整复数转换。

固定版本可查 [DialectConversion.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/DialectConversion.h) 的 OneToNOpAdaptor、ConversionConfig 和签名转换入口，以及 [FuncConversions.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Func/Transforms/FuncConversions.cpp) 的调用结果展开。driver 的规则路径与恢复逻辑位于 [DialectConversion.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/DialectConversion.cpp)；先围绕一个失败案例进入，不从文件第一行开始通读。
