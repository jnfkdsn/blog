---
order: 2
title: MLIR 学习起点与自查
updated: 2026-12-15
excludeFromSidebar: true
prev:
  text: MLIR 编译器构造
  link: /notes/compile/mlir/
next:
  text: MLIR 专题补读目录
  link: /notes/compile/mlir/chapter_plan
---

# MLIR 学习起点与自查

[前八章](../../../book/courses/mlir/index.md)从读 IR 讲到写生成器。之后可以按需要查[专题补读目录](./chapter_plan.md)。想从中间加入，先试着读一段手上的程序，看哪一步解释不下去。

## 选择学习起点

一个函数里有两次加法，第一次给 `x` 加 0 得到 `a`，第二次把 `a` 和 `x` 相加。假设都是普通的 `i32` 整数加法。

```text
%zero = arith.constant 0 : i32
%a = arith.addi %x, %zero : i32
%r = arith.addi %a, %x : i32
```

能算出一个具体输入的结果，接下来可以试着解释编译器怎么改它。要消掉第一次加法，第二次加法的哪个输入需要换掉？`%zero` 现在还有人用吗？改完的程序是否仍能被工具接受？若操作是自己定义的，谁来保证它也满足这条等式？

## 阶段标准

早期材料里的阶段字母可以在这里查到。按自己想补的知识进入相应章节即可。

| 已经能做到 | 进一步可以做什么 | 从哪里进入 |
| --- | --- | --- |
| 读简单函数和加法 | 沿控制流找值，写出工具能验证的小程序 | [A　读懂程序](../../../book/courses/mlir/index.md#读懂并构造一段-ir) |
| 能解释值从哪里来 | 修改一条加法，分别验证成功和拒绝的情况 | [B　修改程序](./chapter_plan.md#修改程序) |
| 能写一个小变换 | 定义操作的输入、类型、验证规则和转换 | [C　定义操作](./chapter_plan.md#定义操作)与[转换](./chapter_plan.md#_1-conversion-基础) |
| 能解释操作之间的转换 | 跟踪一次张量计算中的存储、参数与调用 | [D　张量到执行](./tutorials/pipelines/overview.md) |
| 能追完一次实际执行 | 改动调度或目标映射，说明它依赖的数据与机器条件 | [E　分析](./compiler/analysis/index.md)、[优化](./compiler/optimization/index.md)与[目标后端](./compiler/targets/index.md) |

## 基础 IR 阅读表

[起步的八章](../../../book/courses/mlir/index.md#读懂并构造一段-ir)从多层表示进入对象，再从一条加法走到对整棵树的翻译。已经读到条件循环，可以比较两次交接。条件满足时，`scf.condition` 把哪些值送进循环体？循环体结束时，`scf.yield` 又把哪些值送回条件？[条件循环一章](./dialects/scf/while.md)里有这两组类型不相同的程序。

## 基础阶段的完成边界

能读懂包含分支、循环和存储更新的短程序，并分清某次验证到底查了什么，就可以读[加零消除](./compiler/transforms/index.md)。想亲手创建一个函数，可以先做[第三章的构造实验](../../../book/courses/mlir/representation/building-ir.md)。有过生成程序的经验，可以直接试[一段新程序](../../../book/courses/mlir/representation/from-tree.md#留一段没见过的程序)。想预习具体修改，可以先从[张量图上的两条边](../ai-basics/graph_rewrite_pass.md)看一次替换。

## 定义与转换的衔接

[`my.add`](./compiler/ir_definition/dialect_basics.md) 展示一种操作如何接入工具。[`clamp`](./compiler/ir_definition/op_definition.md) 则需要验证上下界的关系。若把它展开成一组现有运算，普通改写就能描述这个动作。进一步要求输出只能包含某些操作、函数签名也必须变化时，再看[转换的目标与合法性](./compiler/conversion/operation_conversion.md)。

## 与 AI 编译器学习的关系

[TVM](../tvm/index.md) 有自己的 Relax 和 TensorIR。[Triton](../triton/index.md) 使用 MLIR 的基础设施，定义了自己的方言、布局和转换规则。[PyTorch Compiler](../pytorch-compiler/index.md) 还要处理捕获、动态输入与框架状态。能解释一份 IR 以后，可以带着一个具体的问题去对读，比如同一项归约在哪里还保留着归约轴，在哪里已经变成了循环和比较。

## 按需回访

- 出现验证或转换失败时，看[失败与最小复现](./guides/debugging.md)和[回归测试](./guides/regression_tests.md)。
- 要改动复杂的图和类型时，看[控制流与符号维护](./compiler/transforms/ir_maintenance.md)、[一对多转换](./compiler/conversion/one_to_many.md)和[接口](./compiler/ir_definition/region_interfaces.md)。
- 要进入真实编译器时，可以先跟踪[一处变化的源码](./guides/source_reading.md)，再选[独立项目](../capabilities.md)。
