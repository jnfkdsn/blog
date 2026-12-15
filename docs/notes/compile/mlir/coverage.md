---
order: 99
pageClass: compact-tables
prev: false
next: false
excludeFromSidebar: true
title: MLIR 机制索引
updated: 2026-12-15
---

# MLIR 机制索引

拿到一段 IR，可以先区分自己要查的是一条操作的含义、一个值的可用范围，还是把旧程序改成新程序的办法。比如一次替换失败，先看 C04 的使用关系和 C05 的支配关系，再查转换时要求满足的合法性。初次系统学习可走[课程目录](../../../book/courses/mlir/index.md)。

## 核心 IR

| 查找的概念 | 相关正文 |
|---|---|
| C01　[多层表示](../../../book/courses/mlir/representation/representations.md)、文本、内存对象、bytecode 的对应、parser/printer、Context | [对象模型](../../../book/courses/mlir/representation/ir-model.md) · [IR API](./compiler/transforms/ir_api) |
| C02　Operation 字段、Op 包装类、递归所有权、四种关系 | [对象模型](../../../book/courses/mlir/representation/ir-model.md) · [直接输入与捕获](../../../book/courses/mlir/representation/symbols.md) · [IR API](./compiler/transforms/ir_api) · [CFG维护](./compiler/transforms/ir_maintenance) |
| C03　Region/Block/terminator、SSACFG 与 Graph、空 Region | [构造函数](../../../book/courses/mlir/representation/building-ir.md) · [块参数](../../../book/courses/mlir/representation/values-ssa.md) · [条件区域](../../../book/courses/mlir/representation/region-results.md) · [区域操作定义](./compiler/ir_definition/regions_assembly) · [区域接口](./compiler/ir_definition/region_interfaces) |
| C04　OpResult/BlockArgument、operand、use、user、多结果 | [定义与使用](../../../book/courses/mlir/representation/ir-model.md) · [SSA](../../../book/courses/mlir/representation/values-ssa.md) · [IR API](./compiler/transforms/ir_api) · [CFG维护](./compiler/transforms/ir_maintenance) |
| C05　CFG 支配、合流、回边、层次支配与作用域 | [SSA](../../../book/courses/mlir/representation/values-ssa.md) · [从树构造](../../../book/courses/mlir/representation/from-tree.md) · [循环的回边](../../../book/courses/mlir/representation/loop-carried-values.md) · [支配分析](./compiler/analysis/dominance_liveness) |
| C06　标量/容器/函数类型、动态 shape、index、类型相等与 cast | [类型](./core/types_attributes) · [推导](./compiler/ir_definition/type_shape_inference) · [DataLayout](./dialects/llvm/data_layout) · [Index](./dialects/math/index_arithmetic) |
| C07　Attribute、inherent/discardable、Properties、别名、Location | [静态信息](./core/types_attributes) · [复杂ODS](./compiler/ir_definition/complex_ods) · [存储](./compiler/ir_definition/storage_interfaces) |
| C08　SymbolTable、SymbolRef、查找、可见性、IsolatedFromAbove | [符号](../../../book/courses/mlir/representation/symbols.md) · [维护](./compiler/transforms/ir_maintenance) |
| C09　Tensor 值与 MemRef 存储、view/alias、生命周期 | [MemRef](./dialects/memref/) · [内存模块](./compiler/memory/) |
| C10　Read/Write/Allocate/Free、未知效果、递归效果 | [效果](./core/effects) · [接口](./compiler/ir_definition/traits_interfaces) · [资源/阶段](./compiler/analysis/resources_effects) |
| C11　无内存效果、可推测执行、UB、不终止与改写条件 | [效果](./core/effects) · [合法性](./compiler/analysis/legality) |

## 方言语义

| 查找的概念 | 相关正文 |
|---|---|
| D01　builtin.module、Graph 容器、类型/属性归属、转换占位 cast | [builtin](./dialects/builtin) |
| D02　func 定义/声明、call/return、签名、隔离、间接调用 | [func](./dialects/func) |
| D03　arith constant、整数运算/比较、浮点语义、cast/select | [arith](./dialects/arith) |
| D04　cf.br/cond_br、参数合流、回边、入口约束 | [CF](./dialects/cf) · [多路选择](./dialects/scf/regions_switch) · [Shape约束](./dialects/extensions/shape) |
| D05　SCF 区域协议、控制转移与 SSA 结果的关系 | [SCF](./dialects/scf/) |
| D06　scf.if：分支结果、空 else、捕获、嵌套、select 边界 | [if](../../../book/courses/mlir/representation/region-results.md) |
| D07　scf.for：边界、迭代状态、多结果、零次循环、类型与 CFG | [for](../../../book/courses/mlir/representation/loop-carried-values.md) |
| D08　scf.while：before/after、condition/yield、两套类型、do-while | [while](./dialects/scf/while) |
| D09　scf.execute_region、index_switch、parallel、forall、归约 | [多Block/选择](./dialects/scf/regions_switch) · [并行结果](./dialects/scf/parallel_results) |
| D10　tensor：empty/generate、extract/insert、slice、reshape、dim | [Tensor 三篇](./dialects/tensor/) |
| D11　memref：alloc/alloca、load/store、subview、layout/stride/space | [MemRef 三篇](./dialects/memref/) |
| D12　linalg：structured op、indexing_maps、iterator_types、区域标量语义 | [Linalg 三篇](./dialects/linalg/) |
| D13　affine：dim/symbol、AffineMap/IntegerSet、访问与循环限制 | [Affine 三篇](./dialects/affine/) |
| D14　vector：transfer、mask、contract、reduction、layout 与 lowering | [三篇](./dialects/vector/) · [设备布局](./compiler/targets/layout_transfer) |
| D15　math/index/complex：数学函数、近似、整数范围、index 与复数语义 | [Math/Index 两篇](./dialects/math/) · [Complex](./dialects/math/complex) |
| D16　gpu/async：launch、线程层次、空间、同步、异步依赖 | [GPU 三篇](./dialects/gpu/) |
| D17　llvm 与目标方言：类型、指针、DataLayout、NVVM/ROCDL 等 | [LLVM 三篇](./dialects/llvm/) · [Host/Device](./compiler/targets/host_device) |
| D18　项目方言：StableHLO、Triton、Triton-Ascend/AscendNPU IR | [StableHLO/TOSA](./dialects/extensions/graph_ir) |

## 编译器构造、变换与 lowering

| 查找的概念 | 相关正文 |
|---|---|
| M01　Context/Registry、Builder、InsertionPoint、walk、IRMapping、替换/删除 | [C++ IR API](./compiler/transforms/ir_api) · [CFG维护](./compiler/transforms/ir_maintenance) |
| M02　ODS、TableGen、Op/Type/Attr、builders、parser/printer、verifier | [操作定义](./compiler/ir_definition/op_definition) · [Type/Attr](./compiler/ir_definition/types_attributes) · [Region](./compiler/ir_definition/regions_assembly) · [解析打印](./compiler/ir_definition/assembly_format) · [复杂 ODS](./compiler/ir_definition/complex_ods) · [存储](./compiler/ir_definition/storage_interfaces) |
| M03　Trait、Op/Type/Attr Interface、外部模型、推导与效果接口 | [Trait/Interface](./compiler/ir_definition/traits_interfaces) · [类型/形状](./compiler/ir_definition/type_shape_inference) · [区域接口](./compiler/ir_definition/region_interfaces) · [Type/Attr 接口](./compiler/ir_definition/storage_interfaces) · [资源/阶段](./compiler/analysis/resources_effects) |
| M04　fold、canonicalization、RewritePattern、benefit、driver、收敛、PDL/PDLL | [PatternRewriter](./compiler/transforms/rewriting) · [改写驱动](./compiler/transforms/rewrite_drivers) · [声明式改写](./compiler/transforms/declarative_patterns) |
| M05　Dialect Conversion、ConversionTarget、动态合法性、TypeConverter、materialization | [转换模块](./compiler/conversion/) · [进阶参考](./compiler/conversion/advanced) · [1:N](./compiler/conversion/one_to_many) |
| M06　Pass/OpPassManager、嵌套 pipeline、注册、选项、失败与线程约束 | [Pass 与 pipeline](./compiler/transforms/passes) · [小 Pass 教程](./tutorials/first_pass) |
| M07　LLVM dialect lowering、ABI、descriptor、translation、JIT/AOT/runtime | [CPU Lowering](./compiler/lowering/) · [贯通教程](./tutorials/pipelines/cpu) |
| M08　DPS、One-Shot Bufferize、读写冲突、in-place/out-of-place、未知 Op | [内存模块前两篇](./compiler/memory/) · [自定义接口](./compiler/memory/custom_operations) |
| M09　buffer deallocation、ownership、逃逸与跨函数边界 | [所有权与释放](./compiler/memory/ownership) |
| M10　转换 pipeline 的前后置条件、混合方言、失败定位与阶段 IR 契约 | [流程导读](./tutorials/pipelines/overview) · [CPU全链路](./tutorials/pipelines/cpu) · [前端源码](./tutorials/pipelines/frontend) · [调试复现](./guides/debugging) · [SCF边界](./dialects/scf/regions_switch) |

## 分析与优化

| 查找的概念 | 相关正文 |
|---|---|
| A01　Dominance/PostDominance、Liveness、Alias、CallGraph | [可用性](./compiler/analysis/dominance_liveness) · [别名/效果](./compiler/analysis/alias_effects) |
| A02　AnalysisManager、缓存、preserve/invalidate、Pass 依赖 | [缓存失效](./compiler/analysis/caching) |
| A03　DataFlowSolver、格与不动点、稠密/稀疏数据流、控制/区域传播 | [数据流](./compiler/analysis/dataflow) |
| A04　CSE、DCE、LICM：等价性、效果、支配、终止与推测执行 | [合法性](./compiler/analysis/legality) · [归约数值](./guides/numerics_performance) |
| A05　tiling、fusion、interchange：访问关系、依赖、reduction 与边界 | [优化前三篇](./compiler/optimization/) · [Matmul](./tutorials/kernels/matmul) |
| A06　vectorization/unrolling、布局、mask、精度与指令映射 | [向量化](./compiler/optimization/vectorization) · [性能](./compiler/optimization/performance) · [Matmul](./tutorials/kernels/matmul) |
| A07　Transform dialect：handle/payload、匹配、调度、失败与失效 | [正文](./compiler/optimization/transform) |
| A08　GPU/NPU 映射、异步流水、同步、资源占用和代价模型 | [目标五篇](./compiler/targets/) |

## 工具、扩展与验证

| 查找的概念 | 相关正文 |
|---|---|
| X01　mlir-opt、generic print、诊断、verifier、pipeline、IR dump | [阅读与验证](./guides/inspecting_ir) · [Pass](./compiler/transforms/passes) · [调试](./guides/debugging) |
| X02　lit/FileCheck、verify-diagnostics、单测、语义/数值/性能验证 | [回归](./guides/regression_tests) · [数值性能](./guides/numerics_performance) |
| X03　bytecode、版本升级、Dialect version、序列化兼容 | [Bytecode](./guides/bytecode) |
| X04　C API、Python bindings、所有权/生命周期、调试打印 | [C API](./guides/c_api) · [Python](./guides/python_bindings) |
| X05　mlir-reduce、最小复现、统计/timing、LSP 与诊断定位 | [失败复现](./guides/debugging) |
| X06　DataLayout、符号/shape 推导、跨目标约束、插件/动态注册 | [LLVM布局](./dialects/llvm/) · [形状推导](./compiler/ir_definition/type_shape_inference) · [插件](./guides/plugins) · [IRDL](./dialects/extensions/irdl) |
| X07　quant/sparse/shape/IRDL 等扩展领域 | [领域入口](./dialects/extensions/) |
