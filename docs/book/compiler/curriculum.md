---
prev: false
next: false
pageClass: book-catalog
---

<!-- 由课程大纲生成，更新见 ai-compiler-design/public_book.py -->

# AI Compiler 全书目录

<span id="全书目录"></span>

AI Compiler 分 8 部，共 60 门课。展开课名可查阅专题和 862 个暂定章题。章号在每门课内重新起算。正文按课程次序连读。导读和选讲可以单独读，参阅材料只涉及章内的部分内容。没有链接的章题列出规划范围。

从[方向首页](./index.md)选路线，或[按课程阅读](../courses/index.md)。

## 1　AI 编译与计算数学

<details>
<summary>AI Compiler 导论与技术全景 <small>· 4 章</small></summary>

从模型、图、循环和调用辨认系统分工，比较完整路径与局部证据，理解模型交付和运行时选择　[进入现有材料](../../notes/compile/stack.md)

1. 从一行模型到一次执行
2. 一段程序的几种面貌　参阅 [AI 编译器技术全景](../../notes/compile/stack.md)
3. 模型、算子与系统　参阅 [TVM 与 PyTorch Compiler 的系统对照](../../notes/compile/compiler_comparison.md)
4. 换一台机器运行

</details>

<details>
<summary>AI 模型与工作负载分析 <small>· 10 章</small></summary>

预测与训练、卷积与 Transformer、完整生成路径、推荐与图计算、专家路由、多模态和迭代式生成　[进入课程](../courses/workloads/index.md)

1. 一次预测
2. 模型怎样学习
3. 图像与卷积网络
4. Transformer 的一次前向　选讲 · [Transformer 的一次前向](../../book/courses/workloads/decoder/forward.md)　参阅 [大模型中的 Transformer 层与 FFN](../../notes/compile/triton/irregular/01_transformer_ffn.md)
5. 从一段输入到连续生成　选讲 · [从一段输入到连续生成](../../book/courses/workloads/decoder/generation.md)
6. 推荐模型与表查找
7. 专家模型与动态路由　参阅 [MoE 的路由、专家与条件计算](../../notes/compile/triton/irregular/02_moe_semantics.md) · [现代 MoE：专家粒度、共享计算与路由平衡](../../notes/compile/triton/irregular/09_modern_moe.md)
8. 图上的聚合与更新
9. 多模态输入
10. 迭代式生成

</details>

<details>
<summary>TVM 从模型到执行 <small>· 8 章</small></summary>

由 Relax 与 TensorIR 到实现选择和执行，贯通融合、调度、外部实现、VM、源码改写及验证　[进入现有材料](../../notes/compile/tvm/index.md)

1. 从张量模型到 TVM 执行程序　参阅 [从张量模型到 TVM 执行程序](../../notes/compile/tvm/01_execution.md)
2. 模型导入、Relax 数据流与形状信息　参阅 [模型导入、Relax 数据流与形状信息](../../notes/compile/tvm/02_relax.md)
3. 操作实现转换与图融合　参阅 [操作实现转换与图融合](../../notes/compile/tvm/03_graph_optimization.md)
4. TensorIR 的循环、计算块与存储契约　参阅 [TensorIR 的循环、计算块与存储契约](../../notes/compile/tvm/04_tensor_ir.md)
5. TensorIR 调度　参阅 [TensorIR 调度：程序变换、计算位置与存储](../../notes/compile/tvm/05_schedule.md)
6. 自动调度、测量数据库与外部实现　参阅 [自动调度、测量数据库与外部实现](../../notes/compile/tvm/06_implementation_selection.md)
7. 目标代码与 Relax VM　参阅 [TIR Lowering、目标代码与 Relax VM](../../notes/compile/tvm/07_runtime.md)
8. 改写、调度修改与问题定位　参阅 [Relax 改写、调度修改与问题定位](../../notes/compile/tvm/08_investigation.md)

</details>

<details>
<summary>AI 编译通用原理 <small>· 10 章</small></summary>

可观察行为、图中共享、约束与静态分析、改写与融合、实现选择、存储及动态执行　[进入课程](../courses/compilation-principles/index.md)

1. [编译器究竟能改变什么](../../book/courses/compilation-principles/contract.md)
2. [计算图中的值与使用](../../book/courses/compilation-principles/values.md)　参阅 [图上的值和它的使用者](../../notes/compile/ai-basics/graph_ir_basics.md)
3. 从张量操作推导约束
4. 编译器如何获得可用的事实
5. 改写规则与优化次序
6. 图融合与中间结果
7. 从操作到可执行的计算
8. 从逻辑值到可写存储
9. 决定留在编译时还是运行时
10. 一段输出长度未知的程序

</details>

<details>
<summary>张量代数与计算语义 <small>· 9 章</small></summary>

张量与坐标、重索引、归约、线性与多线性代数、对偶与伴随、收缩、间接访问和组合语义　[进入现有材料](../../notes/compile/ai-basics/index.md)

1. 坐标、轴与取值函数
2. 重索引与广播　参阅 [形状、坐标与广播](../../notes/compile/ai-basics/metadata_inference.md)
3. 归约与贡献集合　参阅 [一次归约何时完成](../../notes/compile/ai-basics/reduction.md)
4. 线性映射与矩阵
5. 对偶、内积与伴随
6. 从双线性到张量积
7. 指标、收缩与计算次序
8. 邻域和间接取值　参阅 [一段差分程序的两种读法](../../notes/compile/ai-basics/differences.md)
9. 改变运算所依赖的代数

</details>

<details>
<summary>浮点计算与数值分析 <small>· 8 章</small></summary>

舍入、条件与稳定性、误差界、归约、数学近似、重写的数值约束和可复现性

1. 浮点数能表示什么
2. 问题的条件与算法的稳定性
3. 从一次舍入到一段程序
4. 求和、点积与归约树
5. 并行求和与确定性
6. 非线性函数的稳定计算
7. 编译器允许改变的算术
8. 数值结论怎样验证

</details>

<details>
<summary>混合精度与量化编译 <small>· 12 章</small></summary>

量化、校准、混合精度训练、尺度与累加、误差预算和精度分配。沿 PT2E 追一次真实的转换与执行

1. 表示与量化器
2. 校准与分布漂移
3. 从推理校准到量化感知训练
4. 低精度点积的完整推导
5. 沿归约维变化的尺度　参阅 [低精度点积的缩放、截断与分段累加](../../notes/hardware/gpu/tensor_core/low_precision.md)
6. 精度在计算图中传播
7. 格式落到机器上
8. 全模型精度分配

**误差预算从哪里来**

9. 给表达式分配精度
10. 样本上的精度与全域误差

**量化决策进入真实后端**

11. 从浮点图到可校准程序
12. 低精度计算真的发生了吗

</details>

## 2　语言与编译理论

<details>
<summary>编程语言与程序语义 <small>· 9 章</small></summary>

小步与大步语义、名字和状态、类型推断与类型安全、程序等价与精化、效果和参数化　[进入课程](../courses/programming-languages/index.md)

1. 表达式怎样求值　导读 · [程序语义与求值](../../book/courses/programming-languages/evaluation.md)
2. 名字怎样绑定　参阅 [词法环境和闭包](../../book/courses/programming-languages/evaluation.md#走进另一个函数)
3. 存储与求值次序　参阅 [存储、赋值与求值顺序](../../book/courses/programming-languages/evaluation.md#加入赋值后-表里应该放什么)
4. 异常、控制和可见效果
5. 类型判断　参阅 [条件与调用的类型判断](../../book/courses/programming-languages/evaluation.md#类型判断能提前说出什么)
6. 类型推断与泛化
7. 类型安全的证明
8. 程序等价与精化
9. 用关系证明两种实现等价

</details>

<details>
<summary>编程模型与专用语言设计 <small>· 7 章</small></summary>

数组与数据流、并行抽象、宿主嵌入与分阶段求值、类型与效果、算法与调度、显式数据流、语言原型

1. 数组、循环与数据流
2. 并行程序的抽象　参阅 [DSL 与编程模型的设计](../../notes/compile/triton/design/programming_models.md)
3. 语言嵌入与分阶段计算
4. 类型如何表达程序的限制
5. 算法与调度的分离
6. 可组合的语言扩展
7. 构造一门小语言

</details>

<details>
<summary>传统编译原理 <small>· 27 章</small></summary>

由一门小语言走完前端、控制流、SSA 构造、优化、机器代码与链接，选读闭包、回收、异常和协程　[进入课程](../courses/traditional-compiler/index.md)

**从文本到有类型的树**

1. [从源文件到可调用函数](../../book/courses/traditional-compiler/frontend/source-to-function.md)
2. 词法分析与自动机　正文 · [从源文件到记号流](../../book/courses/traditional-compiler/frontend/tokens.md)　正文 · [从正则表达式构造自动机](../../book/courses/traditional-compiler/frontend/automata.md)　正文 · [最长匹配与回退](../../book/courses/traditional-compiler/frontend/scanner.md)
3. 自顶向下分析　正文 · [文法与预测分析](../../book/courses/traditional-compiler/frontend/prediction.md)　正文 · [用递归下降构造语法树](../../book/courses/traditional-compiler/frontend/descent.md)　正文 · [表达式怎样长成一棵树](../../book/courses/traditional-compiler/frontend/binding-power.md)　正文 · [报错之后，从哪里继续读](../../book/courses/traditional-compiler/frontend/diagnostics.md)
4. 自底向上分析　正文 · [从最右推导到移入与归约](../../book/courses/traditional-compiler/frontend/handles.md)　正文 · [亲手构造一张 LR 分析表](../../book/courses/traditional-compiler/frontend/lr-table.md)　正文 · [LR 自动机为什么认得可行前缀](../../book/courses/traditional-compiler/frontend/viable-prefix.md)　正文 · [一张表里的三种冲突](../../book/courses/traditional-compiler/frontend/lookahead.md)　正文 · [分析栈上的错误与恢复](../../book/courses/traditional-compiler/frontend/lr-errors.md)
5. [名字解析与类型检查](../../book/courses/traditional-compiler/frontend/names-and-types.md)　正文 · [还没读到函数体，怎样检查调用](../../book/courses/traditional-compiler/frontend/function-signatures.md)　正文 · [把类型规则写成检查器](../../book/courses/traditional-compiler/frontend/typing.md)　正文 · [赋值左边需要一个位置](../../book/courses/traditional-compiler/frontend/places.md)　正文 · [转换与重载怎样一起决定调用](../../book/courses/traditional-compiler/frontend/conversions.md)　正文 · [哪些路径还会走到下一句](../../book/courses/traditional-compiler/frontend/fallthrough.md)

**从结构化程序到控制流**

6. 表达式与控制流翻译　正文 · [从表达式到控制流图](../../book/courses/traditional-compiler/control-flow/expressions.md)　正文 · [从语法树构造控制流图](../../book/courses/traditional-compiler/control-flow/from-tree.md)
7. [沿路径读懂 SSA](../../book/courses/traditional-compiler/control-flow/ssa.md)
8. 数组、地址与可变存储

**由路径事实构造 SSA**

9. 数据流方程与迭代求解
10. 支配树与支配边界　参阅 [支配的直觉](../../book/courses/traditional-compiler/control-flow/ssa.md#dominator)
11. 怎样构造 SSA
12. 合流边上的活跃值
13. 按需构造与局部变量提升　参阅 [局部变量提升](../../book/courses/traditional-compiler/control-flow/ssa.md#mem2reg)

**一项优化如何成立**

14. 从传播到删除
15. 从地址关系到内存优化
16. 从循环依赖到向量化　参阅 [循环优化](../../notes/compile/traditional/loop_optimization.md)
17. 优化次序与错误定位

**函数、机器与程序交付**

18. 过程调用与运行环境
19. 指令选择与局部调度
20. 退出 SSA 与并行复制
21. 寄存器分配与溢出
22. 栈帧与最终指令
23. 从目标文件到宿主调用

**高级语言实现选读**

24. 闭包转换和逃逸
25. 对象存活与垃圾回收
26. 异常与清理路径
27. 协程与暂停后的状态

</details>

<details>
<summary>程序分析与优化 <small>· 27 章</small></summary>

抽象解释与固定点、SSA 与全局优化、指针和内存依赖、跨过程分析、投机前提、可验证的分析原型

**路径、方程与固定点**

1. 从一次执行到一组状态
2. 沿控制流传播
3. 偏序与合流
4. 不动点的存在与计算
5. 路径答案和方程答案

**抽象解释与数值域**

6. 抽象与具体化
7. 局部可靠性怎样推出整体保证
8. 区间、拓宽与收窄
9. 同余与组合域
10. 关系域与路径敏感性

**稀疏传播与全局优化**

11. 从程序点到 SSA 值　参阅 [数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md)
12. 条件常量传播 SCCP
13. 控制依赖与死代码
14. 全局值编号 GVN
15. 部分冗余消除 PRE
16. 循环中的代码移动　参阅 [CSE、DCE 与 LICM 的合法性](../../notes/compile/mlir/compiler/analysis/legality.md)

**指针、别名与内存依赖**

17. 存储的抽象
18. 包含约束与合一
19. 敏感性与强更新
20. 调用效果与内存版本　参阅 [别名、效果与内存依赖](../../notes/compile/mlir/compiler/analysis/alias_effects.md)
21. 从依赖查询到实际改写　参阅 [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md) · [同一目标和坐标能保证什么](../../notes/compile/npu-ir/insert_slice_transfer.md#_5-1-相同的目标与坐标)

**跨过程推理与静态信息的边界**

22. 调用图和摘要
23. 上下文与可实现路径
24. 函数特化与反馈

**实现一项分析并研究它**

25. 三个求解器面对同一合流
26. 事实怎样进入一次重写
27. 从论文命题到可检验结果

</details>

<details>
<summary>编译正确性与验证 <small>· 12 章</small></summary>

语义精化、归纳与模拟、SAT/SMT、翻译验证、张量规则与数值并发证明、编译器测试和缩减，结合 Alive2、TensorRight 和 NNSmith

**把正确性写成可判断的命题**

1. 规格与可观察行为
2. 证明程序性质
3. 逻辑与自动求解
4. 从源状态到目标状态
5. 逐次检查一次改写　参阅 [消去一次加法](../../notes/compile/ai-basics/graph_rewrite_pass.md)

**张量、数值和并行语义**

6. 形状多态的张量规则
7. 浮点等价的边界
8. 并行程序的观察者
9. 编译器测试与失败缩减

**从失败程序到可证明的命题**

10. 自动找到一份失败输入
11. 验证一次降低与一族改写

**把验证接回编译器**

12. 一次修正的保证范围

</details>

## 3　编译器构造与目标后端

<details>
<summary>AI 编译器架构与系统设计 <small>· 11 章</small></summary>

从参考解释器、张量 IR 和分析驱动的优化到首个 CPU 目标，再研究版本、回退和多目标扩展。进阶研究 OSR、去优化与 PGO

**组织编译系统**

1. 用户程序和系统边界
2. 设计中间表示的层次
3. 组织优化管线
4. 编译与运行的分工

**动态编译、投机与反馈**

5. 从解释器到多个代码版本
6. 投机优化与版本失效
7. 在运行中切换代码
8. 反馈驱动优化 PGO
9. 两种系统中的恢复边界

**多目标与系统原型**

10. 为系统增加第二个目标
11. 需求变化后重新检验系统

</details>

<details>
<summary>编译器工程实践 <small>· 8 章</small></summary>

可复现构建、生成文件与注册、调试和测试、回归归因、兼容性与真实补丁

1. 还原一次构建　参阅 [源码与实验版本基线](../../notes/compile/triton/guides/version_baseline.md) · [构建 triton-opt 与运行单 Pass](../../notes/compile/triton/guides/source_build.md)
2. 在源码里找到入口　参阅 [沿一个变化阅读 MLIR 源码](../../notes/compile/mlir/guides/source_reading.md)
3. 生成代码与构建边界
4. 最小修改与测试　参阅 [局部源码修改与正反例](../../notes/compile/triton/guides/local_changes.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md)
5. 从失败现象到根因　参阅 [从失败 Pipeline 到最小复现](../../notes/compile/mlir/guides/debugging.md) · [观察产物、缩减输入与定位 Pass](../../notes/compile/triton/guides/debugging.md)
6. 性能回归调查　参阅 [数值误差、边界输入与性能证据](../../notes/compile/mlir/guides/numerics_performance.md)
7. 演进中的编译器接口
8. 从 Issue 到可维护的补丁

</details>

<details>
<summary>MLIR 与多层中间表示 <small>· 64 章</small></summary>

多层表示与编译器架构、从源程序构造 IR、方言设计、分析和重写、转换与缓冲化、结构化优化、CPU 与设备交付、工具开发　[进入课程](../courses/mlir/index.md)

**读懂并构造一段 IR**

1. [同一段程序的几种表示](../../book/courses/mlir/representation/representations.md)　参阅 [从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)
2. [从文本到对象](../../book/courses/mlir/representation/ir-model.md)　参阅 [Builtin：模块与公共基础](../../notes/compile/mlir/dialects/builtin.md) · [阅读、验证 IR 与定位源码](../../notes/compile/mlir/guides/inspecting_ir.md)
3. [从类型到第一次构造](../../book/courses/mlir/representation/building-ir.md)　参阅 [类型、Attribute 与 Properties](../../notes/compile/mlir/core/types_attributes.md) · [C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md)
4. [SSA 与块参数](../../book/courses/mlir/representation/values-ssa.md)　参阅 [CF 与沿边传值](../../notes/compile/mlir/dialects/cf.md) · [Arith：标量计算与数值语义](../../notes/compile/mlir/dialects/arith.md)
5. [区域怎样产生结果](../../book/courses/mlir/representation/region-results.md)　参阅 [多块区域与多路选择](../../notes/compile/mlir/dialects/scf/regions_switch.md)
6. [循环携带的值](../../book/courses/mlir/representation/loop-carried-values.md)　参阅 [贯通教程：从算法读懂 MLIR](../../notes/compile/mlir/tutorials/reading_ir.md) · [SCF While：两区域循环协议](../../notes/compile/mlir/dialects/scf/while.md)
7. [符号与隔离](../../book/courses/mlir/representation/symbols.md)　参阅 [Func：定义、调用与返回](../../notes/compile/mlir/dialects/func.md)
8. [从一棵语法树构造 IR](../../book/courses/mlir/representation/from-tree.md)　正文 · [让提前返回穿过嵌套的区域](../../book/courses/mlir/representation/structured.md)　正文 · [从源文件一直走到 CPU](../../book/courses/mlir/representation/source-to-cpu.md)　参阅 [C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md)

**修改 IR、组织规则与管线**

9. 第一次修改和测试　参阅 [C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md) · [实现并测试一个小 Pass：从规则到编译器工具](../../notes/compile/mlir/tutorials/first_pass.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md) · [Pass 与 pipeline：组织一次 IR 变换](../../notes/compile/mlir/compiler/transforms/passes.md)
10. 结构和作用域的维护　参阅 [C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md) · [CFG 克隆、移动与符号维护](../../notes/compile/mlir/compiler/transforms/ir_maintenance.md) · [支配、活跃性与操作移动](../../notes/compile/mlir/compiler/analysis/dominance_liveness.md)
11. 副作用与可推测执行　参阅 [内存、效果与优化边界](../../notes/compile/mlir/core/effects.md) · [效果的对象、资源与阶段](../../notes/compile/mlir/compiler/analysis/resources_effects.md)
12. 模式与规范化　参阅 [PatternRewriter：把一次 IR 修改写成可应用的规则](../../notes/compile/mlir/compiler/transforms/rewriting.md) · [改写驱动：规则如何协作与收敛](../../notes/compile/mlir/compiler/transforms/rewrite_drivers.md)
13. 声明式改写　参阅 [声明式改写：DRR、PDL 与 PDLL](../../notes/compile/mlir/compiler/transforms/declarative_patterns.md) · [自定义操作与 Dialect 接入](../../notes/compile/mlir/compiler/ir_definition/dialect_basics.md)
14. Pass 管线与分析失效　参阅 [Pass 与 pipeline：组织一次 IR 变换](../../notes/compile/mlir/compiler/transforms/passes.md) · [分析结果的缓存与失效](../../notes/compile/mlir/compiler/analysis/caching.md) · [实现并测试一个小 Pass：从规则到编译器工具](../../notes/compile/mlir/tutorials/first_pass.md)

**把一项新语义做成方言**

15. 从语义到操作定义　参阅 [自定义操作与 Dialect 接入](../../notes/compile/mlir/compiler/ir_definition/dialect_basics.md) · [操作定义：语义、字段与验证](../../notes/compile/mlir/compiler/ir_definition/op_definition.md)
16. 可变段与装配格式　参阅 [可变参数分组与操作属性存储](../../notes/compile/mlir/compiler/ir_definition/complex_ods.md) · [解析与打印：文本和 IR 对象的对应](../../notes/compile/mlir/compiler/ir_definition/assembly_format.md)
17. 类型和属性的内部实现　参阅 [自定义 Attribute 与 Type：参数与结果契约](../../notes/compile/mlir/compiler/ir_definition/types_attributes.md) · [参数存储、类型身份与接口消费](../../notes/compile/mlir/compiler/ir_definition/storage_interfaces.md) · [类型、Attribute 与 Properties](../../notes/compile/mlir/core/types_attributes.md)
18. 带 Region 的新操作　参阅 [Region 操作：执行协议、传值与验证](../../notes/compile/mlir/compiler/ir_definition/regions_assembly.md)
19. 让通用算法读懂方言　参阅 [通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md) · [区域、循环与调用的接口协议](../../notes/compile/mlir/compiler/ir_definition/region_interfaces.md)
20. 从类型推断到动态形状　参阅 [结果类型推导与运行时形状](../../notes/compile/mlir/compiler/ir_definition/type_shape_inference.md) · [Shape 计算、约束与 Witness](../../notes/compile/mlir/dialects/extensions/shape.md)

**让分析决定一次变换**

21. 分析对象与查询　参阅 [支配、活跃性与操作移动](../../notes/compile/mlir/compiler/analysis/dominance_liveness.md) · [别名、效果与内存依赖](../../notes/compile/mlir/compiler/analysis/alias_effects.md)
22. 构造数据流分析　参阅 [数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md)
23. 从查询到 CSE、DCE 和 LICM　参阅 [CSE、DCE 与 LICM 的合法性](../../notes/compile/mlir/compiler/analysis/legality.md)
24. 实现有条件的简化　参阅 [数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md) · [通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md)

**跨方言转换**

25. 目标合法性与操作改写　参阅 [Dialect Conversion：操作转换与目标合法性](../../notes/compile/mlir/compiler/conversion/operation_conversion.md)
26. 类型转换与签名　参阅 [类型转换与函数签名](../../notes/compile/mlir/compiler/conversion/type_conversion.md)
27. 沿边界传递新表示　参阅 [调用与区域边界转换](../../notes/compile/mlir/compiler/conversion/boundaries.md)
28. 混合表示与物化　参阅 [混合表示与边界衔接](../../notes/compile/mlir/compiler/conversion/materialization.md)
29. 一个值拆成多项　参阅 [一个值到多个值的转换](../../notes/compile/mlir/compiler/conversion/one_to_many.md)
30. 驱动器的搜索与回退　参阅 [复杂转换路径与框架行为](../../notes/compile/mlir/compiler/conversion/advanced.md)
31. 合法程序也可能算错　参阅 [一个值到多个值的转换](../../notes/compile/mlir/compiler/conversion/one_to_many.md)

**张量、缓冲与一条可调用的基线**

32. 张量值与局部更新　参阅 [Tensor 值语义与形状](../../notes/compile/mlir/dialects/tensor/values_shapes.md) · [切片与张量更新](../../notes/compile/mlir/dialects/tensor/slices.md) · [形状变换与元素对应](../../notes/compile/mlir/dialects/tensor/reshape.md) · [从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)
33. 结构化计算的表示　参阅 [迭代空间与访问映射](../../notes/compile/mlir/dialects/linalg/iteration_maps.md) · [广播、归约与矩阵乘法](../../notes/compile/mlir/dialects/linalg/structured_computations.md) · [Destination-Passing Style 与结果构造](../../notes/compile/mlir/dialects/linalg/destination_style.md) · [从 PyTorch 矩阵乘法到 Linalg](../../notes/compile/mlir/tutorials/pipelines/frontend.md)
34. MemRef 与视图　参阅 [存储对象与索引访问](../../notes/compile/mlir/dialects/memref/storage.md) · [布局、偏移与步长](../../notes/compile/mlir/dialects/memref/layout.md) · [Subview 与别名关系](../../notes/compile/mlir/dialects/memref/views.md)
35. 缓冲化的选择　参阅 [Tensor 到 Buffer 的表示变化](../../notes/compile/mlir/compiler/memory/bufferization.md) · [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md)
36. One-Shot 的分析与改写　参阅 [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md) · [自定义操作接入 Bufferization](../../notes/compile/mlir/compiler/memory/custom_operations.md)
37. 跨函数生命周期　参阅 [函数边界、所有权与释放](../../notes/compile/mlir/compiler/memory/ownership.md)
38. 从标量运算到显式循环　参阅 [结构化计算到显式循环](../../notes/compile/mlir/compiler/lowering/loops.md) · [Arith：标量计算与数值语义](../../notes/compile/mlir/dialects/arith.md) · [Index 运算与尺寸计算](../../notes/compile/mlir/dialects/math/index_arithmetic.md) · [标量数学、指数与数值实现](../../notes/compile/mlir/dialects/math/scalar_math.md) · [复数语义与标量展开](../../notes/compile/mlir/dialects/math/complex.md)
39. 从 LLVM 方言到 LLVM IR　参阅 [LLVM 类型、指针与低层操作](../../notes/compile/mlir/dialects/llvm/operations.md) · [DataLayout 与 MemRef 描述符](../../notes/compile/mlir/dialects/llvm/data_layout.md) · [LLVM Dialect 与 LLVM IR](../../notes/compile/mlir/dialects/llvm/translation.md)
40. 宿主如何调用生成程序　参阅 [类型降低、ABI 与函数边界](../../notes/compile/mlir/compiler/lowering/abi.md) · [Translation、JIT 与 AOT](../../notes/compile/mlir/compiler/lowering/execution.md) · [Linalg 到 CPU 的最小执行链](../../notes/compile/mlir/tutorials/pipelines/cpu.md) · [从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)

**结构化调度与依赖**

41. Affine 子集　参阅 [Affine Map、维度与符号](../../notes/compile/mlir/dialects/affine/maps.md) · [Integer Set 与循环域](../../notes/compile/mlir/dialects/affine/domains.md) · [Affine 循环与依赖分析边界](../../notes/compile/mlir/dialects/affine/loops_analysis.md)
42. 从结果切片反推计算　参阅 [迭代空间与访问映射](../../notes/compile/mlir/dialects/linalg/iteration_maps.md) · [切片与张量更新](../../notes/compile/mlir/dialects/tensor/slices.md)
43. 分块与融合的实现　参阅 [Tiling 与边界处理](../../notes/compile/mlir/compiler/optimization/tiling.md) · [Fusion 与计算重排](../../notes/compile/mlir/compiler/optimization/fusion.md)
44. 并行结果与调度合法性　参阅 [循环交换、并行化与归约次序](../../notes/compile/mlir/compiler/optimization/interchange.md) · [并行归约与张量结果组装](../../notes/compile/mlir/dialects/scf/parallel_results.md)
45. Transform 方言与调度程序　参阅 [Transform Dialect 与显式调度](../../notes/compile/mlir/compiler/optimization/transform.md)

**向量与设备程序**

46. 向量的值与边界　参阅 [向量值与元素组织](../../notes/compile/mlir/dialects/vector/values.md) · [Transfer、Mask 与边界](../../notes/compile/mlir/dialects/vector/transfer_mask.md)
47. 向量运算的目标选择　参阅 [向量化与目标降低](../../notes/compile/mlir/compiler/optimization/vectorization.md) · [归约、收缩与目标形态](../../notes/compile/mlir/dialects/vector/reduction_contract.md) · [调度选择与性能解释](../../notes/compile/mlir/compiler/optimization/performance.md)
48. 并行工作怎样落到线程　参阅 [并行工作到执行层次](../../notes/compile/mlir/compiler/targets/parallel_mapping.md) · [Kernel 与执行层次](../../notes/compile/mlir/dialects/gpu/execution.md)
49. 设备存储与数据搬运　参阅 [设备布局与数据搬运](../../notes/compile/mlir/compiler/targets/layout_transfer.md) · [地址空间与设备存储](../../notes/compile/mlir/dialects/gpu/memory_spaces.md)
50. 同步与异步流水　参阅 [同步与异步操作](../../notes/compile/mlir/dialects/gpu/synchronization.md) · [同步、异步依赖与流水](../../notes/compile/mlir/compiler/targets/pipelining.md)
51. 从设备模块到宿主启动　参阅 [Host 与 Device 编译及启动](../../notes/compile/mlir/compiler/targets/host_device.md)
52. 换到显式存储的机器　参阅 [NPU 表示与执行约束](../../notes/compile/mlir/compiler/targets/npu_constraints.md) · [参数存储、类型身份与接口消费](../../notes/compile/mlir/compiler/ir_definition/storage_interfaces.md)

**开发调试与交付工具**

53. 从失败管线回到源码　参阅 [阅读、验证 IR 与定位源码](../../notes/compile/mlir/guides/inspecting_ir.md) · [从失败 Pipeline 到最小复现](../../notes/compile/mlir/guides/debugging.md) · [沿一个变化阅读 MLIR 源码](../../notes/compile/mlir/guides/source_reading.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md) · [数值误差、边界输入与性能证据](../../notes/compile/mlir/guides/numerics_performance.md)
54. 跨语言工具和对象生命周期　参阅 [C API 与工具中的 IR 所有权](../../notes/compile/mlir/guides/c_api.md) · [Python 绑定中的构造、变换与生命周期](../../notes/compile/mlir/guides/python_bindings.md)
55. 字节码与版本演进　参阅 [Bytecode 与方言版本升级](../../notes/compile/mlir/guides/bytecode.md)
56. 插件与运行时定义　参阅 [插件注册与动态方言的边界](../../notes/compile/mlir/guides/plugins.md) · [IRDL 中的定义与约束求值](../../notes/compile/mlir/dialects/extensions/irdl.md)

**领域表示与研究方法**

57. 图操作与结构化计算　参阅 [StableHLO、TOSA 与后端可优化表示](../../notes/compile/mlir/dialects/extensions/graph_ir.md) · [从 PyTorch 矩阵乘法到 Linalg](../../notes/compile/mlir/tutorials/pipelines/frontend.md)
58. 量化类型与整数实现　参阅 [量化类型与整数计算的边界](../../notes/compile/mlir/dialects/extensions/quantization.md)
59. 稀疏表示与迭代生成　参阅 [稀疏编码与按存储坐标生成循环](../../notes/compile/mlir/dialects/extensions/sparse.md)
60. 领域抽象的取舍　参阅 [区域、循环与调用的接口协议](../../notes/compile/mlir/compiler/ir_definition/region_interfaces.md) · [通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md)
61. 在何处失去了一次优化机会　参阅 [Fusion 与计算重排](../../notes/compile/mlir/compiler/optimization/fusion.md) · [调度选择与性能解释](../../notes/compile/mlir/compiler/optimization/performance.md)

**独立贯通的算子实践**

62. Softmax 中间结果的命运　参阅 [归约与 Softmax 的结构化表示](../../notes/compile/mlir/tutorials/kernels/reduction_softmax.md) · [Softmax 的存储与融合](../../notes/compile/mlir/tutorials/kernels/softmax_storage.md)
63. 矩阵乘法从计算块到机器　参阅 [Matmul 的分块、累加与复用](../../notes/compile/mlir/tutorials/kernels/matmul.md)
64. 注意力的两种实现　参阅 [Attention 的计算与中间存储](../../notes/compile/mlir/tutorials/kernels/attention.md) · [在线 Softmax 与分块 Attention](../../notes/compile/mlir/tutorials/kernels/online_attention.md)

</details>

<details>
<summary>LLVM 中端与优化管线 <small>· 18 章</small></summary>

LLVM IR、分析维护、循环和自动向量化、跨过程优化。用 Clang 到对象文件的完整调用检验一次中端改动

**从表示到优化管线**

1. LLVM IR 与观测工具
2. 哪些改写会越过语义边界
3. 中端管线与分析管理
4. 从栈槽到标量
5. 内存优化
6. 维护内存分析

**循环分析与自动向量化**

7. 循环规范化和标量演化 ScalarEvolution
8. 依赖和循环版本化　参阅 [循环优化](../../notes/compile/traditional/loop_optimization.md)
9. 从不变量外提到循环重构
10. 循环向量化
11. SLP 与直线代码
12. 从向量化到自动并行化
13. 一次向量化决定的全程复核

**过程与模块边界**

14. 跨过程优化
15. 整条管线的成败

**从源语言承诺到机器程序**

16. Clang 把哪些事实交给中端
17. 从优化报告追到运行路径
18. 修改中端后重新交付

</details>

<details>
<summary>编译器自身的性能与扩展性 <small>· 7 章</small></summary>

编译时间、峰值内存、管线复杂度、编译缓存与失效、增量与并发编译、分层预算与服务延迟

1. 一次编译的成本
2. 编译工作量为何增长
3. 怎样限制优化器的工作量
4. 缓存与增量编译
5. 并发编译
6. 编译请求进入服务以后
7. 有限编译预算下的收益

</details>

<details>
<summary>LLVM 与目标代码生成 <small>· 12 章</small></summary>

指令选择与合法化、机器调度与模调度、图着色和区间分配、向量后端、ABI、对象与 JIT

**进入机器表示**

1. 低层语义与目标描述
2. 合法化和指令选择
3. 从匹配树到共享 DAG

**调度和物理寄存器**

4. 机器指令调度
5. 模调度的下界
6. 构造和验证周期排程
7. 干涉图与图着色
8. 活跃区间与实际分配
9. CPU 向量后端

**二进制与工具链**

10. 函数、二进制与装载
11. 代码可调用之后
12. 扩展一个目标

</details>

<details>
<summary>GPU 后端构造 <small>· 11 章</small></summary>

并行 IR 到设备二进制、控制分歧、内存和矩阵指令、资源分配、NVIDIA 与 AMD 两条后端、指令匹配的修改与回归

1. 设备程序的边界
2. 并行值的降低
3. 分歧、掩码与会合
4. 选择设备指令
5. 异步与目标内存模型
6. 资源分配与调度
7. NVIDIA 目标链
8. AMD 目标链　参阅 [AMD 后端：Wave、LDS 与 MFMA](../../notes/compile/triton/backends/amd.md)
9. 装载与性能归因

**改变一条设备指令的选择**

10. 一次目标匹配的全程
11. 让目标失去一项能力

</details>

<details>
<summary>专用加速器后端与 AscendNPU IR <small>· 19 章</small></summary>

目标 IR 构造、HFusion 合法性与代价、核间切分、HIVM、片上规划、事件、Store 与 InsertSlice、生成后端与交付，在算能 TPU-MLIR 修改分组并重建制品　[进入现有材料](../../notes/compile/npu-ir/index.md)

**从机器能力到目标 IR**

1. 目标机器的编译接口　参阅 [AscendNPU-IR 源码与案例](../../notes/compile/npu-ir/index.md)
2. AscendNPU IR 的软件组织　参阅 [HFusion IR](../../notes/compile/npu-ir/hfusion.md) · [沿 HIVM 向量加法追踪定义与消费](../../notes/compile/npu-ir/source_path.md)
3. 形状、类型与存储限制

**融合的候选、证明和选择**

4. 形成候选子图
5. 合法性与后续可实现性
6. 收益与预算
7. 在 Pass 中落实决定

**切分、存储和异步执行**

8. 核间切分与片上分配
9. 搬运与流水
10. Store 与 InsertSlice 案例　参阅 [Store 与 InsertSlice：冗余搬运的源头预防](../../notes/compile/npu-ir/insert_slice_transfer.md)
11. 从目标表示到设备调用

**从手写后端到自动生成**

12. 构造一个小型后端
13. 由机器描述导出匹配器
14. 换一个存储约束重新生成

**算能 TPU-MLIR 的模型交付**

15. 从模型进入目标方言
16. 在有限片上空间形成一组操作
17. 从目标程序交付到 BModel

**在算能后端改变一次分组**

18. 从中间搬运定位分组边界
19. 修改限制并重建制品

</details>

## 4　模型编译与训练

<details>
<summary>程序捕获与动态形状 <small>· 9 章</small></summary>

宿主语言与捕获、分支和断图、符号形状与类型约束、数据依赖尺寸、可变状态、守卫生成与缓存

1. 宿主语言与张量计算
2. 图边界与控制流
3. 符号形状
4. 形状类型与约束求解
5. 从约束构造守卫
6. 数据相关输出的接口
7. 状态、视图与原地修改
8. 检查、缓存和再编译
9. 在输入序列上研究捕获策略

</details>

<details>
<summary>程序交换与互操作 <small>· 9 章</small></summary>

交换语义、版本、导入与合法化、ONNX 和 StableHLO、Torch-MLIR 与 ONNX-MLIR 导入、独立消费

1. 操作规范与接口
2. 导入与合法化
3. 一份 ONNX 模型的交付
4. 一份 StableHLO 程序的交付
5. 数据也要跨越边界
6. 独立消费与兼容性

**从两种模型表示进入 MLIR**

7. 从框架操作恢复语义
8. 从交换规范得到可执行程序
9. 同一计算跨两个入口

</details>

<details>
<summary>自动微分与程序变换 <small>· 13 章</small></summary>

微分与 JVP、线性化、残余与转置、VJP、控制流和状态、程序变换组合、高阶与自定义微分、Enzyme 低层求导

1. 局部线性化
2. 正向模式
3. 把非线性程序拆成两段
4. 反向模式
5. 索引和复用的伴随
6. 实现一套微分规则
7. 沿哪条执行路径求导
8. 生成反向循环与恢复旧值
9. 批处理与高阶微分
10. 验证新原语的微分规则

**在更低的表示上求导**

11. 哪些值影响导数
12. 更新发生以后怎样求导
13. 优化和微分的次序

</details>

<details>
<summary>图编译与全局优化 <small>· 17 章</small></summary>

图语义、改写和融合、布局与实现的全局选择、子图分区、e-graph 与等价饱和、共享 DAG 抽取、规则发现与搜索

**重写与图边界**

1. 图的结构与合法次序
2. 代数改写与规范化　参阅 [消去一次加法](../../notes/compile/ai-basics/graph_rewrite_pass.md)
3. 图融合的候选范围
4. 融合的收益与实现
5. 高层算法改写怎样接入图

**全图选择与分区**

6. 布局与实现的联合选择
7. 共享如何改变最优解
8. 把实现选择交给求解器
9. 子图分区

**等价饱和与程序抽取**

10. 从等价关系构造 e-graph
11. 匹配、分析和饱和
12. 树上的最低成本表达式
13. 共享 DAG 的抽取
14. 研究一种新的图优化

**从哪里得到重写规则**

15. 枚举与验证图替换
16. 相同规则可以找出哪些程序
17. 当连接次序也成为变量

</details>

<details>
<summary>训练编译 <small>· 15 章</small></summary>

联合图、重算与卸载、随机和跨步状态、混合精度、分片训练。沿 FSDP2 和 TorchTitan 追梯度与下一步，对读 Megatron Core

1. 联合图与前反向边界　参阅 [AOT 与联合图优化](../../notes/compile/pytorch-compiler/inductor/02_aot_joint.md)
2. 残余的生命周期
3. 从检查点到图上的重算
4. 卸载、预取和可重放性
5. 参数更新与跨步状态
6. 混合精度训练
7. 分布式训练中的编译
8. 完整训练步的验证

**分片训练中的一次真实更新**

9. 先分数据还是先分参数
10. 跟踪一份参数分片
11. 一份梯度为什么多了一倍
12. 从一层扩展到一组层
13. 在 TorchTitan 中组合编译和并行
14. 流水划分改变了什么
15. 从检查点继续训练

</details>

<details>
<summary>PyTorch Compiler 与 Inductor <small>· 23 章</small></summary>

Dynamo 捕获、AOTAutograd、Inductor 高层改写及 IR、调度与内核、包装和重放、训练、导出与独立部署　[进入现有材料](../../notes/compile/pytorch-compiler/index.md)

**框架如何捕获一段程序**

1. 一次 torch.compile 调用　参阅 [从 PyTorch 函数到编译执行](../../notes/compile/pytorch-compiler/01_execution.md)
2. Dynamo 与 FX　参阅 [Dynamo 图捕获与 FX 数据流](../../notes/compile/pytorch-compiler/02_capture.md)
3. Guard 与动态输入　参阅 [特化、动态形状与编译缓存](../../notes/compile/pytorch-compiler/03_specialization.md)
4. 观察一次真实管线　参阅 [编译流程与优化位置](../../notes/compile/pytorch-compiler/inductor/pipeline.md) · [U0：观察工具链与 GPU 带宽测量基准](../../notes/compile/pytorch-compiler/inductor/00_observability_and_measurement.md)

**图在前向和反向之间的变化**

5. Pre-grad 的高层语义　参阅 [Pre-grad：高层图改写](../../notes/compile/pytorch-compiler/inductor/01_pre_grad.md)
6. 函数式化与算子分解　参阅 [AOT 编译交接、函数式化与算子分解](../../notes/compile/pytorch-compiler/04_normalization.md)
7. AOTAutograd 与联合图　参阅 [AOT 与联合图优化](../../notes/compile/pytorch-compiler/inductor/02_aot_joint.md)
8. Post-grad 交给后端的图　参阅 [Post-grad：面向后端的图优化](../../notes/compile/pytorch-compiler/inductor/03_post_grad.md)

**Inductor 中间表示和实现选择**

9. GraphLowering 与 Inductor IR　参阅 [GraphLowering：计算与存储选择](../../notes/compile/pytorch-compiler/inductor/04_lowering.md) · [Inductor 的表达式、存储与 Scheduler 融合](../../notes/compile/pytorch-compiler/05_inductor_ir.md)
10. 视图、布局和存储依赖
11. 现成库、模板与生成内核
12. 调度器从何处获得依赖
13. Scheduler 的融合决定　参阅 [Scheduler：调度与组合优化](../../notes/compile/pytorch-compiler/inductor/05_scheduler.md)
14. 全图布局与多消费者

**目标代码和运行程序**

15. CPU 生成路径
16. GPU 生成路径　参阅 [Kernel 生成与调优](../../notes/compile/pytorch-compiler/inductor/06_kernel_codegen.md)
17. 包装、内存与缓存　参阅 [存储规划与运行集成](../../notes/compile/pytorch-compiler/inductor/07_memory_runtime.md)
18. 捕获和重放的条件

**训练、导出与完整模型**

19. 连续训练步　参阅 [AOTAutograd 与前向反向图的协作](../../notes/compile/pytorch-compiler/08_training.md)
20. 导出的程序契约　参阅 [Export 契约与 AOTInductor 部署](../../notes/compile/pytorch-compiler/07_export_aot.md)
21. AOTInductor 与部署
22. 追踪一次完整的模型执行

**反向执行能捕获多大范围**

23. 运行时看见的反向程序

</details>

<details>
<summary>JAX 与 OpenXLA <small>· 14 章</small></summary>

Jaxpr、抽象求值与函数变换、StableHLO、XLA 高层优化与目标执行、SPMD 分区和 PJRT、Pallas 内核、修改 HLO 后重验调用

1. 抽象求值与 Jaxpr
2. 函数变换的组合
3. 扩展一项原语
4. 分阶段计算与程序交付
5. HLO 图优化
6. 布局、调度与缓冲分配
7. 目标代码与库选择
8. 分片与分区
9. 装载和重复执行

**把自定义内核放回函数变换**

10. 用 Pallas 表达分块
11. 内核能参与哪些变换

**从一次 HLO 改写回到调用者**

12. 建立可以重放的后端输入
13. 一项改写改变了哪些下游决定
14. 改过的编译器真的运行了吗

</details>

## 5　算子算法与编译

<details>
<summary>张量算法与高性能算子 <small>· 18 章</small></summary>

矩阵乘、张量收缩、卷积、归约与 Attention、在线算法的推导和自动生成、oneDNN 原语与 cuDNN 执行计划

**从数学表达选择算法**

1. 点积、矩阵向量与矩阵乘
2. 收缩顺序的最优化
3. 高性能矩阵乘法
4. 卷积算法
5. 归约与归一化

**在线算法与数据移动**

6. 稳定 Softmax 与在线算法
7. 注意力的分块推导
8. 变长与解码算子
9. 一份算法的流量账

**由编译器导出新算法**

10. 识别相互依赖的归约
11. 推导可合并的状态
12. 构造在线变换规则
13. 当调用者还要整张权重表
14. 比较生成、匹配和选择
15. 三类实现的对照

**计算交给算子库以后**

16. 从框架调用到 oneDNN 原语
17. 为什么调用库还要重排
18. 从一个算子到一个库执行计划

</details>

<details>
<summary>循环变换与多面体编译 <small>· 10 章</small></summary>

整数多面体与仿射关系、精确依赖、自动调度约束、分块和代码生成、动态边界与间接访问

1. 循环与整数集合
2. 访问关系与依赖
3. 谁写出了这次读取的值
4. 时间戳与合法变换
5. 由无穷多实例得到有限约束
6. 自动构造仿射调度
7. 多维时间与调度树
8. 分块与代码生成
9. 一次端到端的仿射编译
10. 多面体方法的适用范围

</details>

<details>
<summary>张量调度与代码生成 <small>· 13 章</small></summary>

分块、计算位置与缓存、线程映射、自动张量化、软件流水生成、执行组分工、Halide、Transform 与 Exo 的调度表达

**循环、计算位置和存储**

1. 调度的基本对象
2. 循环组织
3. 计算位置与融合
4. 显式管理数据

**从线程映射到自动张量化**

5. 线程映射与张量化
6. 描述和发现指令模式
7. 生成指令周围的程序

**自动构造软件流水**

8. 从依赖图选择阶段
9. 从阶段表生成代码
10. 执行组分工与联合排程

**调度写在哪里**

11. 计算与调度可以怎样分开
12. 调度语言与组合
13. 让使用者扩展调度

</details>

<details>
<summary>数据布局与地址映射 <small>· 7 章</small></summary>

张量存储、视图的地址集合、格式与填充、无复制重塑、重排算法和跨操作传播

1. 从下标到字节地址
2. 视图与地址集合　参阅 [视图、地址与旧值](../../notes/compile/ai-basics/storage.md)
3. 视图是否安全且可写
4. 分块和特殊格式
5. 重塑是否需要复制
6. 实际重排的程序
7. 布局在程序中的传播

</details>

<details>
<summary>缓冲化与存储语义 <small>· 8 章</small></summary>

值与存储更新、别名与冲突、One-Shot 分析及接口、复制消除、控制流与跨函数所有权

1. 值更新与内存更新
2. 原地执行的条件
3. 新分配与复制
4. One-Shot Bufferize
5. 分析顺序与接口精度　参阅 [自定义操作接入 Bufferization](../../notes/compile/mlir/compiler/memory/custom_operations.md) · [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md)
6. 路径与最后使用
7. 跨函数的所有权
8. 值更新是否还需要一次搬运　参阅 [Store 与切片更新的两种含义](../../notes/compile/npu-ir/insert_slice_transfer.md#_2-张量值更新与实际内存写入)

</details>

<details>
<summary>并行布局与数据转换 <small>· 8 章</small></summary>

执行者与元素的关系、整数分解与二元域线性映射、逆像和副本、通信与同步、转换传播与消除

1. 把张量分给执行者
2. 从位置表到布局映射
3. 从基向量构造布局　参阅 [Linear Layout 的映射与组合](../../notes/compile/triton/layouts/linear.md)
4. 逆像与多个合法来源
5. 从两份布局推通信
6. 布局转换怎样实现
7. 传输计划的选择
8. 传播和消除转换

</details>

<details>
<summary>TensorIR 与张量编译器构造 <small>· 17 章</small></summary>

计算块和访问域、算术分析、调度状态与原语实现、张量化、目标生成、搜索空间与变换扩展

**循环树背后的计算**

1. 从函数到存储对象
2. 一次循环执行对应哪块计算
3. 读写区域能说明什么
4. 在编译器里证明一个下标安全
5. 遍历与重建程序

**调度器怎样修改程序**

6. 变换后怎样找到原来的计算
7. 切分、重排和并行化
8. 从需求反推生产循环
9. 移动写回与引入缓存
10. 记录、重放和定位拒绝

**从计算模式到目标实现**

11. 划出可替换的子计算
12. 匹配指令的计算契约
13. 存储怎样落到目标地址
14. 生成线程程序

**让新变换成为可搜索的选择**

15. 从手写调度到生成候选
16. 扩展调度器
17. 表示精度与优化空间

</details>

<details>
<summary>Triton 算子编译器 <small>· 64 章</small></summary>

独立的块语言与编译器实现，含 TTIR、布局代数与传播、AxisInfo、存储、流水、后端、调优、源码研究、MoE 与 Gluon 显式编程　[进入现有材料](../../notes/compile/triton/index.md)

**块程序和可观察行为**

1. 算子编译器留下哪些选择　参阅 [算子编译器的任务与编译过程](../../notes/compile/triton/design/compiler_tasks.md) · [DSL 与编程模型的设计](../../notes/compile/triton/design/programming_models.md) · [算法划分、融合与不规则工作](../../notes/compile/triton/design/algorithm_boundaries.md)
2. 第一次完整调用　参阅 [Triton 的块级编程模型](../../notes/compile/triton/design/block_programming_model.md)
3. 块值的语义　参阅 [块值、类型与广播](../../notes/compile/triton/semantics/values_types.md)
4. 地址与内存效果　参阅 [地址、掩码与边界访问](../../notes/compile/triton/semantics/addresses_masks.md)
5. 并发与局部性　参阅 [原子操作、作用域与内存顺序](../../notes/compile/triton/semantics/memory_model.md) · [缓存策略与访问局部性](../../notes/compile/triton/semantics/cache_policy.md)
6. 归约与数学函数　参阅 [数学函数、Fast Math 与 FTZ](../../notes/compile/triton/semantics/math_functions.md) · [浮点归约与可重复性](../../notes/compile/triton/semantics/reduction_numerics.md) · [矩阵计算的混合精度与缩放](../../notes/compile/triton/semantics/mixed_precision.md)

**从 Python 到一段可分析的程序**

7. JIT 与特化　参阅 [JIT 特化与编译缓存](../../notes/compile/triton/frontend/specialization.md)
8. AST 到 TTIR　参阅 [从 Python AST 生成 TTIR](../../notes/compile/triton/frontend/ast_to_ir.md)
9. 读一段完整的 TTIR　参阅 [TTIR 的块值与类型](../../notes/compile/triton/frontend/ttir_values.md) · [TTIR 的访存与可观察效果](../../notes/compile/triton/frontend/ttir_memory.md) · [TTIR 的归约、Region 与控制流](../../notes/compile/triton/frontend/ttir_control.md)
10. 规范化与阶段交接　参阅 [规范化、组合改写与冗余消除](../../notes/compile/triton/frontend/canonicalization.md) · [Pass 顺序与阶段交接](../../notes/compile/triton/frontend/pipelines.md)

**分布式布局与布局代数**

11. TTGIR 中谁拥有一个值　参阅 [TTGIR 与分布式值](../../notes/compile/triton/layouts/ttgir.md)
12. Blocked 与 Slice　参阅 [Blocked 与 Slice 布局的元素分布](../../notes/compile/triton/layouts/blocked_slice.md)
13. Linear Layout 的实现　参阅 [Linear Layout 的映射与组合](../../notes/compile/triton/layouts/linear.md)
14. 编译器选中了哪个副本　参阅 [来源表与本地副本](../../notes/compile/triton/layouts/linear.md#_6-重复元素与伪逆)
15. 共享存储布局　参阅 [Shared 布局、Bank 与 Swizzle](../../notes/compile/triton/layouts/shared.md)
16. 矩阵操作数与累加器　参阅 [矩阵操作数与累加器片段](../../notes/compile/triton/layouts/matrix_fragments.md)
17. 显式选择布局　参阅 [用 Gluon 显式控制布局](../../notes/compile/triton/layouts/explicit_layouts.md)

**分析如何改变访存与通信**

18. AxisInfo 的抽象状态　参阅 [AxisInfo：从索引表达式推导地址事实](../../notes/compile/triton/analysis/axis_info.md)
19. 控制流中的信息损失　参阅 [分支合流和循环回边](../../notes/compile/triton/analysis/axis_info.md#_5-分支、循环与数据流求解)
20. Coalesce 消费哪些保证　参阅 [Coalesce：把地址连续性变成访存布局](../../notes/compile/triton/analysis/coalescing.md)
21. 从 load 到实际设备读取　参阅 [全局访存的向量化与指令选择](../../notes/compile/triton/codegen/load_store.md) · [修改访存宽度](../../notes/compile/triton/guides/local_changes.md#t2-native)
22. 转换需要哪些通信　参阅 [布局转换的通信与成本](../../notes/compile/triton/layouts/conversions.md)
23. 转换传播和消除　参阅 [布局传播、转换消除与重算](../../notes/compile/triton/analysis/layout_propagation.md)

**并行原语与片上空间**

24. 并行归约　参阅 [并行归约的分层实现](../../notes/compile/triton/scheduling/reduction.md) · [检查归约的 lane 交换](../../notes/compile/triton/guides/local_changes.md#t3-native)
25. 扫描　参阅 [并行扫描与有序前缀](../../notes/compile/triton/scheduling/scan.md)
26. 别名与生命周期　参阅 [存储别名、访问区域与生命周期](../../notes/compile/triton/analysis/alias_liveness.md)
27. 共享存储分配　参阅 [片上空间分配与复用](../../notes/compile/triton/memory/allocation.md)
28. 从危险到屏障　参阅 [依赖、屏障与异步完成](../../notes/compile/triton/analysis/synchronization.md)
29. 从片上走到全局临时存储　参阅 [跨块结果与临时全局存储](../../notes/compile/triton/memory/global_scratch.md)
30. 寄存器压力与驻留　参阅 [寄存器压力、占用与溢出](../../notes/compile/triton/memory/registers.md)

**矩阵计算与自动流水**

31. 从 dot 到矩阵指令　参阅 [矩阵指令选择与操作数准备](../../notes/compile/triton/codegen/matrix.md)
32. 循环组织与计算位置　参阅 [分块、循环变换与计算位置](../../notes/compile/triton/scheduling/loops.md)
33. 描述符和块搬运　参阅 [Tensor Descriptor 与异步块搬运](../../notes/compile/triton/backends/descriptors.md)
34. 排出阶段　参阅 [软件流水的依赖与阶段调度](../../notes/compile/triton/scheduling/pipeline_schedule.md)
35. 从阶段表展开程序　参阅 [流水展开、尾部与等待](../../notes/compile/triton/scheduling/pipeline_expansion.md)
36. 多缓冲的正确性　参阅 [数据搬运与多缓冲协议](../../notes/compile/triton/memory/buffering.md)
37. Warp Specialization 的实现　参阅 [Warp 专职分工与生产消费协议](../../notes/compile/triton/scheduling/warp_specialization.md)
38. 从单个实例到整张卡　参阅 [Program 调度、Persistent 与负载均衡](../../notes/compile/triton/scheduling/work_distribution.md)

**设备代码与不同后端**

39. 分布式值到线程本地程序　参阅 [从分布式块值到线程局部代码](../../notes/compile/triton/codegen/local_values.md)
40. 目标工具链　参阅 [LLVM、目标代码与二进制生成](../../notes/compile/triton/codegen/toolchain.md)
41. NVIDIA 矩阵路径　参阅 [Hopper 与 Blackwell 的矩阵流水](../../notes/compile/triton/backends/hopper_blackwell.md)
42. AMD 的另一套映射　参阅 [AMD 后端：Wave、LDS 与 MFMA](../../notes/compile/triton/backends/amd.md)
43. Triton-Ascend 的入口　参阅 [Triton-Ascend 与 NPU 编译职责](../../notes/compile/triton/backends/npu.md)
44. 昇腾从编译对象到启动

**运行、调优与编译器开发**

45. 装载和启动　参阅 [装载、参数打包与 Kernel 启动](../../notes/compile/triton/tuning_runtime/runtime.md)
46. 静态选择和配置空间　参阅 [静态编译决策与配置搜索](../../notes/compile/triton/tuning_runtime/static_search.md) · [代价模型与性能假设](../../notes/compile/triton/tuning_runtime/cost_models.md)
47. Autotune 的结果能用多久　参阅 [配置搜索、计时与结果缓存](../../notes/compile/triton/tuning_runtime/autotuning.md)
48. 从完整编译中提取最小复现　参阅 [源码与实验版本基线](../../notes/compile/triton/guides/version_baseline.md) · [构建 triton-opt 与运行单 Pass](../../notes/compile/triton/guides/source_build.md) · [观察产物、缩减输入与定位 Pass](../../notes/compile/triton/guides/debugging.md)
49. 一项布局优化的源码研究　参阅 [局部源码修改与正反例](../../notes/compile/triton/guides/local_changes.md) · [综合项目：布局与通信优化的完整评估](../../notes/compile/triton/cases/project.md) · [教材验证与参考结果](../../notes/compile/triton/guides/validation.md)

**三条贯通的内核实现**

50. 一行 Softmax　参阅 [Softmax：从块表达式到并行归约](../../notes/compile/triton/cases/softmax.md)
51. GEMM　参阅 [GEMM：布局、矩阵指令与流水贯通](../../notes/compile/triton/cases/gemm.md)
52. Attention　参阅 [Attention：在线归约、融合与存储代价](../../notes/compile/triton/cases/attention.md)

**从条件计算到跨设备回收**

53. 模型为何产生不规则工作　参阅 [大模型中的 Transformer 层与 FFN](../../notes/compile/triton/irregular/01_transformer_ffn.md) · [MoE 的路由、专家与条件计算](../../notes/compile/triton/irregular/02_moe_semantics.md)
54. 从索引语义到分发　参阅 [Gather、Scatter 与索引语义](../../notes/compile/triton/irregular/03_gather_scatter.md) · [MoE 的 Token 分发与结果合并](../../notes/compile/triton/irregular/04_dispatch_combine.md)
55. 不规则地址的降低　参阅 [不规则访存的分析与 Lowering](../../notes/compile/triton/irregular/05_indirect_lowering.md)
56. 专家计算与稀疏块　参阅 [Grouped GEMM 与专家负载调度](../../notes/compile/triton/irregular/06_grouped_gemm.md) · [稀疏表示与块稀疏计算](../../notes/compile/triton/irregular/07_block_sparse.md)
57. 整层实现与现代路由　参阅 [完整 MoE 层的实现与性能归因](../../notes/compile/triton/irregular/08_moe_layer.md) · [现代 MoE：专家粒度、共享计算与路由平衡](../../notes/compile/triton/irregular/09_modern_moe.md)
58. 从单卡分组到专家并行　参阅 [专家并行：Token 交换、负载与通信计算重叠](../../notes/compile/triton/irregular/10_expert_parallelism.md)
59. 设备端通信与计算融合　参阅 [设备端通信与计算融合：缓冲、信号与流水](../../notes/compile/triton/irregular/11_device_communication.md)

**用 Gluon 控制线程与存储**

60. 同一个程序由谁决定布局
61. 自己安排共享空间
62. 异步搬运与计算的交接
63. 显式安排矩阵与执行组
64. 显式选择之后的编译器

</details>

<details>
<summary>TileLang 算子编译器 <small>· 17 章</small></summary>

显式分块与数据搬运、前端和 IR、片段布局推断、流水与同步、目标管线、完整内核和规则扩展

**从一块数据到一段 Tile 程序**

1. 线程组共同完成什么
2. 数据经过哪些存储
3. 从 Python 构造内核
4. 并行和归约的含义

**把复制与计算的布局接起来**

5. 一次复制由哪些线程完成
6. 局部片段的线程分布
7. 矩阵原语的操作数
8. 把多个操作的约束放在一起
9. 选择搬运指令

**从流水循环到同步协议**

10. 流水循环的语义
11. 规划阶段与改写循环
12. 生产者与消费者分工

**检查和改变一次 Tile 编译**

13. 从 Tile 操作生成目标代码
14. 沿完整 GEMM 反查决定
15. 当中间结果不必全部写出
16. 面对变长与不均匀负载
17. 改动一条编译规则

</details>

<details>
<summary>CuTe 与高性能 GPU 算子构造 <small>· 14 章</small></summary>

布局复合与分割、Copy 和 MMA 原语、CuTe DSL 内核、CUTLASS 分层实现及布局选择

**从整数坐标构造布局**

1. 从坐标到偏移
2. 分层形状与坐标
3. 把两次映射复合
4. 乘积与分割
5. 两套布局代数的交集

**从一条指令铺到整块数据**

6. 一次复制的最小约定
7. 把复制原语铺到整个块
8. 把一条矩阵指令扩展到输出块
9. 对齐复制和矩阵分工

**从构造内核到选择实现**

10. 用 CuTe DSL 生成内核
11. 主循环中的协作
12. 从累加片段到输出
13. 沿 CUTLASS 读一套分层实现
14. 研究一个布局选择器

</details>

<details>
<summary>稀疏与不规则计算编译 <small>· 14 章</small></summary>

默认值、稀疏格式与层级、合并格、循环生成与输出装配、不规则并行、格式选择、MoE、TACO 与 MLIR SparseTensor　[进入现有材料](../../notes/compile/triton/irregular/index.md)

**从语义与格式产生循环**

1. 稀疏计算的语义
2. 存储格式与能力
3. 候选支持集
4. 联合迭代空间
5. 将合并格变成执行代码
6. 稀疏输出的装配
7. 典型张量运算
8. 格式与计算联合选择　参阅 [稀疏编码与按存储坐标生成循环](../../notes/compile/mlir/dialects/extensions/sparse.md) · [稀疏表示与块稀疏计算](../../notes/compile/triton/irregular/07_block_sparse.md)

**不规则并行与实际系统**

9. 不规则并行与动态负载
10. 输入分布决定工作量　参阅 [不规则访存的分析与 Lowering](../../notes/compile/triton/irregular/05_indirect_lowering.md) · [Grouped GEMM 与专家负载调度](../../notes/compile/triton/irregular/06_grouped_gemm.md)
11. 稀疏编译系统研究

**从格式声明到两套遍历器**

12. 从格式能力推导遍历
13. 从张量编码追到稀疏循环
14. 什么时候先转换格式

</details>

## 6　并行计算与体系结构

<details>
<summary>并行算法 <small>· 11 章</small></summary>

并行工作量、跨度与调度，归约扫描和不规则算法，存储层次、红蓝石子模型与通信下界

**从依赖图到并行算法**

1. 并行程序的工作量与跨度
2. 从下界构造调度
3. 归约与扫描
4. 从扫描到数据重排
5. 分治与不规则并行
6. 图计算中的并行前沿

**数据移动的复杂度**

7. 局部性与通信下界
8. 红蓝石子与分阶段计数
9. 经典矩阵乘的下界
10. 注意力中的容量区间
11. 从局部存储到并行通信

</details>

<details>
<summary>并发语义与内存模型 <small>· 7 章</small></summary>

事件与弱内存、作用域、原子与同步、进展、并发程序验证与编译映射

1. 交错执行与原子性
2. 弱内存模型
3. 从执行图枚举结果
4. 同步原语及其参与范围
5. 异步操作的参与者
6. 从语言语义到硬件
7. 进展与调度

</details>

<details>
<summary>CPU 体系结构 <small>· 10 章</small></summary>

ISA、流水线、乱序执行、存储层次、地址翻译、SIMD 与矩阵扩展、一致性、多核与 NUMA

1. 指令集与程序接口
2. 流水线与控制预测
3. 乱序执行
4. 从依赖链到吞吐上限
5. 缓存和并行访存
6. 虚拟地址与主存
7. 向量与矩阵扩展
8. 一致性与跨核共享
9. 多核与 NUMA
10. 从程序测量微体系结构

</details>

<details>
<summary>GPU 体系结构 <small>· 30 章</small></summary>

GPU 整机与 ISA、SM/CU、访存层次和一致性、独立的 Tensor Core 与异步流水、设备调度与系统测量　[进入现有材料](../../notes/hardware/gpu/index.md)

**吞吐处理器与指令执行**

1. GPU 的设计目标与芯片组织　参阅 [GPU 总体架构与执行模型](../../notes/hardware/gpu/execution.md)
2. 从一次启动到线程组
3. SIMT 与控制流
4. 虚拟指令与机器指令
5. SM 与 CU 内部　参阅 [Warp 发射与数据依赖](../../notes/hardware/gpu/microarch/warp_issue.md)
6. 驻留与工作调度　参阅 [片上资源怎样限制 CTA 驻留](../../notes/hardware/gpu/microarch/residency.md)

**地址、数据与并发**

7. 从线程地址到一次访存　参阅 [从 warp 请求到 sector、缓存与显存](../../notes/hardware/gpu/microarch/global_access.md)
8. 寄存器交换和共享存储　参阅 [从 warp 归约到跨线程的数据交接](../../notes/hardware/gpu/microarch/handoff.md)
9. 共享存储的分组与冲突　参阅 [转置中的 shared bank 与宽访存](../../notes/hardware/gpu/microarch/shared_banks.md)
10. 缓存、片上网络与显存　参阅 [存储系统与线程协作](../../notes/hardware/gpu/memory.md)
11. 虚拟存储与主机访问
12. 原子、同步与内存序
13. 缓存和互连的竞争

**Tensor Core 与矩阵执行**

14. 从标量乘加到矩阵操作　参阅 [矩阵计算与数值格式](../../notes/hardware/gpu/matrix.md)
15. 矩阵片段在寄存器中的分布　参阅 [SM80 Tensor Core 的供数、乘加与写回](../../notes/hardware/gpu/tensor_core/sm80_fragment.md)
16. 共享描述符与异步矩阵计算　参阅 [Hopper 矩阵描述符与 shared 输入布局](../../notes/hardware/gpu/tensor_core/hopper_layout.md)
17. 矩阵指令的完成与数据交接　参阅 [WGMMA 分组与输入槽的最后一次使用](../../notes/hardware/gpu/tensor_core/wgmma_groups.md)
18. 专用累加存储与协作　参阅 [SM100 的 TMEM 结果与双 CTA 分区](../../notes/hardware/gpu/tensor_core/blackwell_tmem.md)
19. 低精度矩阵的数值路径　参阅 [低精度点积的缩放、截断与分段累加](../../notes/hardware/gpu/tensor_core/low_precision.md)
20. 矩阵通路的比较

**异步搬运与流水**

21. 一块缓冲区何时可以重用　参阅 [双缓冲中的数据就绪与槽位复用](../../notes/hardware/gpu/async_pipeline/slot_lifetime.md)
22. 从线程拷贝到批量搬运　参阅 [Ampere 异步拷贝组与两层供数流水](../../notes/hardware/gpu/async_pipeline/copy_groups.md)
23. 批量搬运与分代交接　参阅 [Hopper TMA 的二维搬运与分代交接](../../notes/hardware/gpu/async_pipeline/tma_barrier.md)
24. 多级流水的启动、稳态与排空
25. 执行角色和跨块协作　参阅 [流水级数与生产、消费线程的分工](../../notes/hardware/gpu/async_pipeline/warp_roles.md)
26. 流水深度与性能边界　参阅 [异步执行与现代 GPU 设计](../../notes/hardware/gpu/pipeline.md)

**设备系统与架构研究**

27. 整卡执行与资源共享　参阅 [专家 GEMM 的尾波与提交间隔](../../notes/hardware/gpu/device_scheduling/grouped_gemm.md)
28. 并发、隔离与服务质量
29. GPU 在系统中的位置
30. 微体系结构实验

</details>

<details>
<summary>GPU 架构演进与比较 <small>· 15 章</small></summary>

早期 GPGPU、Volta、Ampere、Hopper、Blackwell、Rubin、AMD CDNA 各自的整机组织、代际迁移和比较方法

1. 从图形处理器到通用并行机器
2. Volta 与现代执行模型

**Ampere 的组织与数据供给**

3. Ampere
4. 从一条 SM80 路径推到整卡　参阅 [Ampere 异步拷贝组与两层供数流水](../../notes/hardware/gpu/async_pipeline/copy_groups.md) · [SM80 Tensor Core 的供数、乘加与写回](../../notes/hardware/gpu/tensor_core/sm80_fragment.md)

**Hopper 的执行协作**

5. Hopper
6. 簇、搬运和异步矩阵的配合　参阅 [Hopper TMA 的二维搬运与分代交接](../../notes/hardware/gpu/async_pipeline/tma_barrier.md) · [Hopper 矩阵描述符与 shared 输入布局](../../notes/hardware/gpu/tensor_core/hopper_layout.md)

**Blackwell 的计算与存储**

7. Blackwell　参阅 [Blackwell SM100：矩阵计算、TMEM 与协作执行](../../notes/hardware/gpu/blackwell.md)
8. 跨计算单元的组织选择　参阅 [SM100 的 TMEM 结果与双 CTA 分区](../../notes/hardware/gpu/tensor_core/blackwell_tmem.md)

**Rubin 的芯片、软件与系统**

9. Rubin
10. 从公开接口复原一条计算
11. 从专家负载读系统设计

**AMD CDNA 的执行和互连**

12. AMD CDNA　参阅 [AMD CDNA：Chiplet、Wavefront 与矩阵数据通路](../../notes/hardware/gpu/cdna.md)
13. 另一个生态中的完整负载

**跨代架构的可比性**

14. 跨代架构研究
15. 换架构时怎样重做实验

</details>

<details>
<summary>NPU 与专用加速器体系结构 <small>· 13 章</small></summary>

专用阵列、数据流与片上网络、异步控制、TPU、昇腾的独立机器研究、可配置加速器　[进入现有材料](../../notes/hardware/npu/index.md)

**专用阵列和数据通路**

1. 乘加阵列和向量单元　参阅 [NPU 总体架构与设计目标](../../notes/hardware/npu/architecture.md)
2. 数据流与映射　参阅 [计算阵列与数据流](../../notes/hardware/npu/arrays.md)
3. 二维阵列的时空展开
4. 片上存储与网络　参阅 [存储、互连与执行控制](../../notes/hardware/npu/memory.md)
5. 控制与异步执行

**TPU 与多芯片程序**

6. TPU 的完整设计　参阅 [现代 TPU：TensorCore、显式存储与多芯片执行](../../notes/hardware/npu/tpu.md)
7. 阵列的上游与下游

**昇腾计算、存储与交接**

8. 昇腾的完整设计　参阅 [昇腾 A2/A3：分离计算、存储交接与系统互连](../../notes/hardware/npu/ascend.md)
9. 从 L1 到 Cube　参阅 [一个矩阵元素穿过 L1、L0 与 Cube 的过程](../../notes/hardware/npu/ascend_mechanisms/cube_layout.md)
10. 向量计算与 UB 预算　参阅 [一行 Softmax 的向量地址与 UB 预算](../../notes/hardware/npu/ascend_mechanisms/softmax_ub.md)
11. 跨执行单元的事件　参阅 [同一块 UB 的生产、消费与归还](../../notes/hardware/npu/ascend_mechanisms/events.md)

**专用化的代价**

12. 可配置与专用化
13. 同一矩阵怎样交付　参阅 [同一块矩阵在 GPU、昇腾与 TPU 上如何交付](../../notes/hardware/npu/block_delivery.md)

</details>

<details>
<summary>互连与多设备系统 <small>· 7 章</small></summary>

互连拓扑、排队与网络争用、节点内外数据通路、集合算法、拓扑映射与扩展效率

1. 网络与排队
2. 节点内拓扑
3. 跨节点数据通路
4. 集合通信算法
5. 沿消息追一次全局归约
6. 拓扑感知的调度
7. 通信怎样影响一次作业

</details>

## 7　执行系统与分布式编译

<details>
<summary>内存规划与资源管理 <small>· 8 章</small></summary>

从生命周期与别名到静态地址规划、分配器、异步回收、重物化和多级存储联合选择

1. 内存属于谁
2. 静态内存规划
3. 次序改变可以省下多少空间
4. 动态形状与内存分配器
5. 多流执行与安全回收
6. 重算、卸载与预取
7. 多层存储的联合计划
8. 实现一个规划器

</details>

<details>
<summary>运行时与异步调度 <small>· 12 章</small></summary>

装载与调用、事件和异步执行器、执行计划与重放、NCCL 的通信任务和完成条件、跨调用状态与故障处理

1. 编译产物怎样被调用
2. 任务图与时间线
3. 异步编程接口
4. 从依赖到可执行队列
5. 调度器的组织
6. 静态执行与动态调度
7. 图捕获、实例化与重放
8. 由谁触发下一段计算　参阅 [设备端通信与计算融合：缓冲、信号与流水](../../notes/compile/triton/irregular/11_device_communication.md)
9. 事件驱动的执行器

**集合调用的实际执行**

10. 从框架到一组参与者
11. 从 NCCL 请求到设备任务
12. 返回之后谁可以读结果

</details>

<details>
<summary>IREE 与异步程序编译 <small>· 12 章</small></summary>

输入与分派、设备实现和主机程序、Flow、Stream 资源与时间点、HAL 命令、VM 装载及异步调度优化

**从输入模型到设备工作**

1. 一次完整的本地调用
2. 划出可调度的工作
3. 分派的两侧

**把时间依赖写进程序**

4. 从张量到资源
5. 让执行顺序显式化
6. 两个读者何时都已结束
7. 把计划变成分配和传输
8. 改变一次异步调度

**从设备命令回到调用者**

9. 队列上的等待和信号
10. 一个可装载的模块
11. 换一个执行目标
12. 建立和验证一条优化

</details>

<details>
<summary>异构编译与部署 <small>· 19 章</small></summary>

独立走通 ONNX Runtime 的分区与执行、TensorRT 的构建与交付、ExecuTorch 的端侧委托、TVM BYOC 的外部代码生成，再研究跨系统集成

1. 目标支持范围
2. 子图划分与设备选择
3. 从标注到外部实现　参阅 [自动调度、测量数据库与外部实现](../../notes/compile/tvm/06_implementation_selection.md)
4. 跨边界交接哪些对象
5. 部署引擎与专用实现
6. 加入一种不受支持的操作
7. 交付、版本与升级
8. 多目标系统的代价

**哪些子图能交给加速后端**

9. 由谁划出子图
10. 选中区域怎样执行
11. 改动一个后端的支持条件

**TensorRT 的构建与交付**

12. 一份引擎怎样建成
13. 从制品重新开始
14. 运行与回退的代价

**端侧内存预算与后端委托**

15. 从导出图到委托区域
16. 按符号上界安排空间
17. 有限资源下交付模型

**一次真正的外部代码生成**

18. 从区域到运行时模块
19. 接管条件改变之后

</details>

<details>
<summary>分布式程序与通信生成 <small>· 13 章</small></summary>

分片代数、约束传播、局部程序与通信推导、控制流、分布式微分、验证、Shardy 与 GSPMD

1. 全局值与局部片段　参阅 [把一行分到两台设备](../../notes/compile/ai-basics/sharding.md)
2. 分片怎样经过一个操作
3. 部分结果何时成为全局值
4. 跨图传播与冲突
5. 传播有多个解时
6. 生成局部程序
7. 从语义推导通信
8. 分支、循环和不均匀切分
9. 反向与验证
10. 分区器的实现与研究

**分别实现传播和分区**

11. 带冲突的分片传播
12. 从全局程序到分区程序
13. 追踪一次不同的通信选择

</details>

<details>
<summary>集合通信编译与算法综合 <small>· 12 章</small></summary>

从集合通信规格到局部程序、有限缓冲和验证、MSCCLang、拓扑约束、TACCL、算法综合与执行

**通信的结果和执行代价**

1. 给每个贡献编号
2. 从规格构造两种算法
3. 拓扑给出的限制

**把块的流动编成局部程序**

4. 从分块语言生成局部程序
5. 组织传输与计算
6. 有限缓冲下的进展
7. 独立检查一份候选

**在给定拓扑上寻找算法**

8. 一个能穷举的综合器
9. 由路由得到可执行时序
10. 用通信草图约束搜索
11. 从合成结果到执行
12. 当目标变成作业完成时间

</details>

<details>
<summary>自动并行与分布式执行 <small>· 10 章</small></summary>

混合并行、状态分片、重分布代价、流水阶段划分、Alpa 与策略求解、专家并行、计算与通信联合调度和作业恢复

**给定并行方案怎样执行**

1. 并行策略的分解
2. 训练状态和临时聚合
3. 流水并行
4. 通信与计算重叠
5. 专家并行　参阅 [专家并行：Token 交换、负载与通信计算重叠](../../notes/compile/triton/irregular/10_expert_parallelism.md)

**从策略表示到自动求解**

6. 算子内的分片候选与重分布代价
7. 从链上的最优分片到流水阶段划分
8. 计算与通信联合调度
9. 分解策略损失了什么
10. 作业级执行与恢复

</details>

<details>
<summary>推理系统与编译协同 <small>· 17 章</small></summary>

请求与状态、分批、编译和重放、解码与多设备服务。SGLang 专题独立研究生成程序、前缀共享、受约束的采样与调度

1. 一个请求的全部计算
2. 预填充和解码
3. KV 存储与请求状态
4. 从请求集合构造一次迭代
5. 图分段与算子实现
6. 形状、特化与重放
7. 一次完整的模型追踪
8. 解码算法改变执行协议
9. 多设备与服务指标

**从模型调用到生成程序**

**SGLang 的调用与共享状态**

10. 一次生成与一棵调用树
11. 从入口到引擎循环
12. 多次调用共享一段前缀
13. 命中怎样影响准入
14. 上一批尚未返回
15. 约束怎样到达采样器
16. 多副本的前缀去向

**复用与特化的联合实验**

17. 两种优化会彼此抵消吗

</details>

<details>
<summary>vLLM 推理引擎与编译实现 <small>· 20 章</small></summary>

请求与调度、KV 管理、模型执行、vLLM 后端与 Inductor、重放、多设备和推理策略、源码修改与服务回归

**从请求看到引擎全貌**

1. 引擎启动与请求入口
2. 沿 vLLM 还原一次推理
3. 谁决定下一轮

**请求的进度与存储**

4. 一轮如何分给多个请求
5. 从请求位置到物理块
6. 缓存能免去多少计算
7. 资源耗尽与抢占

**从一次调度到下一个词**

8. 从调度结果构造设备输入
9. 追踪一个完整的解码器
10. 一次注意力调用
11. 谁把结果交还请求

**引擎如何使用编译器**

12. 捕获以后谁重写了图
13. 一次前向用了哪些实现
14. 分段、特化和重放各改变什么
15. 图捕获与运行时分派

**多设备和多步执行**

16. 多个进程怎样执行同一层
17. 路由或阶段改变时
18. 尚未提交的 token

**一次可以复核的引擎修改**

19. 改变一项调度或编译决定
20. 从单次执行到服务表现

</details>

## 8　自动优化与软硬件协同

<details>
<summary>离散优化与编译决策 <small>· 8 章</small></summary>

动态规划、图算法、网络流与割、线性对偶、整数与约束优化、求解代价、近似与误差界

1. 从程序选择到优化问题
2. 动态规划与图算法
3. 树、共享图和状态大小
4. 流、割与划分
5. 线性松弛与对偶证书
6. 整数与约束优化
7. 求解器实际在做什么
8. 复杂度与近似

</details>

<details>
<summary>性能测量与建模 <small>· 9 章</small></summary>

测量边界、统计推断、算力与带宽、时延吞吐、组合性能、模型校准、样本外预测与反事实

1. 测量的对象和边界
2. 一份计时样本能说明什么
3. 两个版本的差异能否复现
4. 工作量、流量和上界
5. 从下界到机器瓶颈
6. 从资源推时间
7. 组合程序的性能
8. 不稳定输入与服务时间
9. 模型校准与预测

</details>

<details>
<summary>自动调优与学习型编译 <small>· 16 章</small></summary>

候选空间、搜索与测量、性能模型和策略学习。用 MetaSchedule 追到整网重编译，用 MLGO 追到最终代码

1. 表示调度与算法候选
2. 空间能否包含好程序
3. 候选从哪里来
4. 下一次测量给谁
5. 测量系统
6. 从程序表示预测性能
7. 搜索怎样改变训练数据
8. 学习优化策略与在线适配
9. 实现和评价调优器

**学习策略进入编译器以后**

10. 怎样描述候选程序
11. 一项在线决策的代价
12. 寄存器驱逐与延迟反馈

**调度记录怎样回到模型**

13. 从模型中提取调优任务
14. 找到记录以后

**在 LLVM 中替换一次策略**

15. 谁提供训练样本
16. 模型输出怎样改变代码

</details>

<details>
<summary>程序综合与生成式优化 <small>· 8 章</small></summary>

规格、枚举与剪枝、SMT 和反例引导合成、超优化、张量程序搜索、生成式优化和独立验证

1. 规格与程序空间
2. 枚举与约束合成
3. 受限指令集的超优化
4. 反例引导的合成
5. 张量程序超优化与多层搜索
6. 验证与剪枝的代价
7. 生成模型参与优化
8. 如何评价一次生成式优化

</details>

<details>
<summary>体系结构仿真与软硬件协同设计 <small>· 15 章</small></summary>

功能与时序模型、GPU 和阵列建模、能耗面积、仿真校准、Gemmini、Timeloop 与 Accelergy、编译与硬件联合搜索

**机器模型与证据**

1. 仿真要回答什么
2. 构造时序模型
3. GPU 仿真
4. 阵列与数据流建模
5. 从部件活动到能耗面积
6. 校准与可信范围

**架构与映射的联合选择**

7. 硬件设计空间探索
8. 编译映射与硬件联合搜索
9. 改变机器后哪些证据还可用
10. 提出一种新硬件能力

**从参数化阵列到硬件表示**

11. 改变一台可生成的机器
12. 把同一设计写进两种模型
13. 生成计算程序和生成硬件

**修改阵列后重新选择程序**

14. 从生成器参数到软件接口
15. 验证机器和映射各自的贡献

</details>

<details>
<summary>研究方法与独立课题 <small>· 7 章</small></summary>

文献与原始证据、理论命题、算法和系统研究、复现与反驳、公开可检验的独立课题

1. 从文献到可检验的问题
2. 复现一条结论
3. 理论研究
4. 算法研究
5. 系统研究
6. 迁移、反例与负结果
7. 独立课题与研究交流

</details>
