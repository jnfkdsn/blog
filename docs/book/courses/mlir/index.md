---
area: 语言与编译
order: 30
description: 构造两种控制流并编译到 CPU，再写一项改写，用驱动记录追查模式命中与分析失效。
---

# MLIR 与多层中间表示

读到 `%c = linalg.matmul …`，能认出这里在做矩阵乘法。若把它展开为循环，就能逐项追查谁读了哪个地址。想写一个只交换循环次序的变换，希望看见循环。想把小块矩阵乘法交给专用指令，又希望一眼认出那块计算。MLIR 允许我们把两者留在同一段程序里。

[MLIR 实验包](../../labs/index.md#mlir)收录了第 1–14 章的输入、C++ 工具与共用的传统编译器前端。还没有安装工具链，也可以先对照变换前后的文本。

第一组章节先从读懂这种表示走到自己构造它。前四章需要知道什么是函数、分支和循环。还不熟悉控制流图，可以先读[从表达式到控制流图](../traditional-compiler/control-flow/expressions.md)。第八章接着[传统课的语法树](../traditional-compiler/control-flow/from-tree.md)来写生成器。

第 9–14 章接着修改同一个程序。已有 SSA 基础的读者也可以从[一份现成 IR](./rewriting/first-pass.md)开始，比较一次正确替换、一次错误克隆和一次过期的分析。最后给[另一段分支程序](./rewriting/practice.md)写自己的变换。

<!-- chapters -->

## 读懂并构造一段 IR

- [第 1 章　MLIR 如何在同一段程序里保留多层表示](./representation/representations.md)　同一个模块里可以既有循环又有矩阵乘法。再看一条选择如何改写成跳转，仍然交出原来的结果。
- [第 2 章　MLIR 的对象模型与定义使用关系](./representation/ir-model.md)　从加法的两个输入位置找到定义，再把程序换种格式打印。
- [第 3 章　用 OpBuilder 构造第一个 MLIR 函数](./representation/building-ir.md)　从函数签名建起入口块，在 C++ 里写下加法和返回。
- [第 4 章　SSA 与块参数](./representation/values-ssa.md)　让不同的边把原值和新值交给同一个出口。
- [第 5 章　scf.if 怎样从选中的区域取得结果](./representation/region-results.md)　把两侧装进一次选择，再追踪展开后的结果和调用。
- [第 6 章　循环携带的值](./representation/loop-carried-values.md)　从零次迭代到最后一次回传，追踪正数之和。再用同样的推理检查第一章分块写出的矩阵。
- [第 7 章　符号表、作用域与区域隔离](./representation/symbols.md)　从 Operation 的通用结构出发，区分包含、使用、执行和符号引用，再看隔离边界。

<!-- chapter 8 从语法树生成 MLIR 并验证结果 -->

- [第 8 章 · 1　从语法树生成带块参数的 SSA](./representation/from-tree.md)　让生成器决定在哪个块继续，下一次读变量时引用谁。
- [第 8 章 · 2　在嵌套的 scf.if 中处理提前返回](./representation/structured.md)　将尚未生成的语句交给能到达它们的分支，沿着两层选择推演构造器的递归。
- [第 8 章 · 3　从源文件到 CPU，怎样验证编译结果](./representation/source-to-cpu.md)　从两个同名的 x 追到 LLVM 的 φ，再用一次只改变调用记录的错误检验整条路径。

## 修改 IR、组织规则与管线


<!-- chapter 9 修改 IR 与编写回归测试 -->

- [第 9 章 · 1　从两种控制流开始写 MLIR Pass](./rewriting/first-pass.md)　用同一条消除加零的规则处理 CF 和 SCF，追踪调用参数与出口值。
- [第 9 章 · 2　SSA 使用链与操作数替换](./rewriting/uses.md)　沿同一个加法的两个输入槽找到两次使用，再给结果接上第二个使用者。
- [第 9 章 · 3　IRRewriter 的替换语义与遍历安全](./rewriting/replace.md)　给出加零改写的适用域和支配证明，区分删除当前节点与清理它的生产者。
- [第 9 章 · 4　用 FileCheck 和调用记录验证改写](./rewriting/regression.md)　让结构断言抓住接错的值，让调用者识别只丢了事件的错误程序。

<!-- chapter 10 IR 移动与克隆中的引用、支配和作用域 -->

- [第 10 章 · 1　跨区域移动操作时的支配与执行条件](./rewriting/move.md)　把取负移出 scf.if，分别检查移动处的输入、原来的使用和新增的执行。
- [第 10 章 · 2　用 IRMapping 克隆带捕获的区域](./rewriting/clone.md)　一次通过验证的克隆为何在 81 对输入中算错 36 对，沿条件和区域内的值分别追查。
- [第 10 章 · 3　合流块参数与前驱边的同步修改](./rewriting/edges.md)　把一个合流值拆成两个形参，逐边核对哪一项可以传给新槽。
- [第 10 章 · 4　符号改名与跨函数引用](./rewriting/rename.md)　沿着一次私有函数改名，辨认声明、调用和无法穷举的外部使用者。

<!-- chapter 11 副作用与可推测执行 -->

- [第 11 章 · 1　内存效果接口中的资源、对象与阶段](./rewriting/effects.md)　从一次重叠复制推导读写次序，沿递归效果查出区域里隐藏的写入。
- [第 11 章 · 2　无用操作删除与重复读取的条件](./rewriting/dead.md)　从四个查询辨认一次无人使用的 load 为什么可以删，却不能随意复用或提前。
- [第 11 章 · 3　零次循环与整数除法的可推测性](./rewriting/speculation.md)　比较除以 2、−1 和参数的循环外提，分清语义允许的范围与接口实际采用的证据。

<!-- chapter 12 改写模式、折叠与规范化 -->

- [第 12 章 · 1　改写模式的匹配、替换与通知](./rewriting/pattern.md)　把加零规则交给 PatternRewriter，沿一次使用链更新理解驱动需要收到哪些消息。
- [第 12 章 · 2　操作折叠、常量物化与规范化](./rewriting/fold.md)　从 x + 0 和 2 + 3 的不同返回结果理解 fold 可以表达的变化。
- [第 12 章 · 3　用匹配记录区分折叠与模式改写](./rewriting/attribution.md)　固定输入和规则，单独打开折叠，再交换规范化和自定义 Pass 的顺序。

<!-- chapter 13 重写系统的终止性、合流性与贪心驱动 -->

- [第 13 章 · 1　改写关系、语义等价与正规形](./rewriting/systems.md)　从同一条加法得到乘法和左移两种终态，考察下一条规则还能匹配什么。
- [第 13 章 · 2　终止性、局部合流与唯一正规形](./rewriting/confluence.md)　用下降度量排除无限路径，再从局部分叉推导任意两条有限路径都能汇合。
- [第 13 章 · 3　贪心改写的工作表与重复匹配](./rewriting/worklist.md)　重放两条加法的四次尝试，解释两个修改通知和一次重新处理的关系。
- [第 13 章 · 4　PatternBenefit 与改写预算的边界](./rewriting/limits.md)　对照五次驱动轨迹，定位优先级、每轮改写上限和外层迭代上限各自的作用。

<!-- chapter 14 Pass 管线与分析失效 -->

- [第 14 章 · 1　Pass 注册、管线嵌套与并行边界](./rewriting/pipeline.md)　沿 course-direct 的运行入口，决定哪些修改可以交给函数，哪些必须回到模块。
- [第 14 章 · 2　AnalysisManager 的缓存与失效](./rewriting/invalidation.md)　让两次查询夹住同一项修改，用全量重算揭露仍在命中的旧结论。
- [第 14 章 · 3　从失败转储定位错误的分析保留声明](./rewriting/diagnosis.md)　区分发现错误和引入错误的 Pass，再用 64 个函数量出局部失效省掉的重建。
- [第 14 章 · 4　操作接口怎样影响通用变换](./rewriting/contracts.md)　给同一操作补上结果范围，看懂为什么有了上界仍无法删除操作。
- [第 14 章 · 5　独立实践　消除分支合流处的冗余结果](./rewriting/practice.md)　在新函数上自行选择匹配条件、实现一次改写，并用能排除错误实现的观察方式检查它。

<!-- /chapters -->

[随文工程](../../../../examples/mlir/ir-construction/README.md)包含构造程序、输入和输出。把一处赋值改为局部声明，观察生成器把哪个值交给后面的调用。再对照[词法作用域和求值](../programming-languages/evaluation.md)，就能把选择声明与选择路径这两步分开。

## 后续与补读

前两个单元用现有方言构造和修改程序。第 15 章起将从操作的定义者一侧进入方言与接口，随后讨论分析、转换、张量与存储以及目标代码生成。[全书目录](../../compiler/curriculum.md#course-mlir)列出了详细分章。

要查一种机制，可以直接看[内存与效果](../../../notes/compile/mlir/core/effects.md)、[条件循环](../../../notes/compile/mlir/dialects/scf/while.md)或[方言索引](../../../notes/compile/mlir/dialects/index.md)。已有的[专题补读目录](../../../notes/compile/mlir/chapter_plan.md)另有顺序。
