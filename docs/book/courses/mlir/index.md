---
area: 语言与编译
order: 30
description: 从语法树构造多层 IR，定义方言，证明并实施优化，把程序编译成可调用的共享库。
---

# MLIR 与多层中间表示

读到 `%c = linalg.matmul …`，能认出这里在做矩阵乘法。若把它展开为循环，就能逐项追查谁读了哪个地址。想写一个只交换循环次序的变换，希望看见循环。想把小块矩阵乘法交给专用指令，又希望一眼认出那块计算。MLIR 允许我们把两者留在同一段程序里。

[MLIR 实验包](../../labs/index.md#mlir)收录了第 1–37 章的输入、C++ 工具与共用的传统编译器前端。还没有安装工具链，也可以先对照变换前后的文本。

第一组章节先从读懂这种表示走到自己构造它。前四章需要知道什么是函数、分支和循环。还不熟悉控制流图，可以先读[从表达式到控制流图](../traditional-compiler/control-flow/expressions.md)。第八章接着[传统课的语法树](../traditional-compiler/control-flow/from-tree.md)来写生成器。

第 9–14 章接着修改同一个程序。已有 SSA 基础的读者也可以从[一份现成 IR](./rewriting/first-pass.md)开始，比较一次正确替换、一次错误克隆和一次过期的分析。最后给[另一段分支程序](./rewriting/practice.md)写自己的变换。

第 15–21 章从[整数限幅](./dialect/clamp.md)开始写自己的方言。把一个上界交给另一段优化程序以后，区间端点上的一个错误就可能改变执行结果。学完可以给[一条新的区间选择操作](./dialect/practice.md)设计表示和验证，接入同一份工具。

第 22–26 章要查清，控制流和内存里的哪些信息足以支持一次改写。从[两次加载之间的写入](./analysis/alias.md)到[跨越区域与调用的比较](./analysis/calls.md)，同一套工具既能重放求解过程，也能把得到的程序交给 CPU。最后独立判断[哪些下标检查可以省去](./analysis/practice.md)。

第 27–34 章把这些工作接到一起。从[两条限幅的去向](./conversion/target.md)出发，可以先[为条件跳转补一个转换模式](./conversion/edges.md#条件跳转的独立实现练习)，再跟踪[一对多的分量](./conversion/route.md)。最后看[同一份源文件的三条路径](./conversion/front.md#一棵树的两个用途)，核对返回值和外部事件，再独立为调用者[多交付一个结果](./conversion/practice.md)。

第 35–37 章回到第 1 章的矩阵乘法。想从张量开始，可以先读第 1、2 章和第 4–6 章，再看[局部更新保留了哪个版本](./structured/versions.md)。从[一个输出元素的累加](./structured/matmul.md)出发，为同一段计算接上[两种调用者](./structured/contract.md)。最后在[独立实践](./structured/practice.md)里改变偏置的形状约定。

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

## 把一项新语义做成方言


<!-- chapter 15 从语义到操作定义 -->

- [第 15 章 · 1　整数限幅的语义与边界](./dialect/clamp.md)　从一个可消去的比较出发，区分限幅、回绕后的限幅和饱和加法。
- [第 15 章 · 2　从 my.add 到 ODS、代码生成与方言注册](./dialect/registration.md)　沿着一条加法找到生成的操作类、方言初始化和工具入口。
- [第 15 章 · 3　限幅操作的操作数、属性与结果](./dialect/fields.md)　沿同一条限幅的通用形式和 C++ 访问器，辨认运行时的值与静态参数。
- [第 15 章 · 4　构造器与验证器在何时拒绝非法 IR](./dialect/verification.md)　比较三处错误的诊断，再让构造器和未注册的解析器各接收一次逆序边界。

<!-- chapter 16 变长操作数分组与 MLIR 自定义语法 -->

- [第 16 章 · 1　变长操作数的分段与可选参数](./dialect/segments.md)　从连续的 SSA 操作数恢复输入、权重和可选初值，判别三种不合法的切分。
- [第 16 章 · 2　嵌套变长组、空组与结果分段](./dialect/nested-groups.md)　同样三条边切成不同的组，用编译后的返回值检验分组含义。
- [第 16 章 · 3　操作属性、默认值与 Properties](./dialect/properties.md)　从两种打印结果追到生成的属性访问器，判断哪些信息能安全省略。
- [第 16 章 · 4　声明式装配格式与手写解析打印](./dialect/assembly.md)　把一个未解析的 SSA 名还原成输入边，再检查两条打印路径能否往返。

<!-- chapter 17 类型和属性的内部实现 -->

- [第 17 章 · 1　把整数范围写进属性还是结果类型](./dialect/refinement.md)　让限幅结果穿过函数边界，观察区间保证如何传递、何时失去。
- [第 17 章 · 2　存储键、哈希与上下文内的类型唯一化](./dialect/uniquing.md)　从两次 RangeType 构造追到同一份存储，区分键相等和范围包含。
- [第 17 章 · 3　数组类型参数的拷贝与分配器寿命](./dialect/array-storage.md)　修改调用者的形状数组，跟踪旧类型、重新查找和字节数查询。
- [第 17 章 · 4　递归类型怎样在身份确定后补全定义](./dialect/recursive-types.md)　给同名节点建立自引用，区分补全类型主体和改变类型身份。

<!-- chapter 18 带 Region 的新操作 -->

- [第 18 章 · 1　单块 Region 的入口参数、捕获与返回](./dialect/scope.md)　为只执行一次的区域定义传值协议，从输入 5 追到结果 7。
- [第 18 章 · 2　Region 验证的次序与跨边类型约束](./dialect/region-verifier.md)　用多一个入口参数和错误终结操作区分结构验证、边检查与自定义区域验证。
- [第 18 章 · 3　可跳过的区域与 scf.if 展开](./dialect/guarded.md)　从一次带调用的条件执行，检查跳过路径的值、调用次数和展开顺序。

<!-- chapter 19 Trait 与 Interface 如何让通用算法读懂方言 -->

- [第 19 章 · 1　Trait 与接口分别把什么交给通用算法](./dialect/traits.md)　对比三种限幅的结果范围、效果和可推测性，给不同查询找到合适的承诺者。
- [第 19 章 · 2　操作接口的分派与外部模型注册](./dialect/models.md)　跟踪一次 getMaximum 调用，再在不改操作定义的情况下为它接入外部模型。
- [第 19 章 · 3　用范围上界消除比较，错误接口会怎样](./dialect/consumer.md)　用 99 和 100 两个端点区分保守近似、缺失的接口与错误承诺。
- [第 19 章 · 4　RegionBranchOpInterface 的控制流边与传值](./dialect/region-edges.md)　把区域入口、终结操作和跳过路径上的值配对，推导合流后的可用上界。
- [第 19 章 · 5　动手扩展限幅操作的范围模型](./dialect/model-lab.md)　修改外部模型并重建工具，沿着上界查询、比较消除与 CPU 返回值检查一次改动。

<!-- chapter 20 从类型推断到动态形状 -->

- [第 20 章 · 1　结果类型推断能确定哪些形状信息](./dialect/inference.md)　从两种构造器追到 inferReturnTypes，区分类型相同与运行时尺寸相等。
- [第 20 章 · 2　形状具体化与 tensor.dim 的前移](./dialect/reification.md)　用输入维度表达输出形状，让只求行数的函数避开整张矩阵的计算。
- [第 20 章 · 3　广播条件、Shape 约束与 witness](./dialect/witness.md)　推导一维广播的成功条件，追踪断言如何让后续运算可以依赖这一条件。
- [第 20 章 · 4　静态形状细化与函数返回类型的修复](./dialect/refinement-users.md)　把行数已知为 8 的值交回动态接口，分析 tensor.cast 的方向和适用前提。

<!-- chapter 21 声明式改写的 DRR、PDL 与 PDLL -->

- [第 21 章 · 1　共享表达式上的加零改写](./dialect/sharing.md)　把手写规则移到 my.add，逐条追踪多个使用者和仍需保留的零常量。
- [第 21 章 · 2　从 DRR 树模式到生成的 C++ 改写](./dialect/drr.md)　逐个对照 Pat 中的绑定、附加约束和替换与生成的 matchAndRewrite。
- [第 21 章 · 3　从 PDLL 到 PDL 和匹配解释器](./dialect/pdl.md)　沿同一个零值条件追踪语言前端、模式 IR、解释器分支与原生函数绑定。
- [第 21 章 · 4　三种改写的对照与匹配错误定位](./dialect/pattern-checks.md)　让一条语法正确的规则删错操作数，在实际返回值上找到反例。
- [第 21 章 · 5　独立实践　定义并验证一条区间选择操作](./dialect/practice.md)　为一种带回退值的新操作设计方言定义，检验接口承诺及实际调用。

## 让分析决定一次变换


<!-- chapter 22 支配、活跃性与别名查询 -->

- [第 22 章 · 1　支配关系与 SSA 值的可用位置](./analysis/dominance.md)　从一个分支合流点读出 dominates 和 properlyDominates 的差别，再检查嵌套区域。
- [第 22 章 · 2　块参数、沿边使用与活跃性分析](./analysis/liveness.md)　手算一次 LiveIn 和 LiveOut，改变合流处的一个输入，比较旧集合和重算结果。
- [第 22 章 · 3　两次加载之间的别名与地址重叠](./analysis/alias.md)　让同一个函数接收两个不同缓冲区或同一缓冲区，观察复用旧值会改变哪次返回。
- [第 22 章 · 4　ModRef 查询与加载复用的充分条件](./analysis/modref.md)　从单个操作对一个对象的影响，推出两次读取之间需要排除的干扰。

<!-- chapter 23 用 DataFlowSolver 构造数据流分析 -->

- [第 23 章 · 1　从循环回边推导三种格状态](./analysis/lattice.md)　用低四位能否保证为零，分清尚无贡献、可以证明和不能保证。
- [第 23 章 · 2　DataFlowSolver 的状态、锚点与程序点](./analysis/anchors.md)　给一条按位与定位三类状态，沿求解器的初始化与队列找到分析的分工。
- [第 23 章 · 3　实现稀疏前向分析的传递函数](./analysis/transfer.md)　把常量、加法和乘法接到 SparseForwardDataFlowAnalysis，逐步分清转移与合流。
- [第 23 章 · 4　状态订阅与工作项的重新入队](./analysis/subscriptions.md)　重放一次迟到的回边贡献，区分按使用链通知和按程序点显式订阅。
- [第 23 章 · 5　固定点、订阅开销与遗失的依赖](./analysis/convergence.md)　证明有限求解为何会停，改变同一值的使用次数，区分状态变化和访问成本。

<!-- chapter 24 区域分支、调用与稀疏传播的边界 -->

- [第 24 章 · 1　可执行边和块参数怎样配对](./analysis/edges.md)　同一条常真分支换一种跳法，沿 CFGEdge 的键和后继编号查出精度差异。
- [第 24 章 · 2　区域分支的前驱、入口参数与操作结果](./analysis/regions.md)　对照 cf、scf.if 和 my.scope，找出一条没有 yield 的结果来源。
- [第 24 章 · 3　scf.for 的零轮路径与回传方程](./analysis/carry.md)　把循环携带值的四条传递关系还原到求解器，区分归纳变量与初始实参。
- [第 24 章 · 4　直接调用、外部声明与间接调用的返回值](./analysis/calls.md)　从实参进入函数体再由返回操作回到调用点，检查未知目标和关闭跨过程分析时的处理。
- [第 24 章 · 5　同一个被调函数为什么会混入另一次调用的事实](./analysis/contexts.md)　为恒等函数加一个调用者，沿着共用形参与返回格找出精度损失的位置。

<!-- chapter 25 从查询到 CSE、DCE 和 LICM -->

- [第 25 章 · 1　公共子表达式消除怎样找到可复用的定义](./analysis/cse.md)　沿支配树跟踪候选表，区分结构相同、已有结果可用和引入新计算。
- [第 25 章 · 2　两次读取之间的写入与 CSE 的精度](./analysis/read-cse.md)　用七组相同的读取对照别名查询、递归效果和真正影响 CSE 的判定。
- [第 25 章 · 3　从无用结果到整段区域的死代码消除](./analysis/elimination.md)　检查 CSE 中的局部 DCE 如何处理有符号除法、外部调用和嵌套读写。
- [第 25 章 · 4　循环不变量外提怎样改变执行次数](./analysis/motion.md)　跟随 LICM 的工作队列，逐项核查操作数、可推测性和可观察的调用次数。

<!-- chapter 26 用取值上界简化整数比较 -->

- [第 26 章 · 1　用稳定的上界证明有符号比较恒真](./analysis/proof.md)　从 my.scope 的两条返回路径构造证明，用迟到的回边检验何时可以改写。
- [第 26 章 · 2　最小值的传递函数与单调性证明](./analysis/minimum.md)　分开控制流的二选一与同时取两个数的最小值，推导九格表和空输入的反例。
- [第 26 章 · 3　合流前后取最小值为什么会损失精度](./analysis/precision.md)　把四种传递规则用在六个程序上，区分局部匹配、传播能力和成对关系的损失。
- [第 26 章 · 4　从比较替换到分支消除](./analysis/consumer.md)　跟踪真值常量的使用，辨认操作数方向、符号解释、后续清理和不可删除的调用。
- [第 26 章 · 5　修改上界以后，旧证明在哪里失效](./analysis/stale.md)　用 99 改成 100 的实验，区分重算事实与重新生成已经被特化的代码。
- [第 26 章 · 6　展开限幅前后，哪一层能消除比较](./analysis/lowering.md)　对照 my 方言的上界接口、最小值传递与 MLIR 整数范围优化，解释同一结论的不同来源。
- [第 26 章 · 7　独立实践　证明一个下标检查可以删除](./analysis/practice.md)　为新的区间性质接入传播与消费规则，找出撤回控制流前提后第一个失效的证明。

## 跨方言转换


<!-- chapter 27 目标合法性与操作改写 -->

- [第 27 章 · 1　转换目标与操作合法性](./conversion/target.md)　把两个都能展开的限幅交给同一个后端，区分方言定义、合法目标和注册的改写。
- [第 27 章 · 2　从限幅语义构造转换模式](./conversion/pattern.md)　证明带符号的两步展开，追踪 OpConversionPattern 中的属性、操作数和替换值。
- [第 27 章 · 3　部分转换、完整转换与分析转换](./conversion/modes.md)　用同一份输入区分保留未知操作、要求全部合法化和查询可转换集合。

<!-- chapter 28 类型转换与签名 -->

- [第 28 章 · 1　范围类型的整数表示与值域保证](./conversion/range.md)　让范围值的生产者与读取者一起降低，区分类型信息消失和限幅计算消失。
- [第 28 章 · 2　TypeConverter 的规则顺序与转换失败](./conversion/rules.md)　让恒等规则覆盖一次专用规则，再区分拒绝、继续查找和成功删除一个类型。
- [第 28 章 · 3　函数签名转换与参数位置映射](./conversion/signature.md)　五个形参转换后仍是五个，从每项的宽度恢复旧参数在新入口块里的位置。

<!-- chapter 29 跨越调用、分支与区域的类型转换 -->

- [第 29 章 · 1　函数定义、调用与返回的同步转换](./conversion/calls.md)　沿范围值往返一次私有函数，找齐声明、入口参数、调用实参和返回值的约束。
- [第 29 章 · 2　块签名与分支实参的逐边转换](./conversion/edges.md)　沿每条边核对传给块参数的值，再独立为 cf.cond_br 扩展一种转换模式。
- [第 29 章 · 3　区域结果转换与条件执行的保持](./conversion/regions.md)　对照 scf.if 换结果类型和 my.scope 换控制结构，沿两条路径追踪输入及出口。
- [第 29 章 · 4　index 的目标位宽与外部调用约定](./conversion/index-width.md)　编译一行原样返回，分别检查上层签名、LLVM 方言位宽与宿主接口的承诺。

<!-- chapter 30 混合表示与物化 -->

- [第 30 章 · 1　旧操作数与适配器中的新值](./conversion/adaptor.md)　跟踪一次没有生成指令的读取，区分类型映射、值替换和使用点更新。
- [第 30 章 · 2　源物化与目标物化的方向](./conversion/material.md)　给同一个值安排一位旧读者和一个新调用，判断哪里要恢复范围、哪里要读出整数。
- [第 30 章 · 3　未实现的转换与真实计算](./conversion/casts.md)　沿 unrealized_conversion_cast 查找活跃使用者，判别往返消解、推迟物化和缺失的表示转换。
- [第 30 章 · 4　完整转换之后为什么仍有范围类型](./conversion/closure.md)　一次规范化把选择移入 arith 方言，追出反复物化的原因并修正合法性判断。

<!-- chapter 31 一对多类型转换与分量传递 -->

- [第 31 章 · 1　一个 SSA 结果怎样替换成一组值](./conversion/pieces.md)　为 pack 和两个投影实现一对多转换，辨认参数分组与分量下标。
- [第 31 章 · 2　二元组跨调用与汇合块的分量次序](./conversion/route.md)　把一个额外标签放在二元组之后，从调用实参追到两条边和三个返回值。
- [第 31 章 · 3　零分量转换与同型分量错位](./conversion/arity.md)　实际调用删去空参数的函数，再用一对交换过的分量检验位置约定。

<!-- chapter 32 方言转换驱动器的搜索与回退 -->

- [第 32 章 · 1　合法化图与转换模式的候选排序](./conversion/graph.md)　从一条直接路径和一条经过中间操作的路径推导深度，再看驱动器实际知道哪些边。
- [第 32 章 · 2　候选失败后的回退与延迟替换](./conversion/rollback.md)　跟到子操作合法化失败的位置，再看重写器怎样恢复旧根并尝试下一条规则。
- [第 32 章 · 3　转换日志、监听器与分析模式的副本](./conversion/trace.md)　把模式尝试、插入通知、最终输出三份记录对齐，测量一次失败候选多做了多少工作。

<!-- chapter 33 表示关系与转换的语义正确性 -->

- [第 33 章 · 1　用表示关系证明两条降低路径](./conversion/relation.md)　分别证明直接展开和经过中间方言的实现，明确每一段能对哪些输入作假设。
- [第 33 章 · 2　沿每条可达入边证明分量对应](./conversion/simulation.md)　对带分支的私有函数和调用者分别建立关系，说明证明怎样穿过调用和投影。
- [第 33 章 · 3　为转换错误选择能区分实现的调用者](./conversion/observer.md)　算出哪些输入会让差值测试失效，再分清内部表示、外部约定和独立参照。

<!-- chapter 34 从自定义方言到可调用的标量编译器 -->

- [第 34 章 · 1　从源程序的条件赋值识别限幅](./conversion/front.md)　从同一棵已绑定的语法树对照三条执行路径，跟踪两次条件赋值怎样成为一次限幅。
- [第 34 章 · 2　合流处的范围证明与保守编译](./conversion/decision.md)　同一棵树编出两版代码，改变上界或拿掉一条路径上的限幅，定位比较留下的原因。
- [第 34 章 · 3　限幅展开、外部库调用与返回值摘要](./conversion/library.md)　在同一对比较上改变运算的可见性，用一条明确的库函数约定恢复优化依据。
- [第 34 章 · 4　从 LLVM 方言到可调用的共享库](./conversion/delivery.md)　沿同一个汇合值走过块参数和 phi，明确谁实现宿主入口、外部符号和实际装载。
- [第 34 章 · 5　用外部事件定位返回值相同的误编译](./conversion/events.md)　重放一处错误的恒真判断，对照语法树、两份本机代码和第一条分歧记录。
- [第 34 章 · 6　独立实践　为同一函数交付两种调用接口](./conversion/practice.md)　让新调用者同时取得结果与审计值，安排跨分支传递和独立验收，保留旧入口。

## 张量值与结构化算子


<!-- chapter 35 张量值与局部更新 -->

- [第 35 章 · 1　张量的值语义与一次元素更新](./structured/versions.md)　在更新之后同时读取新旧张量，沿 SSA 找到每次读取依赖的版本。
- [第 35 章 · 2　张量切片的坐标、步长与降阶](./structured/slices.md)　从一个跨列读取的窗口推导提取与插入的坐标关系，核对边界和单位轴。
- [第 35 章 · 3　拼接、分块写回与结果的完整覆盖](./structured/coverage.md)　把拼接分解成两次局部更新，再证明边缘块没有留下未定义的元素。
- [第 35 章 · 4　轴的合并与展开怎样保持元素次序](./structured/reshape.md)　推导 collapse_shape 的坐标双射，辨别恢复原形状需要的尺寸与实现能推断的信息。

<!-- chapter 36 Linalg 的索引映射与结构化计算 -->

- [第 36 章 · 1　从 linalg.generic 读出一次结构化计算](./structured/generic.md)　把迭代点、输入坐标、输出坐标和标量块参数对应起来，辨认广播与转置。
- [第 36 章 · 2　从操作数形状推导迭代域](./structured/bounds.md)　用广播和矩阵乘法推导形状到循环的映射，分清求出边界和检查尺寸相容。
- [第 36 章 · 3　目的操作数、归约初值与空迭代域](./structured/reduction.md)　对照广播、按列求和与零次归约，判断 outs 提供了哪些形状和旧值。
- [第 36 章 · 4　矩阵乘加的收缩维与累加过程](./structured/matmul.md)　从三张索引映射重建矩阵乘加，逐步检查一格的部分和，再改变标量运算检验识别条件。
- [第 36 章 · 5　从 torch.mm 到命名操作与通用标量区域](./structured/import.md)　跟踪一次真实导出，比较矩阵乘法导入、通用化与专门化各自需要的证据。
- [第 36 章 · 6　卷积索引映射与尾块的输入范围](./structured/convolution.md)　复算论文中一维卷积的末块，比较单次核偏移和完整窗口在输入轴上的投影。

<!-- chapter 37 张量操作的结构化分解与形状约束 -->

- [第 37 章 · 1　带初值和偏置的矩阵乘法该返回什么](./structured/contract.md)　从两种调用者划定同一项张量操作的输入、输出和形状前提，确定结构化程序的入口。
- [第 37 章 · 2　静态形状验证与运行时维度检查](./structured/constraints.md)　把七个轴长分成三个相等组，用同一组关系实现 verifier 和运行时断言。
- [第 37 章 · 3　将组合操作分解为矩阵乘加与按列加法](./structured/split.md)　沿 C++ 构造器检查两条 Linalg 操作的参数、类型与结果替换，并证明分解保持计算语义。
- [第 37 章 · 4　偏置加在归约之前、之中还是之后](./structured/placement.md)　用三种可执行的表示推导偏置的实际次数，再由额外输出和数值语义判断可替换范围。
- [第 37 章 · 5　从张量返回值到 CPU 逐项核对](./structured/execution.md)　沿同一份结构化输入核对两种调用、输入保护、错误形状和输出独立性，区分三个层次的证据。
- [第 37 章 · 6　独立实践　为列偏置增加长度一的广播](./structured/practice.md)　修改自定义操作的形状契约、结构化分解和调用验证，保留严格入口作对照。

<!-- /chapters -->

[随文工程](../../../../examples/mlir/ir-construction/README.md)包含构造程序、输入和输出。把一处赋值改为局部声明，观察生成器把哪个值交给后面的调用。再对照[词法作用域和求值](../programming-languages/evaluation.md)，就能把选择声明与选择路径这两步分开。

## 后续与补读

想动手改一次编译器，可以先[给限幅操作换一个范围模型](./dialect/model-lab.md)，再[把同一个范围传过不同的控制流](./analysis/edges.md)，检查改变一条边会不会使改写失去依据。

[第 19 章的两个条件执行函数](./dialect/region-edges.md)留下了一次本可消去的比较。沿[第 23 章的回边](./analysis/lattice.md)看事实怎样变化，再到[第 26 章](./analysis/proof.md)判断哪一次比较可以替换。想弄清为什么有的优化只在展开以后发生，可以直接对照[两种表示上的求解](./analysis/lowering.md)。

后续沿用第 37 章的[结构化程序](../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)，先讨论存储复用和可调用的接口，再研究调度与目标代码生成。[全书目录](../../compiler/curriculum.md#course-mlir)列出了详细分章。

要查一种机制，可以直接看[内存与效果](../../../notes/compile/mlir/core/effects.md)、[条件循环](../../../notes/compile/mlir/dialects/scf/while.md)或[方言索引](../../../notes/compile/mlir/dialects/index.md)。已有的[专题补读目录](../../../notes/compile/mlir/chapter_plan.md)另有顺序。
