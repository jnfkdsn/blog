---
prev: false
next: false
pageClass: book-catalog compiler-outline
---

<!-- 由课程分章生成，更新见 book-design/compiler/public_book.py -->

<script setup>
import CurriculumFinder from "../../.vitepress/theme/CurriculumFinder.vue"
</script>

# AI Compiler 全书目录

<span id="全书目录"></span>

全书分 8 部，63 门课，共 1088 个规划章题。展开课程看专题，点章名查看知识点和阅读材料。想从已有文章开始，可以[按课程阅读](../courses/index.md)，也可以从[方向首页](./index.md)选路线。

<CurriculumFinder />

「正文」可顺序阅读。「导读」和「选讲」覆盖部分内容。「可参阅」链接到相关材料，本章尚未成文。「规划中」列出后续要讲的内容。

## 1　AI 编译与计算数学

<details id="course-orientation" class="outline-course" data-keys="AI 编译器入门、AI Compiler、全景、模型编译与算子编译、执行路径、技术全景">
<summary>AI Compiler 导论与技术全景 <small>· 4 章</small></summary>

从模型、图、循环和调用辨认系统分工，比较完整路径与局部证据，理解模型交付和运行时选择　[进入现有材料](../../notes/compile/stack.md)

<details id="chapter-orientation-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从一行模型到一次执行</strong><small>规划中</small></summary>
<p class="chapter-points">模型的一行算式 · 实际执行的两次调用 · 哪些准备工作能由下一批数据沿用</p>

</details>

<details id="chapter-orientation-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从源程序、计算图和循环到机器指令</strong><small>可参阅</small></summary>
<p class="chapter-points">源程序与计算图 · 一项操作展开成循环 · 从循环到机器指令 · 沿结果反查编译产物</p>

参阅　[AI 编译器技术全景](../../notes/compile/stack.md)

</details>

<details id="chapter-orientation-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>模型编译、算子编译与运行时的分工</strong><small>可参阅</small></summary>
<p class="chapter-points">模型编译器决定什么 · 算子开发者能控制什么 · 目标后端和运行时怎样接手 · 两套实际工具链的分工</p>

参阅　[TVM 与 PyTorch Compiler 的系统对照](../../notes/compile/compiler_comparison.md)

</details>

<details id="chapter-orientation-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>换一台机器运行</strong><small>规划中</small></summary>
<p class="chapter-points">从 CPU 改到 GPU · 现成算子与专用代码 · 提前编译和即时编译 · 读一份陌生的执行记录</p>

</details>

</details>

<details id="course-workloads" class="outline-course" data-keys="工作负载、模型结构、CNN、Transformer、Embedding、MoE、推荐、多模态、图神经网络、MoE 模型、生成模型">
<summary>AI 模型与工作负载分析 <small>· 10 章</small></summary>

预测与训练、卷积与 Transformer、完整生成路径、推荐与图计算、专家路由、多模态和迭代式生成　[进入课程](../courses/workloads/index.md)

<p id="topic-workloads-1" class="outline-topic"><span>一次预测与一次参数更新</span></p>

<details id="chapter-workloads-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>一次预测</strong><small>规划中</small></summary>
<p class="chapter-points">从三个特征得到一个数 · 一行样本与一列参数 · 广播与激活值 · 从特征到类别分数 · 输入变化和批量变化</p>

</details>

<details id="chapter-workloads-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从损失到参数更新</strong><small>规划中</small></summary>
<p class="chapter-points">损失与梯度 · 一步参数更新 · 梯度累积和动量 · 多个训练步之间保留的状态</p>

</details>

<p id="topic-workloads-2" class="outline-topic"><span>空间结构与共享权重</span></p>

<details id="chapter-workloads-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>图像与卷积网络</strong><small>规划中</small></summary>
<p class="chapter-points">滑动窗口和权重共享 · 通道、分组与空间尺寸 · 残差分支 · 一层卷积的工作量与数据复用</p>

</details>

<p id="topic-workloads-3" class="outline-topic"><span>序列中的全局依赖与跨调用状态</span></p>

<details id="chapter-workloads-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>Transformer 的一次前向</strong><small>选讲</small></summary>
<p class="chapter-points">从 token 到向量 · 注意力中的查询、键和值 · 多头、残差和归一化 · 前馈网络与整层开销</p>

- 选讲　[Transformer 的一次前向](../../book/courses/workloads/decoder/forward.md)

参阅　[大模型中的 Transformer 层与 FFN](../../notes/compile/triton/irregular/01_transformer_ffn.md)

</details>

<details id="chapter-workloads-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>从预填充到逐步解码</strong><small>选讲</small></summary>
<p class="chapter-points">从请求到输入序列 · 沿一个完整解码器追到 logits · 采样与下一次输入 · 预填充和逐词解码 · 多层 KV 缓存的容量与增长</p>

- 选讲　[从预填充到逐步解码](../../book/courses/workloads/decoder/generation.md)

</details>

<p id="topic-workloads-4" class="outline-topic"><span>表查找、专家路由与图聚合</span></p>

<details id="chapter-workloads-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>推荐模型与表查找</strong><small>规划中</small></summary>
<p class="chapter-points">稠密特征与类别特征 · Embedding 与分袋聚合 · 特征交互与评分 · 重复索引与稀疏更新</p>

</details>

<details id="chapter-workloads-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>专家模型与动态路由</strong><small>可参阅</small></summary>
<p class="chapter-points">门控和选择 · 分桶、重排与还原 · 专家矩阵乘的形状分布 · 容量与负载不均</p>

参阅　[MoE 的路由、专家与条件计算](../../notes/compile/triton/irregular/02_moe_semantics.md) · [现代 MoE：专家粒度、共享计算与路由平衡](../../notes/compile/triton/irregular/09_modern_moe.md)

</details>

<details id="chapter-workloads-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>图神经网络的消息传递与聚合</strong><small>规划中</small></summary>
<p class="chapter-points">顶点与边的特征 · 变长邻接与消息函数 · 聚合顺序和重复边 · 采样改变每层所需的子图</p>

</details>

<p id="topic-workloads-5" class="outline-topic"><span>多模态输入与迭代生成</span></p>

<details id="chapter-workloads-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>多模态输入</strong><small>规划中</small></summary>
<p class="chapter-points">从图像块和音频片段到序列 · 不同模态怎样对齐 · 拼接、交叉注意力与掩码 · 追踪一个请求里形状变化的来源</p>

</details>

<details id="chapter-workloads-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>从噪声到样本的迭代生成</strong><small>规划中</small></summary>
<p class="chapter-points">从噪声状态到下一步 · 同一去噪网络的重复调用 · 条件分支与批处理 · 区分跨步不变条件和必须更新的状态</p>

</details>

</details>

<details id="course-tvm" class="outline-course" data-keys="TVM、Relax、TensorIR、计算块、FuseTIR">
<summary>TVM 从模型到执行 <small>· 8 章</small></summary>

由 Relax 与 TensorIR 到实现选择和执行，贯通融合、调度、外部实现、VM、源码改写及验证　[进入现有材料](../../notes/compile/tvm/index.md)

<p id="topic-tvm-1" class="outline-topic"><span>一次执行与模型导入</span></p>

<details id="chapter-tvm-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从张量模型到 TVM 执行程序</strong><small>可参阅</small></summary>
<p class="chapter-points">手算一层 · 把模型交给编译器 · IRModule 中的两种函数 · 编译时安排调用和运行时填入结果 · 同一程序换偏置 · 同一数据换程序</p>

参阅　[从张量模型到 TVM 执行程序](../../notes/compile/tvm/01_execution.md)

</details>

<details id="chapter-tvm-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>模型导入、Relax 数据流与形状信息</strong><small>可参阅</small></summary>
<p class="chapter-points">一张图的两份输入说明 · 沿加法读 FX 导入器 · StructInfo · 区域结果 · 权重与签名 · 符号行数</p>

参阅　[模型导入、Relax 数据流与形状信息](../../notes/compile/tvm/02_relax.md)

</details>

<p id="topic-tvm-2" class="outline-topic"><span>从 Relax 图融合到 TensorIR 计算块</span></p>

<details id="chapter-tvm-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>操作实现转换与图融合</strong><small>可参阅</small></summary>
<p class="chapter-points">LegalizeOps · 广播与分组条件 · 从矩阵乘的使用者看融合 · 结果也要交给调用者时 · FuseOps 与 FuseTIR 各自改变了什么</p>

参阅　[操作实现转换与图融合](../../notes/compile/tvm/03_graph_optimization.md)

</details>

<details id="chapter-tvm-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>TensorIR 的循环、计算块与存储契约</strong><small>可参阅</small></summary>
<p class="chapter-points">可单独运行的矩阵乘 · 计算块与实例 · 循环变量与计算坐标 · 归约初始化和更新 · 由一个点推到一片读写区域 · 读取共享与写入冲突</p>

参阅　[TensorIR 的循环、计算块与存储契约](../../notes/compile/tvm/04_tensor_ir.md)

</details>

<p id="topic-tvm-3" class="outline-topic"><span>调度、测量与实现选择</span></p>

<details id="chapter-tvm-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>TensorIR 的循环调度与缓存放置</strong><small>可参阅</small></summary>
<p class="chapter-points">把访问顺序写成循环 · 同时推进八列的条件 · 缓存读入位置 · 写回位置 · 加法内联 · 让一行共用一个内积</p>

参阅　[TensorIR 调度：程序变换、计算位置与存储](../../notes/compile/tvm/05_schedule.md)

</details>

<details id="chapter-tvm-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>自动调度、测量数据库与外部实现</strong><small>可参阅</small></summary>
<p class="chapter-points"><b>调度搜索与测量数据库</b>　手写调度留下的选择 · 构造分块空间 · 有限预算下的搜索 · 记录匹配和应用 · 区分记录命中与实际生效</p>
<p class="chapter-points"><b>调用外部实现</b>　只有函数名时怎样调用 · 在图上划出外部子图 · 对比搜索生成的实现、调用外部函数与交付整个子图</p>

参阅　[自动调度、测量数据库与外部实现](../../notes/compile/tvm/06_implementation_selection.md)

</details>

<p id="topic-tvm-4" class="outline-topic"><span>目标代码、运行与诊断</span></p>

<details id="chapter-tvm-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>目标代码与 Relax VM</strong><small>可参阅</small></summary>
<p class="chapter-points">TIR 降低 · 从 LLVM 向量写入回查临时数组 · 准备输出参数 · VM 与存储寿命 · 导出与装载</p>

参阅　[TIR Lowering、目标代码与 Relax VM](../../notes/compile/tvm/07_runtime.md)

</details>

<details id="chapter-tvm-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>改写、调度修改与问题定位</strong><small>可参阅</small></summary>
<p class="chapter-points">删除重复计算 · 沿定义查找操作 · 规则次序 · 核对实际用到的调度 · 数值症状相同的两种错误 · 陌生程序的诊断 · 接入库实现</p>

参阅　[Relax 改写、调度修改与问题定位](../../notes/compile/tvm/08_investigation.md)

</details>

</details>

<details id="course-compilation-principles" class="outline-course" data-keys="AI 编译原理">
<summary>AI 编译通用原理 <small>· 19 章</small></summary>

从一段模型构造可调用的程序，推导张量约束、局部改写与融合条件，安排循环与存储，为一类计算自动选择实现，检验版本覆盖与跨调用状态　[进入课程](../courses/compilation-principles/index.md)

<nav class="topic-jumps" aria-label="AI 编译通用原理的专题"><a href="#topic-compilation-principles-1">模型程序与编译边界</a><a href="#topic-compilation-principles-2">张量操作的含义</a><a href="#topic-compilation-principles-3">静态分析与图变换</a><a href="#topic-compilation-principles-4">算子实现与计算调度</a><a href="#topic-compilation-principles-5">存储、调用与执行次序</a><a href="#topic-compilation-principles-6">多版本编译与实现选择</a><a href="#topic-compilation-principles-7">带状态的模型与动态长度输出</a></nav>

<p id="topic-compilation-principles-1" class="outline-topic"><span>模型程序与编译边界</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-1" class="outline-chapter" data-keys="编译流程">
<summary><span>1</span><strong>从模型函数到可执行程序</strong><small>正文</small></summary>
<p class="chapter-points"><b>一次模型调用</b>　输入、参数与激活 · 编译时生成的程序与运行时产生的数 · 函数入口、计算函数与返回对象</p>
<p class="chapter-points"><b>程序约定与实现自由</b>　允许的输入与可观察结果 · 增加一个返回值 · 两个输出能否一次写完 · 如何用两份输入证明必要的信息已经丢失</p>
<p class="chapter-points"><b>实现的选择</b>　图上的操作、库调用与生成代码 · 正确性、机器支持与代价</p>

- 正文　[从全连接层的计算公式到三重循环](../../book/courses/compilation-principles/layer.md)
- 正文　[按形状生成并复用计算程序](../../book/courses/compilation-principles/generate.md)
- 正文　[模型的返回值如何限制编译优化](../../book/courses/compilation-principles/contract.md)
- 正文　[全连接层的库调用与代码生成](../../book/courses/compilation-principles/calls.md)

</details>

<details id="chapter-compilation-principles-2" class="outline-chapter" data-keys="计算图、graph ir、使用者">
<summary><span>2</span><strong>计算图中的值、依赖与执行顺序</strong><small>正文</small></summary>
<p class="chapter-points">操作、结果与操作数位置 · 返回也是一次使用 · 表达式树与共享子图 · 拓扑次序与值的存活 · 读写、分支和循环带来的次序约束</p>

- 正文　[计算图中的定义、使用与使用者](../../book/courses/compilation-principles/values.md)
- 正文　[计算图中的共享与重复计算](../../book/courses/compilation-principles/sharing.md)
- 正文　[拓扑序与中间值的生存期](../../book/courses/compilation-principles/schedule.md)
- 正文　[内存依赖、控制依赖与循环携带依赖](../../book/courses/compilation-principles/order.md)

</details>

<details id="chapter-compilation-principles-3" class="outline-chapter" data-keys="模型捕获、图捕获、图中断">
<summary><span>3</span><strong>计算图捕获、路径条件与执行恢复</strong><small>正文</small></summary>
<p class="chapter-points"><b>程序的边界</b>　模型函数里的张量运算与宿主计算 · 构图、跟踪与显式控制流 · 函数参数、常量与外部状态</p>
<p class="chapter-points"><b>一次执行能代表哪些输入</b>　形状分支与数据分支 · 一条路径遗漏的行为 · 检查条件与回到宿主执行的位置 · 与下一段图交接的值和写入</p>

- 正文　[显式构图与 Python 运算跟踪](../../book/courses/compilation-principles/record.md)
- 正文　[路径条件与计算图的适用范围](../../book/courses/compilation-principles/guards.md)
- 正文　[PyTorch 如何捕获带形状分支的程序](../../book/courses/compilation-principles/capture.md)
- 正文　[数据依赖分支、图中断与执行恢复](../../book/courses/compilation-principles/resume.md)

</details>

<p id="topic-compilation-principles-2" class="outline-topic"><span>张量操作的含义</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-4" class="outline-chapter" data-keys="张量的阶、rank">
<summary><span>4</span><strong>张量算子的索引与归约语义</strong><small>正文</small></summary>
<p class="chapter-points"><b>一条图边上的整张表</b>　标量、形状、轴与空域 · 逐点取值、转置与广播 · 复合操作的取值关系</p>
<p class="chapter-points"><b>多项贡献与归约</b>　点积和收缩轴 · 初值、更新与空归约 · 一格减去整行最大值 · 用两行只差一个元素的输入检验依赖</p>

- 正文　[张量的形状与坐标域](../../book/courses/compilation-principles/domain.md)
- 正文　[逐点运算、转置与广播的取值规则](../../book/courses/compilation-principles/indexing.md)
- 正文　[归约的贡献项、初值与空轴](../../book/courses/compilation-principles/reduction.md)
- 正文　[减去行最大值时，每个输出依赖哪些输入](../../book/courses/compilation-principles/row-maximum.md)
- 正文　[argmax 归约如何处理并列最大值](../../book/courses/compilation-principles/argmax.md)

</details>

<details id="chapter-compilation-principles-5" class="outline-chapter" data-keys="形状传播、形状推断">
<summary><span>5</span><strong>形状关系与静态推断</strong><small>正文</small></summary>
<p class="chapter-points"><b>从局部规则到整张图</b>　矩阵乘的收缩维 · 单向扩展与双向广播 · 长度 0 和 1 · 下游要求怎样约束上游</p>
<p class="chapter-points"><b>未定的维度</b>　符号相等与条件分支 · 证明成立、证明冲突与尚待检查 · 输入形状能决定的长度与需要看数据的长度</p>

- 正文　[计算图的形状推断与输入约束](../../book/courses/compilation-principles/shape-rules.md)
- 正文　[单向扩展、双向广播与反向形状约束](../../book/courses/compilation-principles/broadcast.md)
- 正文　[torch.export 的符号维度与入口检查](../../book/courses/compilation-principles/symbolic.md)
- 正文　[布尔筛选的输出长度为何依赖数据](../../book/courses/compilation-principles/mask-shape.md)

</details>

<details id="chapter-compilation-principles-6" class="outline-chapter" data-keys="精度">
<summary><span>6</span><strong>元素类型、累加与数值语义</strong><small>正文</small></summary>
<p class="chapter-points"><b>不同位置的类型</b>　存储类型、运算类型、累加器与结果转换 · 窄整数乘加和溢出 · 归约树与舍入次序</p>
<p class="chapter-points"><b>改写的数值边界</b>　平移一整行后再减最大值 · 有限输入上的舍入反例 · 无穷大、NaN 与并列最大值 · 逐位要求与允许误差的接口</p>

- 正文　[整数点积的乘积、累加与写回类型](../../book/courses/compilation-principles/precision.md)
- 正文　[FP32 的间距、舍入与融合乘加](../../book/courses/compilation-principles/rounding.md)
- 正文　[减去行最大值之前，能否消去共同偏移](../../book/courses/compilation-principles/shift.md)
- 正文　[浮点归约树与求值次序](../../book/courses/compilation-principles/trees.md)
- 正文　[数值误差界与比较标准](../../book/courses/compilation-principles/numerical-contract.md)

</details>

<p id="topic-compilation-principles-3" class="outline-topic"><span>静态分析与图变换</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-7" class="outline-chapter" data-keys="静态分析、区间分析、别名分析">
<summary><span>7</span><strong>保守分析、区间推理与存储依赖</strong><small>正文</small></summary>
<p class="chapter-points"><b>可能取值与必然性质</b>　常量、区间与条件细化 · 合流丢失的关联 · 分析结果适用的程序点</p>
<p class="chapter-points"><b>读写范围与干扰</b>　元素集合与包围区间 · 共享存储上的偶数格与奇数格 · 可能冲突、真实冲突与补充检查</p>

- 正文　[程序点、可达状态与区间推理](../../book/courses/compilation-principles/facts.md)
- 正文　[分支合流与丢失的形状关联](../../book/courses/compilation-principles/join.md)
- 正文　[怎样用读写集合判断存储冲突](../../book/courses/compilation-principles/interference.md)
- 正文　[LLVM 别名分析与冗余加载消除](../../book/courses/compilation-principles/alias-llvm.md)
- 正文　[怎样证明消去行偏移不改变 FP32 结果](../../book/courses/compilation-principles/prove-shift.md)

</details>

<details id="chapter-compilation-principles-8" class="outline-chapter" data-keys="图改写">
<summary><span>8</span><strong>图改写的前提与次序</strong><small>正文</small></summary>
<p class="chapter-points"><b>局部替换</b>　匹配与条件证明 · 前向改写与求导限制 · 常量折叠、代数消去与结果替换 · 多结果、错误与可见写入 · 公共子表达式能共享到哪一步</p>
<p class="chapter-points"><b>一组规则的执行</b>　算子分解暴露的新机会 · 丢失的库匹配 · 更新使用关系与失效的分析 · 终止与合流性</p>
<p class="chapter-points"><b>证明覆盖的输入</b>　切片与动态更新的一维证明和二维反例 · 归约下标的对应关系</p>

- 正文　[图改写的模式、前提与替换范围](../../book/courses/compilation-principles/pattern.md)
- 正文　[在 PyTorch FX 中替换结果与清理死节点](../../book/courses/compilation-principles/fx-rewrite.md)
- 正文　[公共子表达式消除与可观察的副作用](../../book/courses/compilation-principles/sharing-results.md)
- 正文　[常量折叠、算子分解与规则次序](../../book/courses/compilation-principles/rewrite-order.md)
- 正文　[一维张量的改写证明能否推广到高维](../../book/courses/compilation-principles/rank-proof.md)

</details>

<details id="chapter-compilation-principles-9" class="outline-chapter" data-keys="图融合、融合">
<summary><span>9</span><strong>子图划分与图融合的合法性</strong><small>正文</small></summary>
<p class="chapter-points"><b>从图中取出一段程序</b>　跨界输入、内部使用和外部输出 · 多输出融合 · 缩点无环与连续拓扑序 · 多组冲突 · 拆分与复制</p>
<p class="chapter-points"><b>融合之后还要决定什么</b>　区域接口、生成函数与实际调用 · 同一函数里的多段循环与读写 · 后端拒绝候选的原因</p>

- 正文　[如何确定融合子图的输入和输出](../../book/courses/compilation-principles/boundary.md)
- 正文　[子图融合的无环条件与拓扑序](../../book/courses/compilation-principles/contraction.md)
- 正文　[拆分、扩大子图与复制生产者](../../book/courses/compilation-principles/fusion-choices.md)
- 正文　[用 PyTorch FX 提取子函数并恢复返回顺序](../../book/courses/compilation-principles/extract.md)
- 正文　[Inductor 融合循环中的重算与写回](../../book/courses/compilation-principles/fused-loops.md)

</details>

<p id="topic-compilation-principles-4" class="outline-topic"><span>算子实现与计算调度</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-10" class="outline-chapter" data-keys="算子降低、matmul、归约初始化">
<summary><span>10</span><strong>从张量操作到库调用和循环</strong><small>正文</small></summary>
<p class="chapter-points"><b>选择已有实现</b>　矩阵乘加偏置的库接口 · 数据类型、布局、附加计算与工作区 · 格式转换、分解与后备实现</p>
<p class="chapter-points"><b>生成实现</b>　从坐标域构造循环 · 归约初始化的位置 · 循环变量与计算坐标 · 计算定义、独立调度与显式块程序</p>

- 正文　[矩阵乘加的实现选择与返回要求](../../book/courses/compilation-principles/lowering.md)
- 正文　[从 torch.addmm 看矩阵布局与输入复制](../../book/courses/compilation-principles/addmm.md)
- 正文　[归约循环的生成与循环不变式](../../book/courses/compilation-principles/reduction-loop.md)
- 正文　[TensorIR 的计算块与循环调度](../../book/courses/compilation-principles/tensor-block.md)

</details>

<details id="chapter-compilation-principles-11" class="outline-chapter" data-keys="循环分块、数据竞争">
<summary><span>11</span><strong>分块、并行与归约次序</strong><small>正文</small></summary>
<p class="chapter-points"><b>一次分块的完整推导</b>　整除分解与唯一覆盖 · 尾块的读写保护 · 输出块与归约块 · 部分和的初始化及合并</p>
<p class="chapter-points"><b>并行执行条件</b>　独立输出与共享更新 · 线程间传递与同步范围 · 片上容量和无法同时驻留的块</p>

- 正文　[列分块怎样覆盖每一列并保护尾块](../../book/courses/compilation-principles/tile-domain.md)
- 正文　[循环重排与块内复用](../../book/courses/compilation-principles/tile-order.md)
- 正文　[归约分块与部分和的合并](../../book/courses/compilation-principles/split-reduction.md)
- 正文　[并行循环的独立性与数据竞争](../../book/courses/compilation-principles/parallel-updates.md)
- 正文　[跨块归约的同步与驻留条件](../../book/courses/compilation-principles/row-join.md)

</details>

<details id="chapter-compilation-principles-12" class="outline-chapter" data-keys="物化、中间值、重计算">
<summary><span>12</span><strong>中间值的保存与重算</strong><small>正文</small></summary>
<p class="chapter-points"><b>计算位置与取值范围</b>　逐点消费、相邻窗口与整行归约 · 内联、按行计算与整表计算 · 计算位置和存储位置的分离</p>
<p class="chapter-points"><b>两次扫描之间保留什么</b>　逐格重算的工作量与单遍读取的信息下界 · 输出空间暂存 · 多交付一个结果 · 固定分组的存储预算 · 矩阵乘加与逐元素加法的四份生成程序</p>

- 正文　[生产者的计算位置与存储范围](../../book/courses/compilation-principles/producer-placement.md)
- 正文　[两遍扫描的重算次数与信息下界](../../book/courses/compilation-principles/two-passes.md)
- 正文　[借用输出空间暂存中间值](../../book/courses/compilation-principles/output-space.md)
- 正文　[按块重算时的存储预算](../../book/courses/compilation-principles/grouped-recompute.md)
- 正文　[Inductor 如何保存、重算或覆盖中间结果](../../book/courses/compilation-principles/matrix-paths.md)

</details>

<p id="topic-compilation-principles-5" class="outline-topic"><span>存储、调用与执行次序</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-13" class="outline-chapter" data-keys="步长、视图、虚拟张量">
<summary><span>13</span><strong>布局、视图与地址映射</strong><small>正文</small></summary>
<p class="chapter-points"><b>逻辑坐标与物理位置</b>　基址、偏移、步长和元素宽度 · 转置与切片 · 广播产生的重复地址 · 形状相同的两种访问</p>
<p class="chapter-points"><b>数据搬运的去向</b>　视图、显式复制与消费端重索引 · 连续存储要求 · 多个物理对象组成的逻辑张量</p>

- 正文　[从张量坐标到存储地址](../../book/courses/compilation-principles/addresses.md)
- 正文　[切片、转置与步长的复合](../../book/courses/compilation-principles/view-composition.md)
- 正文　[广播、别名与重叠地址](../../book/courses/compilation-principles/overlap.md)
- 正文　[连续布局、展平与显式复制](../../book/courses/compilation-principles/compact-layout.md)
- 正文　[拼接的索引映射与虚拟张量](../../book/courses/compilation-principles/virtual-concat.md)

</details>

<details id="chapter-compilation-principles-14" class="outline-chapter" data-keys="原地更新、峰值空间、内存规划、内存复用、缓冲化">
<summary><span>14</span><strong>原地更新、缓冲化与内存规划</strong><small>正文</small></summary>
<p class="chapter-points"><b>覆盖一份旧值</b>　外部观察与写权限 · 旧内容的最后一次读取 · 相邻求和的正序、逆序与并行写 · 用输出数组保存中间结果</p>
<p class="chapter-points"><b>不同对象复用空间</b>　别名与有效生存期 · 临时区、输出与库工作区 · 峰值空间 · 释放与所有权移交</p>

- 正文　[相邻求和的原地更新与迭代方向](../../book/courses/compilation-principles/in-place.md)
- 正文　[输出暂存、跨行别名与写权限](../../book/courses/compilation-principles/write-rights.md)
- 正文　[MLIR 缓冲化的原地更新与复制](../../book/courses/compilation-principles/bufferization.md)
- 正文　[分支执行次序与峰值内存](../../book/courses/compilation-principles/peak-memory.md)
- 正文　[缓冲区生存期与连续内存分配](../../book/courses/compilation-principles/arena.md)

</details>

<details id="chapter-compilation-principles-15" class="outline-chapter" data-keys="任务偏序、异步执行">
<summary><span>15</span><strong>主机调用、异步执行与同步</strong><small>正文</small></summary>
<p class="chapter-points"><b>组装可调用的程序</b>　参数与形状描述 · 输出由谁分配 · 库与生成函数的衔接 · 多个结果的打包</p>
<p class="chapter-points"><b>从顺序到偏序</b>　提交、依赖和等待 · 传输与计算的重叠 · 函数返回、结果可读与空间可复用的时刻</p>

- 正文　[C 调用中的张量描述符与参数检查](../../book/courses/compilation-principles/entry.md)
- 正文　[TVM 如何为双输出函数分配并返回结果](../../book/courses/compilation-principles/return-path.md)
- 正文　[异步任务的偏序与等待条件](../../book/courses/compilation-principles/task-order.md)
- 正文　[CUDA 跨流同步与读写次序](../../book/courses/compilation-principles/cuda-events.md)
- 正文　[跨批传输的重叠与缓冲区复用](../../book/courses/compilation-principles/pipeline-space.md)

</details>

<p id="topic-compilation-principles-6" class="outline-topic"><span>多版本编译与实现选择</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-16" class="outline-chapter" data-keys="特化、guard、重编译">
<summary><span>16</span><strong>特化、守卫与运行时分派</strong><small>正文</small></summary>
<p class="chapter-points"><b>适用的输入集合</b>　静态与动态维度 · 连续布局与通用步长 · 一个版本覆盖的范围 · 重叠条件、遗漏输入与后备路径</p>
<p class="chapter-points"><b>一串实际请求</b>　提前编译与按需编译 · 缓存命中与重新编译 · 失败检查前已发生的效果 · 参数更新与假设失效</p>
<p class="chapter-points"><b>为一类计算自动选择实现</b>　识别归约与逐点计算的组合 · 根据输出约定选择保存或重算 · 生成循环、检查实参并按约定交付</p>

- 正文　[用列数与步长特化循环](../../book/courses/compilation-principles/specialization.md)
- 正文　[有序分派的安全性与覆盖性](../../book/courses/compilation-principles/ordered-guards.md)
- 正文　[拼接窗口的分派与缓存条件](../../book/courses/compilation-principles/window-versions.md)
- 正文　[PyTorch 的版本复用与重编译](../../book/courses/compilation-principles/version-trace.md)
- 正文　[识别 FX 图中的行归约，选择保存或重算](../../book/courses/compilation-principles/graph-plan.md)
- 正文　[FX 图的代码生成与 C 函数复用](../../book/courses/compilation-principles/native-dispatch.md)

</details>

<details id="chapter-compilation-principles-17" class="outline-chapter" data-keys="实现选择、关键路径、roofline、盈亏平衡、版本缓存、性能建模">
<summary><span>17</span><strong>性能建模、测量与版本选择</strong><small>正文</small></summary>
<p class="chapter-points"><b>比较同一任务的实现</b>　有用计算与重复计算 · 临时空间、逻辑读写与实际流量 · 并行度与关键路径 · 候选的资源限制</p>
<p class="chapter-points"><b>为一组请求选择版本</b>　准备成本与执行成本 · 盈亏平衡点 · 负载分布与留出测量 · 从预测失误追查遗漏的代价 · 为行最大值扩展编译器（选做）</p>

- 正文　[两遍扫描的工作量与数组读写](../../book/courses/compilation-principles/source-cost.md)
- 正文　[关键路径、并行度与 Roofline 性能上界](../../book/courses/compilation-principles/resource-bounds.md)
- 正文　[在 CPU 上比较保存与重算](../../book/courses/compilation-principles/cpu-comparison.md)
- 正文　[从 x86 反汇编核对实际重算次数](../../book/courses/compilation-principles/machine-loop.md)
- 正文　[特化的准备成本与盈亏平衡点](../../book/courses/compilation-principles/break-even.md)
- 正文　[版本缓存、请求次序与重编译代价](../../book/courses/compilation-principles/version-cache.md)
- 正文　[拼接结果何时值得物化](../../book/courses/compilation-principles/materialize.md)

</details>

<p id="topic-compilation-principles-7" class="outline-topic"><span>带状态的模型与动态长度输出</span><a href="#course-compilation-principles">回到课首 ↑</a></p>

<details id="chapter-compilation-principles-18" class="outline-chapter" data-keys="权重打包、输入梯度、自动微分、激活检查点、重算调度、checkmate">
<summary><span>18</span><strong>跨调用状态、梯度计算与激活重算</strong><small>正文</small></summary>
<p class="chapter-points"><b>重新调用同一层</b>　程序、参数内容与打包权重的生存期 · 保留下来的前一次输出 · 同一份代码处理新权重</p>
<p class="chapter-points"><b>从前向计算到一次更新</b>　状态转移与输出独立性 · 反向需要的旧激活 · 自动微分中零梯度与未使用参数对更新的影响 · 随机状态与检查点 · 重算调度的空间下界 · 训练步交付的结果和新状态 · 连续两步揭露的错误</p>

- 正文　[参数更新后的代码、权重副本与旧输出](../../book/courses/compilation-principles/weights.md)
- 正文　[可变缓冲区与跨调用的状态传递](../../book/courses/compilation-principles/state-transition.md)
- 正文　[一次训练更新里的旧参数与输入梯度](../../book/courses/compilation-principles/training-step.md)
- 正文　[矩阵乘法的反向传播与原地修改检查](../../book/courses/compilation-principles/matrix-gradients.md)
- 正文　[激活检查点与随机状态的恢复](../../book/courses/compilation-principles/checkpoint.md)
- 正文　[重算调度与峰值内存的下界](../../book/courses/compilation-principles/rematerialization.md)

</details>

<details id="chapter-compilation-principles-19" class="outline-chapter" data-keys="动态输出、前缀和、排他前缀、流压缩、前缀扫描">
<summary><span>19</span><strong>稳定筛选与动态输出的交付</strong><small>正文</small></summary>
<p class="chapter-points"><b>由数据决定长度</b>　紧凑值与有效长度 · 掩码、排他前缀与写入位置 · 树形扫描与块偏移 · 唯一性、完整覆盖与稳定顺序 · 空输入及全不选</p>
<p class="chapter-points"><b>从算法到接口</b>　先计数再分配和按上界预留 · 重算谓词的条件 · 主机需要长度的时刻与设备交接 · 调用者只要汇总值时的另一份程序 · 多批筛选的独立实践</p>

- 正文　[稳定筛选的顺序语义与并行写入](../../book/courses/compilation-principles/stable-selection.md)
- 正文　[排他前缀和如何保证稳定写入](../../book/courses/compilation-principles/exclusive-prefix.md)
- 正文　[并行前缀扫描的树形算法与分块](../../book/courses/compilation-principles/tree-scan.md)
- 正文　[动态输出的精确分配与借用期限](../../book/courses/compilation-principles/selection-storage.md)
- 正文　[GPU 筛选中的长度回传与跨流交付](../../book/courses/compilation-principles/device-selection.md)
- 正文　[筛选与归约融合后，哪些计算可以消失](../../book/courses/compilation-principles/filtered-sum.md)
- 正文　[结课实践　有限容量下的多批筛选](../../book/courses/compilation-principles/delivery-project.md)

</details>

</details>

<details id="course-tensor-algebra" class="outline-course" data-keys="张量计算">
<summary>张量代数与计算语义 <small>· 19 章</small></summary>

坐标与归约、线性映射与信息恢复、对偶与伴随、张量积与分解秩、指标消去、半环和图上的差分　[进入课程](../courses/tensor-algebra/index.md)

<nav class="topic-jumps" aria-label="张量代数与计算语义的专题"><a href="#topic-tensor-algebra-1">坐标、读取与归约</a><a href="#topic-tensor-algebra-2">线性映射与信息恢复</a><a href="#topic-tensor-algebra-3">多线性映射与张量积</a><a href="#topic-tensor-algebra-4">指标语言与收缩次序</a><a href="#topic-tensor-algebra-5">改变代数与计算条件</a></nav>

<p id="topic-tensor-algebra-1" class="outline-topic"><span>坐标、读取与归约</span><a href="#course-tensor-algebra">回到课首 ↑</a></p>

<details id="chapter-tensor-algebra-1" class="outline-chapter" data-keys="坐标">
<summary><span>1</span><strong>数组的坐标域与取值</strong><small>正文</small></summary>
<p class="chapter-points">同形数组的轴含义与逐点对齐 · 坐标域和取值函数 · 标量、单元素向量与空数组 · 沿空轴求和</p>

- 正文　[张量的轴与逐点运算](../../book/courses/tensor-algebra/axes/roles.md)
- 正文　[形状、坐标域与数组的取值函数](../../book/courses/tensor-algebra/axes/domain.md)
- 正文　[标量、单元素向量与空数组](../../book/courses/tensor-algebra/axes/empty.md)

</details>

<details id="chapter-tensor-algebra-2" class="outline-chapter" data-keys="广播、重索引、原像、可逆重排、重塑">
<summary><span>2</span><strong>重索引、映射复合与可逆性</strong><small>正文</small></summary>
<p class="chapter-points">转置与切片的下标代入 · 原像、输入恢复与输出可达 · 重塑和拼接的来源映射 · 广播中的长度一与空轴</p>

- 正文　[转置与切片的坐标映射如何复合](../../book/courses/tensor-algebra/reindex/compose.md)
- 正文　[原像、重复读取与信息恢复](../../book/courses/tensor-algebra/reindex/fibres.md)
- 正文　[数组重塑与拼接的下标映射](../../book/courses/tensor-algebra/reindex/ordinal.md)
- 正文　[广播的坐标投影与空轴](../../book/courses/tensor-algebra/reindex/broadcast.md)

</details>

<details id="chapter-tensor-algebra-3" class="outline-chapter" data-keys="gather、scatter、滑动窗口">
<summary><span>3</span><strong>间接索引、滑动窗口与写入冲突</strong><small>正文</small></summary>
<p class="chapter-points">gather 的两次读取 · 越界语义与下标代入的前提 · 滑动窗口的覆盖次数与区间近似 · scatter 的重复目标与写入规则</p>

- 正文　[间接索引与 gather 的两次读取](../../book/courses/tensor-algebra/indirect/gather.md)
- 正文　[越界语义与下标代入的安全条件](../../book/courses/tensor-algebra/indirect/bounds.md)
- 正文　[滑动窗口的读取范围与覆盖次数](../../book/courses/tensor-algebra/indirect/windows.md)
- 正文　[scatter 的目标冲突与更新次序](../../book/courses/tensor-algebra/indirect/scatter.md)

</details>

<details id="chapter-tensor-algebra-4" class="outline-chapter" data-keys="归约、左折叠、前缀扫描、argmax">
<summary><span>4</span><strong>归约、前缀扫描与反向累加</strong><small>正文</small></summary>
<p class="chapter-points">贡献序列、左折叠与空归约 · 分段边界、前缀扫描与区间查询 · 按原像反向累加 · 并列最大值的下标与次数</p>

- 正文　[归约的贡献序列与左折叠](../../book/courses/tensor-algebra/reduce/terms.md)
- 正文　[分段归约与前缀扫描](../../book/courses/tensor-algebra/reduce/segments.md)
- 正文　[按原像归约与反向累加](../../book/courses/tensor-algebra/reduce/group.md)
- 正文　[查表后的 argmax 返回哪个下标](../../book/courses/tensor-algebra/reduce/winner.md)

</details>

<details id="chapter-tensor-algebra-5" class="outline-chapter" data-keys="分段摘要、查询下界">
<summary><span>5</span><strong>分段合并、等价变换与查询下界</strong><small>正文</small></summary>
<p class="chapter-points">初值、单位元与归约树 · 分段摘要的充分性与等价类 · 两级分组与次序 · 相邻差分的消去与舍入 · 自适应算法的查询下界</p>

- 正文　[分块归约中的初值与结合律](../../book/courses/tensor-algebra/combine/summary.md)
- 正文　[怎样判断分段摘要是否足够](../../book/courses/tensor-algebra/combine/state.md)
- 正文　[两级分组能否合成一次归约](../../book/courses/tensor-algebra/combine/regroup.md)
- 正文　[相邻差分的消去与浮点反例](../../book/courses/tensor-algebra/combine/differences.md)
- 正文　[读取范围、值依赖与查询下界](../../book/courses/tensor-algebra/combine/queries.md)
- 阶段实践一　[分袋加权求和中的重复读取能否合并](../../book/courses/tensor-algebra/combine/bags.md)

</details>

<p id="topic-tensor-algebra-2" class="outline-topic"><span>线性映射与信息恢复</span><a href="#course-tensor-algebra">回到课首 ↑</a></p>

<details id="chapter-tensor-algebra-6" class="outline-chapter" data-keys="读取矩阵">
<summary><span>6</span><strong>读取矩阵与可辨识的信息</strong><small>正文</small></summary>
<p class="chapter-points">单点数组与矩阵的列 · 一张表丢掉了哪些变化 · 哪些读数可以同时出现 · 复合读取后的可辨识性 · 固定下标与依赖数据的选择</p>

- 正文　[读取的核与像](../../book/courses/tensor-algebra/linear/differences.md)
- 正文　[单点数组、基与线性映射的矩阵](../../book/courses/tensor-algebra/linear/columns.md)
- 正文　[复合读取后还能确定哪些量](../../book/courses/tensor-algebra/linear/recover.md)

</details>

<details id="chapter-tensor-algebra-7" class="outline-chapter" data-keys="对偶">
<summary><span>7</span><strong>线性泛函、对偶映射与换基</strong><small>正文</small></summary>
<p class="chapter-points">给各个读数打分 · 同源位置的系数为什么相加 · 两次读取按何种次序推回 · 观察不见的变化与读数约束 · 系数的换基</p>

- 正文　[线性泛函与对偶映射](../../book/courses/tensor-algebra/dual/coefficients.md)
- 正文　[复合映射的拉回与读数约束](../../book/courses/tensor-algebra/dual/constraints.md)
- 正文　[向量、矩阵与对偶系数的换基](../../book/courses/tensor-algebra/dual/basis.md)

</details>

<details id="chapter-tensor-algebra-8" class="outline-chapter" data-keys="读取伴随">
<summary><span>8</span><strong>数组空间的内积与伴随</strong><small>正文</small></summary>
<p class="chapter-points">点积与 Frobenius 配对 · 从观察系数到代表向量 · 加权误差怎样改变伴随 · 换基与改变内积 · 复数坐标中的共轭</p>

- 正文　[内积与线性泛函的代表向量](../../book/courses/tensor-algebra/adjoint/pairing.md)
- 正文　[伴随映射与加权内积](../../book/courses/tensor-algebra/adjoint/operator.md)
- 正文　[伴随的复合、正交与换基](../../book/courses/tensor-algebra/adjoint/composition.md)
- 正文　[复数内积与共轭转置](../../book/courses/tensor-algebra/adjoint/complex.md)

</details>

<details id="chapter-tensor-algebra-9" class="outline-chapter" data-keys="平均重建">
<summary><span>9</span><strong>重复读取的伴随与重建</strong><small>正文</small></summary>
<p class="chapter-points">由原像大小求读取矩阵的秩 · 复制、切片和重复索引的反向累加 · 覆盖次数与左逆 · 不一致的观测与最小二乘 · 投影到可实现的读数</p>

- 正文　[读取矩阵的秩与覆盖范围](../../book/courses/tensor-algebra/reconstruction/rank.md)
- 正文　[重复索引的伴随与左逆](../../book/courses/tensor-algebra/reconstruction/sum.md)
- 正文　[不一致读数的最小二乘重建](../../book/courses/tensor-algebra/reconstruction/fit.md)
- 正文　[正交投影与读取矩阵的广义逆](../../book/courses/tensor-algebra/reconstruction/project.md)
- 阶段实践二　[混合测量的伴随与最小二乘重建](../../book/courses/tensor-algebra/reconstruction/measurement.md)

</details>

<details id="chapter-tensor-algebra-10" class="outline-chapter" data-keys="fold、unfold、转置卷积">
<summary><span>10</span><strong>重叠窗口与卷积的转置</strong><small>正文</small></summary>
<p class="chapter-points">步长、膨胀和填充决定的窗口 · 窗口展开与重叠相加 · 漏采样时哪些输入无法恢复 · 互相关、卷积与核的方向 · 固定滤波器的转置与输出尺寸 · 当核与信号都能变化 · 一张二维核的两种算法</p>

- 正文　[窗口展开、零填充与覆盖次数](../../book/courses/tensor-algebra/windows/coverage.md)
- 正文　[窗口展开的伴随与重叠相加](../../book/courses/tensor-algebra/windows/fold.md)
- 正文　[互相关、卷积与核的方向](../../book/courses/tensor-algebra/windows/correlation.md)
- 正文　[转置卷积与输出尺寸](../../book/courses/tensor-algebra/windows/transpose.md)
- 正文　[信号与滤波核的双线性](../../book/courses/tensor-algebra/windows/bilinear.md)
- 正文　[可分离二维滤波与中间结果复用](../../book/courses/tensor-algebra/windows/separable.md)

</details>

<p id="topic-tensor-algebra-3" class="outline-topic"><span>多线性映射与张量积</span><a href="#course-tensor-algebra">回到课首 ↑</a></p>

<details id="chapter-tensor-algebra-11" class="outline-chapter" data-keys="多线性、张量积">
<summary><span>11</span><strong>从双线性映射构造张量积</strong><small>正文</small></summary>
<p class="chapter-points">从可变滤波器到分别线性 · 为什么拼接两个输入仍不够 · 用基向量对构造空间 · 线性延拓的存在与唯一性 · 泛性质怎样消除选基的影响 · 多个因子的张量积</p>

- 正文　[双线性计算与成对乘积](../../book/courses/tensor-algebra/product/pairs.md)
- 正文　[张量积的构造与泛性质](../../book/courses/tensor-algebra/product/universal.md)
- 正文　[张量积的换基、换序与结合](../../book/courses/tensor-algebra/product/canonical.md)

</details>

<details id="chapter-tensor-algebra-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>张量的坐标与自然收缩</strong><small>正文</small></summary>
<p class="chapter-points">从向量与线性泛函构造线性算子 · 对偶因子之间的配对 · 矩阵复合中的中间基如何消去 · 取迹、取对角和内积对坐标的要求 · 映射的张量积与 Kronecker 积</p>

- 正文　[向量与线性泛函怎样组成算子](../../book/courses/tensor-algebra/pair/operators.md)
- 正文　[自然配对与矩阵乘法的收缩](../../book/courses/tensor-algebra/pair/composition.md)
- 正文　[取对角线、取迹与双线性型的换基](../../book/courses/tensor-algebra/pair/trace.md)
- 正文　[映射的张量积与 Kronecker 积](../../book/courses/tensor-algebra/pair/kronecker.md)

</details>

<details id="chapter-tensor-algebra-13" class="outline-chapter" data-keys="张量秩">
<summary><span>13</span><strong>简单张量与分解的秩</strong><small>正文</small></summary>
<p class="chapter-points">一个外积能表示哪些数组 · 二阶张量的分解秩与矩阵秩 · 展开矩阵给出的秩下界 · 为什么一次矩阵分解还不够 · 可分离滤波器的两种求值 · 双线性算法的乘法次数</p>

- 正文　[二阶张量的分解秩与矩阵秩](../../book/courses/tensor-algebra/rank/matrix.md)
- 正文　[展开矩阵与 CP 秩的下界](../../book/courses/tensor-algebra/rank/unfold.md)
- 正文　[所有展开都只有秩二，为什么仍需三个简单项](../../book/courses/tensor-algebra/rank/border.md)
- 正文　[从二维核构造可分离滤波器](../../book/courses/tensor-algebra/rank/separate.md)
- 正文　[双线性算法的乘法下界](../../book/courses/tensor-algebra/rank/bilinear.md)
- 阶段实践三　[一次矩阵展开能证明张量的秩吗](../../book/courses/tensor-algebra/rank/certificate.md)

</details>

<p id="topic-tensor-algebra-4" class="outline-topic"><span>指标语言与收缩次序</span><a href="#course-tensor-algebra">回到课首 ↑</a></p>

<details id="chapter-tensor-algebra-14" class="outline-chapter" data-keys="einsum">
<summary><span>14</span><strong>从指标等式读懂 einsum</strong><small>正文</small></summary>
<p class="chapter-points">自由指标、约束指标与显式输出 · 共享批轴和跨批求和 · 同一操作数内的对角限制 · 省略号与跨操作数广播 · 空维、标量与输出排列</p>

- 正文　[einsum 的显式输出与有限求和](../../book/courses/tensor-algebra/indices/notation.md)
- 正文　[重复指标、对角选择与迹](../../book/courses/tensor-algebra/indices/diagonal.md)
- 正文　[批量矩阵乘法与跨批归约](../../book/courses/tensor-algebra/indices/batch.md)
- 正文　[PyTorch einsum 的广播、省略号与隐式输出](../../book/courses/tensor-algebra/indices/library.md)

</details>

<details id="chapter-tensor-algebra-15" class="outline-chapter" data-keys="收缩">
<summary><span>15</span><strong>收缩中的读取、累加与伴随</strong><small>正文</small></summary>
<p class="chapter-points">一次贡献的坐标和三个操作数的读映射 · 由输出映射区分并行轴与归约轴 · 在 Linalg 和循环中定位初值 · 固定其余因子求一个输入的伴随 · 对角嵌入和广播求和</p>

- 正文　[张量收缩的贡献域与索引映射](../../book/courses/tensor-algebra/contract/reads.md)
- 正文　[从 Linalg 收缩到带初值的循环](../../book/courses/tensor-algebra/contract/loops.md)
- 正文　[固定两个因子，推导第三个因子的伴随](../../book/courses/tensor-algebra/contract/pullback.md)
- 正文　[对角嵌入、广播求和与重复输入](../../book/courses/tensor-algebra/contract/repeat.md)

</details>

<details id="chapter-tensor-algebra-16" class="outline-chapter" data-keys="变量消元">
<summary><span>16</span><strong>多因子收缩与指标消去</strong><small>正文</small></summary>
<p class="chapter-points">中间结果要保留哪些指标 · 第三个因子仍要用的下标 · 分配律与局部消去的证明 · 矩阵链的动态规划与计算树 · 共享指标的分布与稀疏基数估计 · 多返回值和共享中间结果</p>

- 正文　[过早求和会丢掉哪些权重信息](../../book/courses/tensor-algebra/eliminate/loss.md)
- 正文　[因子的外部依赖与局部消元](../../book/courses/tensor-algebra/eliminate/boundary.md)
- 正文　[矩阵链的括号、乘法次数与中间表](../../book/courses/tensor-algebra/eliminate/chain.md)
- 正文　[Galley 中的变量消元与稀疏表达式改写](../../book/courses/tensor-algebra/eliminate/galley.md)
- 选讲　[从共享指标的分布估计稀疏中间结果](../../book/courses/tensor-algebra/eliminate/estimate.md)

</details>

<p id="topic-tensor-algebra-5" class="outline-topic"><span>改变代数与计算条件</span><a href="#course-tensor-algebra">回到课首 ↑</a></p>

<details id="chapter-tensor-algebra-17" class="outline-chapter" data-keys="半环">
<summary><span>17</span><strong>半环上的矩阵乘法</strong><small>正文</small></summary>
<p class="chapter-points">和积、布尔可达性与最短路 · 两个单位元与零的吸收律 · 从两段路径到固定长度的路径 · 矩阵乘法结合律的逐项证明 · 重复路径与幂等性</p>

- 正文　[固定步数的路径计数、可达性与最小代价](../../book/courses/tensor-algebra/semiring/walks.md)
- 正文　[半环的两种运算与两个单位元](../../book/courses/tensor-algebra/semiring/laws.md)
- 正文　[半环矩阵乘法结合律的逐项证明](../../book/courses/tensor-algebra/semiring/associative.md)
- 正文　[矩阵幂与恰好 k 步的游走](../../book/courses/tensor-algebra/semiring/powers.md)

</details>

<details id="chapter-tensor-algebra-18" class="outline-chapter" data-keys="稀疏支撑">
<summary><span>18</span><strong>缺省值、稀疏支撑与混合归约</strong><small>正文</small></summary>
<p class="chapter-points">跳过缺省项需要的等式 · 候选支撑与抵消后的实际支撑 · 重复项何时能合并 · 求和与取最大值的次序 · 浮点零、无穷与重排的反例</p>

- 正文　[非零支撑、候选位置与数值抵消](../../book/courses/tensor-algebra/support/pattern.md)
- 正文　[非零缺省值与重复坐标的解码](../../book/courses/tensor-algebra/support/records.md)
- 正文　[浮点零何时可以从乘积与归约中省略](../../book/courses/tensor-algebra/support/exceptional.md)
- 正文　[求和与最大值的交换条件](../../book/courses/tensor-algebra/support/mixed.md)
- 阶段实践四　[稀疏计算的合法性与代价](../../book/courses/tensor-algebra/support/practice.md)

</details>

<details id="chapter-tensor-algebra-19" class="outline-chapter" data-keys="图拉普拉斯">
<summary><span>19</span><strong>从图上的差分到拉普拉斯算子</strong><small>正文</small></summary>
<p class="chapter-points">端点读取与关联矩阵 · 由伴随把边上的量送回顶点 · 能量恒等式与连通分量 · 多通道信号的两种收缩次序 · 改变边的方向、权重或可见输出</p>

- 正文　[图上的差分、关联矩阵与读数一致性](../../book/courses/tensor-algebra/signals/differences.md)
- 正文　[差分的伴随与图拉普拉斯的逐点计算](../../book/courses/tensor-algebra/signals/divergence.md)
- 正文　[能量恒等式、半正定性与拉普拉斯的核](../../book/courses/tensor-algebra/signals/energy.md)
- 正文　[多通道图信号的收缩次序与可见输出](../../book/courses/tensor-algebra/signals/channels.md)
- 正文　[课程总结 · 一张窗口表可以省到什么程度](../../book/courses/tensor-algebra/signals/synthesis.md)
- 阶段实践五　[多通道时延相关的实现与验证](../../book/courses/tensor-algebra/signals/project.md)

</details>

</details>

<details id="course-numerical-analysis" class="outline-course" data-keys="舍入、浮点语义、误差分析、数值稳定性、误差传播、ULP">
<summary>浮点计算与数值分析 <small>· 8 章</small></summary>

舍入、条件与稳定性、误差界、归约、数学近似、重写的数值约束和可复现性

<p id="topic-numerical-analysis-1" class="outline-topic"><span>机器数与误差传播</span></p>

<details id="chapter-numerical-analysis-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>浮点数能表示什么</strong><small>规划中</small></summary>
<p class="chapter-points">编码、间距与舍入 · 次正规数、溢出和特殊值 · 一次基本运算的误差模型</p>

</details>

<details id="chapter-numerical-analysis-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>问题的条件与算法的稳定性</strong><small>规划中</small></summary>
<p class="chapter-points">向量和矩阵范数 · 条件数 · 前向与后向误差 · 消去现象</p>

</details>

<details id="chapter-numerical-analysis-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从舍入误差推导点积的误差界</strong><small>规划中</small></summary>
<p class="chapter-points">在明确的正规数与舍入假设下组合相对误差 · 逐步推一个点积的前向误差界 · 严重消去时改看绝对误差 · 下溢和溢出为何需要另算</p>

</details>

<p id="topic-numerical-analysis-2" class="outline-topic"><span>求和、归约与非线性函数</span></p>

<details id="chapter-numerical-analysis-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>求和、点积与归约树</strong><small>规划中</small></summary>
<p class="chapter-points">固定长度和输入，分别画出顺序、成对与融合乘加的舍入点 · 逐项误差传播 · 点积的乘积精度与累加精度 · 同一组数在不同树形下的舍入差异</p>

</details>

<details id="chapter-numerical-analysis-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>并行求和与确定性</strong><small>规划中</small></summary>
<p class="chapter-points">从分区、树深和线程完成次序解释结果变化 · 补偿求和与宽累加的保证范围 · 固定归约树时的可复现性 · 改变设备数量后再检查</p>

</details>

<details id="chapter-numerical-analysis-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>非线性函数的稳定计算</strong><small>规划中</small></summary>
<p class="chapter-points">近似与有效区间 · 指数和对数 · 稳定 Softmax 与在线更新 · 数学库和编译选项</p>

</details>

<p id="topic-numerical-analysis-3" class="outline-topic"><span>算术变换与数值检验</span></p>

<details id="chapter-numerical-analysis-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>浮点语义允许哪些算术变换</strong><small>规划中</small></summary>
<p class="chapter-points">有符号零、NaN 与例外行为 · 乘加收缩和重新结合 · 近似函数的有效域 · 从源程序的约定追到目标运算</p>

</details>

<details id="chapter-numerical-analysis-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>数值结论怎样验证</strong><small>规划中</small></summary>
<p class="chapter-points">高精度参考 · ULP 与相对、绝对误差 · 极端输入 · 算子误差与最终模型指标</p>

</details>

</details>

<details id="course-quantization" class="outline-course" data-keys="低精度、量化、Quantization、量化编译、混合精度、块缩放、校准">
<summary>混合精度与量化编译 <small>· 12 章</small></summary>

量化、校准、混合精度训练、尺度与累加、误差预算和精度分配。沿 PT2E 追一次真实的转换与执行

<p id="topic-quantization-1" class="outline-topic"><span>量化表示、校准与训练</span></p>

<details id="chapter-quantization-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>表示与量化器</strong><small>规划中</small></summary>
<p class="chapter-points">浮点、整数与块缩放 · 范围、分辨率和截断 · 尺度、零点和分组粒度</p>

</details>

<details id="chapter-quantization-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>校准与分布漂移</strong><small>规划中</small></summary>
<p class="chapter-points">对称和非对称范围 · 离群值、饱和与舍入 · 直方图阈值 · 校准集以外的误差</p>

</details>

<details id="chapter-quantization-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从推理校准到量化感知训练</strong><small>规划中</small></summary>
<p class="chapter-points">权重、激活与动态尺度 · 模拟量化与梯度估计 · 学到的尺度如何交给推理图 · 训练算术与部署舍入的差异</p>

</details>

<p id="topic-quantization-2" class="outline-topic"><span>低精度点积与累加</span></p>

<details id="chapter-quantization-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>低精度点积的完整推导</strong><small>规划中</small></summary>
<p class="chapter-points">整数点积与零点修正 · 偏置尺度 · 累加位宽 · 重缩放与饱和</p>

</details>

<details id="chapter-quantization-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>沿归约维变化的尺度</strong><small>可参阅</small></summary>
<p class="chapter-points">分组点积的尺度能否移到求和外 · 分段累加、重标定和溢出 · 块缩放元数据和尾组</p>

参阅　[低精度点积的缩放、截断与分段累加](../../notes/hardware/gpu/tensor_core/low_precision.md)

</details>

<p id="topic-quantization-3" class="outline-topic"><span>计算图中的精度与实现选择</span></p>

<details id="chapter-quantization-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>精度在计算图中传播</strong><small>规划中</small></summary>
<p class="chapter-points">量化与反量化操作 · 转置和拼接后的参数轴 · 融合与精度边界 · 不支持算子的回退</p>

</details>

<details id="chapter-quantization-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>低精度数据的打包、转换与指令</strong><small>规划中</small></summary>
<p class="chapter-points">打包与对齐 · 尺度元数据 · 乘法与累加指令 · 格式转换的时间和空间</p>

</details>

<details id="chapter-quantization-8" class="outline-chapter" data-keys="精度分配">
<summary><span>8</span><strong>全模型精度分配</strong><small>规划中</small></summary>
<p class="chapter-points">误差预算 · 各层敏感性 · 成本与硬件支持 · 统一精度、局部选择和联合搜索</p>

</details>

<p id="topic-quantization-4" class="outline-topic"><span>误差预算从哪里来</span></p>

<details id="chapter-quantization-9" class="outline-chapter" data-keys="fptuner">
<summary><span>9</span><strong>给表达式分配精度</strong><small>规划中</small></summary>
<p class="chapter-points">为同一段多项式列出候选格式和转换 · 在有限输入域手推误差与成本 · 对读 FPTuner 的约束精度调优</p>

</details>

<details id="chapter-quantization-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>样本上的精度与全域误差</strong><small>规划中</small></summary>
<p class="chapter-points">对照基于校准数据的分配、输入域误差界和训练后的指标 · 改变输入尾部与硬件支持 · 确定哪些约束仍然成立</p>

</details>

<p id="topic-quantization-5" class="outline-topic"><span>量化决策进入真实后端</span></p>

<details id="chapter-quantization-11" class="outline-chapter" data-keys="pt2e、torchao">
<summary><span>11</span><strong>PT2E 怎样插入观察点并校准模型</strong><small>规划中</small></summary>
<p class="chapter-points">以 torchao 的 PT2E 路线为例 · 从模型导出得到图 · 量化器标注与观察位置 · 校准样本如何改变参数 · 残差处的尺度冲突</p>

</details>

<details id="chapter-quantization-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>低精度计算真的发生了吗</strong><small>规划中</small></summary>
<p class="chapter-points">对照转换后的量化与反量化、后端识别的区域和实际算子 · 查权重打包、累加与写回 · 修改一条标注，定位第一次数值分叉或浮点回退</p>

</details>

</details>

## 2　语言与编译理论

<details id="course-programming-languages" class="outline-course" data-keys="PL、求值、类型系统、效果、程序等价、类型与效果、关系证明">
<summary>编程语言与程序语义 <small>· 9 章</small></summary>

求值与效果、类型推断与安全、终止性与关系参数性、程序等价、精化与表示独立性　[进入课程](../courses/programming-languages/index.md)

<p id="topic-programming-languages-1" class="outline-topic"><span>表达式、函数与操作语义</span></p>

<details id="chapter-programming-languages-1" class="outline-chapter" data-keys="求值上下文、推导树、发散、操作语义、大步语义、小步语义">
<summary><span>1</span><strong>表达式求值与大步、小步语义</strong><small>正文</small></summary>
<p class="chapter-points">语法树和数学对象 · 求值判断与推导树 · 大步和小步语义 · 终止、出错与发散 · 用求值上下文区分卡住与无限归约 · 对纯片段的终止结果证明两种语义一致</p>

- 导读　[程序语义与求值](../../book/courses/programming-languages/evaluation.md)
- 正文　[大步语义与求值推导树](../../book/courses/programming-languages/operational/judgments.md)
- 正文　[小步语义与求值上下文](../../book/courses/programming-languages/operational/steps.md)
- 正文　[值、错误、卡住与发散](../../book/courses/programming-languages/operational/outcomes.md)
- 正文　[大步与小步为什么得到同一个值](../../book/courses/programming-languages/operational/agreement.md)

</details>

<details id="chapter-programming-languages-2" class="outline-chapter" data-keys="避免捕获、自由变量、按值调用、递归绑定、闭包、词法作用域">
<summary><span>2</span><strong>名字绑定、环境与闭包</strong><small>正文</small></summary>
<p class="chapter-points">作用域与遮蔽 · 自由变量和代换 · 函数、环境与闭包 · 递归定义 · 避免变量捕获的代换与闭包求值的对照</p>

- 正文　[名字绑定、自由变量与避免捕获的代换](../../book/courses/programming-languages/functions/binding.md)
- 正文　[函数应用与按值调用](../../book/courses/programming-languages/functions/application.md)
- 正文　[词法作用域、环境与闭包](../../book/courses/programming-languages/functions/closures.md)
- 正文　[代换与环境的对应关系](../../book/courses/programming-languages/functions/readback.md)
- 正文　[递归绑定与无限归约](../../book/courses/programming-languages/functions/recursion.md)

</details>

<p id="topic-programming-languages-2" class="outline-topic"><span>可变存储与程序效果</span></p>

<details id="chapter-programming-languages-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>存储、引用与求值次序</strong><small>正文</small></summary>
<p class="chapter-points">引用值与可变名字 · 状态传递和赋值 · 分配时刻与状态共享 · 位置重命名与存储同构</p>

- 正文　[引用、别名与闭包里的位置](../../book/courses/programming-languages/storage/locations.md)
- 正文　[存储传递与从左到右的求值](../../book/courses/programming-languages/storage/sequence.md)
- 正文　[闭包的状态共享与引用的分配时机](../../book/courses/programming-languages/storage/sharing.md)
- 正文　[新鲜位置的分配与存储同构](../../book/courses/programming-languages/storage/fresh.md)

</details>

<details id="chapter-programming-languages-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>异常、控制与可观察效果</strong><small>正文</small></summary>
<p class="chapter-points">异常传播与事件轨迹 · 处理范围与栈展开 · 提前求值与发散 · 从读写依赖证明交换条件</p>

- 正文　[异常传播、存储与事件轨迹](../../book/courses/programming-languages/effects/exceptions.md)
- 正文　[求值上下文、控制栈与异常处理范围](../../book/courses/programming-languages/effects/frames.md)
- 正文　[提前求值、失败与发散](../../book/courses/programming-languages/effects/speculation.md)
- 正文　[两个计算何时可以交换次序](../../book/courses/programming-languages/effects/commute.md)

</details>

<p id="topic-programming-languages-3" class="outline-topic"><span>类型系统与类型安全</span></p>

<details id="chapter-programming-languages-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>类型判断与静态类型检查</strong><small>正文</small></summary>
<p class="chapter-points">类型环境与判断 · 函数与积类型的引入和消去 · 遮蔽 · 语法制导检查器的可靠性与完备性 · 双向类型检查中的综合和检查</p>

- 正文　[类型环境与类型判断](../../book/courses/programming-languages/checking/judgments.md)
- 正文　[函数与积类型的引入和消去](../../book/courses/programming-languages/checking/functions.md)
- 正文　[从类型规则到语法制导的检查器](../../book/courses/programming-languages/checking/algorithm.md)
- 正文　[双向类型检查中的综合与检查](../../book/courses/programming-languages/checking/bidirectional.md)

</details>

<details id="chapter-programming-languages-6" class="outline-chapter" data-keys="类型推断、主类型方案、值限制">
<summary><span>6</span><strong>类型推断、合一与多态泛化</strong><small>正文</small></summary>
<p class="chapter-points">从语法产生类型约束 · 合一、代换复合与出现检查 · let 多态的泛化与实例化 · 算法 W 与环境更新 · 单个闭定义的主类型方案 · 可变引用的反例与值限制</p>

- 正文　[无标注函数的类型约束](../../book/courses/programming-languages/inference/constraints.md)
- 正文　[类型代换、合一与最一般解](../../book/courses/programming-languages/inference/unification.md)
- 正文　[let 多态、类型方案与实例化](../../book/courses/programming-languages/inference/schemes.md)
- 正文　[算法 W 与类型环境的更新](../../book/courses/programming-languages/inference/algorithm-w.md)
- 正文　[主类型方案与 let 绑定的推导](../../book/courses/programming-languages/inference/principal.md)
- 正文　[多态引用与值限制](../../book/courses/programming-languages/inference/value-restriction.md)

</details>

<details id="chapter-programming-languages-7" class="outline-chapter" data-keys="类型安全、逻辑谓词、关系参数性、自由定理">
<summary><span>7</span><strong>类型安全与纯函数的性质</strong><small>正文</small></summary>
<p class="chapter-points">典范形式与进展 · 弱化与闭值代换引理 · 保持与多步类型安全 · 错误的应用规则 · 逻辑谓词与纯语言的终止性 · 关系参数性与自由定理 · 存储相容性和分配时的扩展 · 一般递归与终止性</p>

- 正文　[典范形式与进展定理](../../book/courses/programming-languages/safety/progress.md)
- 正文　[类型环境的弱化与代换引理](../../book/courses/programming-languages/safety/substitution.md)
- 正文　[保持定理与多步类型安全](../../book/courses/programming-languages/safety/preservation.md)
- 正文　[用逻辑谓词证明纯语言的终止性](../../book/courses/programming-languages/safety/termination.md)
- 正文　[关系参数性与多态函数的行为](../../book/courses/programming-languages/safety/parametricity.md)
- 正文　[位置、存储类型与相容性](../../book/courses/programming-languages/safety/store-typing.md)
- 正文　[分配、存储扩展与带状态的保持定理](../../book/courses/programming-languages/safety/state-safety.md)
- 正文　[一般递归、终止与类型安全的边界](../../book/courses/programming-languages/safety/recursion.md)

</details>

<p id="topic-programming-languages-4" class="outline-topic"><span>程序等价与精化</span></p>

<details id="chapter-programming-languages-8" class="outline-chapter" data-keys="上下文等价">
<summary><span>8</span><strong>上下文等价与程序精化</strong><small>正文</small></summary>
<p class="chapter-points">数组别名与区分上下文 · 上下文等价和同余性 · 行为集合与精化方向 · 发散、规定的失败与未定义行为 · 分支外提的充分条件与具体程序的最弱前提</p>

- 正文　[数组别名与区分上下文](../../book/courses/programming-languages/equivalence/observers.md)
- 正文　[上下文等价与表达式替换](../../book/courses/programming-languages/equivalence/contexts.md)
- 正文　[非确定性、行为集合与程序精化](../../book/courses/programming-languages/equivalence/refinement.md)
- 正文　[发散、规定的失败与未定义行为](../../book/courses/programming-languages/equivalence/outcomes.md)
- 正文　[把计算移出分支的等价证明](../../book/courses/programming-languages/equivalence/motion.md)

</details>

<details id="chapter-programming-languages-9" class="outline-chapter" data-keys="强双模拟、表示独立性">
<summary><span>9</span><strong>用模拟关系证明两种实现等价</strong><small>正文</small></summary>
<p class="chapter-points">表示独立性与关系不变量 · 分阶段的模拟关系 · 零步匹配与良基下降 · 终态匹配与完整行为包含 · 正反向模拟与 CompCert · 轨迹等价、最大模拟与强双模拟 · 客户端组合与回调重入 · 多实例工厂的表示独立性</p>

- 正文　[表示独立性与计数器的状态关系](../../book/courses/programming-languages/simulation/representation.md)
- 正文　[一步对多步的模拟与中间状态](../../book/courses/programming-languages/simulation/matching.md)
- 正文　[零步匹配、无限执行与良基下降](../../book/courses/programming-languages/simulation/progress.md)
- 正文　[模拟方向与完整行为的包含关系](../../book/courses/programming-languages/simulation/directions.md)
- 正文　[轨迹相等、相互模拟与强双模拟](../../book/courses/programming-languages/simulation/bisimulation.md)
- 正文　[封装下的可替换性与回调重入](../../book/courses/programming-languages/simulation/clients.md)
- 正文　[计数器工厂的表示独立性与状态共享](../../book/courses/programming-languages/simulation/factories.md)

</details>

</details>

<details id="course-programming-models" class="outline-course" data-keys="DSL、分阶段、SPMD、Halide、Exo、分阶段计算、语言嵌入、语义保持">
<summary>编程模型与专用语言设计 <small>· 7 章</small></summary>

数组与数据流、并行抽象、宿主嵌入与分阶段求值、类型与效果、算法与调度、显式数据流、语言原型

<p id="topic-programming-models-1" class="outline-topic"><span>数组、数据流与并行程序</span></p>

<details id="chapter-programming-models-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>数组、循环与数据流</strong><small>规划中</small></summary>
<p class="chapter-points">数组表达式的整体含义 · 循环中的更新次序 · 节点和数据依赖 · 同一算法的表达成本</p>

</details>

<details id="chapter-programming-models-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>并行程序的抽象</strong><small>可参阅</small></summary>
<p class="chapter-points">SPMD 的实例和通信 · 块值与分块计算 · 显式线程和存储 · 参与范围及可移植性</p>

参阅　[DSL 与编程模型的设计](../../notes/compile/triton/design/programming_models.md)

</details>

<p id="topic-programming-models-2" class="outline-topic"><span>语言嵌入与静态约束</span></p>

<details id="chapter-programming-models-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>语言嵌入与分阶段计算</strong><small>规划中</small></summary>
<p class="chapter-points">独立语法和宿主语言 · 立即执行和构造程序 · 编译期常量与运行期值 · 源位置和错误反馈</p>

</details>

<details id="chapter-programming-models-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>用类型表达形状、别名与并行约束</strong><small>规划中</small></summary>
<p class="chapter-points">维度变量与约束 · 只读视图、可写区域和别名 · 并行参与条件 · 把拒绝、动态检查和放宽语义分别做成明确的语言选择</p>

</details>

<p id="topic-programming-models-3" class="outline-topic"><span>从调度接口到 DSL 实现</span></p>

<details id="chapter-programming-models-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>算法与调度的分离</strong><small>规划中</small></summary>
<p class="chapter-points">Halide 的生产与消费 · TensorIR 的计算块 · Triton 的块程序 · Exo 的变换前提 · 对照 TileLang 的显式搬运和 CuTe 的指令分工</p>

</details>

<details id="chapter-programming-models-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>可组合的语言扩展</strong><small>规划中</small></summary>
<p class="chapter-points">自定义操作的形状规则、求值与副作用 · 变换组合时的作用域与卫生性 · 解释器和编译器共享哪些约定</p>

</details>

<details id="chapter-programming-models-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>为一门小语言实现解释器和 MLIR 前端</strong><small>规划中</small></summary>
<p class="chapter-points">规定类型和求值 · 写解释器 · 生成 MLIR · 用反例检查缺失的语义 · 比较两个目标上的表达能力</p>

</details>

</details>

<details id="course-traditional-compiler" class="outline-course" data-keys="传统编译器、编译原理、前端、语法、传统编译、垃圾回收">
<summary>传统编译原理 <small>· 27 章</small></summary>

由一门小语言走完前端、控制流、SSA 构造、优化、机器代码与链接，选读闭包、回收、异常和协程　[进入课程](../courses/traditional-compiler/index.md)

<nav class="topic-jumps" aria-label="传统编译原理的专题"><a href="#topic-traditional-compiler-1">从文本到有类型的树</a><a href="#topic-traditional-compiler-2">从结构化程序到控制流</a><a href="#topic-traditional-compiler-3">由路径事实构造 SSA</a><a href="#topic-traditional-compiler-4">一项优化如何成立</a><a href="#topic-traditional-compiler-5">函数、机器与程序交付</a><a href="#topic-traditional-compiler-6">高级语言实现选读</a></nav>

<p id="topic-traditional-compiler-1" class="outline-topic"><span>从文本到有类型的树</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从源文件到可调用函数</strong><small>正文</small></summary>
<p class="chapter-points">一次调用与一次编译 · 从文本、树和控制流看到目标文件与宿主 · 约定整数、求值次序、调用与错误 · 逐步解释一个函数，记录返回值和发生过的事件 · 在哪一层第一次看得出错了</p>

- 正文　[从源文件到可调用函数](../../book/courses/traditional-compiler/frontend/source-to-function.md)

</details>

<details id="chapter-traditional-compiler-2" class="outline-chapter" data-keys="词法">
<summary><span>2</span><strong>词法分析与自动机</strong><small>正文</small></summary>
<p class="chapter-points">输入字符、记号和源范围 · 从正则式构造 ε-NFA · 闭包与子集构造，证明一个状态集合代表哪些前缀 · DFA 等价状态与压缩 · 最长接受前缀、规则优先级与回退 · 从关键字前缀和无效字符定位错误</p>

- 正文　[从源文件到记号流](../../book/courses/traditional-compiler/frontend/tokens.md)
- 正文　[从正则表达式构造自动机](../../book/courses/traditional-compiler/frontend/automata.md)
- 正文　[最长匹配与回退](../../book/courses/traditional-compiler/frontend/scanner.md)

</details>

<details id="chapter-traditional-compiler-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>自顶向下语法分析</strong><small>正文</small></summary>
<p class="chapter-points">文法、歧义与语法树 · 可空、FIRST、FOLLOW 和预测表 · 递归下降处理声明与语句 · 表达式优先级、Pratt 与结合性 · 消左递归后为何要恢复左结合 · 用源范围构造 AST、恢复到下一条语句</p>

- 正文　[文法与预测分析](../../book/courses/traditional-compiler/frontend/prediction.md)
- 正文　[用递归下降构造语法树](../../book/courses/traditional-compiler/frontend/descent.md)
- 正文　[表达式的优先级、结合性与 Pratt 分析](../../book/courses/traditional-compiler/frontend/binding-power.md)
- 正文　[递归下降分析中的错误诊断与恢复](../../book/courses/traditional-compiler/frontend/diagnostics.md)

</details>

<details id="chapter-traditional-compiler-4" class="outline-chapter" data-keys="lr(1)">
<summary><span>4</span><strong>自底向上语法分析</strong><small>正文</small></summary>
<p class="chapter-points">从最右推导的逆过程到可行前缀 · 项目闭包、转移、有效项目的双向证明、状态栈与归约动作 · 手造 ACTION 与 GOTO · LR(0)、SLR、规范 LR(1) 与 LALR 的信息差别 · 判断冲突来自文法、前看还是状态合并 · 比较出错点与恢复</p>

- 正文　[从最右推导到移入与归约](../../book/courses/traditional-compiler/frontend/handles.md)
- 正文　[亲手构造一张 LR 分析表](../../book/courses/traditional-compiler/frontend/lr-table.md)
- 正文　[LR 自动机为什么认得可行前缀](../../book/courses/traditional-compiler/frontend/viable-prefix.md)
- 正文　[LR 分析表中的冲突从哪里来](../../book/courses/traditional-compiler/frontend/lookahead.md)
- 正文　[LR 分析栈上的错误与恢复](../../book/courses/traditional-compiler/frontend/lr-errors.md)

</details>

<details id="chapter-traditional-compiler-5" class="outline-chapter" data-keys="名字解析">
<summary><span>5</span><strong>名字解析与类型检查</strong><small>正文</small></summary>
<p class="chapter-points">符号表、声明身份、遮蔽、块退出和递归签名 · 可赋值位置和读取值 · 自底向上推类型、按上下文检查参数和返回 · 严格布尔、隐式转换和重载候选 · 未初始化路径与缺失返回 · 有类型的树、解释执行和精确报错</p>

- 正文　[从名字绑定到带类型的语法树](../../book/courses/traditional-compiler/frontend/names-and-types.md)
- 正文　[还没读到函数体，怎样检查调用](../../book/courses/traditional-compiler/frontend/function-signatures.md)
- 正文　[把类型规则写成检查器](../../book/courses/traditional-compiler/frontend/typing.md)
- 正文　[赋值左边需要一个位置](../../book/courses/traditional-compiler/frontend/places.md)
- 正文　[转换与重载怎样一起决定调用](../../book/courses/traditional-compiler/frontend/conversions.md)
- 正文　[缺失返回与确定赋值分析](../../book/courses/traditional-compiler/frontend/fallthrough.md)

</details>

<p id="topic-traditional-compiler-2" class="outline-topic"><span>从结构化程序到控制流</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-6" class="outline-chapter" data-keys="cfg">
<summary><span>6</span><strong>表达式与控制流翻译</strong><small>正文</small></summary>
<p class="chapter-points">栈式求值与三地址码 · 临时量和求值顺序 · 条件的值与跳转两种译法 · 短路与回填 · 基本块、终结指令、后继、可达性 · 循环、break、continue、提前返回及两侧都结束 · 多实参的求值和返回位置 · 函数内控制流、调用图与调用栈 · 写出并解释执行普通 CFG</p>

- 正文　[从表达式到控制流图](../../book/courses/traditional-compiler/control-flow/expressions.md)
- 正文　[从语法树构造控制流图](../../book/courses/traditional-compiler/control-flow/from-tree.md)
- 正文　[函数调用怎样接回原来的基本块](../../book/courses/traditional-compiler/control-flow/calls.md)

</details>

<details id="chapter-traditional-compiler-7" class="outline-chapter" data-keys="ssa">
<summary><span>7</span><strong>沿路径读懂 SSA</strong><small>正文</small></summary>
<p class="chapter-points">普通图的到达定义和 SSA 的定义使用关系 · φ 的入边与块参数 · 图上路径、支配与结构正确的错译 · 多个合流点与提前返回 · 静态依赖环、动态取值、并行传值与 break 出口 · 读 LLVM 的两条循环 φ</p>

- 正文　[从可变变量到静态单赋值](../../book/courses/traditional-compiler/control-flow/ssa.md)
- 正文　[支配关系与 SSA 值的可用性](../../book/courses/traditional-compiler/control-flow/dominance.md)
- 正文　[循环中的静态单赋值](../../book/courses/traditional-compiler/control-flow/loop-ssa.md)

</details>

<details id="chapter-traditional-compiler-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>数组、地址与可变存储</strong><small>正文</small></summary>
<p class="chapter-points">变量的值和位置 · 数组参数的基址、长度与元素宽度 · 从多维下标到偏移、对齐与边界检查 · 同一地址可读到两个不同值 · 形参指向同一片数据时的读写顺序 · 地址被传走后哪些对象还可用 · 以读写位置关系解释保留、消除或转发读取</p>

- 正文　[数组视图与别名](../../book/courses/traditional-compiler/storage/views.md)
- 正文　[从下标到字节地址](../../book/courses/traditional-compiler/storage/address.md)
- 正文　[翻译一次数组赋值](../../book/courses/traditional-compiler/storage/store.md)
- 正文　[第二次读取何时可以省掉](../../book/courses/traditional-compiler/storage/loads.md)
- 阶段实践一　[从源文件到可执行的控制流图](../../book/courses/traditional-compiler/project/first-compiler.md)

</details>

<p id="topic-traditional-compiler-3" class="outline-topic"><span>由路径事实构造 SSA</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-9" class="outline-chapter" data-keys="活跃性、到达定义、工作队列">
<summary><span>9</span><strong>数据流方程与迭代求解</strong><small>正文</small></summary>
<p class="chapter-points"><b>定义沿路径到达</b>　从 mark 的一次读取反查所有可能的定义 · 每个块生成的定义与覆盖的旧定义（gen、kill） · 合成块传递函数 · 入口、空块与不可达块</p>
<p class="chapter-points"><b>逆向求活跃变量</b>　先于本块首次赋值的读取 · use 与 def 的区别 · 沿后继求活出和活入 · 回边使哪一项重新入队</p>
<p class="chapter-points"><b>求解与证明</b>　有一路可能与每路必然 · 并、交与边界初值 · 由单调性和有限高度证明迭代终止 · 用不同队列次序重算</p>

- 正文　[到达定义与块传递函数](../../book/courses/traditional-compiler/construction/reaching.md)
- 正文　[活跃变量与逆向数据流](../../book/courses/traditional-compiler/construction/liveness.md)
- 正文　[工作队列与不动点](../../book/courses/traditional-compiler/construction/fixed-point.md)

</details>

<details id="chapter-traditional-compiler-10" class="outline-chapter" data-keys="支配边界、支配树">
<summary><span>10</span><strong>支配树与支配边界</strong><small>正文</small></summary>
<p class="chapter-points"><b>从路径到树</b>　可达块的支配集合与直接支配 · 沿树查询与块内指令次序 · 删除一个块后验证支配关系</p>
<p class="chapter-points"><b>从树到边界</b>　沿合流点的前驱回溯 · 循环头为何可能属于自己的边界 · 自然循环和多入口循环</p>

- 正文　[从路径交集到支配树](../../book/courses/traditional-compiler/construction/dominators.md)
- 正文　[支配边界与循环回边](../../book/courses/traditional-compiler/construction/frontier.md)

参阅　[支配的直觉](../../book/courses/traditional-compiler/control-flow/dominance.md#dominator)

</details>

<details id="chapter-traditional-compiler-11" class="outline-chapter" data-keys="ssa 构造、裁剪 ssa、迭代支配边界">
<summary><span>11</span><strong>基于支配边界的 SSA 构造</strong><small>正文</small></summary>
<p class="chapter-points"><b>放置 φ</b>　按声明身份收集定义块 · 迭代支配边界 · 合流产生新定义时为何再查一次</p>
<p class="chapter-points"><b>裁剪</b>　用第 9 章的原变量活入集合省去无用的 φ · 增加一个使用者后重新构造</p>
<p class="chapter-points"><b>重命名与验证</b>　沿支配树压栈与恢复 · 填写后继参数 · 作用域、未初始化路径与 SSA 验证器</p>

- 正文　[迭代支配边界与 φ 的放置](../../book/courses/traditional-compiler/construction/placement.md)
- 正文　[沿支配树重命名](../../book/courses/traditional-compiler/construction/rename.md)
- 正文　[SSA 验证器与一处合法的错译](../../book/courses/traditional-compiler/construction/verify.md)

</details>

<details id="chapter-traditional-compiler-12" class="outline-chapter" data-keys="沿边活跃性">
<summary><span>12</span><strong>φ 的沿边使用与 SSA 活跃性</strong><small>正文</small></summary>
<p class="chapter-points"><b>把使用放在边上</b>　原变量活入与改名后的值活跃 · 为什么同一 φ 的两个输入分别在不同入边上使用 · 块头定义与沿边使用的传递方程</p>
<p class="chapter-points"><b>在循环上核对</b>　循环回传与临界边 · 对照显式跳转实参与块参数 · 为退出 SSA 的并行复制标出位置</p>

- 正文　[φ 的沿边使用与 SSA 活跃性](../../book/courses/traditional-compiler/construction/edge-live.md)
- 正文　[临界边与并行复制](../../book/courses/traditional-compiler/construction/copies.md)

</details>

<details id="chapter-traditional-compiler-13" class="outline-chapter" data-keys="封闭基本块">
<summary><span>13</span><strong>按需构造 SSA 与局部变量提升</strong><small>正文</small></summary>
<p class="chapter-points"><b>按需构造</b>　已知前驱时递归查定义并缓存 · 未接好的回边、临时 φ 与封闭基本块 · 平凡 φ 消解与使用者更新 · 对照先建 CFG 再改名</p>
<p class="chapter-points"><b>从内存提升</b>　辨认可提升的栈槽 · 将读写替换成 SSA 使用与定义 · 地址逃逸、不可提升对象与仍留在内存的数组</p>

- 正文　[按需构造 SSA 与封闭基本块](../../book/courses/traditional-compiler/construction/sealed.md)
- 正文　[从栈槽到 SSA 值的局部变量提升](../../book/courses/traditional-compiler/construction/promotion.md)

参阅　[局部变量提升](../../book/courses/traditional-compiler/control-flow/loop-ssa.md#mem2reg)

</details>

<p id="topic-traditional-compiler-4" class="outline-topic"><span>一项优化如何成立</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-14" class="outline-chapter" data-keys="常量传播、公共子表达式消除、死代码消除、条件常量传播、cse、dce、不可达块">
<summary><span>14</span><strong>常量传播、公共子表达式消除与死代码消除</strong><small>正文</small></summary>
<p class="chapter-points"><b>常量折叠与传播</b>　折叠一次运算 · 检查目标整数的范围 · 沿使用关系传播</p>
<p class="chapter-points"><b>条件成为常量</b>　值与可执行边怎样互相影响 · 区分暂时未知和已经证明不可行</p>
<p class="chapter-points"><b>删除不可达块</b>　简化分支 · 按入边修复 φ 和使用关系 · 还有其他前驱的合流块</p>
<p class="chapter-points"><b>公共子表达式</b>　沿支配树找可复用结果 · 合流处有等值结果却无可用定义</p>
<p class="chapter-points"><b>死代码消除</b>　无使用者的结果与可观察效果 · 出错与不终止的计算 · 删除一条指令后重新检查其输入</p>
<p class="chapter-points"><b>几种优化如何相互促进</b>　按顺序回看传播、删边和清理 · 规范化带来的下一次机会</p>

- 正文　[常量折叠与常量传播](../../book/courses/traditional-compiler/optimization/constants.md)
- 正文　[条件常量传播与可执行边](../../book/courses/traditional-compiler/optimization/conditional.md)
- 正文　[分支简化、不可达块与 φ 修复](../../book/courses/traditional-compiler/optimization/prune.md)
- 正文　[公共子表达式消除与支配关系](../../book/courses/traditional-compiler/optimization/cse.md)
- 正文　[死代码消除与可观察行为](../../book/courses/traditional-compiler/optimization/dead.md)

</details>

<details id="chapter-traditional-compiler-15" class="outline-chapter" data-keys="存储转发、死存储消除、dse、调用摘要、memoryssa">
<summary><span>15</span><strong>从地址关系到内存优化</strong><small>正文</small></summary>
<p class="chapter-points"><b>读与写的关系</b>　重复读取与存储转发 · 部分覆盖、别名与数组参数重叠</p>
<p class="chapter-points"><b>最后一次可见写入</b>　死存储消除 · 调用者、提前退出和未知调用可能读到的值</p>
<p class="chapter-points"><b>越过函数边界</b>　调用摘要与内联分别提供什么 · 跨过程常量的边界</p>
<p class="chapter-points"><b>跨块内存优化</b>　MemoryPhi 合流 · 结合别名信息追查可能影响读取的写入</p>

- 正文　[重复读取、存储转发与别名](../../book/courses/traditional-compiler/optimization/forwarding.md)
- 正文　[死存储消除与写入的可见性](../../book/courses/traditional-compiler/optimization/stores.md)
- 正文　[调用摘要、内联与跨过程常量](../../book/courses/traditional-compiler/optimization/summaries.md)
- 正文　[跨基本块的内存优化与 MemorySSA](../../book/courses/traditional-compiler/optimization/memory-ssa.md)

</details>

<details id="chapter-traditional-compiler-16" class="outline-chapter" data-keys="自然循环、licm、循环不变量外提、循环交换、标量收尾、依赖距离、循环分块">
<summary><span>16</span><strong>从循环依赖到向量化</strong><small>正文</small></summary>
<p class="chapter-points"><b>循环结构与外提</b>　循环头、回边、前置块与归纳变量 · 零次迭代与可能失败的运算</p>
<p class="chapter-points"><b>改变迭代顺序</b>　从下标推依赖方向和距离 · 交换与分块的合法性</p>
<p class="chapter-points"><b>分块与数据复用</b>　部分和的寿命 · 尾块、容量与搬运量</p>
<p class="chapter-points"><b>从标量到向量</b>　展开、向量主体与标量收尾 · 运行时别名检查 · 浮点归约何时破坏原承诺</p>

- 正文　[自然循环与循环不变量外提](../../book/courses/traditional-compiler/optimization/licm.md)
- 正文　[从下标等式到循环依赖、交换与分块](../../book/courses/traditional-compiler/optimization/dependences.md)
- 正文　[循环分块与数据复用](../../book/courses/traditional-compiler/optimization/tiling.md)
- 正文　[循环向量化、运行时检查与标量收尾](../../book/courses/traditional-compiler/optimization/vectorization.md)

</details>

<details id="chapter-traditional-compiler-17" class="outline-chapter" data-keys="分析失效、过期的支配树、编译预算、错误编译、差分测试、用例缩减、优化收益">
<summary><span>17</span><strong>优化次序与错误定位</strong><small>正文</small></summary>
<p class="chapter-points"><b>组合优化</b>　优化次序与不动点 · 编译预算 · 分析失效与过期的支配树</p>
<p class="chapter-points"><b>定位与缩减</b>　差分测试 · 越界和溢出前的事件 · 定位首次分歧 · 缩减失败用例、修复与回归</p>
<p class="chapter-points"><b>收益与代价</b>　静态规模、动态次数与机器运行时间 · 编译成本的摊销</p>

- 正文　[优化次序、不动点与编译预算](../../book/courses/traditional-compiler/optimization/ordering.md)
- 正文　[分析失效与过期的支配树](../../book/courses/traditional-compiler/optimization/invalidation.md)
- 正文　[错误编译的定位与差分测试](../../book/courses/traditional-compiler/optimization/diagnosis.md)
- 正文　[从一次错译缩减到可复现的反例](../../book/courses/traditional-compiler/optimization/reduction.md)
- 正文　[优化究竟节省了什么](../../book/courses/traditional-compiler/optimization/cost.md)
- 阶段实践二　[给编译器增加一项优化](../../book/courses/traditional-compiler/project/optimizer.md)

</details>

<p id="topic-traditional-compiler-5" class="outline-topic"><span>函数、机器与程序交付</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-18" class="outline-chapter" data-keys="调用约定、活动记录、栈对齐、system v">
<summary><span>18</span><strong>过程调用与运行环境</strong><small>正文</small></summary>
<p class="chapter-points">参数求值、按值与传引用 · 调用栈、递归、局部对象与逃逸 · 选定机器和调用约定 · 参数、返回、保留位置与调用破坏集 · 栈对齐与嵌套调用 · 手写一个可由 C 调用的函数</p>

- 正文　[一次函数调用需要保存什么](../../book/courses/traditional-compiler/backend/calls.md)
- 正文　[System V AMD64 调用约定](../../book/courses/traditional-compiler/backend/abi.md)
- 正文　[手写一个能由 C 调用的函数](../../book/courses/traditional-compiler/backend/hand.md)

</details>

<details id="chapter-traditional-compiler-19" class="outline-chapter" data-keys="指令选择、树覆盖、局部调度">
<summary><span>19</span><strong>指令选择与局部调度</strong><small>正文</small></summary>
<p class="chapter-points">小目标的机器操作、寻址与立即数 · 以结果位置为状态做树覆盖动态规划 · 两处共享的子表达式使哪一步失去最优性 · 目标约束、真实依赖、错误检查的先后与寄存器压力 · 用全栈槽版本作参照</p>

- 正文　[从 SSA 到机器操作](../../book/courses/traditional-compiler/backend/selection.md)
- 正文　[指令树覆盖的动态规划](../../book/courses/traditional-compiler/backend/cover.md)
- 正文　[基本块内的指令调度](../../book/courses/traditional-compiler/backend/schedule.md)

</details>

<details id="chapter-traditional-compiler-20" class="outline-chapter" data-keys="并行复制、退出 ssa、拆分临界边、复制环">
<summary><span>20</span><strong>退出 SSA 与并行复制</strong><small>正文</small></summary>
<p class="chapter-points">将 φ 列表改写为每条入边上的同时赋值 · 源块末尾与目标块开头各会破坏谁 · 拆临界边与新增块 · 回边上两个循环变量交换时谁先读取 · 虚拟位置上的复制和合并机会 · 区分放在哪条边与怎样打破复制环</p>

- 正文　[从 φ 表生成边上的复制](../../book/courses/traditional-compiler/backend/edges.md)
- 正文　[并行复制的顺序化算法](../../book/courses/traditional-compiler/backend/parallel.md)

</details>

<details id="chapter-traditional-compiler-21" class="outline-chapter" data-keys="寄存器分配、线性扫描、干涉图、活跃空洞、图着色">
<summary><span>21</span><strong>寄存器分配与溢出</strong><small>正文</small></summary>
<p class="chapter-points">由活跃集合求干涉，处理固定寄存器和跨调用的值 · 线性扫描中的区间空洞、拆分、溢出和重装 · 图着色、合并与代价 · 三个同时活跃的值只有两个位置 · 重写后重新验证约束</p>

- 正文　[活跃点、干涉与调用约束](../../book/courses/traditional-compiler/backend/conflicts.md)
- 正文　[线性扫描与溢出选择](../../book/courses/traditional-compiler/backend/scan.md)
- 正文　[图着色、活跃空洞与复制合并](../../book/courses/traditional-compiler/backend/color.md)

</details>

<details id="chapter-traditional-compiler-22" class="outline-chapter" data-keys="栈帧布局、栈槽交换、错误传播">
<summary><span>22</span><strong>栈帧与最终指令</strong><small>正文</small></summary>
<p class="chapter-points">由实际保存集和溢出槽确定帧布局 · 序言、尾声与多出口 · 物理位置的复制环、交换和临时空间 · 内存到内存复制受限时的补救 · 用不同寄存器初值检查调用者可见状态</p>

- 正文　[栈帧布局与寄存器保存](../../book/courses/traditional-compiler/backend/frame.md)
- 正文　[把并行复制写成合法的机器指令](../../book/courses/traditional-compiler/backend/moves.md)
- 正文　[从地址检查到跨函数错误返回](../../book/courses/traditional-compiler/backend/errors.md)

</details>

<details id="chapter-traditional-compiler-23" class="outline-chapter" data-keys="重定位、宿主调用、elf、后端调试">
<summary><span>23</span><strong>从目标文件到宿主调用</strong><small>正文</small></summary>
<p class="chapter-points">汇编、节、符号、重定位、链接与装载 · 分开编译调用者和被调用者 · 生成函数再调用外部函数 · 缺失符号与调用约定错误 · JIT、解释执行与静态交付 · 从一次错误返回查到第一次错误翻译</p>

- 正文　[目标文件、符号与重定位](../../book/courses/traditional-compiler/backend/object.md)
- 正文　[从可执行文件到宿主调用](../../book/courses/traditional-compiler/backend/load.md)
- 正文　[从错误返回值追到第一次错误翻译](../../book/courses/traditional-compiler/backend/diagnose.md)
- 阶段实践三　[把自己编译的函数交给另一份程序](../../book/courses/traditional-compiler/project/delivery.md)

</details>

<p id="topic-traditional-compiler-6" class="outline-topic"><span>高级语言实现选读</span><a href="#course-traditional-compiler">回到课首 ↑</a></p>

<details id="chapter-traditional-compiler-24" class="outline-chapter" data-keys="闭包转换">
<summary><span>24</span><strong>闭包转换和逃逸</strong><small>规划中</small></summary>
<p class="chapter-points">自由变量与环境参数 · 捕获值和捕获位置 · 多个闭包共享一个可写对象 · 逃逸与栈、堆选择 · 异步任务比调用者活得更久时谁拥有环境 · 尾调用与环境寿命 · 对照直接调用和间接调用</p>

</details>

<details id="chapter-traditional-compiler-25" class="outline-chapter" data-keys="gc">
<summary><span>25</span><strong>对象存活与垃圾回收</strong><small>规划中</small></summary>
<p class="chapter-points">对象头、根集与可达性 · 标记清扫、复制与移动 · 安全点和精确栈映射 · 优化后仍要报告的栈和寄存器引用 · 分代回收与写屏障 · 移动后仍使用旧内部指针的反例</p>

</details>

<details id="chapter-traditional-compiler-26" class="outline-chapter" data-keys="异常处理">
<summary><span>26</span><strong>异常与清理路径</strong><small>规划中</small></summary>
<p class="chapter-points">正常与异常后继 · 局部处理、跨帧展开和清理 · 哪些资源已经初始化 · 每条退出路径恰好清理一次 · 对比显式状态返回与展开表</p>

</details>

<details id="chapter-traditional-compiler-27" class="outline-chapter" data-keys="协程">
<summary><span>27</span><strong>协程与暂停后的状态</strong><small>规划中</small></summary>
<p class="chapter-points">从两次暂停画恢复点 · 活跃变量、状态编号、协程帧和恢复入口 · 局部地址跨暂停点 · 取消与异常离开时的释放 · 对照递归调用与暂停恢复</p>

</details>

</details>

<details id="course-program-analysis" class="outline-course" data-keys="支配、抽象解释、程序分析、抽象域、内存依赖">
<summary>程序分析与优化 <small>· 36 章</small></summary>

从可达状态推导数据流方程和抽象解释，构造 SSA 和循环优化，分析指针、内存与跨过程行为，研究按需和增量求解，让分析结果实际改变程序　[进入课程](../courses/program-analysis/index.md)

<nav class="topic-jumps" aria-label="程序分析与优化的专题"><a href="#topic-program-analysis-1">路径、方程与固定点</a><a href="#topic-program-analysis-2">抽象解释与数值域</a><a href="#topic-program-analysis-3">稀疏传播与全局优化</a><a href="#topic-program-analysis-4">表达式放置与循环优化</a><a href="#topic-program-analysis-5">指针、别名与内存依赖</a><a href="#topic-program-analysis-6">跨过程推理与静态信息的边界</a><a href="#topic-program-analysis-7">按需求解、增量维护与分析精度</a><a href="#topic-program-analysis-8">实现一项分析并研究它</a></nav>

<p id="topic-program-analysis-1" class="outline-topic"><span>路径、方程与固定点</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-1" class="outline-chapter" data-keys="收集语义">
<summary><span>1</span><strong>可达状态与收集语义</strong><small>正文</small></summary>
<p class="chapter-points">程序点与执行状态 · 有限执行前缀与循环中的可达性 · 从一步转移构造集合方程 · 空集、未知输入与失败出口 · 可能性质与必然性质的量词 · 当前值、执行前缀与定义来源</p>

- 正文　[程序点与执行状态](../../book/courses/program-analysis/states/points.md)
- 正文　[有限执行前缀与收集语义](../../book/courses/program-analysis/states/collect.md)
- 正文　[可达状态方程与最小性](../../book/courses/program-analysis/states/closure.md)
- 正文　[当前值与到达定义的区别](../../book/courses/program-analysis/states/origins.md)

</details>

<details id="chapter-program-analysis-2" class="outline-chapter" data-keys="数据流、活跃性、非常忙表达式、预期表达式、到达定义">
<summary><span>2</span><strong>正向与反向数据流分析</strong><small>正文</small></summary>
<p class="chapter-points">从最近一次赋值推导到达定义 · 从未来的使用反推活跃性 · 可用表达式与必求值表达式（Very Busy Expressions） · 入口、出口和空路径 · 无限路径与必求值条件 · 固定初态与所有输入的步数上界 · φ 操作数在哪条边上活跃</p>

- 正文　[到达定义与基本块的生成、消去集合](../../book/courses/program-analysis/flow/definitions.md)
- 正文　[活跃变量与反向数据流方程](../../book/courses/program-analysis/flow/liveness.md)
- 正文　[φ 操作数的沿边使用](../../book/courses/program-analysis/flow/edges.md)
- 正文　[可用表达式与必求值表达式](../../book/courses/program-analysis/flow/expressions.md)
- 正文　[无限路径、必求值与等待步数](../../book/courses/program-analysis/flow/futures.md)

</details>

<details id="chapter-program-analysis-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>偏序、格与合流</strong><small>正文</small></summary>
<p class="chapter-points">从包含关系构造上确界 · 必然事实的对偶次序 · 常量格与乘积 · 整个状态不可达与某个值未知 · 尚未处理的依赖</p>

- 正文　[偏序、上下界与数据流合流](../../book/courses/program-analysis/order/joins.md)
- 正文　[常量格、乘积与不可达状态](../../book/courses/program-analysis/order/product.md)
- 正文　[传递函数的单调性与语义保证](../../book/courses/program-analysis/order/monotone.md)

</details>

<details id="chapter-program-analysis-4" class="outline-chapter" data-keys="固定点、不动点">
<summary><span>4</span><strong>不动点的存在与计算</strong><small>正文</small></summary>
<p class="chapter-points">完备格与最小不动点定理 · 从底迭代、连续性与无限链 · 有限高度下的终止与最小性 · 工作队列的公平性与代价 · 强连通分量和访问次序</p>

- 正文　[最小不动点与归纳不变式](../../book/courses/program-analysis/fixed/existence.md)
- 正文　[从底迭代、有限高度与连续性](../../book/courses/program-analysis/fixed/iteration.md)
- 正文　[工作队列、依赖通知与方程复核](../../book/courses/program-analysis/fixed/worklist.md)
- 正文　[迭代代价、逆后序与强连通分量](../../book/courses/program-analysis/fixed/cost.md)

</details>

<details id="chapter-program-analysis-5" class="outline-chapter" data-keys="停机问题、可判定性、数据流方程、mop、mfp">
<summary><span>5</span><strong>路径合流解与数据流方程解</strong><small>正文</small></summary>
<p class="chapter-points">沿路径传递后合流的 MOP · 逐块求出的 MFP 与对偶约定 · 单调性给出的包含关系 · 分配律何时保证相等 · 合流丢失关联与不可行路径</p>
<p class="chapter-points"><b>静态分析的可判定性与近似</b>　从停机问题归约到可达性与活跃性 · 有限状态与状态空间增长 · 保守回答与优化机会</p>

- 正文　[常量传播在合流处丢失的变量关系](../../book/courses/program-analysis/paths/correlation.md)
- 正文　[不可行路径与重复分支条件](../../book/courses/program-analysis/paths/feasibility.md)
- 正文　[路径合流解 MOP 与方程解 MFP](../../book/courses/program-analysis/paths/solutions.md)
- 正文　[分配律何时保证 MOP 与 MFP 相等](../../book/courses/program-analysis/paths/distributivity.md)
- 正文　[静态分析的可判定性与保守近似](../../book/courses/program-analysis/paths/limits.md)
- 正文　[独立实践 · 为一次表达式移动查找依据](../../book/courses/program-analysis/paths/practice.md)

</details>

<p id="topic-program-analysis-2" class="outline-topic"><span>抽象解释与数值域</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-6" class="outline-chapter" data-keys="galois 连接">
<summary><span>6</span><strong>抽象、具体化与 Galois 连接</strong><small>正文</small></summary>
<p class="chapter-points">具体集合的最佳覆盖 · 伴随条件的两个方向 · 实数与整数上的开区间覆盖 · 最佳正确近似与复合传递的精度</p>

- 正文　[抽象与具体化，怎样比较分析精度](../../book/courses/program-analysis/abstraction/maps.md)
- 正文　[最小覆盖与 Galois 连接](../../book/courses/program-analysis/abstraction/cover.md)
- 正文　[从具体语义推导最佳正确近似](../../book/courses/program-analysis/abstraction/transfer.md)
- 正文　[逐条最优与整段最优的差距](../../book/courses/program-analysis/abstraction/compose.md)

</details>

<details id="chapter-program-analysis-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>局部可靠性与归纳不变式</strong><small>正文</small></summary>
<p class="chapter-points">指令后继与抽象传递 · 分支过滤、错误和未建模操作 · 对执行前缀归纳 · 用独立检查器复核候选不变式 · 可靠性与精度</p>

- 正文　[抽象传递怎样覆盖正常边与失败边](../../book/courses/program-analysis/invariants/edges.md)
- 正文　[逐边归纳为何能覆盖任意次循环](../../book/courses/program-analysis/invariants/induction.md)
- 正文　[独立检查器与不可达的反例](../../book/courses/program-analysis/invariants/checking.md)
- 正文　[检查失败的三种含义](../../book/courses/program-analysis/invariants/precision.md)

</details>

<details id="chapter-program-analysis-8" class="outline-chapter" data-keys="区间分析、widening">
<summary><span>8</span><strong>区间、拓宽与收窄</strong><small>正文</small></summary>
<p class="chapter-points">整数区间的算术与条件 · 回边上的上升链 · 拓宽点、延迟与阈值 · 收窄能恢复哪些界 · 收集语义、MOP、MFP 与归纳上界</p>

- 正文　[整数区间的算术与条件过滤](../../book/courses/program-analysis/intervals/arithmetic.md)
- 正文　[步长循环的区间方程与最小解](../../book/courses/program-analysis/intervals/loop.md)
- 正文　[拓宽、循环切点与阈值选择](../../book/courses/program-analysis/intervals/widening.md)
- 正文　[收窄能恢复哪些界](../../book/courses/program-analysis/intervals/narrowing.md)
- 正文　[从收集语义到 MOP、MFP 与归纳上界](../../book/courses/program-analysis/intervals/comparison.md)

</details>

<details id="chapter-program-analysis-9" class="outline-chapter" data-keys="同余分析、约化积">
<summary><span>9</span><strong>同余与组合域</strong><small>正文</small></summary>
<p class="chapter-points">同余类的合流与交 · 平移、缩放与步长 · 区间与同余的约化积 · 从元素下标推出字节地址的约束</p>

- 正文　[整数同余域与步长的合流](../../book/courses/program-analysis/strides/congruences.md)
- 正文　[同余类的交与仿射变换](../../book/courses/program-analysis/strides/intersection.md)
- 正文　[区间与同余的约化积](../../book/courses/program-analysis/strides/reduction.md)
- 正文　[从下标同余到字节地址对齐](../../book/courses/program-analysis/strides/alignment.md)

</details>

<details id="chapter-program-analysis-10" class="outline-chapter" data-keys="dbm、八边形域">
<summary><span>10</span><strong>关系域与差分约束</strong><small>正文</small></summary>
<p class="chapter-points"><b>差分约束与闭包</b>　独立范围与变量差值 · 差分约束矩阵、闭包与负环 · 赋值、遗忘与合流</p>
<p class="chapter-points"><b>关系域的表达能力</b>　八边形域的强闭包与整数收紧 · 仿射等式与凸多面体能保留什么</p>

- 正文　[从变量范围到差分约束矩阵](../../book/courses/program-analysis/relations/differences.md)
- 正文　[最短路闭包、负环与差分约束的可满足性](../../book/courses/program-analysis/relations/closure.md)
- 正文　[差分约束的条件过滤、变量遗忘与赋值](../../book/courses/program-analysis/relations/updates.md)
- 正文　[差分约束的合流与共同上界](../../book/courses/program-analysis/relations/joins.md)
- 正文　[八边形域的强闭包与整数收紧](../../book/courses/program-analysis/relations/octagons.md)
- 正文　[仿射等式、凸多面体与关系域的选择](../../book/courses/program-analysis/relations/hulls.md)

</details>

<details id="chapter-program-analysis-11" class="outline-chapter" data-keys="路径敏感">
<summary><span>11</span><strong>谓词、路径分区与精度</strong><small>正文</small></summary>
<p class="chapter-points">形状合流中的伪反例 · 以控制历史或值谓词区分状态 · 谓词抽象和不可行路径 · 循环中分区的合并预算 · 表示关系与保留析取</p>

- 正文　[广播检查中的形状关联与伪反例](../../book/courses/program-analysis/partition/shapes.md)
- 正文　[谓词抽象、赋值与不可行路径](../../book/courses/program-analysis/partition/predicates.md)
- 正文　[轨迹分区与控制历史的保留](../../book/courses/program-analysis/partition/history.md)
- 正文　[循环的分区预算与反例可行性](../../book/courses/program-analysis/partition/budget.md)

</details>

<details id="chapter-program-analysis-12" class="outline-chapter" data-keys="knownbits">
<summary><span>12</span><strong>机器整数与已知位分析</strong><small>正文</small></summary>
<p class="chapter-points">定宽加法、回绕和有符号比较 · 陷阱与溢出前提 · 已知零位和一位 · 移位与算术的位级传递 · 同一操作数出现两次</p>

- 正文　[定宽整数的回绕、比较与循环终止](../../book/courses/program-analysis/machine/words.md)
- 正文　[溢出检查、LLVM 的无回绕标志与 poison](../../book/courses/program-analysis/machine/overflow.md)
- 正文　[已知位域的两个掩码与移位规则](../../book/courses/program-analysis/machine/masks.md)
- 正文　[加法的进位集合与最佳已知位](../../book/courses/program-analysis/machine/carry.md)
- 正文　[乘法规则的精度、组合与同一操作数](../../book/courses/program-analysis/machine/products.md)
- 正文　[独立实践 · 为有条件更新的下标构造不变式](../../book/courses/program-analysis/machine/practice.md)

</details>

<p id="topic-program-analysis-3" class="outline-topic"><span>稀疏传播与全局优化</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>从稠密数据流到 SSA 稀疏传播</strong><small>正文</small></summary>
<p class="chapter-points">程序点事实与值事实 · 从方程提取依赖图 · 合流边与新的使用者 · 对照全图扫描与依赖重访 · 哪些状态不能只挂在值上</p>

- 正文　[程序点环境与 SSA 值上的事实](../../book/courses/program-analysis/sparse/locations.md)
- 正文　[稠密方程怎样化成定义上的方程](../../book/courses/program-analysis/sparse/projection.md)
- 正文　[从方程的读取关系构造稀疏工作队列](../../book/courses/program-analysis/sparse/dependencies.md)
- 正文　[稀疏求解的工作量与精度对照](../../book/courses/program-analysis/sparse/cost.md)

参阅　[数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md)

</details>

<details id="chapter-program-analysis-14" class="outline-chapter" data-keys="sccp">
<summary><span>14</span><strong>稀疏条件常量传播（SCCP）</strong><small>正文</small></summary>
<p class="chapter-points">可执行边和值的联合迭代 · 新边激活 φ 与旧值退化 · 两个分支值相同和单边可达 · 未决分支的处理 · 从 CFG 到区域结果</p>

- 正文　[可执行边与常量的联合不动点](../../book/courses/program-analysis/conditional/system.md)
- 正文　[循环 φ 的首次常量与回边退化](../../book/courses/program-analysis/conditional/backedge.md)
- 正文　[φ 的两类重算通知与未决分支](../../book/courses/program-analysis/conditional/events.md)
- 正文　[从稳定的常量事实到删边与 φ 修复](../../book/courses/program-analysis/conditional/rewrite.md)
- 正文　[MLIR 区域结果的常量传播与合流位置](../../book/courses/program-analysis/conditional/regions.md)

</details>

<details id="chapter-program-analysis-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>使用点的条件事实与检查消除</strong><small>正文</small></summary>
<p class="chapter-points">从已检查的索引到支配区域内的已知谓词 · 边上的范围收紧 · 重复测试与相关条件 · 循环重入、合流和事实失效 · 检查失败时的可观察行为</p>

- 正文　[边支配与使用点的已知谓词](../../book/courses/program-analysis/predicates/edge-dominance.md)
- 正文　[区间沿边过滤与冗余检查消除](../../book/courses/program-analysis/predicates/filter.md)
- 正文　[重复测试、相关条件与谓词分区](../../book/courses/program-analysis/predicates/correlation.md)
- 正文　[循环重入、别名写入与检查结果的有效期](../../book/courses/program-analysis/predicates/validity.md)

</details>

<details id="chapter-program-analysis-16" class="outline-chapter" data-keys="adce、后支配">
<summary><span>16</span><strong>控制依赖与激进死代码消除</strong><small>正文</small></summary>
<p class="chapter-points">多出口图的后支配 · 从后支配边界到控制依赖 · 后向切片与 ADCE · 保留必要的分支 · 无结果的调用与不终止循环</p>

- 正文　[多出口控制流图上的后支配](../../book/courses/program-analysis/control/postdominance.md)
- 正文　[从后支配边界推导控制依赖](../../book/courses/program-analysis/control/dependence.md)
- 正文　[从可观察行为构造后向切片](../../book/courses/program-analysis/control/marking.md)
- 正文　[活跃 φ 如何保留前驱选择](../../book/courses/program-analysis/control/selection.md)
- 正文　[删除死分支与修复 SSA](../../book/courses/program-analysis/control/redirection.md)
- 正文　[不终止循环与无用的递推](../../book/courses/program-analysis/control/nontermination.md)

</details>

<details id="chapter-program-analysis-17" class="outline-chapter" data-keys="gvn">
<summary><span>17</span><strong>全局值编号 GVN</strong><small>正文</small></summary>
<p class="chapter-points"><b>同余类的构造</b>　局部值编号与支配树遍历 · 表达式同余和语义标志 · 循环中的乐观值编号与等价类细化</p>
<p class="chapter-points"><b>代表值的选择</b>　可用表达式缺少支配定义时 · φ 合并已有结果 · 读内存的值编号</p>

- 正文　[值编号与表达式同余](../../book/courses/program-analysis/numbering/congruence.md)
- 正文　[沿支配树寻找可用的代表值](../../book/courses/program-analysis/numbering/dominance.md)
- 正文　[表达式处处可用，为何仍需要 φ](../../book/courses/program-analysis/numbering/representatives.md)
- 正文　[读取的值编号与内存版本](../../book/courses/program-analysis/numbering/memory.md)
- 正文　[循环中的乐观值编号与等价类细化](../../book/courses/program-analysis/numbering/refinement.md)
- 正文　[稳定同余类的正确性与代表替换](../../book/courses/program-analysis/numbering/induction.md)
- 正文　[研究选读 · GVN 的完备性针对哪些等式](../../book/courses/program-analysis/numbering/herbrand.md)
- 正文　[独立实践 · 在多层合流中复用已有计算](../../book/courses/program-analysis/numbering/practice.md)

</details>

<p id="topic-program-analysis-4" class="outline-topic"><span>表达式放置与循环优化</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-18" class="outline-chapter" data-keys="pre、延迟代码移动">
<summary><span>18</span><strong>部分冗余消除 PRE</strong><small>正文</small></summary>
<p class="chapter-points"><b>部分冗余从哪里来</b>　完全冗余与部分冗余 · 可用性与预期性方程 · 沿边补算、关键边拆分与 φ</p>
<p class="chapter-points"><b>延迟代码移动</b>　安全性与最早位置 · 可推迟性与最晚位置 · 临时量生存期与动态求值次数</p>
<p class="chapter-points"><b>SSA 上的稀疏 PRE</b>　表达式合流、重命名与下安全性 · 两种放置算法的实现与行为核对</p>

- 正文　[部分冗余消除 PRE 与沿边补算](../../book/courses/program-analysis/placement/checked.md)
- 正文　[关键边拆分与 φ 的入边修复](../../book/courses/program-analysis/placement/critical.md)
- 正文　[可用性与预期性的数据流方程](../../book/courses/program-analysis/placement/boundaries.md)
- 正文　[延迟代码移动的起点 · 最早安全放置](../../book/courses/program-analysis/placement/earliest.md)
- 正文　[可推迟性、最晚放置与孤立计算](../../book/courses/program-analysis/placement/latest.md)
- 正文　[延迟代码移动为何能同时减少求值和缩短生存期](../../book/courses/program-analysis/placement/optimality.md)
- 正文　[循环中的预期性与零次执行](../../book/courses/program-analysis/placement/loop-demand.md)
- 正文　[SSA PRE 的表达式合流与重命名](../../book/courses/program-analysis/placement/rename.md)
- 正文　[稀疏 PRE 的下安全性、插入决定与最终 SSA](../../book/courses/program-analysis/placement/decisions.md)

</details>

<details id="chapter-program-analysis-19" class="outline-chapter" data-keys="licm">
<summary><span>19</span><strong>循环不变式外提 LICM</strong><small>正文</small></summary>
<p class="chapter-points">自然循环、预头和退出边 · 递归识别不变计算 · 必执行与可投机 · 零次循环、提前失败与读写干扰 · 改写后的分析维护</p>

- 正文　[自然循环、回边与循环预头](../../book/courses/program-analysis/motion/natural.md)
- 正文　[循环不变计算的递归识别与外提顺序](../../book/courses/program-analysis/motion/invariants.md)
- 正文　[外提的执行安全性 · 可投机、必执行与失败次序](../../book/courses/program-analysis/motion/safety.md)
- 正文　[循环中的地址检查、加载与别名干扰](../../book/courses/program-analysis/motion/loads.md)
- 正文　[外提后的分析维护与 LLVM LICM](../../book/courses/program-analysis/motion/maintenance.md)

参阅　[CSE、DCE 与 LICM 的合法性](../../notes/compile/mlir/compiler/analysis/legality.md)

</details>

<details id="chapter-program-analysis-20" class="outline-chapter" data-keys="强度削弱">
<summary><span>20</span><strong>归纳变量与强度削弱</strong><small>正文</small></summary>
<p class="chapter-points">从 φ 提取递推式 · 用加法递推替代循环内的乘法 · 跨迭代等价与退出值 · 末次多算一步的溢出 · 归纳变量消除与代价</p>

- 正文　[从循环头 φ 提取归纳变量的递推式](../../book/courses/program-analysis/induction/recurrences.md)
- 正文　[强度削弱与受保护的递推更新](../../book/courses/program-analysis/induction/strength.md)
- 正文　[最后一次递增、提前退出与出口 φ](../../book/courses/program-analysis/induction/exits.md)
- 正文　[归纳变量消除与循环测试的替换](../../book/courses/program-analysis/induction/elimination.md)
- 正文　[LLVM 循环强度削弱与目标机寻址代价](../../book/courses/program-analysis/induction/cost.md)
- 正文　[独立实践 · 实现一次有失败风险的 SSA 变换](../../book/courses/program-analysis/induction/practice.md)

</details>

<p id="topic-program-analysis-5" class="outline-topic"><span>指针、别名与内存依赖</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-21" class="outline-chapter" data-keys="别名分析">
<summary><span>21</span><strong>存储对象与读写区域的抽象</strong><small>正文</small></summary>
<p class="chapter-points">位置、分配点、字段与数组段 · 访问起点和字节范围 · 可能别名、必然别名与部分重叠 · 未知来源与对象生命周期</p>

- 正文　[存储对象、地址与生命周期](../../book/courses/program-analysis/locations/objects.md)
- 正文　[从具体堆到分配点与指向集](../../book/courses/program-analysis/locations/points-to.md)
- 正文　[访问宽度与字节区间的别名判定](../../book/courses/program-analysis/locations/bytes.md)
- 正文　[字段、数组段与未知指针来源](../../book/courses/program-analysis/locations/unknown.md)

</details>

<details id="chapter-program-analysis-22" class="outline-chapter" data-keys="指针分析、指向分析、andersen">
<summary><span>22</span><strong>Andersen 指针分析与包含约束</strong><small>正文</small></summary>
<p class="chapter-points">取址、复制、间接读取和写入 · 动态增加包含边 · 新事实与旧约束的双向触发 · 差量传播与环合并 · 最小解和代价</p>

- 正文　[Andersen 指针分析的四类包含约束](../../book/courses/program-analysis/inclusion/rules.md)
- 正文　[包含约束的最小解与具体执行的覆盖证明](../../book/courses/program-analysis/inclusion/least.md)
- 正文　[动态包含边与旧事实的补传播](../../book/courses/program-analysis/inclusion/replay.md)
- 正文　[差量求解的正确性与传播次数的三次方上界](../../book/courses/program-analysis/inclusion/cost.md)
- 正文　[包含图的强连通分量与在线环检测](../../book/courses/program-analysis/inclusion/cycles.md)

</details>

<details id="chapter-program-analysis-23" class="outline-chapter" data-keys="steensgaard">
<summary><span>23</span><strong>Steensgaard 指针分析与合一</strong><small>正文</small></summary>
<p class="chapter-points">位置类型与指向的目标 · 条件合一和待处理约束 · 并查集、递归结构与代表元 · 与包含法比较额外别名和工作量 · 正常执行与条件合一的次序无关性</p>

- 正文　[Steensgaard 指针分析的目标等价类](../../book/courses/program-analysis/unification/targets.md)
- 正文　[条件合一与待处理约束](../../book/courses/program-analysis/unification/conditional.md)
- 正文　[间接读写、结构合一与递归指针](../../book/courses/program-analysis/unification/recursive.md)
- 正文　[并查集实现与近线性求解代价](../../book/courses/program-analysis/unification/complexity.md)
- 正文　[同一批别名查询上的精度与求解成本](../../book/courses/program-analysis/unification/compare.md)
- 正文　[研究选读 · 条件合一在什么条件下与处理次序无关](../../book/courses/program-analysis/unification/order.md)

</details>

<details id="chapter-program-analysis-24" class="outline-chapter" data-keys="强更新、逃逸分析">
<summary><span>24</span><strong>分析敏感性、强更新与逃逸</strong><small>正文</small></summary>
<p class="chapter-points">流、字段与上下文敏感性 · 单元素指向集与唯一对象 · 强更新和弱更新 · 堆摘要、逃逸与栈上分配的条件 · 回边上的逐点指向集合与强弱更新</p>

- 正文　[流、字段与上下文敏感性](../../book/courses/program-analysis/heap/sensitivity.md)
- 正文　[强更新与弱更新的覆盖条件](../../book/courses/program-analysis/heap/strong.md)
- 正文　[最近分配抽象与堆引用重命名](../../book/courses/program-analysis/heap/recency.md)
- 正文　[逃逸分析、对象可达性与栈上分配](../../book/courses/program-analysis/heap/escape.md)
- 正文　[流敏感指针分析 · 回边如何改变强更新](../../book/courses/program-analysis/heap/flow.md)

</details>

<details id="chapter-program-analysis-25" class="outline-chapter" data-keys="mod/ref、memoryssa">
<summary><span>25</span><strong>调用效果与 MemorySSA</strong><small>正文</small></summary>
<p class="chapter-points">Mod/Ref 和未知调用 · MemoryDef、MemoryUse 与 MemoryPhi · 沿内存版本查找可能改写本次读取的定义 · 别名信息怎样改变查询结果</p>

- 正文　[调用对一段内存的读写效果 · Mod/Ref](../../book/courses/program-analysis/memory-ssa/effects.md)
- 正文　[MemorySSA 的版本图与内存合流](../../book/courses/program-analysis/memory-ssa/versions.md)
- 正文　[从写入点和支配边界构造 MemorySSA](../../book/courses/program-analysis/memory-ssa/build.md)
- 正文　[沿内存版本查找可能改写读取的定义](../../book/courses/program-analysis/memory-ssa/clobber.md)
- 正文　[LLVM 14 的 MemorySSA 打印结果与调用属性](../../book/courses/program-analysis/memory-ssa/llvm.md)

参阅　[别名、效果与内存依赖](../../notes/compile/mlir/compiler/analysis/alias_effects.md)

</details>

<details id="chapter-program-analysis-26" class="outline-chapter" data-keys="dse">
<summary><span>26</span><strong>借助内存依赖消除读写</strong><small>正文</small></summary>
<p class="chapter-points"><b>消除读取</b>　重复读取消除与存储转发 · gather 的索引重读和旧值复用</p>
<p class="chapter-points"><b>删除写入</b>　所有后继路径上的无用写入 · 部分覆盖、异常与可见出口</p>
<p class="chapter-points"><b>存储版本与生命周期</b>　重叠视图和张量旧值 · 异步任务的最后使用</p>

- 正文　[存储转发与重复读取消除的不同证明](../../book/courses/program-analysis/accesses/forward.md)
- 正文　[gather 的索引重读与范围检查能否同时消除](../../book/courses/program-analysis/accesses/gather.md)
- 正文　[用访问范围证明循环加载可以外提](../../book/courses/program-analysis/accesses/hoist.md)
- 正文　[无用写入消除的逐字节路径判据](../../book/courses/program-analysis/accesses/dead.md)
- 正文　[张量旧值、重叠切片与原地缓冲化](../../book/courses/program-analysis/accesses/buffers.md)
- 正文　[异步任务的最后使用与存储复用](../../book/courses/program-analysis/accesses/async.md)

参阅　[One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md) · [同一目标和坐标能保证什么](../../notes/compile/npu-ir/insert_slice_transfer.md#_5-1-相同的目标与坐标)

</details>

<p id="topic-program-analysis-6" class="outline-topic"><span>跨过程推理与静态信息的边界</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-27" class="outline-chapter" data-keys="过程间分析、跨过程分析、函数摘要">
<summary><span>27</span><strong>调用图和摘要</strong><small>正文</small></summary>
<p class="chapter-points">实参、形参与返回值 · 可见副作用与缺少函数体的外部调用 · 间接调用和指向关系 · 递归分量中的联合不动点</p>

- 正文　[函数调用的内存效果摘要](../../book/courses/program-analysis/summaries/effects.md)
- 正文　[实参与形参之间的效果映射](../../book/courses/program-analysis/summaries/arguments.md)
- 正文　[递归调用图的强连通分量与摘要不动点](../../book/courses/program-analysis/summaries/recursion.md)
- 正文　[间接调用目标与指向关系的联合求解](../../book/courses/program-analysis/summaries/indirect.md)
- 正文　[递归函数的输入输出关系与正常返回](../../book/courses/program-analysis/summaries/relations.md)

</details>

<details id="chapter-program-analysis-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>调用上下文与可实现路径</strong><small>正文</small></summary>
<p class="chapter-points">两个调用点之间的错误返回 · 栈匹配与尚未返回的调用 · 调用串、按输入记忆与函数摘要 · 上下文合并的代价</p>

- 正文　[跨过程控制流图中的错误返回](../../book/courses/program-analysis/contexts/returns.md)
- 正文　[可实现路径、配平路径和分支可行性](../../book/courses/program-analysis/contexts/balanced.md)
- 正文　[有限调用串的截短与上下文合并](../../book/courses/program-analysis/contexts/strings.md)
- 正文　[按入口事实记忆化与函数式摘要](../../book/courses/program-analysis/contexts/memo.md)

</details>

<details id="chapter-program-analysis-29" class="outline-chapter" data-keys="ifds、ide">
<summary><span>29</span><strong>IFDS 与跨过程数据流求解</strong><small>正文</small></summary>
<p class="chapter-points"><b>从分配律到图可达性</b>　有限事实集 · 展开图与零事实 · 调用、返回和绕过调用</p>
<p class="chapter-points"><b>递归制表</b>　路径边与摘要边 · 正确性与复杂度 · 不满足分配律的传递</p>
<p class="chapter-points"><b>从 IFDS 到 IDE</b>　边函数、复合与合流</p>

- 正文　[IFDS 的有限事实集与分配律](../../book/courses/program-analysis/ifds/facts.md)
- 正文　[展开图与零事实，怎样表示一条传递](../../book/courses/program-analysis/ifds/exploded.md)
- 正文　[传参、返回与绕过调用的局部事实](../../book/courses/program-analysis/ifds/sites.md)
- 正文　[从配平路径到跨过程数据流解](../../book/courses/program-analysis/ifds/paths.md)
- 正文　[路径边、摘要边与 IFDS 制表算法](../../book/courses/program-analysis/ifds/tabulation.md)
- 正文　[递归制表的正确性与有限路径见证](../../book/courses/program-analysis/ifds/proof.md)
- 正文　[IFDS 的终止性与立方时间界](../../book/courses/program-analysis/ifds/cost.md)
- 正文　[从 IFDS 到 IDE，边上的值函数如何复合](../../book/courses/program-analysis/ifds/ide.md)

</details>

<details id="chapter-program-analysis-30" class="outline-chapter" data-keys="pgo">
<summary><span>30</span><strong>函数特化与剖面反馈</strong><small>正文</small></summary>
<p class="chapter-points">内联、常量实参与版本复制 · 热度和静态保证 · 守卫、通用回退与覆盖范围 · 已有副作用时的去优化与状态恢复</p>

- 正文　[常量实参、内联与函数特化](../../book/courses/program-analysis/specialization/clone.md)
- 正文　[剖面反馈能估计收益，怎样保证版本选择正确](../../book/courses/program-analysis/specialization/profile.md)
- 正文　[LLVM 怎样用值剖面提升间接调用](../../book/courses/program-analysis/specialization/promotion.md)
- 正文　[守卫的位置与多版本的适用范围](../../book/courses/program-analysis/specialization/guards.md)
- 正文　[去优化时怎样恢复控制位置、局部值与可见效果](../../book/courses/program-analysis/specialization/deopt.md)
- 正文　[独立实践 · 跨过程访问查询与返回见证](../../book/courses/program-analysis/specialization/practice.md)

</details>

<p id="topic-program-analysis-7" class="outline-topic"><span>按需求解、增量维护与分析精度</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-31" class="outline-chapter" data-keys="按需分析">
<summary><span>31</span><strong>按需分析与查询代价</strong><small>正文</small></summary>
<p class="chapter-points">从一个使用点确定依赖 · 反向追踪依赖与正向求解 · 循环查询的记忆和收敛 · 预算耗尽时的保守回答 · 多次查询何时值得预计算</p>

- 正文　[按需分析的查询目标与可能写者](../../book/courses/program-analysis/demand/query.md)
- 正文　[反向发现依赖，正向求出查询结果](../../book/courses/program-analysis/demand/closure.md)
- 正文　[循环查询的暂存值与可复用的最终答案](../../book/courses/program-analysis/demand/cycles.md)
- 正文　[查询预算耗尽时，哪些结论仍然可靠](../../book/courses/program-analysis/demand/budget.md)
- 正文　[单次查询、共享缓存与整图求解的代价](../../book/courses/program-analysis/demand/cost.md)
- 正文　[SUPA 如何沿候选值流按需做强更新](../../book/courses/program-analysis/demand/supa.md)

</details>

<details id="chapter-program-analysis-32" class="outline-chapter" data-keys="增量分析">
<summary><span>32</span><strong>程序改写后的增量数据流分析</strong><small>正文</small></summary>
<p class="chapter-points">依赖变化、失效与重算 · 新增路径和删除路径的不对称性 · 环内残留事实 · 受影响分量的重新求解 · 与整图重算的差分验证</p>

- 正文　[增量数据流分析中的残留事实](../../book/courses/program-analysis/incremental/stale.md)
- 正文　[依赖失效范围与局部重算的正确性](../../book/courses/program-analysis/incremental/region.md)
- 正文　[强连通分量的重算与结果复用](../../book/courses/program-analysis/incremental/components.md)
- 正文　[调用目标变化与增量分析的差分验证](../../book/courses/program-analysis/incremental/edits.md)
- 正文　[IncIDFA 对环内旧事实的清除与再传播](../../book/courses/program-analysis/incremental/incidfa.md)
- 正文　[拓宽之后，增量结果应与什么比较](../../book/courses/program-analysis/incremental/widening.md)

</details>

<details id="chapter-program-analysis-33" class="outline-chapter" data-keys="传递函数合成">
<summary><span>33</span><strong>抽象传递函数的精度与合成</strong><small>正文</small></summary>
<p class="chapter-points"><b>精度上限</b>　枚举有限位宽的最佳结果 · 独立规则的交 · 输入间关联的影响</p>
<p class="chapter-points"><b>合成与验证</b>　描述候选规则的语言 · 反例引导的搜索与验证 · 生成成本和运行成本</p>

- 正文　[已知位乘法的最佳抽象传递函数](../../book/courses/program-analysis/synthesis/specification.md)
- 正文　[用候选语言描述乘法的低位、区间与移位规则](../../book/courses/program-analysis/synthesis/language.md)
- 正文　[反例筛选与条件移位的可靠性](../../book/courses/program-analysis/synthesis/counterexamples.md)
- 正文　[传递规则取交与贪心选择](../../book/courses/program-analysis/synthesis/selection.md)
- 正文　[乘积连续已知低位的最优长度与 LLVM 实现](../../book/courses/program-analysis/synthesis/suffix.md)
- 正文　[部分积、进位与重复使用同一操作数的关联](../../book/courses/program-analysis/synthesis/products.md)
- 正文　[可靠的传递函数也可能不单调](../../book/courses/program-analysis/synthesis/monotonicity.md)
- 正文　[从有限枚举到 NiceToMeetYou 的抽象传递函数合成](../../book/courses/program-analysis/synthesis/research.md)

</details>

<p id="topic-program-analysis-8" class="outline-topic"><span>实现一项分析并研究它</span><a href="#course-program-analysis">回到课首 ↑</a></p>

<details id="chapter-program-analysis-34" class="outline-chapter" data-keys="连续分组">
<summary><span>34</span><strong>控制流合流后的已知位、数值范围与连续分组</strong><small>正文</small></summary>
<p class="chapter-points">对照具体执行、路径解与稀疏迭代 · 常量未知时的共同低位 · 区域合流与形状谓词 · 连续组缩短后重新推导整除性 · 解释工具输出的限度</p>

- 正文　[常量传播在合流处丢掉了什么](../../book/courses/program-analysis/join/paths.md)
- 正文　[已知位合流与奇偶性的精确投影](../../book/courses/program-analysis/join/parity.md)
- 正文　[循环回边上的已知位与稀疏迭代](../../book/courses/program-analysis/join/iteration.md)
- 正文　[在 MLIR 中传播区域结果并改写按位与](../../book/courses/program-analysis/join/mlir.md)
- 正文　[有符号最小值的上界与合流处的相关性](../../book/courses/program-analysis/join/minimum.md)
- 正文　[形状条件合流与切片的范围证明](../../book/courses/program-analysis/join/shapes.md)
- 正文　[Triton AxisInfo 的连续性合流与组首整除性](../../book/courses/program-analysis/join/groups.md)

</details>

<details id="chapter-program-analysis-35" class="outline-chapter" data-keys="冗余检查">
<summary><span>35</span><strong>利用程序分析消除冗余检查</strong><small>正文</small></summary>
<p class="chapter-points"><b>从事实到改写</b>　证明使用点的检查冗余 · 对齐之外的范围和掩码 · 改写和更新使用者 · 必须保留的检查</p>
<p class="chapter-points"><b>循环 gather 综合实验</b>　范围检查与索引复用 · 重叠视图和调用摘要 · 被调函数改变后的失效与重算 · 对照返回、失败与副作用</p>

- 正文　[循环 gather 的执行顺序与可观察行为](../../book/courses/program-analysis/gather/observations.md)
- 正文　[从循环头的 φ 到两次索引访问的范围证明](../../book/courses/program-analysis/gather/range.md)
- 正文　[写入摘要、视图重叠与调用后的索引范围](../../book/courses/program-analysis/gather/alias.md)
- 正文　[在 SSA 上替换重读并消除已证明冗余的检查](../../book/courses/program-analysis/gather/lowering.md)
- 正文　[被调函数修改后的分析失效与代码恢复](../../book/courses/program-analysis/gather/revision.md)
- 正文　[差分执行与错误复用的反例](../../book/courses/program-analysis/gather/replay.md)
- 正文　[从偏移整除性到宽读取的对齐、边界与掩码](../../book/courses/program-analysis/gather/width.md)

</details>

<details id="chapter-program-analysis-36" class="outline-chapter" data-keys="优化收益">
<summary><span>36</span><strong>程序分析的精度、优化收益与实验设计</strong><small>正文</small></summary>
<p class="chapter-points">从论文命题区分域、规则、求解器与优化使用者 · 构造反例和独立基准 · 衡量机会、编译时间和空间 · 在第二类程序上检查迁移 · 从通用算法进入实际框架</p>

- 正文　[把分析精度写成可以检验的优化命题](../../book/courses/program-analysis/research/question.md)
- 正文　[从确定位数到可删除的检查](../../book/courses/program-analysis/research/opportunities.md)
- 正文　[乘积的最佳已知位为何仍不足以消除后续检查](../../book/courses/program-analysis/research/transfer.md)
- 正文　[分析耗时、存储开销与实际少执行的指令](../../book/courses/program-analysis/research/cost.md)
- 正文　[ABCD 的按需边界检查消除与效果评估](../../book/courses/program-analysis/research/abcd.md)
- 正文　[边界检查未被消除，问题出在分析还是改写](../../book/courses/program-analysis/research/framework.md)
- 正文　[独立实践 · 实现一项分析并检验优化效果](../../book/courses/program-analysis/research/practice.md)

</details>

</details>

<details id="course-compiler-verification" class="outline-course" data-keys="正确性、形式化验证、编译器测试、差分测试、程序精化、CompCert">
<summary>编译正确性与验证 <small>· 12 章</small></summary>

语义精化、归纳与模拟、SAT/SMT、翻译验证、张量规则与数值并发证明、编译器测试和缩减，结合 Alive2、TensorRight 和 NNSmith

<p id="topic-compiler-verification-1" class="outline-topic"><span>把正确性写成可判断的命题</span></p>

<details id="chapter-compiler-verification-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>规格与可观察行为</strong><small>规划中</small></summary>
<p class="chapter-points">正确性与精化 · 输入域、别名和未定义行为 · 放宽浮点承诺的边界 · 如何陈述一个编译错误</p>

</details>

<details id="chapter-compiler-verification-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>最弱前置条件与循环不变式</strong><small>规划中</small></summary>
<p class="chapter-points">断言与最弱前置条件 · 循环不变式 · 归纳与模拟关系 · 分离内存上的组合证明</p>

</details>

<details id="chapter-compiler-verification-3" class="outline-chapter" data-keys="smt">
<summary><span>3</span><strong>SAT、SMT 与验证条件</strong><small>规划中</small></summary>
<p class="chapter-points">从命题可满足性到理论求解 · 位向量、数组与数学整数 · 验证条件 · 一个模型如何还原成程序输入 · 超时和未知</p>

</details>

<details id="chapter-compiler-verification-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>编译正确性的模拟证明</strong><small>规划中</small></summary>
<p class="chapter-points">一条操作可能对应多步或零步 · 对应关系和进度 · 组合翻译阶段 · 用小语言理解 CompCert 一类编译器证明的目标与信任边界</p>

</details>

<details id="chapter-compiler-verification-5" class="outline-chapter" data-keys="翻译验证、alive2">
<summary><span>5</span><strong>用翻译验证检查一次改写</strong><small>规划中</small></summary>
<p class="chapter-points">按具体输入程序构造精化条件 · 表达未定义行为和溢出 · 用 Alive2 一类工具读反例 · 区分快照检查、有限展开与一般证明</p>

</details>

<p id="topic-compiler-verification-2" class="outline-topic"><span>张量、数值和并行语义</span></p>

<details id="chapter-compiler-verification-6" class="outline-chapter" data-keys="张量程序验证、tensorright">
<summary><span>6</span><strong>形状多态的张量规则</strong><small>规划中</small></summary>
<p class="chapter-points">从索引域和覆盖推等值 · 空维和重复索引 · 输入输出别名 · 原地变换的隐藏读写 · 对照 TensorRight 的问题范围</p>

</details>

<details id="chapter-compiler-verification-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>浮点等价的边界</strong><small>规划中</small></summary>
<p class="chapter-points">有符号零、NaN、结合次序与误差范围 · 逐位一致、误差证明与经验容差 · 无法共享规格时如何报告</p>

</details>

<details id="chapter-compiler-verification-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>并行程序的观察者</strong><small>规划中</small></summary>
<p class="chapter-points">数据竞争、内存可见性和作用域 · 屏障参与与进展 · 无越界仍能算错的交错 · 将证明假设交给 并发语义与内存模型 复核</p>

</details>

<p id="topic-compiler-verification-3" class="outline-topic"><span>从失败程序到可证明的命题</span></p>

<details id="chapter-compiler-verification-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>编译器测试与失败缩减</strong><small>规划中</small></summary>
<p class="chapter-points">合法程序生成 · 差分与蜕变测试 · 参考实现和首次差异 · 缩减、回归与覆盖</p>

</details>

<details id="chapter-compiler-verification-10" class="outline-chapter" data-keys="nnsmith">
<summary><span>10</span><strong>用 NNSmith 生成和缩减失败模型</strong><small>规划中</small></summary>
<p class="chapter-points">沿 NNSmith 研究算子约束与有效模型生成 · 限定数值范围和参考实现 · 保留首次分歧并缩减计算图</p>

</details>

<details id="chapter-compiler-verification-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>Alive2 与 TensorRight 的验证范围</strong><small>规划中</small></summary>
<p class="chapter-points">从失败中抽出可在 Alive2 检查的 LLVM IR 精化问题 · 独立写出 TensorRight 一类张量规则及索引前提 · 比较输入语言、量词和无法表达的条件</p>

</details>

<p id="topic-compiler-verification-4" class="outline-topic"><span>把验证接回编译器</span></p>

<details id="chapter-compiler-verification-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>一次修正的保证范围</strong><small>规划中</small></summary>
<p class="chapter-points">选择实现支持的整数优化 · 在真实工具中重现一次错误匹配或构造反例 · 追到缺失前提，收紧规则 · 对照原反例、边界值与应当仍能触发的输入 · 标明超时、未建模和证明范围</p>

</details>

</details>

## 3　编译器构造与目标后端

<details id="course-compiler-architecture" class="outline-course" data-keys="编译器架构、系统设计、端到端、MiniTensor">
<summary>AI 编译器架构与系统设计 <small>· 33 章</small></summary>

从部署条件比较整图和分段编译、算子分解、优化次序、生成宿主代码和解释执行，研究版本、异构目标与去优化。另设 MiniTensor 综合工程　[进入课程](../courses/compiler-architecture/index.md)

<nav class="topic-jumps" aria-label="AI 编译器架构与系统设计的专题"><a href="#topic-compiler-architecture-1">组织编译系统</a><a href="#topic-compiler-architecture-2">语言、表示与算子体系</a><a href="#topic-compiler-architecture-3">分析、优化与实现选择</a><a href="#topic-compiler-architecture-4">执行模型与运行时接口</a><a href="#topic-compiler-architecture-5">动态形状与版本管理</a><a href="#topic-compiler-architecture-6">多目标后端与异构执行</a><a href="#topic-compiler-architecture-7">动态编译、投机与反馈</a><a href="#topic-compiler-architecture-8">系统演进与研究</a></nav>

<p id="topic-compiler-architecture-1" class="outline-topic"><span>组织编译系统</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-1" class="outline-chapter" data-keys="编译器设计">
<summary><span>1</span><strong>从部署需求划定编译系统的边界</strong><small>正文</small></summary>
<p class="chapter-points">一次模型调用涉及的程序与进程 · 训练更新、离线部署与设备委托 · 由调用者可见的结果、状态和失败方式确定系统责任</p>

- 正文　[编译器、宿主与运行时各自负责什么](../../book/courses/compiler-architecture/boundaries/responsibility.md)
- 正文　[训练回调、离线部署与设备委托](../../book/courses/compiler-architecture/boundaries/deployment.md)
- 正文　[参数绑定、版本与一次请求的边界](../../book/courses/compiler-architecture/boundaries/binding.md)

</details>

<details id="chapter-compiler-architecture-2" class="outline-chapter" data-keys="整图编译、断图、图中断、图捕获">
<summary><span>2</span><strong>逐算子执行、图分段与整图编译</strong><small>正文</small></summary>
<p class="chapter-points">计算区域由谁确定 · 在同一段 PyTorch 程序中加入宿主观察 · 分段处要交还哪些值和控制权 · 回退与已发生的效果</p>

- 正文　[逐算子执行、图捕获与编译区域](../../book/courses/compiler-architecture/boundaries/regions.md)
- 正文　[从 torch.compile 的后端入口观察断图](../../book/courses/compiler-architecture/boundaries/capture.md)
- 正文　[编译区域的输入、输出与跨界存活值](../../book/courses/compiler-architecture/boundaries/cut.md)
- 正文　[图中断、运行失败与安全回退](../../book/courses/compiler-architecture/boundaries/effects.md)

</details>

<details id="chapter-compiler-architecture-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>程序语义与编译正确性的分层</strong><small>正文</small></summary>
<p class="chapter-points">抽象值、参数身份和外部结果 · 归约次序与数值模式 · 从源程序到图再到机器实现的两次判断 · 用不同观察者定位偏差</p>

- 正文　[从源程序到机器实现的两层正确性](../../book/courses/compiler-architecture/boundaries/contract.md)
- 正文　[多返回值的别名、所有权与跨调用寿命](../../book/courses/compiler-architecture/boundaries/ownership.md)
- 正文　[浮点归约次序与乘加收缩](../../book/courses/compiler-architecture/boundaries/rounding.md)
- 正文　[从批量变化定位数值差异](../../book/courses/compiler-architecture/boundaries/diagnosis.md)

</details>

<details id="chapter-compiler-architecture-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从 TVM Relax 模型到 CPU 制品的装载与调用</strong><small>正文</small></summary>
<p class="chapter-points">沿一份 Relax 程序找到图、内核、分配和调用 · 对照宿主直接调用与虚拟机执行 · 多返回一个值改变了哪份产物 · 重建完整的系统边界图</p>

- 正文　[从 Relax 函数到可装载的 CPU 制品](../../book/courses/compiler-architecture/boundaries/relax.md)
- 正文　[沿 VM 寄存器追踪分配、写入与最后使用](../../book/courses/compiler-architecture/boundaries/slots.md)
- 正文　[宿主直接调用与整图入口的责任分配](../../book/courses/compiler-architecture/boundaries/host.md)
- 正文　[控制程序的编译与运行时观测边界](../../book/courses/compiler-architecture/boundaries/control.md)

</details>

<p id="topic-compiler-architecture-2" class="outline-topic"><span>语言、表示与算子体系</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-5" class="outline-chapter" data-keys="嵌入式 dsl、python dsl">
<summary><span>5</span><strong>内嵌语言与分阶段求值</strong><small>正文</small></summary>
<p class="chapter-points">静态参数、符号张量和运行时数据 · Python 构图与程序捕获 · JAX 的跟踪、降低和编译边界 · 依赖数据的控制流与宿主副作用</p>

- 正文　[内嵌语言中的静态值、符号张量与运行时数据](../../book/courses/compiler-architecture/language/stages.md)
- 正文　[显式构图、运算符重载与程序捕获](../../book/courses/compiler-architecture/language/capture.md)
- 正文　[JAX 跟踪、降低和编译各阶段的调用签名](../../book/courses/compiler-architecture/language/jax.md)
- 正文　[数据依赖的分支与宿主副作用](../../book/courses/compiler-architecture/language/control.md)

</details>

<details id="chapter-compiler-architecture-6" class="outline-chapter" data-keys="torch.export、图导入">
<summary><span>6</span><strong>模型导入与源接口还原</strong><small>正文</small></summary>
<p class="chapter-points">torch.export 的参数、缓冲区和用户实参 · 按重载和类型翻译 · 同一扁平图的元组与字典结果 · 重复引用、视图和状态更新的处理</p>

- 正文　[torch.export 的图签名与参数绑定](../../book/courses/compiler-architecture/language/signature.md)
- 正文　[从 ATen 重载到目标操作的适用条件](../../book/courses/compiler-architecture/language/overload.md)
- 正文　[扁平图的返回顺序与源语言的结果结构](../../book/courses/compiler-architecture/language/results.md)
- 正文　[重复引用、张量视图与状态写回](../../book/courses/compiler-architecture/language/state.md)

</details>

<details id="chapter-compiler-architecture-7" class="outline-chapter" data-keys="ir 分层">
<summary><span>7</span><strong>表示分层与信息保留</strong><small>正文</small></summary>
<p class="chapter-points">单一表示持续改写、多层降低和保留高层程序 · 图、迭代域、存储、指令各能回答什么 · 操作接口、来源对应与不可逆的信息丢失</p>

- 正文　[中间表示丢失了哪些信息](../../book/courses/compiler-architecture/language/erasure.md)
- 正文　[广播轴如何改变内存寻址](../../book/courses/compiler-architecture/language/levels.md)
- 正文　[单一表示、分层降低与保留高层程序](../../book/courses/compiler-architecture/language/organization.md)
- 正文　[操作接口、来源追踪与验证的分工](../../book/courses/compiler-architecture/language/interfaces.md)

</details>

<details id="chapter-compiler-architecture-8" class="outline-chapter" data-keys="算子分解">
<summary><span>8</span><strong>基础算子、领域操作与分解时机</strong><small>正文</small></summary>
<p class="chapter-points">逐元素、广播、归约和收缩的语义 · 从线性层到矩阵乘与偏置 · 提前展开、延迟展开和整项委托 · 保留融合机会的条件</p>

- 正文　[基础算子的坐标语义与计算结构](../../book/courses/compiler-architecture/language/operators.md)
- 正文　[线性层的领域语义与算子分解](../../book/courses/compiler-architecture/language/linear.md)
- 正文　[提前分解、延迟分解与整项委托](../../book/courses/compiler-architecture/language/timing.md)
- 正文　[融合库的输出限制与交付中间结果的代价](../../book/courses/compiler-architecture/language/fusion.md)

</details>

<details id="chapter-compiler-architecture-9" class="outline-chapter" data-keys="多前端">
<summary><span>9</span><strong>多前端之间的语义对应</strong><small>正文</small></summary>
<p class="chapter-points">对齐 nn.Linear 和显式矩阵乘的权重方向 · 从行均值的广播轴检查形状以外的语义 · 按拓扑序论证组合翻译 · 跨来源复用代码的条件</p>

- 正文　[线性层与显式矩阵乘的权重方向](../../book/courses/compiler-architecture/language/weights.md)
- 正文　[行均值的广播轴与能区分错误的输入](../../book/courses/compiler-architecture/language/centering.md)
- 正文　[沿计算图证明前端翻译的正确性](../../book/courses/compiler-architecture/language/correspondence.md)
- 正文　[多前端共用代码的条件与独立验证](../../book/courses/compiler-architecture/language/reuse.md)

</details>

<p id="topic-compiler-architecture-3" class="outline-topic"><span>分析、优化与实现选择</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-10" class="outline-chapter" data-keys="pass 管线、等价图、规则重写、代价函数">
<summary><span>10</span><strong>优化管线中的改写顺序、候选搜索与等价饱和</strong><small>正文</small></summary>
<p class="chapter-points">固定 Pass 序列、规则驱动的改写和候选搜索 · 优化次序怎样改变可见机会 · 迭代终止、预算和回退位置</p>

- 正文　[优化管线怎样决定一个实现能否被选中](../../book/courses/compiler-architecture/planning/pipeline.md)
- 正文　[局部改写的冲突、终止与固定点](../../book/courses/compiler-architecture/planning/rewrite.md)
- 正文　[候选搜索为何要保留暂时更贵的程序](../../book/courses/compiler-architecture/planning/search.md)
- 正文　[等价饱和与共享计算图的候选提取](../../book/courses/compiler-architecture/planning/alternatives.md)

</details>

<details id="chapter-compiler-architecture-11" class="outline-chapter" data-keys="分析失效、增量分析、递增分析">
<summary><span>11</span><strong>图分析的共享与失效</strong><small>正文</small></summary>
<p class="chapter-points">从返回边和内部消费者推导需求 · 操作提供的性质与全图事实 · 改一条使用边后的失效范围 · 用重算结果检查增量维护</p>

- 正文　[从返回位置推导图上的有效使用](../../book/courses/compiler-architecture/planning/demand.md)
- 正文　[原位写入需要哪些全图事实](../../book/courses/compiler-architecture/planning/last-read.md)
- 正文　[只改返回边时，需求怎样增量更新](../../book/courses/compiler-architecture/planning/update.md)
- 正文　[分析缓存的有效期由什么决定](../../book/courses/compiler-architecture/planning/invalidation.md)

</details>

<details id="chapter-compiler-architecture-12" class="outline-chapter" data-keys="算子融合、图融合">
<summary><span>12</span><strong>区域选择与多输出融合</strong><small>正文</small></summary>
<p class="chapter-points">从匹配到合法的子图接口 · 逐点链、归约后处理和分支汇合 · 保留共享值、复制计算与放弃融合 · 检查覆盖与成环风险</p>

- 正文　[从定义与使用关系推导融合区域的输入和输出](../../book/courses/compiler-architecture/planning/interface.md)
- 正文　[收缩子图后的依赖环](../../book/courses/compiler-architecture/planning/cycles.md)
- 正文　[逐点融合与归约后处理的计算位置](../../book/courses/compiler-architecture/planning/epilogue.md)
- 正文　[从区域候选到可执行的全图分区](../../book/courses/compiler-architecture/planning/cover.md)

</details>

<details id="chapter-compiler-architecture-13" class="outline-chapter" data-keys="布局选择、布局优化">
<summary><span>13</span><strong>布局、库调用与候选的联合选择</strong><small>正文</small></summary>
<p class="chapter-points">局部最快的乘法怎样引入全图重排 · 线性链动态规划及其证明 · 共享转换为何打破逐边计价 · 在小图上核对不同选择次序</p>

- 正文　[张量布局怎样改变库调用的成本](../../book/courses/compiler-architecture/planning/formats.md)
- 正文　[线性链布局选择的动态规划](../../book/courses/compiler-architecture/planning/chain.md)
- 正文　[共享转换为何会颠倒全图的选择](../../book/courses/compiler-architecture/planning/shared.md)
- 正文　[分支计算图中的布局选择与活跃边界](../../book/courses/compiler-architecture/planning/frontier.md)

</details>

<details id="chapter-compiler-architecture-14" class="outline-chapter" data-keys="内存规划">
<summary><span>14</span><strong>缓冲区规划与所有权</strong><small>正文</small></summary>
<p class="chapter-points">逻辑张量、视图和实际存储 · 分支执行次序怎样改变最后使用 · 工作区上限和跨调用存活的结果 · 从执行记录辨认复制</p>

- 正文　[从逻辑张量的最后使用到存储的释放](../../book/courses/compiler-architecture/planning/lifetime.md)
- 正文　[分支次序怎样把三块矩阵降到两块](../../book/courses/compiler-architecture/planning/peak.md)
- 正文　[视图、重叠与写入权限](../../book/courses/compiler-architecture/planning/overlap.md)
- 正文　[连续空间分配与跨调用的结果寿命](../../book/courses/compiler-architecture/planning/arena.md)

</details>

<details id="chapter-compiler-architecture-15" class="outline-chapter" data-keys="算子调度">
<summary><span>15</span><strong>调度、代码生成与优化反馈</strong><small>正文</small></summary>
<p class="chapter-points">独立列向量化与归约重排 · 资源、尾部和库内核限制 · 代码生成失败后怎样撤销局部选择 · 核对实际执行的循环和入口</p>

- 正文　[向量化输出列与重排归约的语义差别](../../book/courses/compiler-architecture/planning/columns.md)
- 正文　[从输出列分组到机器循环与尾部](../../book/courses/compiler-architecture/planning/assembly.md)
- 正文　[代码生成失败后，哪些决定需要撤销](../../book/courses/compiler-architecture/planning/feedback.md)
- 正文　[改变内核接口后重新证明空间上限](../../book/courses/compiler-architecture/planning/execute.md)
- 正文　[独立实践　为新增输出和受限库重新选择方案](../../book/courses/compiler-architecture/planning/practice.md)

</details>

<p id="topic-compiler-architecture-4" class="outline-topic"><span>执行模型与运行时接口</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-16" class="outline-chapter" data-keys="虚拟机、字节码">
<summary><span>16</span><strong>生成宿主代码、解释执行计划与混合执行</strong><small>正文</small></summary>
<p class="chapter-points">相同内核的三种调用组织 · 对读 TVM 的字节码与编译型 VM 入口 · 生成控制逻辑后仍由运行时提供的服务 · 改变需求时谁需要重建</p>

- 正文　[相同内核的三种宿主执行方式](../../book/courses/compiler-architecture/execution/hosts.md)
- 正文　[TVM 的字节码与编译型 VM 怎样返回一个元组](../../book/courses/compiler-architecture/execution/vm-return.md)
- 正文　[运行时服务与一次调用的状态](../../book/courses/compiler-architecture/execution/runtime.md)
- 正文　[绑定时机与控制程序的重建范围](../../book/courses/compiler-architecture/execution/rebuild.md)

</details>

<details id="chapter-compiler-architecture-17" class="outline-chapter" data-keys="运行时">
<summary><span>17</span><strong>执行计划的语义与验证</strong><small>正文</small></summary>
<p class="chapter-points">从值依赖到分配、调用、释放和返回 · 用槽位状态解释一条指令 · 初始化、别名、覆盖和释放条件 · 证明一段计划与直接调用对应</p>

- 正文　[从值依赖到分配、调用和返回](../../book/courses/compiler-architecture/execution/instructions.md)
- 正文　[执行状态、槽位和初始化](../../book/courses/compiler-architecture/execution/state.md)
- 正文　[别名、原位覆盖与释放条件](../../book/courses/compiler-architecture/execution/alias.md)
- 正文　[用前缀不变量证明执行计划正确](../../book/courses/compiler-architecture/execution/proof.md)

</details>

<details id="chapter-compiler-architecture-18" class="outline-chapter" data-keys="abi、独立装载">
<summary><span>18</span><strong>制品、装载与调用约定</strong><small>正文</small></summary>
<p class="chapter-points">编译进程与部署进程之间传递什么 · 符号、参数、常量和目标依赖 · 调用者与被调方分配结果的取舍 · 拿掉 Python 或编译器后的交付检查</p>

- 正文　[从编译进程到部署进程的制品边界](../../book/courses/compiler-architecture/execution/artifact.md)
- 正文　[二进制调用约定与张量参数绑定](../../book/courses/compiler-architecture/execution/abi.md)
- 正文　[结果由谁分配，谁能继续使用](../../book/courses/compiler-architecture/execution/results.md)
- 正文　[用独立进程检验装载与调用](../../book/courses/compiler-architecture/execution/deploy.md)

</details>

<details id="chapter-compiler-architecture-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>失败边界、回退与结果交付</strong><small>正文</small></summary>
<p class="chapter-points">区分源错误、候选拒绝、装载失败与执行失败 · 部分写入和可见提交点 · 何时允许更换实现 · 从错误记录追到原程序</p>

- 正文　[源程序错误、候选拒绝与运行失败](../../book/courses/compiler-architecture/execution/failure.md)
- 正文　[部分写入、提交点与可见副作用](../../book/courses/compiler-architecture/execution/commit.md)
- 正文　[更换实现与重试的正确性条件](../../book/courses/compiler-architecture/execution/retry.md)
- 正文　[从运行时故障还原源操作与交付状态](../../book/courses/compiler-architecture/execution/diagnosis.md)
- 正文　[独立实践　为一种新的返回协议设计执行计划](../../book/courses/compiler-architecture/execution/practice.md)

</details>

<p id="topic-compiler-architecture-5" class="outline-topic"><span>动态形状与版本管理</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-20" class="outline-chapter" data-keys="动态形状、形状推断、形状守卫、形状推导">
<summary><span>20</span><strong>符号形状、入口约束与形状程序</strong><small>正文</small></summary>
<p class="chapter-points">绑定符号和计算输出大小 · 数据相关尺寸为何需要另一种分配接口 · 导出约束、服务范围与候选守卫 · 重叠、空隙和装载后的实际覆盖</p>

- 正文　[符号维度、形状绑定与结果分配](../../book/courses/compiler-architecture/versions/symbols.md)
- 正文　[数据相关的输出尺寸与分配接口](../../book/courses/compiler-architecture/versions/cardinality.md)
- 正文　[源程序、导出约束和服务入口的接受范围](../../book/courses/compiler-architecture/versions/domains.md)
- 正文　[装载后的版本覆盖与分派优先级](../../book/courses/compiler-architecture/versions/coverage.md)

</details>

<details id="chapter-compiler-architecture-21" class="outline-chapter" data-keys="aot、jit">
<summary><span>21</span><strong>部分求值、提前编译与按需特化</strong><small>正文</small></summary>
<p class="chapter-points">AOT、JIT 和混合策略的已知信息 · 区间特化与精确尺寸版本 · 在同一批请求上核算编译预算和等待 · 检查换版本时的数值行为</p>

- 正文　[部分求值与编译时机](../../book/courses/compiler-architecture/versions/staging.md)
- 正文　[精确尺寸、区间特化与内核复用](../../book/courses/compiler-architecture/versions/specialize.md)
- 正文　[编译预算、排队与请求完成时间](../../book/courses/compiler-architecture/versions/waiting.md)
- 正文　[版本切换与浮点结果的一致性](../../book/courses/compiler-architecture/versions/rounding.md)

</details>

<details id="chapter-compiler-architecture-22" class="outline-chapter" data-keys="编译缓存、并发编译">
<summary><span>22</span><strong>编译缓存、参数快照与并发</strong><small>正文</small></summary>
<p class="chapter-points">区分代码、包装、打包数据和请求状态 · 连续布局何时仍共享存储 · 并发缺失、参数更新与代际切换 · 旧版本的最后一次使用和回收</p>

- 正文　[编译缓存的身份与复用条件](../../book/courses/compiler-architecture/versions/identity.md)
- 正文　[连续布局、存储别名与参数快照](../../book/courses/compiler-architecture/versions/snapshot.md)
- 正文　[并发编译、验证与版本发布](../../book/courses/compiler-architecture/versions/publication.md)
- 正文　[请求一致性、版本退役与最后一次使用](../../book/courses/compiler-architecture/versions/retire.md)
- 正文　[独立实践　为一次在线更新重新证明服务范围](../../book/courses/compiler-architecture/versions/practice.md)

</details>

<p id="topic-compiler-architecture-6" class="outline-topic"><span>多目标后端与异构执行</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-23" class="outline-chapter" data-keys="多后端、后端扩展">
<summary><span>23</span><strong>直接降低、外部库与子图委托</strong><small>正文</small></summary>
<p class="chapter-points">三种接入点的责任范围 · 后端能力与可接受的语义 · 目标接管后谁掌握调度和工作区 · 能力查询、发射及不支持时的诊断</p>

- 正文　[后端的接入位置与编译器的控制范围](../../book/courses/compiler-architecture/targets/boundaries.md)
- 正文　[行主序矩阵怎样调用列主序乘法库](../../book/courses/compiler-architecture/targets/library.md)
- 正文　[后端能力、数值约定与区域接口](../../book/courses/compiler-architecture/targets/capability.md)
- 正文　[从能力查询到发射、装载与失效诊断](../../book/courses/compiler-architecture/targets/query.md)

</details>

<details id="chapter-compiler-architecture-24" class="outline-chapter" data-keys="异构分区、图切分">
<summary><span>24</span><strong>异构分区与数据移动</strong><small>正文</small></summary>
<p class="chapter-points">在共享值的每条边上标出位置与格式 · 计算跨设备复制和回传次数 · 一个局部加速却使整图变慢的分区 · 把边界代价带回实现选择</p>

- 正文　[异构分区中的值、位置与副本](../../book/courses/compiler-architecture/targets/locations.md)
- 正文　[数据移动、返回集合与端到端代价](../../book/courses/compiler-architecture/targets/traffic.md)
- 正文　[共享分支的传输复用与局部最优](../../book/courses/compiler-architecture/targets/shared.md)
- 正文　[二元放置的最小割与共享传输](../../book/courses/compiler-architecture/targets/mincut.md)

</details>

<details id="chapter-compiler-architecture-25" class="outline-chapter" data-keys="">
<summary><span>25</span><strong>设备代码与宿主程序的分工</strong><small>正文</small></summary>
<p class="chapter-points">从相同计算分出 CPU 和 GPU 路径 · 线程映射、尾部保护与内核抽取 · 模块、启动参数和目标特性 · 由实际调用核对设备执行</p>

- 正文　[共同的循环表示与两条目标路径](../../book/courses/compiler-architecture/targets/paths.md)
- 正文　[线程映射、尾部保护与内核抽取](../../book/courses/compiler-architecture/targets/mapping.md)
- 正文　[模块装载、内核参数与宿主调用约定](../../book/courses/compiler-architecture/targets/abi.md)
- 正文　[从库调用到设备结果的执行证据](../../book/courses/compiler-architecture/targets/dispatch.md)

</details>

<details id="chapter-compiler-architecture-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>异步执行与资源回收</strong><small>正文</small></summary>
<p class="chapter-points">从同步程序恢复真实依赖 · 就绪、读完、释放与结果可见 · 由关键路径下界到可行调度 · 多请求与设备错误时的资源寿命</p>

- 正文　[从串行调用恢复异步依赖图](../../book/courses/compiler-architecture/targets/dependencies.md)
- 正文　[复制、映射与输入缓冲区的最后一次读取](../../book/courses/compiler-architecture/targets/overwrite.md)
- 正文　[关键路径下界、资源约束与可行调度](../../book/courses/compiler-architecture/targets/schedule.md)
- 正文　[完成通知、异步回收与失败后的资源寿命](../../book/courses/compiler-architecture/targets/lifetime.md)
- 正文　[独立实践　为共享输入设计一份可执行的异构方案](../../book/courses/compiler-architecture/targets/practice.md)

</details>

<p id="topic-compiler-architecture-7" class="outline-topic"><span>动态编译、投机与反馈</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-27" class="outline-chapter" data-keys="动态编译、方法编译、跟踪 jit、内联缓存、投机优化、分层编译">
<summary><span>27</span><strong>解释器、跟踪编译与分层执行</strong><small>正文</small></summary>
<p class="chapter-points">程序位置和解释器帧 · 方法入口编译与热路径跟踪 · 热点阈值、层级提升和投机依赖 · 编译预算耗尽后的执行</p>

- 正文　[解释器的程序位置、调用帧与可暂停执行](../../book/courses/compiler-architecture/feedback/frames.md)
- 正文　[方法编译、跟踪编译与路径守卫](../../book/courses/compiler-architecture/feedback/units.md)
- 正文　[调用点反馈、内联缓存与投机依赖](../../book/courses/compiler-architecture/feedback/dependencies.md)
- 正文　[分层编译的热点阈值、提升时机与预算](../../book/courses/compiler-architecture/feedback/tiers.md)

</details>

<details id="chapter-compiler-architecture-28" class="outline-chapter" data-keys="osr、去优化、反优化、循环切换、逆优化">
<summary><span>28</span><strong>栈上替换与去优化时的状态重建</strong><small>正文</small></summary>
<p class="chapter-points">循环回边上的 OSR · 从机器值恢复局部变量和内联帧 · 写入前后的安全点 · 入口重选和中途恢复的正确性</p>

- 正文　[栈上替换与循环的第二个入口](../../book/courses/compiler-architecture/feedback/osr.md)
- 正文　[去优化的恢复映射与内联帧重建](../../book/courses/compiler-architecture/feedback/rebuild.md)
- 正文　[恢复点的正确性、可见效果与守卫移动](../../book/courses/compiler-architecture/feedback/proof.md)
- 正文　[从 V8 的字节码与执行记录定位一次去优化](../../book/courses/compiler-architecture/feedback/engine.md)

</details>

<details id="chapter-compiler-architecture-29" class="outline-chapter" data-keys="间接调用提升、续执行、pgo、反馈驱动优化">
<summary><span>29</span><strong>剖面反馈与代码布局</strong><small>正文</small></summary>
<p class="chapter-points">插桩、采样及源位置对应 · 调用目标提升、内联和热冷分离 · 旧剖面遇到分布漂移 · 分解同一批请求的编译和执行成本</p>

- 正文　[剖面反馈的采集、归属与信息损失](../../book/courses/compiler-architecture/feedback/profiles.md)
- 正文　[间接调用提升、内联与未命中路径](../../book/courses/compiler-architecture/feedback/promotion.md)
- 正文　[基本块布局、热路径直落与冷代码](../../book/courses/compiler-architecture/feedback/layout.md)
- 正文　[剖面漂移、首次失配与重新编译的收益](../../book/courses/compiler-architecture/feedback/drift.md)
- 正文　[PyTorch 断图后的续执行与版本重选](../../book/courses/compiler-architecture/feedback/continuations.md)
- 正文　[独立实践　为可暂停的批处理程序设计两条执行路径](../../book/courses/compiler-architecture/feedback/practice.md)

</details>

<p id="topic-compiler-architecture-8" class="outline-topic"><span>系统演进与研究</span><a href="#course-compiler-architecture">回到课首 ↑</a></p>

<details id="chapter-compiler-architecture-30" class="outline-chapter" data-keys="softmax">
<summary><span>30</span><strong>新计算语义怎样改变旧架构</strong><small>正文</small></summary>
<p class="chapter-points">从逐点消费者转到跨列归一化 · 领域操作、分解与库实现的竞争 · 在旧目标上保留通用路径 · 检验已有优化的隐含假设</p>

- 正文　[从逐点后处理到逐行 Softmax](../../book/courses/compiler-architecture/evolution/dependence.md)
- 正文　[领域操作、分解与实现选择的时机](../../book/courses/compiler-architecture/evolution/lowering.md)
- 正文　[旧目标的实现覆盖与通用路径](../../book/courses/compiler-architecture/evolution/coverage.md)
- 正文　[融合后的存储寿命与旧优化的反例](../../book/courses/compiler-architecture/evolution/audit.md)

</details>

<details id="chapter-compiler-architecture-31" class="outline-chapter" data-keys="版本迁移、二进制兼容">
<summary><span>31</span><strong>接口演进与版本兼容</strong><small>正文</small></summary>
<p class="chapter-points">源级兼容、可重编和二进制兼容 · 旧模型遇到新运行时或新设备 · 数据、代码和计划的迁移 · 缩减跨版本故障</p>

- 正文　[源代码、模型语义与二进制兼容](../../book/courses/compiler-architecture/evolution/interfaces.md)
- 正文　[旧客户端加载新库时需要什么](../../book/courses/compiler-architecture/evolution/binary.md)
- 正文　[ONNX Softmax 的版本迁移与轴语义](../../book/courses/compiler-architecture/evolution/axis.md)
- 正文　[制品迁移、计划失效与跨版本故障定位](../../book/courses/compiler-architecture/evolution/migration.md)

</details>

<details id="chapter-compiler-architecture-32" class="outline-chapter" data-keys="系统架构、独立设计、编译器架构设计、原型验证、评分服务">
<summary><span>32</span><strong>部署约束下的编译器架构设计与原型验证</strong><small>正文</small></summary>
<p class="chapter-points">从分类输出推导分数的计算与保存需求 · 专用代码和解释计划的选择时机 · 用原型验证重算、掩码和拒绝条件 · 单次读取与浮点次序 · 评分服务跨版本、跨设备的重试条件</p>

- 正文　[分类推理的输出语义与计算需求](../../book/courses/compiler-architecture/evolution/brief.md)
- 正文　[生成专用代码，还是由运行时解释执行计划](../../book/courses/compiler-architecture/evolution/systems.md)
- 正文　[用可执行原型验证重算策略与计划合法性](../../book/courses/compiler-architecture/evolution/probe.md)
- 正文　[单次读取约束下的 Softmax 算法重构](../../book/courses/compiler-architecture/evolution/redesign.md)
- 正文　[综合案例　评分服务的端到端执行与故障恢复](../../book/courses/compiler-architecture/evolution/service.md)

</details>

<details id="chapter-compiler-architecture-33" class="outline-chapter" data-keys="候选搜索、实验归因">
<summary><span>33</span><strong>架构选择的实验研究</strong><small>正文</small></summary>
<p class="chapter-points">用小图穷举区分表示、搜索和估价损失 · 固定编译预算比较两种策略 · 在留出的程序和请求分布上复测 · 给出能推翻原判断的结果</p>

- 正文　[怎样为架构实验定义一个可穷举的实现空间](../../book/courses/compiler-architecture/evolution/space.md)
- 正文　[表示、搜索与最终选择的损失分解](../../book/courses/compiler-architecture/evolution/loss.md)
- 正文　[编译预算、试跑噪声与独立复测](../../book/courses/compiler-architecture/evolution/budget.md)
- 正文　[留出程序、请求分布与架构结论的适用范围](../../book/courses/compiler-architecture/evolution/evidence.md)
- 正文　[独立结课设计　交付一套能应对条件变化的编译系统](../../book/courses/compiler-architecture/evolution/practice.md)

</details>

</details>

<details id="course-compiler-engineering" class="outline-course" data-keys="源码、构建、调试、开源、补丁、回归、Issue、编译器工程、回归测试、增量构建、性能回归、失败缩减">
<summary>编译器工程实践 <small>· 8 章</small></summary>

可复现构建、生成文件与注册、调试和测试、回归归因、兼容性与真实补丁

<p id="topic-compiler-engineering-1" class="outline-topic"><span>从构建到定位编译入口</span></p>

<details id="chapter-compiler-engineering-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>还原一次构建</strong><small>可参阅</small></summary>
<p class="chapter-points">输入、版本和目标 · 打印编译阶段 · 识别缓存命中 · 区分实际产物和预期路径</p>

参阅　[源码与实验版本基线](../../notes/compile/triton/guides/version_baseline.md) · [构建 triton-opt 与运行单 Pass](../../notes/compile/triton/guides/source_build.md)

</details>

<details id="chapter-compiler-engineering-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>在源码里找到入口</strong><small>可参阅</small></summary>
<p class="chapter-points">宿主调用和驱动器 · 注册表和生成文件 · 搜索操作定义与实际调用者 · 断点与日志 · 对照生成式注册表与动态加载的扩展，跟到实际运行的版本</p>

参阅　[沿一个变化阅读 MLIR 源码](../../notes/compile/mlir/guides/source_reading.md)

</details>

<details id="chapter-compiler-engineering-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>生成代码与构建边界</strong><small>规划中</small></summary>
<p class="chapter-points">从定义到生成声明、对象文件和实际装载的插件 · 区分头文件、缓存和错误二进制造成的假象 · 在干净环境核对最小依赖</p>

</details>

<p id="topic-compiler-engineering-2" class="outline-topic"><span>从局部修改到可维护的补丁</span></p>

<details id="chapter-compiler-engineering-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>最小修改与测试</strong><small>可参阅</small></summary>
<p class="chapter-points">编译工具和依赖 · 改一条规则 · 正例、拒绝例与边界输入 · IR 测试和执行测试</p>

参阅　[局部源码修改与正反例](../../notes/compile/triton/guides/local_changes.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md)

</details>

<details id="chapter-compiler-engineering-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>从失败现象到根因</strong><small>可参阅</small></summary>
<p class="chapter-points">程序缩减 · 定位第一个错误阶段 · 区分生成错误与运行错误 · 跨版本回归</p>

参阅　[从失败 Pipeline 到最小复现](../../notes/compile/mlir/guides/debugging.md) · [观察产物、缩减输入与定位 Pass](../../notes/compile/triton/guides/debugging.md)

</details>

<details id="chapter-compiler-engineering-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>性能回归调查</strong><small>可参阅</small></summary>
<p class="chapter-points">确定可比较基线 · 生成程序差异 · 机器计数与测量误差 · 判断影响范围</p>

参阅　[数值误差、边界输入与性能证据](../../notes/compile/mlir/guides/numerics_performance.md)

</details>

<details id="chapter-compiler-engineering-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>演进中的编译器接口</strong><small>规划中</small></summary>
<p class="chapter-points">变更一个 IR 字段、序列化版本或调用约定 · 读旧程序、写新程序、拒绝不兼容组合 · 下游工具与回滚验证</p>

</details>

<details id="chapter-compiler-engineering-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>从 Issue 到可维护的补丁</strong><small>规划中</small></summary>
<p class="chapter-points">复现历史问题 · 决定修复层次 · 兼容性和长期测试 · 评审意见与设计说明</p>

</details>

</details>

<details id="course-mlir" class="outline-course" data-keys="MLIR、方言">
<summary>MLIR 与多层中间表示 <small>· 72 章</small></summary>

多层表示、重写与分析、方言与接口、转换与调用、结构化张量、缓冲化与调度、向量与设备、工具与领域扩展、验证与独立设计　[进入课程](../courses/mlir/index.md)

<nav class="topic-jumps" aria-label="MLIR 与多层中间表示的专题"><a href="#topic-mlir-1">读懂并构造一段 IR</a><a href="#topic-mlir-2">修改 IR、组织规则与管线</a><a href="#topic-mlir-3">把一项新语义做成方言</a><a href="#topic-mlir-4">让分析决定一次变换</a><a href="#topic-mlir-5">跨方言转换</a><a href="#topic-mlir-6">张量值与结构化算子</a><a href="#topic-mlir-7">张量、缓冲与一条可调用的基线</a><a href="#topic-mlir-8">结构化调度与依赖</a><a href="#topic-mlir-9">向量语义与目标选择</a><a href="#topic-mlir-10">设备程序与异构交付</a><a href="#topic-mlir-11">开发调试与交付工具</a><a href="#topic-mlir-12">领域方言与互操作</a><a href="#topic-mlir-13">领域表示与研究方法</a><a href="#topic-mlir-14">独立贯通的算子实践</a></nav>

<p id="topic-mlir-1" class="outline-topic"><span>读懂并构造一段 IR</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-1" class="outline-chapter" data-keys="多层中间表示">
<summary><span>1</span><strong>MLIR 如何在同一段程序里保留多层表示</strong><small>正文</small></summary>
<p class="chapter-points">从整张矩阵到逐元素分块与生产者融合 · 由输出块推导输入切片与累加初值 · 操作、方言与抽象层次 · 由选择结果到汇合参数 · 构造、变换与调用</p>

- 正文　[MLIR 如何在同一段程序里保留多层表示](../../book/courses/mlir/representation/representations.md)

参阅　[从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)

</details>

<details id="chapter-mlir-2" class="outline-chapter" data-keys="operation、opoperand、mlircontext、operationequivalence">
<summary><span>2</span><strong>MLIR 的对象模型与定义使用关系</strong><small>正文</small></summary>
<p class="chapter-points">从 Operation、Region、Block 找到一条加法 · 操作结果与块参数 · 操作数槽和 SSA 使用链 · 通用打印格式与矩阵乘加的区域 · MLIRContext 中的类型唯一化、对象身份与重解析后的结构对应</p>

- 正文　[MLIR 的对象模型与定义使用关系](../../book/courses/mlir/representation/ir-model.md)

参阅　[Builtin：模块与公共基础](../../notes/compile/mlir/dialects/builtin.md) · [阅读、验证 IR 与定位源码](../../notes/compile/mlir/guides/inspecting_ir.md)

</details>

<details id="chapter-mlir-3" class="outline-chapter" data-keys="insertionguard、owningopref、operationstate、opbuilder">
<summary><span>3</span><strong>用 OpBuilder 构造第一个 MLIR 函数</strong><small>正文</small></summary>
<p class="chapter-points">从签名到入口块参数 · 常量属性与值 · 从 OperationState 到结果类型推断和插入点 · 终结操作与诊断 · 结构验证与错译 · 对象所有权、插入点恢复和定义支配使用</p>

- 正文　[用 OpBuilder 构造第一个 MLIR 函数](../../book/courses/mlir/representation/building-ir.md)

参阅　[类型、Attribute 与 Properties](../../notes/compile/mlir/core/types_attributes.md) · [C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md)

</details>

<details id="chapter-mlir-4" class="outline-chapter" data-keys="blockargument">
<summary><span>4</span><strong>SSA 与块参数</strong><small>正文</small></summary>
<p class="chapter-points">两条可达路径给 x 不同的定义 · 比较谓词和条件边 · 后继实参与块参数逐项对应 · 原值仍可共用，新值需要汇合 · 只在左边定义的值为何不能在出口直接使用 · 支配与图区域的适用范围</p>

- 正文　[SSA 与块参数](../../book/courses/mlir/representation/values-ssa.md)

参阅　[CF 与沿边传值](../../notes/compile/mlir/dialects/cf.md) · [Arith：标量计算与数值语义](../../notes/compile/mlir/dialects/arith.md)

</details>

<details id="chapter-mlir-5" class="outline-chapter" data-keys="scf、scf.if">
<summary><span>5</span><strong>scf.if 怎样从选中的区域取得结果</strong><small>正文</small></summary>
<p class="chapter-points">同一选择从 cf 到 scf.if · 由父操作决定入口、捕获和退出 · yield 与函数返回 · select 两个输入何时已求值 · 多块 execute_region 与多路 index_switch 的出口</p>

- 正文　[scf.if 怎样从选中的区域取得结果](../../book/courses/mlir/representation/region-results.md)

参阅　[多块区域与多路选择](../../notes/compile/mlir/dialects/scf/regions_switch.md)

</details>

<details id="chapter-mlir-6" class="outline-chapter" data-keys="scf.for、循环携带变量">
<summary><span>6</span><strong>循环携带的值</strong><small>正文</small></summary>
<p class="chapter-points">以正数之和推导前缀不变量 · scf.for 的初值、迭代参数、回传和结果 · 空输入与原样回传的错误循环 · 展开为 CFG 时的索引和值 · scf.while 两个区域可传递不同类型序列 · 从空张量到完整矩阵的覆盖不变量</p>

- 正文　[循环携带的值](../../book/courses/mlir/representation/loop-carried-values.md)

参阅　[贯通教程：从算法读懂 MLIR](../../notes/compile/mlir/tutorials/reading_ir.md) · [SCF While：两区域循环协议](../../notes/compile/mlir/dialects/scf/while.md)

</details>

<details id="chapter-mlir-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>符号表、作用域与区域隔离</strong><small>正文</small></summary>
<p class="chapter-points">Operation 的直接输入、捕获、包含与执行 · 从函数签名读直接与间接调用 · SSA 引用、符号路径和可见性 · 嵌套符号表、查找起点与重命名 · 可以捕获外层值的区域和隔离操作 · 调用关系图为何不同于包含树</p>

- 正文　[符号表、作用域与区域隔离](../../book/courses/mlir/representation/symbols.md)

参阅　[Func：定义、调用与返回](../../notes/compile/mlir/dialects/func.md)

</details>

<details id="chapter-mlir-8" class="outline-chapter" data-keys="mlir 前端">
<summary><span>8</span><strong>从语法树生成 MLIR 并验证结果</strong><small>正文</small></summary>
<p class="chapter-points">把绑定好的声明映到当前值，退出作用域时移去局部绑定 · 每条路径交回可继续插入的块和环境 · 两侧继续、只有一侧继续、两侧都返回 · 何时传新块参数，何时恢复外层插入点 · 用延续生成嵌套选择、比较公共出口和静态膨胀 · 为一个计数循环造出初值、迭代参数、回边和出口 · 拒绝缺失返回，定位生成错误 · 源文件到 CPU 的四路对照 · 陌生函数的独立构造</p>

- 正文　[从语法树生成带块参数的 SSA](../../book/courses/mlir/representation/from-tree.md)
- 正文　[在嵌套的 scf.if 中处理提前返回](../../book/courses/mlir/representation/structured.md)
- 正文　[从源文件到 CPU，怎样验证编译结果](../../book/courses/mlir/representation/source-to-cpu.md)

参阅　[C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md)

</details>

<p id="topic-mlir-2" class="outline-topic"><span>修改 IR、组织规则与管线</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>修改 IR 与编写回归测试</strong><small>正文</small></summary>
<p class="chapter-points">将第 8 章的 CF 与 SCF 交给同一工具，区分未注册、验证失败和未命中 · 沿 use 槽更新同一 user 的两处引用，再加入第二个 user · 支配、类型、迭代器与删除时机 · 从 i32 加零到加一、i64、带标志的拒绝对照 · 用 FileCheck 约束引用，用实际调用检查事件</p>

- 正文　[从两种控制流开始写 MLIR Pass](../../book/courses/mlir/rewriting/first-pass.md)
- 正文　[SSA 使用链与操作数替换](../../book/courses/mlir/rewriting/uses.md)
- 正文　[IRRewriter 的替换语义与遍历安全](../../book/courses/mlir/rewriting/replace.md)
- 正文　[用 FileCheck 和调用记录验证改写](../../book/courses/mlir/rewriting/regression.md)

参阅　[C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md) · [实现并测试一个小 Pass：从规则到编译器工具](../../notes/compile/mlir/tutorials/first_pass.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md) · [Pass 与 pipeline：组织一次 IR 变换](../../notes/compile/mlir/compiler/transforms/passes.md)

</details>

<details id="chapter-mlir-10" class="outline-chapter" data-keys="irmapping">
<summary><span>10</span><strong>IR 移动与克隆中的引用、支配和作用域</strong><small>正文</small></summary>
<p class="chapter-points">区域中的插入点、前驱和捕获 · 移动时同步块参数、边实参与后继 · 按定义次序建立 IRMapping，分别画出内部值和外部引用 · 克隆后支配正确、来源却错误的程序 · 另查符号改名、未知使用者与隔离边界</p>

- 正文　[跨区域移动操作时的支配与执行条件](../../book/courses/mlir/rewriting/move.md)
- 正文　[用 IRMapping 克隆带捕获的区域](../../book/courses/mlir/rewriting/clone.md)
- 正文　[合流块参数与前驱边的同步修改](../../book/courses/mlir/rewriting/edges.md)
- 正文　[符号改名与跨函数引用](../../book/courses/mlir/rewriting/rename.md)

参阅　[C++ IR API：从读取对象到安全地修改 IR](../../notes/compile/mlir/compiler/transforms/ir_api.md) · [CFG 克隆、移动与符号维护](../../notes/compile/mlir/compiler/transforms/ir_maintenance.md) · [支配、活跃性与操作移动](../../notes/compile/mlir/compiler/analysis/dominance_liveness.md)

</details>

<details id="chapter-mlir-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>副作用与可推测执行</strong><small>正文</small></summary>
<p class="chapter-points">读写的资源、作用对象、阶段和递归效果 · 结果无人使用、可重复求值与可提前执行的不同判断 · 不执行循环时能否先除一次 · i32 除数 2、−1 与未知值的对照 · 由无接口的操作检验保守行为</p>

- 正文　[内存效果接口中的资源、对象与阶段](../../book/courses/mlir/rewriting/effects.md)
- 正文　[无用操作删除与重复读取的条件](../../book/courses/mlir/rewriting/dead.md)
- 正文　[零次循环与整数除法的可推测性](../../book/courses/mlir/rewriting/speculation.md)

参阅　[内存、效果与优化边界](../../notes/compile/mlir/core/effects.md) · [效果的对象、资源与阶段](../../notes/compile/mlir/compiler/analysis/resources_effects.md)

</details>

<details id="chapter-mlir-12" class="outline-chapter" data-keys="rewriting、patternrewriter、folding">
<summary><span>12</span><strong>改写模式、折叠与规范化</strong><small>正文</small></summary>
<p class="chapter-points">在 PatternRewriter 中匹配、修改和通知 · 匹配失败为什么不能留下半次修改 · fold 能交还已有值、属性或原地更新的哪些结果 · 比较小 Pass 与规范化的日志 · 同一终态怎样由不同机制得到</p>

- 正文　[改写模式的匹配、替换与通知](../../book/courses/mlir/rewriting/pattern.md)
- 正文　[操作折叠、常量物化与规范化](../../book/courses/mlir/rewriting/fold.md)
- 正文　[用匹配记录区分折叠与模式改写](../../book/courses/mlir/rewriting/attribution.md)

参阅　[PatternRewriter：把一次 IR 修改写成可应用的规则](../../notes/compile/mlir/compiler/transforms/rewriting.md) · [改写驱动：规则如何协作与收敛](../../notes/compile/mlir/compiler/transforms/rewrite_drivers.md)

</details>

<details id="chapter-mlir-13" class="outline-chapter" data-keys="贪心改写、终止性与合流性">
<summary><span>13</span><strong>重写系统的终止性、合流性与贪心驱动</strong><small>正文</small></summary>
<p class="chapter-points">把规则看成一步关系 · 两条都能匹配的规则怎样分叉 · 给出下降度量，判断局部峰能否重新汇合 · 分开等价、终止和唯一正规形 · 工作表、遍历、benefit、重新入队与迭代限额 · 构造语义相同却错过下一条匹配的两种终态</p>

- 正文　[改写关系、语义等价与正规形](../../book/courses/mlir/rewriting/systems.md)
- 正文　[终止性、局部合流与唯一正规形](../../book/courses/mlir/rewriting/confluence.md)
- 正文　[贪心改写的工作表与重复匹配](../../book/courses/mlir/rewriting/worklist.md)
- 正文　[PatternBenefit 与改写预算的边界](../../book/courses/mlir/rewriting/limits.md)

</details>

<details id="chapter-mlir-14" class="outline-chapter" data-keys="pass、mlir 架构、passmanager、分析失效、编译流水线">
<summary><span>14</span><strong>Pass 管线与分析失效</strong><small>正文</small></summary>
<p class="chapter-points">从注册到 OperationPass、管线锚点与嵌套 · 并行运行对可见对象和写入范围的限制 · AnalysisManager 按谁缓存，何时重新求值 · 显式保留一项错误结论与全量重算对照 · 交换小 Pass 和规范化的顺序，沿失败信号、诊断与 IR 转储回查</p>

- 正文　[Pass 注册、管线嵌套与并行边界](../../book/courses/mlir/rewriting/pipeline.md)
- 正文　[AnalysisManager 的缓存与失效](../../book/courses/mlir/rewriting/invalidation.md)
- 正文　[从失败转储定位错误的分析保留声明](../../book/courses/mlir/rewriting/diagnosis.md)
- 正文　[操作接口怎样影响通用变换](../../book/courses/mlir/rewriting/contracts.md)
- 正文　[独立实践　消除分支合流处的冗余结果](../../book/courses/mlir/rewriting/practice.md)

参阅　[Pass 与 pipeline：组织一次 IR 变换](../../notes/compile/mlir/compiler/transforms/passes.md) · [分析结果的缓存与失效](../../notes/compile/mlir/compiler/analysis/caching.md) · [实现并测试一个小 Pass：从规则到编译器工具](../../notes/compile/mlir/tutorials/first_pass.md)

</details>

<p id="topic-mlir-3" class="outline-topic"><span>把一项新语义做成方言</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-15" class="outline-chapter" data-keys="dialect、ods、ir 验证">
<summary><span>15</span><strong>用 ODS 定义和验证整数限幅操作</strong><small>正文</small></summary>
<p class="chapter-points">把整数限幅与带饱和的算术区分开 · 从 my.add 实例读回 ODS、生成的声明与定义、链接和注册 · 为 my.clamp 规定位宽、边界和非法区间 · 构造器、结构约束、验证顺序及诊断定位</p>

- 正文　[整数限幅的语义与边界](../../book/courses/mlir/dialect/clamp.md)
- 正文　[从 my.add 到 ODS、代码生成与方言注册](../../book/courses/mlir/dialect/registration.md)
- 正文　[限幅操作的操作数、属性与结果](../../book/courses/mlir/dialect/fields.md)
- 正文　[构造器与验证器在何时拒绝非法 IR](../../book/courses/mlir/dialect/verification.md)

参阅　[自定义操作与 Dialect 接入](../../notes/compile/mlir/compiler/ir_definition/dialect_basics.md) · [操作定义：语义、字段与验证](../../notes/compile/mlir/compiler/ir_definition/op_definition.md)

</details>

<details id="chapter-mlir-16" class="outline-chapter" data-keys="属性字典">
<summary><span>16</span><strong>变长操作数分组与 MLIR 自定义语法</strong><small>正文</small></summary>
<p class="chapter-points">两组变长操作数如何恢复各自边界 · 可选段、结果段与分段属性 · 通用装配形式和自定义解析打印的往返条件 · 默认值、省略和 Properties 的存放与访问 · 用空段及歧义反例检验</p>

- 正文　[变长操作数的分段与可选参数](../../book/courses/mlir/dialect/segments.md)
- 正文　[嵌套变长组、空组与结果分段](../../book/courses/mlir/dialect/nested-groups.md)
- 正文　[操作属性、默认值与 Properties](../../book/courses/mlir/dialect/properties.md)
- 正文　[声明式装配格式与手写解析打印](../../book/courses/mlir/dialect/assembly.md)

参阅　[可变参数分组与操作属性存储](../../notes/compile/mlir/compiler/ir_definition/complex_ods.md) · [解析与打印：文本和 IR 对象的对应](../../notes/compile/mlir/compiler/ir_definition/assembly_format.md)

</details>

<details id="chapter-mlir-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>类型和属性的内部实现</strong><small>正文</small></summary>
<p class="chapter-points">同一范围放在操作、属性或类型会约束哪些使用者 · 存储键等价、哈希与上下文内唯一化 · 数组参数的拷贝和分配器寿命 · 递归类型的受限可变性 · 改变保证后怎样处理已有引用</p>

- 正文　[把整数范围写进属性还是结果类型](../../book/courses/mlir/dialect/refinement.md)
- 正文　[存储键、哈希与上下文内的类型唯一化](../../book/courses/mlir/dialect/uniquing.md)
- 正文　[数组类型参数的拷贝与分配器寿命](../../book/courses/mlir/dialect/array-storage.md)
- 正文　[递归类型怎样在身份确定后补全定义](../../book/courses/mlir/dialect/recursive-types.md)

参阅　[自定义 Attribute 与 Type：参数与结果契约](../../notes/compile/mlir/compiler/ir_definition/types_attributes.md) · [参数存储、类型身份与接口消费](../../notes/compile/mlir/compiler/ir_definition/storage_interfaces.md) · [类型、Attribute 与 Properties](../../notes/compile/mlir/core/types_attributes.md)

</details>

<details id="chapter-mlir-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>带 Region 的操作设计、验证与控制流</strong><small>正文</small></summary>
<p class="chapter-points">先规定执行一次的入口、捕获、参数、yield 与结果，再加入可以跳过的出口 · 分层验证与跨区域约束 · 合法嵌套不等于真实控制流 · 在父操作、区域和终结操作之间交接数据</p>

- 正文　[单块 Region 的入口参数、捕获与返回](../../book/courses/mlir/dialect/scope.md)
- 正文　[Region 验证的次序与跨边类型约束](../../book/courses/mlir/dialect/region-verifier.md)
- 正文　[可跳过的区域与 scf.if 展开](../../book/courses/mlir/dialect/guarded.md)

参阅　[Region 操作：执行协议、传值与验证](../../notes/compile/mlir/compiler/ir_definition/regions_assembly.md)

</details>

<details id="chapter-mlir-19" class="outline-chapter" data-keys="regionbranchopinterface、trait、interface">
<summary><span>19</span><strong>Trait 与 Interface 如何让通用算法读懂方言</strong><small>正文</small></summary>
<p class="chapter-points">Trait、操作接口、类型接口和方言接口的承诺对象 · 生成的分派和外部模型注册 · 比较三种限幅的 StaticBounds、效果和可推测性 · RegionBranchOpInterface 如何说明前驱与值 · 由错误承诺与未提供承诺区分错算和漏优化 · 动手改外部模型，检查上界、改写与执行</p>

- 正文　[Trait 与接口分别把什么交给通用算法](../../book/courses/mlir/dialect/traits.md)
- 正文　[操作接口的分派与外部模型注册](../../book/courses/mlir/dialect/models.md)
- 正文　[用范围上界消除比较，错误接口会怎样](../../book/courses/mlir/dialect/consumer.md)
- 正文　[RegionBranchOpInterface 的控制流边与传值](../../book/courses/mlir/dialect/region-edges.md)
- 正文　[动手扩展限幅操作的范围模型](../../book/courses/mlir/dialect/model-lab.md)

参阅　[通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md) · [区域、循环与调用的接口协议](../../notes/compile/mlir/compiler/ir_definition/region_interfaces.md)

</details>

<details id="chapter-mlir-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>从类型推断到动态形状</strong><small>正文</small></summary>
<p class="chapter-points">结果类型推断、运行时尺寸值与动态维相等分别要证明什么 · 由操作数重新构造结果形状 · Shape 约束、witness 和判断的有效位置 · 静态细化后怎样修复使用者 · 构造会失败的广播形状</p>

- 正文　[结果类型推断能确定哪些形状信息](../../book/courses/mlir/dialect/inference.md)
- 正文　[形状具体化与 tensor.dim 的前移](../../book/courses/mlir/dialect/reification.md)
- 正文　[广播条件、Shape 约束与 witness](../../book/courses/mlir/dialect/witness.md)
- 正文　[静态形状细化与函数返回类型的修复](../../book/courses/mlir/dialect/refinement-users.md)

参阅　[结果类型推导与运行时形状](../../notes/compile/mlir/compiler/ir_definition/type_shape_inference.md) · [Shape 计算、约束与 Witness](../../notes/compile/mlir/dialects/extensions/shape.md)

</details>

<details id="chapter-mlir-21" class="outline-chapter" data-keys="pdll、pdl">
<summary><span>21</span><strong>声明式改写的 DRR、PDL 与 PDLL</strong><small>正文</small></summary>
<p class="chapter-points">把第 12 章的手写规则换成已定义的 my 操作 · 从 DRR 的树模式到生成的 C++ · 由 PDLL 追到 PDL、匹配与执行 · DAG 共享、多个使用者与原生约束 · 保持同样的正反例，比较各实现能排除哪些错误</p>

- 正文　[共享表达式上的加零改写](../../book/courses/mlir/dialect/sharing.md)
- 正文　[从 DRR 树模式到生成的 C++ 改写](../../book/courses/mlir/dialect/drr.md)
- 正文　[从 PDLL 到 PDL 和匹配解释器](../../book/courses/mlir/dialect/pdl.md)
- 正文　[C++、DRR 与 PDLL 的匹配结果和错误定位](../../book/courses/mlir/dialect/pattern-checks.md)
- 正文　[独立实践　定义并验证一条区间选择操作](../../book/courses/mlir/dialect/practice.md)

参阅　[声明式改写：DRR、PDL 与 PDLL](../../notes/compile/mlir/compiler/transforms/declarative_patterns.md) · [自定义操作与 Dialect 接入](../../notes/compile/mlir/compiler/ir_definition/dialect_basics.md)

</details>

<p id="topic-mlir-4" class="outline-topic"><span>让分析决定一次变换</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-22" class="outline-chapter" data-keys="支配性">
<summary><span>22</span><strong>支配、活跃性与别名查询</strong><small>正文</small></summary>
<p class="chapter-points">块内次序、块间支配与区域类型 · 沿边使用与区域的活跃范围 · 比较相同地址和相同内存内容 · 从 AliasAnalysis、ModRef 到转发的剩余条件 · 查询前后改一次 IR，定位过期结论</p>

- 正文　[支配关系与 SSA 值的可用位置](../../book/courses/mlir/analysis/dominance.md)
- 正文　[块参数、沿边使用与活跃性分析](../../book/courses/mlir/analysis/liveness.md)
- 正文　[两次加载之间的别名与地址重叠](../../book/courses/mlir/analysis/alias.md)
- 正文　[ModRef 查询与加载复用的充分条件](../../book/courses/mlir/analysis/modref.md)

参阅　[支配、活跃性与操作移动](../../notes/compile/mlir/compiler/analysis/dominance_liveness.md) · [别名、效果与内存依赖](../../notes/compile/mlir/compiler/analysis/alias_effects.md)

</details>

<details id="chapter-mlir-23" class="outline-chapter" data-keys="dataflowsolver">
<summary><span>23</span><strong>用 DataFlowSolver 构造数据流分析</strong><small>正文</small></summary>
<p class="chapter-points">从一轮加 16 和一轮加 8 的回边抽出状态 · 分开初始、不可达和无法保证 · 由分析锚点、值、程序点与依赖登记恢复一次入队 · 合流何时触发通知 · 有限高度、迟到贡献和漏订阅 · 最小值传递的单调性反例与订阅开销 · 用机制推演对照源码</p>

- 正文　[从循环回边推导三种格状态](../../book/courses/mlir/analysis/lattice.md)
- 正文　[DataFlowSolver 的状态、锚点与程序点](../../book/courses/mlir/analysis/anchors.md)
- 正文　[实现稀疏前向分析的传递函数](../../book/courses/mlir/analysis/transfer.md)
- 正文　[状态订阅与工作项的重新入队](../../book/courses/mlir/analysis/subscriptions.md)
- 正文　[固定点、订阅开销与遗失的依赖](../../book/courses/mlir/analysis/convergence.md)

参阅　[数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md)

</details>

<details id="chapter-mlir-24" class="outline-chapter" data-keys="区域分支、上下文敏感性、调用摘要">
<summary><span>24</span><strong>区域分支、调用与稀疏传播的边界</strong><small>正文</small></summary>
<p class="chapter-points">将同一合流写成 cf、scf.if 和带出口的自定义操作 · 逐位对应后继输入、传递值和内部产生的结果 · 由零次执行与回传推导两条流 · 已知直接调用、外部声明与未知目标的保守路径 · 关掉一份接口模型，区分求解器没有边与传递函数没有结论</p>

- 正文　[可执行边和块参数怎样配对](../../book/courses/mlir/analysis/edges.md)
- 正文　[区域分支的前驱、入口参数与操作结果](../../book/courses/mlir/analysis/regions.md)
- 正文　[scf.for 的零轮路径与回传方程](../../book/courses/mlir/analysis/carry.md)
- 正文　[直接调用、外部声明与间接调用的返回值](../../book/courses/mlir/analysis/calls.md)
- 正文　[上下文不敏感分析为何会混合不同调用点的信息](../../book/courses/mlir/analysis/contexts.md)

</details>

<details id="chapter-mlir-25" class="outline-chapter" data-keys="循环不变式外提">
<summary><span>25</span><strong>从查询到 CSE、DCE 和 LICM</strong><small>正文</small></summary>
<p class="chapter-points">对同一张候选表分别问表达式相同、定义可用和期间无干扰 · 对照 region 内外的读写、递归效果和未知操作 · 回到有符号除法解释删除与外提的差异 · 核查真实变换的判定和未采用的充分条件</p>

- 正文　[公共子表达式消除怎样找到可复用的定义](../../book/courses/mlir/analysis/cse.md)
- 正文　[两次读取之间的写入与 CSE 的精度](../../book/courses/mlir/analysis/read-cse.md)
- 正文　[从无用结果到整段区域的死代码消除](../../book/courses/mlir/analysis/elimination.md)
- 正文　[循环不变量外提怎样改变执行次数](../../book/courses/mlir/analysis/motion.md)

参阅　[CSE、DCE 与 LICM 的合法性](../../notes/compile/mlir/compiler/analysis/legality.md)

</details>

<details id="chapter-mlir-26" class="outline-chapter" data-keys="staticbounds">
<summary><span>26</span><strong>用取值上界简化整数比较</strong><small>正文</small></summary>
<p class="chapter-points">从程序分析课的最小值进入 my.clamp · 实现 i32 上界、常量、StaticBounds 与未知调用的传递 · CFG、SCF、不可达边与回边 · 稳定后使用结论并保留外部事件 · 交换左右、提早展开、信息不足与消费者不会用的分离试验 · 废弃和重算</p>

- 正文　[用稳定的上界证明有符号比较恒真](../../book/courses/mlir/analysis/proof.md)
- 正文　[最小值的传递函数与单调性证明](../../book/courses/mlir/analysis/minimum.md)
- 正文　[合流前后取最小值为什么会损失精度](../../book/courses/mlir/analysis/precision.md)
- 正文　[从比较替换到分支消除](../../book/courses/mlir/analysis/consumer.md)
- 正文　[修改上界以后，旧证明在哪里失效](../../book/courses/mlir/analysis/stale.md)
- 正文　[展开限幅前后，哪一层能消除比较](../../book/courses/mlir/analysis/lowering.md)
- 正文　[独立实践　证明一个下标检查可以删除](../../book/courses/mlir/analysis/practice.md)

参阅　[数据流事实的传播与收敛](../../notes/compile/mlir/compiler/analysis/dataflow.md) · [通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md)

</details>

<p id="topic-mlir-5" class="outline-topic"><span>跨方言转换</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-27" class="outline-chapter" data-keys="conversion、dialect conversion、方言转换">
<summary><span>27</span><strong>目标合法性与操作改写</strong><small>正文</small></summary>
<p class="chapter-points">给限幅选择合法目标及展开式 · 静态、动态、未知与递归合法性 · 部分、完整与分析转换分别能声称什么 · 模式看到的原操作与 adaptor · 一个模式成功而全局仍失败 · 操作与值的两份记录</p>

- 正文　[转换目标与操作合法性](../../book/courses/mlir/conversion/target.md)
- 正文　[从限幅语义构造转换模式](../../book/courses/mlir/conversion/pattern.md)
- 正文　[部分转换、完整转换与分析转换](../../book/courses/mlir/conversion/modes.md)

参阅　[Dialect Conversion：操作转换与目标合法性](../../notes/compile/mlir/compiler/conversion/operation_conversion.md)

</details>

<details id="chapter-mlir-28" class="outline-chapter" data-keys="typeconverter">
<summary><span>28</span><strong>类型转换与签名</strong><small>正文</small></summary>
<p class="chapter-points">范围类型变为裸整数时承诺去了哪里 · TypeConverter 的规则顺序、拒绝和恒等映射 · 零、一、多结果映射 · SignatureConversion 对应入口块、形参与返回列表 · 何时需要包装调用</p>

- 正文　[范围类型的整数表示与值域保证](../../book/courses/mlir/conversion/range.md)
- 正文　[TypeConverter 的规则顺序与转换失败](../../book/courses/mlir/conversion/rules.md)
- 正文　[函数签名转换与参数位置映射](../../book/courses/mlir/conversion/signature.md)

参阅　[类型转换与函数签名](../../notes/compile/mlir/compiler/conversion/type_conversion.md)

</details>

<details id="chapter-mlir-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>跨越调用、分支与区域的类型转换</strong><small>正文</small></summary>
<p class="chapter-points">沿函数定义、调用者和 return 追踪同一分量 · 同步普通块、跳转实参和后继参数 · 对照区域出口与父操作结果 · 改一端的诊断，index 与目标位宽的关系 · 独立练习　为 cf.cond_br 扩展一种转换模式</p>

- 正文　[函数定义、调用与返回的同步转换](../../book/courses/mlir/conversion/calls.md)
- 正文　[块签名与分支实参的逐边转换](../../book/courses/mlir/conversion/edges.md)
- 正文　[区域结果转换与条件执行的保持](../../book/courses/mlir/conversion/regions.md)
- 正文　[index 的目标位宽与外部调用约定](../../book/courses/mlir/conversion/index-width.md)

参阅　[调用与区域边界转换](../../notes/compile/mlir/compiler/conversion/boundaries.md)

</details>

<details id="chapter-mlir-30" class="outline-chapter" data-keys="materialization">
<summary><span>30</span><strong>混合表示与物化</strong><small>正文</small></summary>
<p class="chapter-points">新生产者同时服务新旧消费者 · 源物化、目标物化及所见类型 · 还未兑现的转换为何能暂存 · 判别可以消解的一对往返和必须生成的真实计算 · 从残留 cast 找到缺口</p>

- 正文　[旧操作数与适配器中的新值](../../book/courses/mlir/conversion/adaptor.md)
- 正文　[源物化与目标物化的方向](../../book/courses/mlir/conversion/material.md)
- 正文　[临时类型转换何时能消去，何时需要实际运算](../../book/courses/mlir/conversion/casts.md)
- 正文　[完整转换之后为什么仍有范围类型](../../book/courses/mlir/conversion/closure.md)

参阅　[混合表示与边界衔接](../../notes/compile/mlir/compiler/conversion/materialization.md)

</details>

<details id="chapter-mlir-31" class="outline-chapter" data-keys="一对多转换">
<summary><span>31</span><strong>一对多类型转换与分量传递</strong><small>正文</small></summary>
<p class="chapter-points">从 pair 到两项的表示关系和位置次序 · 记录旧操作数对应的新范围 · 重复提取与跨调用传递 · 再加入带分支的使用者逐边核对 · 用相同类型的两个分量构造顺序错误</p>

- 正文　[一个 SSA 结果怎样替换成一组值](../../book/courses/mlir/conversion/pieces.md)
- 正文　[二元组跨调用与汇合块的分量次序](../../book/courses/mlir/conversion/route.md)
- 正文　[零分量转换与同型分量错位](../../book/courses/mlir/conversion/arity.md)

参阅　[一个值到多个值的转换](../../notes/compile/mlir/compiler/conversion/one_to_many.md)

</details>

<details id="chapter-mlir-32" class="outline-chapter" data-keys="">
<summary><span>32</span><strong>方言转换驱动器的搜索与回退</strong><small>正文</small></summary>
<p class="chapter-points">合法化图、中间操作和递归边界 · 跟踪一条候选失败后的备选路径 · 哪些改动立即可见、哪些延后应用 · IR 恢复、外部副作用与备选路径的尝试成本 · 对照分析模式、调试记录与版本</p>

- 正文　[合法化图与转换模式的候选排序](../../book/courses/mlir/conversion/graph.md)
- 正文　[候选失败后的回退与延迟替换](../../book/courses/mlir/conversion/rollback.md)
- 正文　[转换日志、监听器与分析模式的副本](../../book/courses/mlir/conversion/trace.md)

参阅　[复杂转换路径与框架行为](../../notes/compile/mlir/compiler/conversion/advanced.md)

</details>

<details id="chapter-mlir-33" class="outline-chapter" data-keys="">
<summary><span>33</span><strong>表示关系与转换的语义正确性</strong><small>正文</small></summary>
<p class="chapter-points">从值对应扩展到块、函数参数与返回 · 比较直接降低和经中间层降低 · 分量错位仍通过验证，为什么加法不够、减法能区分 · 从调用者可见行为推导包装层责任 · 独立参照与有限测试的边界</p>

- 正文　[用表示关系证明两条降低路径](../../book/courses/mlir/conversion/relation.md)
- 正文　[沿每条可达入边证明分量对应](../../book/courses/mlir/conversion/simulation.md)
- 正文　[为转换错误选择能区分实现的调用者](../../book/courses/mlir/conversion/observer.md)

参阅　[一个值到多个值的转换](../../notes/compile/mlir/compiler/conversion/one_to_many.md)

</details>

<details id="chapter-mlir-34" class="outline-chapter" data-keys="标量编译器">
<summary><span>34</span><strong>从自定义方言到可调用的标量编译器</strong><small>正文</small></summary>
<p class="chapter-points">把受限前端、限幅定义、分析、改写和合法化接入同一个工具 · 选择两处观察点记录剩余承诺 · 指定整数边界和外部符号，把 LLVM 方言翻译并链接到宿主 · 同时比较优化版、保守版和独立源语义 · 禁用一项注册、换一个调用者，定位第一个分歧 · 沿已绑定的语法树区分解释器、两版编译和独立实验</p>

- 正文　[从源程序的条件赋值识别限幅](../../book/courses/mlir/conversion/front.md)
- 正文　[合流处的范围证明与保守编译](../../book/courses/mlir/conversion/decision.md)
- 正文　[限幅展开、外部库调用与返回值摘要](../../book/courses/mlir/conversion/library.md)
- 正文　[从 LLVM 方言到可调用的共享库](../../book/courses/mlir/conversion/delivery.md)
- 正文　[用外部事件定位返回值相同的误编译](../../book/courses/mlir/conversion/events.md)
- 正文　[独立实践　为同一函数交付两种调用接口](../../book/courses/mlir/conversion/practice.md)

</details>

<p id="topic-mlir-6" class="outline-topic"><span>张量值与结构化算子</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-35" class="outline-chapter" data-keys="">
<summary><span>35</span><strong>张量值与局部更新</strong><small>正文</small></summary>
<p class="chapter-points">把读写坐标和旧版本的用途标在 SSA 上 · 动态尺寸、提取、插入和拼接 · collapse 与 expand 的元素次序与可逆范围 · 同时交付旧值和新值时哪些信息不能丢</p>

- 正文　[张量的值语义与一次元素更新](../../book/courses/mlir/structured/versions.md)
- 正文　[张量切片的坐标、步长与降阶](../../book/courses/mlir/structured/slices.md)
- 正文　[拼接、分块写回与结果的完整覆盖](../../book/courses/mlir/structured/coverage.md)
- 正文　[轴的合并与展开怎样保持元素次序](../../book/courses/mlir/structured/reshape.md)

参阅　[Tensor 值语义与形状](../../notes/compile/mlir/dialects/tensor/values_shapes.md) · [切片与张量更新](../../notes/compile/mlir/dialects/tensor/slices.md) · [形状变换与元素对应](../../notes/compile/mlir/dialects/tensor/reshape.md) · [从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)

</details>

<details id="chapter-mlir-36" class="outline-chapter" data-keys="linalg">
<summary><span>36</span><strong>Linalg 的索引映射与结构化计算</strong><small>正文</small></summary>
<p class="chapter-points">由迭代器、索引映射、目的操作数与标量区域恢复一次写入 · 广播、置换、归约、收缩与命名操作 · 输出维度如何约束循环域 · 并行轴的声明与归约写冲突 · 初值是否被读取和 K 为零时的结果 · 从导入的乘法重新识别</p>

- 正文　[从 linalg.generic 读出一次结构化计算](../../book/courses/mlir/structured/generic.md)
- 正文　[从操作数形状推导迭代域](../../book/courses/mlir/structured/bounds.md)
- 正文　[目的操作数、归约初值与空迭代域](../../book/courses/mlir/structured/reduction.md)
- 正文　[迭代器类型与并行执行的合法性](../../book/courses/mlir/structured/iterators.md)
- 正文　[矩阵乘加的收缩维与累加过程](../../book/courses/mlir/structured/matmul.md)
- 正文　[从 torch.mm 到命名操作与通用标量区域](../../book/courses/mlir/structured/import.md)
- 正文　[卷积索引映射与尾块的输入范围](../../book/courses/mlir/structured/convolution.md)

参阅　[迭代空间与访问映射](../../notes/compile/mlir/dialects/linalg/iteration_maps.md) · [广播、归约与矩阵乘法](../../notes/compile/mlir/dialects/linalg/structured_computations.md) · [Destination-Passing Style 与结果构造](../../notes/compile/mlir/dialects/linalg/destination_style.md) · [从 PyTorch 矩阵乘法到 Linalg](../../notes/compile/mlir/tutorials/pipelines/frontend.md)

</details>

<details id="chapter-mlir-37" class="outline-chapter" data-keys="结构化分解">
<summary><span>37</span><strong>张量操作的结构化分解与形状约束</strong><small>正文</small></summary>
<p class="chapter-points">为带偏置的收缩选择组合表示或保留专用操作 · 证明访问坐标、归约初值和输出一一对应 · 动态维相容条件由谁建立，未满足时在哪里拒绝 · 新增一个需要返回的中间结果，再检查分解是否合法且足够 · 保留同一份可运行的调度输入</p>

- 正文　[带初值和偏置的矩阵乘法该返回什么](../../book/courses/mlir/structured/contract.md)
- 正文　[静态形状验证与运行时维度检查](../../book/courses/mlir/structured/constraints.md)
- 正文　[将组合操作分解为矩阵乘加与按列加法](../../book/courses/mlir/structured/split.md)
- 正文　[偏置加在归约之前、之中还是之后](../../book/courses/mlir/structured/placement.md)
- 正文　[从张量返回值到 CPU 逐项核对](../../book/courses/mlir/structured/execution.md)
- 正文　[独立实践　为列偏置增加长度一的广播](../../book/courses/mlir/structured/practice.md)

</details>

<p id="topic-mlir-7" class="outline-topic"><span>张量、缓冲与一条可调用的基线</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-38" class="outline-chapter" data-keys="">
<summary><span>38</span><strong>MemRef 与视图</strong><small>正文</small></summary>
<p class="chapter-points">从分配、地址空间和数据指针恢复对象身份 · 用 offset、size、stride 复算地址 · 嵌套 subview 与重新解释的基准差异 · 从两份视图检查重叠与写入条件 · 改布局后调用者仍能看到什么</p>

- 正文　[从张量值到 MemRef 的存储对象](../../book/courses/mlir/buffers/object.md)
- 正文　[偏移、尺寸与步长怎样决定元素地址](../../book/courses/mlir/buffers/address.md)
- 正文　[嵌套 subview 与 reinterpret_cast 的坐标基准](../../book/courses/mlir/buffers/subviews.md)
- 正文　[两个视图何时访问同一格](../../book/courses/mlir/buffers/overlap.md)

参阅　[存储对象与索引访问](../../notes/compile/mlir/dialects/memref/storage.md) · [布局、偏移与步长](../../notes/compile/mlir/dialects/memref/layout.md) · [Subview 与别名关系](../../notes/compile/mlir/dialects/memref/views.md)

</details>

<details id="chapter-mlir-39" class="outline-chapter" data-keys="bufferization、缓冲区别名、原地缓冲化、destination-style">
<summary><span>39</span><strong>缓冲化中的复用、分配与复制</strong><small>正文</small></summary>
<p class="chapter-points">目的操作数为什么只是候选 · 分别变化旧读、输入写权限和局部覆盖 · 识别写入后仍需读旧值的路径 · 沿结果反查 One-Shot 的决定 · 保留别名和版本推导</p>

- 正文　[原地缓冲化的条件与新缓冲区的初始化](../../book/courses/mlir/buffers/reuse.md)
- 正文　[从定义、写入和读取判定版本冲突](../../book/courses/mlir/buffers/versions.md)
- 正文　[One-Shot 怎样为操作数选择缓冲](../../book/courses/mlir/buffers/analysis.md)
- 正文　[切片别名与保守复制](../../book/courses/mlir/buffers/windows.md)
- 正文　[矩阵乘加与偏置的两次复制](../../book/courses/mlir/buffers/copies.md)

参阅　[Tensor 到 Buffer 的表示变化](../../notes/compile/mlir/compiler/memory/bufferization.md) · [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md)

</details>

<details id="chapter-mlir-40" class="outline-chapter" data-keys="one-shot bufferize、bufferizableopinterface">
<summary><span>40</span><strong>为自定义操作接入 One-Shot Bufferize</strong><small>正文</small></summary>
<p class="chapter-points">为 my.add_one 接入 BufferizableOpInterface · 逐项说明读写、可能别名、确定等价和可写性 · 分离接口报告、分析选择与实际重写 · 改变分析次序、撤下模型或留下未知操作，比较冲突、分配与复制</p>

- 正文　[给 my.add_one 选择一个缓冲化实现](../../book/courses/mlir/buffers/model.md)
- 正文　[BufferizableOpInterface 的读写与别名契约](../../book/courses/mlir/buffers/interface.md)
- 正文　[从操作数的缓冲生成逐元素循环](../../book/courses/mlir/buffers/rewrite.md)
- 正文　[分析顺序怎样改变原地选择与复制代价](../../book/courses/mlir/buffers/order.md)
- 正文　[缺少缓冲化模型时，转换在哪里停下](../../book/courses/mlir/buffers/unknown.md)

参阅　[One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md) · [自定义操作接入 Bufferization](../../notes/compile/mlir/compiler/memory/custom_operations.md)

</details>

<details id="chapter-mlir-41" class="outline-chapter" data-keys="所有权、内存释放">
<summary><span>41</span><strong>跨函数的缓冲区所有权与释放</strong><small>正文</small></summary>
<p class="chapter-points">调用者的借用与返回别名 · 跨分支交接每个分配的释放责任 · 循环携带新旧缓冲区时谁还持有它 · 分开 One-Shot 与所有权驱动的释放流程 · 由最后一次访问追到真正释放或交还的地方</p>

- 正文　[函数边界上的借用与所有权转移](../../book/courses/mlir/buffers/ownership.md)
- 正文　[bufferization.dealloc 怎样保留仍在使用的分配](../../book/courses/mlir/buffers/retain.md)
- 正文　[分支合流后的条件释放](../../book/courses/mlir/buffers/branch.md)
- 正文　[循环携带的缓冲与释放责任](../../book/courses/mlir/buffers/carry.md)
- 正文　[返回独立结果为什么会增加复制](../../book/courses/mlir/buffers/returned.md)

参阅　[函数边界、所有权与释放](../../notes/compile/mlir/compiler/memory/ownership.md)

</details>

<details id="chapter-mlir-42" class="outline-chapter" data-keys="">
<summary><span>42</span><strong>从结构化计算到循环与标量运算</strong><small>正文</small></summary>
<p class="chapter-points">从 Linalg 索引映射生成循环，从 SCF 到 CFG · 空归约、尾块与回边 · 循环控制与标量运算的分工 · 比较谓词、index 宽度、向上整除与溢出 · 浮点求值次序、数学函数实现、复数运算与类型表示</p>

- 正文　[从 Linalg 索引映射生成循环与标量读写](../../book/courses/mlir/buffers/loops.md)
- 正文　[从 scf.for 到控制流图，尾块与循环携带值](../../book/courses/mlir/buffers/control.md)
- 正文　[向上整除的有限位宽实现与比较谓词](../../book/courses/mlir/buffers/division.md)
- 正文　[浮点表达式的求值顺序、内建函数与数学库](../../book/courses/mlir/buffers/math.md)
- 正文　[复数乘法的运算展开与类型表示](../../book/courses/mlir/buffers/complex.md)

参阅　[结构化计算到显式循环](../../notes/compile/mlir/compiler/lowering/loops.md) · [Arith：标量计算与数值语义](../../notes/compile/mlir/dialects/arith.md) · [Index 运算与尺寸计算](../../notes/compile/mlir/dialects/math/index_arithmetic.md) · [标量数学、指数与数值实现](../../notes/compile/mlir/dialects/math/scalar_math.md) · [复数语义与标量展开](../../notes/compile/mlir/dialects/math/complex.md)

</details>

<details id="chapter-mlir-43" class="outline-chapter" data-keys="llvm翻译">
<summary><span>43</span><strong>从 LLVM 方言到 LLVM IR</strong><small>正文</small></summary>
<p class="chapter-points">块参数与 PHI、指针与地址计算 · DataLayout、索引位宽和描述符字段 · 复算一次带步长访问 · 操作转换与翻译注册的不同职责 · 从残留方言定位失败</p>

- 正文　[LLVM 方言中的 MemRef 描述符与 DataLayout](../../book/courses/mlir/buffers/descriptor.md)
- 正文　[从 memref.load 到 getelementptr 与 load](../../book/courses/mlir/buffers/gep.md)
- 正文　[LLVM 方言的块参数如何翻译成 PHI](../../book/courses/mlir/buffers/phi.md)
- 正文　[操作转换与 LLVM IR 翻译的失败边界](../../book/courses/mlir/buffers/translation.md)

参阅　[LLVM 类型、指针与低层操作](../../notes/compile/mlir/dialects/llvm/operations.md) · [DataLayout 与 MemRef 描述符](../../notes/compile/mlir/dialects/llvm/data_layout.md) · [LLVM Dialect 与 LLVM IR](../../notes/compile/mlir/dialects/llvm/translation.md)

</details>

<details id="chapter-mlir-44" class="outline-chapter" data-keys="memrefcopy">
<summary><span>44</span><strong>宿主如何调用生成程序</strong><small>正文</small></summary>
<p class="chapter-points">从第 34 章的标量接口扩展到描述符、展开参数及返回对象 · 比较 C 包装函数、JIT 解析与 AOT 链接 · 保持非连续输入和保护区 · 区分缺失运行库、错误步长和所有权故障 · 给调度版留下一份可复用基线</p>

- 正文　[从展开参数到 C 包装函数的调用约定](../../book/courses/mlir/buffers/abi.md)
- 正文　[JIT 装载与 AOT 链接中的运行库依赖](../../book/courses/mlir/buffers/link.md)
- 正文　[用带间距的输入和连续两次调用检验返回对象](../../book/courses/mlir/buffers/host.md)
- 正文　[为后续调度保留一条可复核的执行基线](../../book/courses/mlir/buffers/checks.md)
- 正文　[独立实践　把两个结果写进调用者的矩阵窗口](../../book/courses/mlir/buffers/practice.md)

参阅　[类型降低、ABI 与函数边界](../../notes/compile/mlir/compiler/lowering/abi.md) · [Translation、JIT 与 AOT](../../notes/compile/mlir/compiler/lowering/execution.md) · [Linalg 到 CPU 的最小执行链](../../notes/compile/mlir/tutorials/pipelines/cpu.md) · [从张量计算到执行结果](../../notes/compile/mlir/tutorials/pipelines/overview.md)

</details>

<p id="topic-mlir-8" class="outline-topic"><span>结构化调度与依赖</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-45" class="outline-chapter" data-keys="">
<summary><span>45</span><strong>Affine 的映射、整数集与依赖</strong><small>正文</small></summary>
<p class="chapter-points">把 SSA 值绑定到维度与符号 · 从三角域和分段边界得到整数约束 · 相同地址和原始先后怎样形成冲突对 · 用调度的字典序检查依赖 · 读取固定版查询的回答与失败 · 数据相关下标为何越出可表达范围</p>

- 正文　[Affine 映射中维度与符号的绑定](../../book/courses/mlir/scheduling/maps.md)
- 正文　[整数集、分段边界与循环迭代域](../../book/courses/mlir/scheduling/domains.md)
- 正文　[从内存访问关系推导循环携带依赖](../../book/courses/mlir/scheduling/relations.md)
- 正文　[用字典序检验循环交换与并行化](../../book/courses/mlir/scheduling/order.md)
- 正文　[Affine 依赖查询的三种结果与精度边界](../../book/courses/mlir/scheduling/query.md)

参阅　[Affine Map、维度与符号](../../notes/compile/mlir/dialects/affine/maps.md) · [Integer Set 与循环域](../../notes/compile/mlir/dialects/affine/domains.md) · [Affine 循环与依赖分析边界](../../notes/compile/mlir/dialects/affine/loops_analysis.md)

</details>

<details id="chapter-mlir-46" class="outline-chapter" data-keys="">
<summary><span>46</span><strong>从结果切片反推计算</strong><small>正文</small></summary>
<p class="chapter-points">沿读映射求消费者需求，再按写映射取生产者逆像 · 投影掉的归约轴仍须覆盖 · 尾块、步长、空洞、多个消费者的并集 · 多算几个点会不会改变可观察行为 · 需求集合的成立条件</p>

- 正文　[从消费者的访问映射求生产者迭代域](../../book/courses/mlir/scheduling/demand.md)
- 正文　[矩阵乘法的结果块、归约轴与初值](../../book/courses/mlir/scheduling/contraction.md)
- 正文　[切片的步长、空洞与额外计算](../../book/courses/mlir/scheduling/holes.md)
- 正文　[多消费者融合中的共享、重算与外部输出](../../book/courses/mlir/scheduling/sharing.md)

参阅　[迭代空间与访问映射](../../notes/compile/mlir/dialects/linalg/iteration_maps.md) · [切片与张量更新](../../notes/compile/mlir/dialects/tensor/slices.md)

</details>

<details id="chapter-mlir-47" class="outline-chapter" data-keys="tilinginterface、分块融合">
<summary><span>47</span><strong>分块与融合的实现</strong><small>正文</small></summary>
<p class="chapter-points">从结果位置回到迭代域，用 TilingInterface 接入自定义操作 · 构造切片、局部计算、结果和回写 · 对照逐元素内联与生产者融合 · 接口拒绝步长 2 时检查缺少的能力 · 增加外部结果后重新计算复用、工作和存储</p>

- 正文　[串行分块中的局部计算与结果回写](../../book/courses/mlir/scheduling/tiles.md)
- 正文　[TilingInterface 如何连接通用循环与算子实现](../../book/courses/mlir/scheduling/interface.md)
- 正文　[为 my.add_one 实现分块接口](../../book/courses/mlir/scheduling/model.md)
- 正文　[步长为 2 的合法切片为何未能融合](../../book/courses/mlir/scheduling/swap.md)
- 正文　[逐元素内联、块内融合与外部结果](../../book/courses/mlir/scheduling/fusion.md)

参阅　[Tiling 与边界处理](../../notes/compile/mlir/compiler/optimization/tiling.md) · [Fusion 与计算重排](../../notes/compile/mlir/compiler/optimization/fusion.md)

</details>

<details id="chapter-mlir-48" class="outline-chapter" data-keys="">
<summary><span>48</span><strong>并行结果与调度合法性</strong><small>正文</small></summary>
<p class="chapter-points">同一波前递推的三种分块 · 证明覆盖再查具体反向依赖 · scf.parallel 的归约次序与私有化 · scf.forall 的共享输出与不重叠写入 · 从合流的抽象值追到实际回写和同步</p>

- 正文　[覆盖完整的分块为何打乱了依赖](../../book/courses/mlir/scheduling/blocking.md)
- 正文　[改变块的遍历方向与核查 Affine 分块判据](../../book/courses/mlir/scheduling/repair.md)
- 正文　[scf.parallel 的归约、私有部分和与合并次序](../../book/courses/mlir/scheduling/parallel.md)
- 正文　[scf.forall 的共享输出与并行切片组装](../../book/courses/mlir/scheduling/workers.md)
- 正文　[从并行张量结果追到缓冲区写回](../../book/courses/mlir/scheduling/writeback.md)

参阅　[循环交换、并行化与归约次序](../../notes/compile/mlir/compiler/optimization/interchange.md) · [并行归约与张量结果组装](../../notes/compile/mlir/dialects/scf/parallel_results.md)

</details>

<details id="chapter-mlir-49" class="outline-chapter" data-keys="transform dialect">
<summary><span>49</span><strong>Transform 方言与调度程序</strong><small>正文</small></summary>
<p class="chapter-points">分开变换程序与被变换的 IR · 从匹配到分块、融合与跟踪替换 · 句柄指向多项、消耗及嵌套对象失效 · 可抑制的失败和确定失败 · 在失效句柄上预测下一条指令</p>

- 正文　[Transform 方言中的调度程序与被变换程序](../../book/courses/mlir/scheduling/language.md)
- 正文　[匹配范围、句柄基数与逐函数调度](../../book/courses/mlir/scheduling/scope.md)
- 正文　[句柄消耗、嵌套对象失效与替换跟踪](../../book/courses/mlir/scheduling/lifetime.md)
- 正文　[循环初值为何挡住生产者融合](../../book/courses/mlir/scheduling/producer.md)

参阅　[Transform Dialect 与显式调度](../../notes/compile/mlir/compiler/optimization/transform.md)

</details>

<details id="chapter-mlir-50" class="outline-chapter" data-keys="transform 扩展">
<summary><span>50</span><strong>可组合的调度扩展与失败处理</strong><small>正文</small></summary>
<p class="chapter-points">实现一个 Transform 扩展操作，给出载荷条件和句柄效果 · 序列、备选与隔离范围 · 失败前已完成的修改是否仍然可见 · 对照直接调用变换、脚本与复用同一扩展的第二个程序 · 将变体送回同一 CPU 入口验收</p>

- 正文　[把一次分块实现为 Transform 扩展操作](../../book/courses/mlir/scheduling/extension.md)
- 正文　[变换操作的句柄效果与三种执行结果](../../book/courses/mlir/scheduling/effects.md)
- 正文　[序列中的失败传播与 alternatives 的作用域](../../book/courses/mlir/scheduling/alternatives.md)
- 正文　[分块循环如何把一处复制放大为四次 memrefCopy 调用](../../book/courses/mlir/scheduling/costs.md)
- 正文　[同一调用者下比较直接 Pass、调度脚本与融合](../../book/courses/mlir/scheduling/compare.md)
- 正文　[独立实践　为多出口程序设计一项有条件的调度](../../book/courses/mlir/scheduling/practice.md)

</details>

<p id="topic-mlir-9" class="outline-topic"><span>向量语义与目标选择</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-51" class="outline-chapter" data-keys="">
<summary><span>51</span><strong>多维向量的值与边界</strong><small>正文</small></summary>
<p class="chapter-points">从分块结果到带坐标的 Vector 值 · 传送映射、降秩、广播和填充 · 换轴前后的读写掩码 · 有效输出与余块覆盖</p>

- 正文　[多维向量的元素次序与形状变换](../../book/courses/mlir/vectors/values.md)
- 正文　[向量传送的起点、置换与广播](../../book/courses/mlir/vectors/transfer.md)
- 正文　[边界、填充值与掩码的坐标系](../../book/courses/mlir/vectors/mask.md)
- 正文　[把带列偏置的尾块变成固定形状的向量](../../book/courses/mlir/vectors/bias.md)
- 正文　[向量主循环与标量余块的覆盖证明](../../book/courses/mlir/vectors/remainder.md)

参阅　[向量值与元素组织](../../notes/compile/mlir/dialects/vector/values.md) · [Transfer、Mask 与边界](../../notes/compile/mlir/dialects/vector/transfer_mask.md)

</details>

<details id="chapter-mlir-52" class="outline-chapter" data-keys="">
<summary><span>52</span><strong>向量收缩的分解与数值语义</strong><small>正文</small></summary>
<p class="chapter-points">把乘积坐标折叠回收缩 · 点积和外积的次序、掩码与复用 · 匹配失败和通用拆分 · 结合顺序、舍入与特殊值 · 高维操作的逐行降低与访存</p>

- 正文　[矩阵乘法向量化后的乘积与归约轴](../../book/courses/mlir/vectors/products.md)
- 正文　[从逐元素乘法恢复 vector.contract](../../book/courses/mlir/vectors/contract.md)
- 正文　[点积与外积的累加次序和数据复用](../../book/courses/mlir/vectors/paths.md)
- 正文　[收缩降低的模式选择与逐维回退](../../book/courses/mlir/vectors/selection.md)
- 正文　[浮点归约的次序与乘加的舍入次数](../../book/courses/mlir/vectors/rounding.md)
- 正文　[从向量外积到行操作和实际访存](../../book/courses/mlir/vectors/lowering.md)

参阅　[向量化与目标降低](../../notes/compile/mlir/compiler/optimization/vectorization.md) · [归约、收缩与目标形态](../../notes/compile/mlir/dialects/vector/reduction_contract.md)

</details>

<details id="chapter-mlir-53" class="outline-chapter" data-keys="向量降低、向量化">
<summary><span>53</span><strong>从向量 IR 到机器指令的归因</strong><small>正文</small></summary>
<p class="chapter-points">从同一标量程序定位自动向量化 · 比较两种显式路径与目标特性 · 区分生成的循环与可执行路径 · 用错位、保护页和同入口测量核对目标选择</p>

- 正文　[怎样区分显式向量化与 LLVM 自动向量化](../../book/courses/mlir/vectors/controls.md)
- 正文　[LLVM 循环向量化的运行时检查与余数](../../book/courses/mlir/vectors/automatic.md)
- 正文　[掩码访存在两种 x86 目标上的指令选择](../../book/courses/mlir/vectors/machine.md)
- 正文　[尾部的动态路径、哨兵与保护页](../../book/courses/mlir/vectors/bounds.md)
- 正文　[逐点计算的四种实现与向量化性能归因](../../book/courses/mlir/vectors/measure.md)
- 正文　[独立实践　为相邻元素计算选择向量化方案](../../book/courses/mlir/vectors/practice.md)

参阅　[调度选择与性能解释](../../notes/compile/mlir/compiler/optimization/performance.md)

</details>

<p id="topic-mlir-10" class="outline-topic"><span>设备程序与异构交付</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-54" class="outline-chapter" data-keys="gpu.launch">
<summary><span>54</span><strong>从并行循环到 GPU 线程</strong><small>正文</small></summary>
<p class="chapter-points">十项工作与四线程分组的边界 · 分别从 scf.parallel 和 forall 追到 gpu.launch · 空工作与设备约束 · 捕获值、线程索引、工作组和启动参数</p>

- 正文　[分组交换的语义与 GPU 线程分工](../../book/courses/mlir/device/groups.md)
- 正文　[scf.parallel 的层次映射与启动范围](../../book/courses/mlir/device/parallel.md)
- 正文　[scf.forall 映射中的资源不足与多余线程](../../book/courses/mlir/device/forall.md)
- 正文　[gpu.launch 的执行坐标与捕获值](../../book/courses/mlir/device/launch.md)

参阅　[并行工作到执行层次](../../notes/compile/mlir/compiler/targets/parallel_mapping.md) · [Kernel 与执行层次](../../notes/compile/mlir/dialects/gpu/execution.md)

</details>

<details id="chapter-mlir-55" class="outline-chapter" data-keys="bank冲突">
<summary><span>55</span><strong>设备存储与数据搬运</strong><small>正文</small></summary>
<p class="chapter-points">从转置访问推导线程与数据映射 · 内存空间、实际分配和拷贝 · 全局、组内与线程私有存储的寿命 · 标出每个共享槽的写者、填充值与读者</p>

- 正文　[全局、工作组与线程私有存储的身份](../../book/courses/mlir/device/spaces.md)
- 正文　[设备分配、主机注册与双向复制](../../book/courses/mlir/device/copies.md)
- 正文　[矩阵转置的线程映射与共享内存布局](../../book/courses/mlir/device/transpose.md)

参阅　[设备布局与数据搬运](../../notes/compile/mlir/compiler/targets/layout_transfer.md) · [地址空间与设备存储](../../notes/compile/mlir/dialects/gpu/memory_spaces.md)

</details>

<details id="chapter-mlir-56" class="outline-chapter" data-keys="">
<summary><span>56</span><strong>同步与异步流水</strong><small>正文</small></summary>
<p class="chapter-points">区分组内屏障、异步完成与宿主等待 · 尾部无有效输入的参与者 · 双缓冲的覆盖、最后读取和复用 · 增加一级流水后重新计算等待和资源 · 从 IR 核对哪些约束交给目标</p>

- 正文　[工作组屏障的参与条件与内存可见性](../../book/courses/mlir/device/barrier.md)
- 正文　[异步令牌、执行流与宿主等待](../../book/courses/mlir/device/tokens.md)
- 正文　[循环流水中缓冲槽的最后读取与复用](../../book/courses/mlir/device/reuse.md)
- 正文　[从 NVGPU 异步拷贝到 PTX 等待组](../../book/courses/mlir/device/async-copy.md)

参阅　[同步与异步操作](../../notes/compile/mlir/dialects/gpu/synchronization.md) · [同步、异步依赖与流水](../../notes/compile/mlir/compiler/targets/pipelining.md)

</details>

<details id="chapter-mlir-57" class="outline-chapter" data-keys="设备交付">
<summary><span>57</span><strong>从设备模块到宿主启动</strong><small>正文</small></summary>
<p class="chapter-points">核函数抽离、捕获和 gpu.launch_func 的符号 · 目标属性、设备序列化和对象 · 宿主桩、参数打包与运行库 · 核对离线镜像、宿主引用和未解析符号 · 单列桥接加载、设备执行与计时所需的证据</p>

- 正文　[核函数抽离与 gpu.launch_func 的符号引用](../../book/courses/mlir/device/outlining.md)
- 正文　[NVVM 目标属性、设备序列化与 PTX 镜像](../../book/courses/mlir/device/image.md)
- 正文　[从 memref 形参到启动参数指针数组](../../book/courses/mlir/device/parameters.md)
- 正文　[宿主目标文件的链接与 CUDA 驱动调用](../../book/courses/mlir/device/runtime.md)
- 正文　[改变启动参数，验证 GPU 核函数的边界处理](../../book/courses/mlir/device/probe.md)

参阅　[Host 与 Device 编译及启动](../../notes/compile/mlir/compiler/targets/host_device.md)

</details>

<details id="chapter-mlir-58" class="outline-chapter" data-keys="">
<summary><span>58</span><strong>显式管理片上存储的 NPU 目标</strong><small>正文</small></summary>
<p class="chapter-points">为一块矩阵追踪搬入、计算和搬出 · 容量、对齐、指令粒度与事件 · 从 HIVM 的操作数与分块信息追到库调用 · 比较通用操作、内存空间、目标接口和专用操作的表达能力 · 给目标后端交出可核查的尚未解决条件</p>

- 正文　[显式片上存储下的矩阵乘数据路径](../../book/courses/mlir/device/cube.md)
- 正文　[矩阵块的容量约束与 K 维分段](../../book/courses/mlir/device/capacity.md)
- 正文　[矩阵流水的就绪事件与缓冲区归还](../../book/courses/mlir/device/flags.md)
- 正文　[从 HIVM 矩阵操作到库调用与目标约束](../../book/courses/mlir/device/contracts.md)
- 正文　[专题实践　变长记录的分帧、补位与设备交付](../../book/courses/mlir/device/practice.md)

参阅　[NPU 表示与执行约束](../../notes/compile/mlir/compiler/targets/npu_constraints.md) · [参数存储、类型身份与接口消费](../../notes/compile/mlir/compiler/ir_definition/storage_interfaces.md)

</details>

<p id="topic-mlir-11" class="outline-topic"><span>开发调试与交付工具</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-59" class="outline-chapter" data-keys="误编译">
<summary><span>59</span><strong>误编译的复现、源码定位与回归测试</strong><small>正文</small></summary>
<p class="chapter-points">区分诊断、崩溃、错算和性能回退 · 从逐 Pass 转储构造最小复现与缩减判据 · 回查注册、生成定义与实现 · 验收一项修复确实消除了原故障</p>

- 正文　[编译成功，返回值为什么变了](../../book/courses/mlir/tools/failure.md)
- 正文　[逐 Pass 转储与语义分歧的定位](../../book/courses/mlir/tools/trace.md)
- 正文　[最小复现与保留故障的缩减判据](../../book/courses/mlir/tools/reduction.md)
- 正文　[从 Pass 注册追到合并规则的正确性条件](../../book/courses/mlir/tools/repair.md)
- 正文　[回归测试怎样区分修复、绕过与偶然通过](../../book/courses/mlir/tools/evidence.md)

参阅　[阅读、验证 IR 与定位源码](../../notes/compile/mlir/guides/inspecting_ir.md) · [从失败 Pipeline 到最小复现](../../notes/compile/mlir/guides/debugging.md) · [沿一个变化阅读 MLIR 源码](../../notes/compile/mlir/guides/source_reading.md) · [回归测试与证据层次](../../notes/compile/mlir/guides/regression_tests.md) · [数值误差、边界输入与性能证据](../../notes/compile/mlir/guides/numerics_performance.md)

</details>

<details id="chapter-mlir-60" class="outline-chapter" data-keys="">
<summary><span>60</span><strong>跨语言工具和对象生命周期</strong><small>正文</small></summary>
<p class="chapter-points">从 C API 看拥有、借用和转移 · Python 构造、遍历与驱动管线 · 父对象销毁、移动、替换之后的句柄有效性 · 对照逻辑相同的 C++ 工具和脚本入口</p>

- 正文　[从 C++ 到 C API，谁拥有这段 IR](../../book/courses/mlir/tools/ownership.md)
- 正文　[插入操作、转移所有权与改接 SSA 使用](../../book/courses/mlir/tools/transfer.md)
- 正文　[Python 构造与遍历，操作包装对象何时失效](../../book/courses/mlir/tools/bindings.md)
- 正文　[用 C、C++ 与 Python 驱动同一项变换](../../book/courses/mlir/tools/drivers.md)

参阅　[C API 与工具中的 IR 所有权](../../notes/compile/mlir/guides/c_api.md) · [Python 绑定中的构造、变换与生命周期](../../notes/compile/mlir/guides/python_bindings.md)

</details>

<details id="chapter-mlir-61" class="outline-chapter" data-keys="mlir bytecode">
<summary><span>61</span><strong>字节码与版本演进</strong><small>正文</small></summary>
<p class="chapter-points">文本、字节码和外部资源 · 方言版本及自定义读写 · 旧制品中缺少的字段如何恢复默认语义 · 不能恢复时验证加载器的拒绝行为</p>

- 正文　[MLIR 字节码的文件头、分节与引用](../../book/courses/mlir/tools/format.md)
- 正文　[资源句柄与常量数据的交付](../../book/courses/mlir/tools/resources.md)
- 正文　[方言版本与旧操作的语义升级](../../book/courses/mlir/tools/migration.md)
- 正文　[兼容性矩阵与自定义字节码编码](../../book/courses/mlir/tools/compatibility.md)

参阅　[Bytecode 与方言版本升级](../../notes/compile/mlir/guides/bytecode.md)

</details>

<details id="chapter-mlir-62" class="outline-chapter" data-keys="irdl">
<summary><span>62</span><strong>插件与运行时定义</strong><small>正文</small></summary>
<p class="chapter-points">比较未注册、未加载与加载缺失依赖 · 各自装入方言和 Pass 插件 · 用 IRDL 定义运行期结构约束 · 同一输入能读、能验证和能被消费者优化的条件</p>

- 正文　[方言注册、按需加载与 Pass 依赖](../../book/courses/mlir/tools/registry.md)
- 正文　[用一个共享库分别加载方言与 Pass 插件](../../book/courses/mlir/tools/plugins.md)
- 正文　[IRDL 动态定义与约束变量的相等关系](../../book/courses/mlir/tools/constraints.md)
- 正文　[同名操作为什么有不同的优化结果](../../book/courses/mlir/tools/consumers.md)
- 正文　[独立实践　接手一份丢失计量单位的编译制品](../../book/courses/mlir/tools/practice.md)

参阅　[插件注册与动态方言的边界](../../notes/compile/mlir/guides/plugins.md) · [IRDL 中的定义与约束求值](../../notes/compile/mlir/dialects/extensions/irdl.md)

</details>

<p id="topic-mlir-12" class="outline-topic"><span>领域方言与互操作</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-63" class="outline-chapter" data-keys="">
<summary><span>63</span><strong>广播语义、领域方言与跨工具转换</strong><small>正文</small></summary>
<p class="chapter-points">追踪图操作的广播、形状和数值约束 · 对照实际 Linalg 的迭代域与标量区 · 用 StableHLO 的独立语义规范比较交换边界 · 区分解析、注册、合法化与导入链依赖</p>

- 正文　[TOSA 逐元素加法的形状与广播规则](../../book/courses/mlir/domains/broadcast.md)
- 正文　[从 TOSA 广播生成 Linalg 索引映射](../../book/courses/mlir/domains/maps.md)
- 正文　[动态广播的形状条件与分支生成](../../book/courses/mlir/domains/dynamic.md)
- 正文　[StableHLO 的显式广播与轴对应](../../book/courses/mlir/domains/axes.md)
- 正文　[跨工具交换中的解析、验证与合法化](../../book/courses/mlir/domains/exchange.md)

参阅　[StableHLO、TOSA 与后端可优化表示](../../notes/compile/mlir/dialects/extensions/graph_ir.md) · [从 PyTorch 矩阵乘法到 Linalg](../../notes/compile/mlir/tutorials/pipelines/frontend.md)

</details>

<details id="chapter-mlir-64" class="outline-chapter" data-keys="量化">
<summary><span>64</span><strong>量化类型与整数实现</strong><small>正文</small></summary>
<p class="chapter-points">还原存储整数、表达值、尺度、零点与量化轴 · 对照类型、属性和显式操作 · 在重标度边界检验舍入与饱和 · 分清仅有类型转换和已经实现整数计算的产物</p>

- 正文　[均匀量化的存储码、尺度与零点](../../book/courses/mlir/domains/grid.md)
- 正文　[按轴量化如何生成参数索引](../../book/courses/mlir/domains/channels.md)
- 正文　[量化转换、存储重解释与整数接口](../../book/courses/mlir/domains/casts.md)
- 正文　[量化加法的重标度、舍入与饱和](../../book/courses/mlir/domains/rescale.md)
- 正文　[从 tosa.rescale 到可执行的整数加法](../../book/courses/mlir/domains/integer.md)

参阅　[量化类型与整数计算的边界](../../notes/compile/mlir/dialects/extensions/quantization.md)

</details>

<details id="chapter-mlir-65" class="outline-chapter" data-keys="">
<summary><span>65</span><strong>稀疏表示与迭代生成</strong><small>正文</small></summary>
<p class="chapter-points">从逻辑坐标到存储层级、位置和坐标数组 · 由编码推导遍历与输出装配 · 空行、隐式零、重复项和非零缺省值 · 观察生成循环并分开报告运行库与成本</p>

- 正文　[稀疏张量的逻辑维度与存储层级](../../book/courses/mlir/domains/levels.md)
- 正文　[CSR 矩阵向量乘法的循环生成](../../book/courses/mlir/domains/matvec.md)
- 正文　[从 CSR 换到 CSC，归约和并行性怎样变化](../../book/courses/mlir/domains/order.md)
- 正文　[稀疏表达式的迭代格与双路合并](../../book/courses/mlir/domains/merge.md)
- 正文　[稀疏输出的装配、显式零与运行库](../../book/courses/mlir/domains/assembly.md)
- 正文　[跳过缺项的语义条件，浮点例外与量化零点](../../book/courses/mlir/domains/absence.md)
- 正文　[独立实践　为按列校正的稀疏数据实现一个接收端](../../book/courses/mlir/domains/practice.md)

参阅　[稀疏编码与按存储坐标生成循环](../../notes/compile/mlir/dialects/extensions/sparse.md)

</details>

<p id="topic-mlir-13" class="outline-topic"><span>领域表示与研究方法</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-66" class="outline-chapter" data-keys="mlir 编译器走读、表示选择、warp">
<summary><span>66</span><strong>领域方言的设计与通用编译基础设施</strong><small>正文</small></summary>
<p class="chapter-points">为带区域的同一计算比较专用循环树与可扩展操作 · 逐一接入控制、效果和分块接口 · 变更使用者时哪些证明或实现需要重写 · 沿真实 Triton 编译追踪通用与专用变换，再换一个系统检验解释 · 从一条对齐承诺追到运行时分派</p>

- 正文　[专用循环树与可扩展 IR 如何表示同一段计算](../../book/courses/mlir/research/representation.md)
- 正文　[区域的控制流与副作用如何分别约束优化](../../book/courses/mlir/research/contracts.md)
- 正文　[分块接口怎样把一次迭代变成局部计算](../../book/courses/mlir/research/partition.md)
- 正文　[Triton 的地址计算与线程布局](../../book/courses/mlir/research/layouts.md)
- 正文　[通用 Pass 与目标后端如何共同组织编译](../../book/courses/mlir/research/pipelines.md)
- 正文　[Triton 编译器架构与运行时分派](../../book/courses/mlir/research/architecture.md)

参阅　[区域、循环与调用的接口协议](../../notes/compile/mlir/compiler/ir_definition/region_interfaces.md) · [通用语义：Trait 与 Interface](../../notes/compile/mlir/compiler/ir_definition/traits_interfaces.md)

</details>

<details id="chapter-mlir-67" class="outline-chapter" data-keys="重写验证">
<summary><span>67</span><strong>从操作语义到重写验证</strong><small>正文</small></summary>
<p class="chapter-points">区分结构验证、规则验证和翻译验证 · 为小整数片段写出输入域与可见行为 · 用独立枚举寻找反例，沿验证方言把语义变成下一种 IR · 对照 poison、未定义行为、精化方向和建模遗漏 · 说明通过验证还依赖哪些假设</p>

- 正文　[结构验证、规则证明与翻译验证](../../book/courses/mlir/research/questions.md)
- 正文　[上界的可靠性与比较消除的充分条件](../../book/courses/mlir/research/bounds.md)
- 正文　[把 Arith 运算降到 SMT 方言](../../book/courses/mlir/research/logic.md)
- 正文　[poison、未定义行为与精化方向](../../book/courses/mlir/research/refinement.md)
- 正文　[验证方言的可信范围与独立参照](../../book/courses/mlir/research/models.md)

</details>

<details id="chapter-mlir-68" class="outline-chapter" data-keys="漏优化">
<summary><span>68</span><strong>漏优化的定位、消融实验与代价测量</strong><small>正文</small></summary>
<p class="chapter-points">复现一个早降与保留结构的差异 · 用独立使用者、未知操作和反向依赖拆出拒绝原因 · 联合消融规则与表示 · 固定相同的转置语义和目标，改变布局策略 · 改变 IR 规模和编辑范围，测量编译时间、峰值内存与重算量 · 分开报告可证范围、编译代价与实际交付</p>

- 正文　[用联合消融定位一次比较消除](../../book/courses/mlir/research/ablation.md)
- 正文　[从传播事实区分分析缺口与改写缺口](../../book/courses/mlir/research/misses.md)
- 正文　[调用、控制流与优化的反向依赖](../../book/courses/mlir/research/dependence.md)
- 正文　[编译成本、峰值内存与重算范围](../../book/courses/mlir/research/cost.md)
- 正文　[固定转置语义，测量布局选择的代价](../../book/courses/mlir/research/experiment.md)

参阅　[Fusion 与计算重排](../../notes/compile/mlir/compiler/optimization/fusion.md) · [调度选择与性能解释](../../notes/compile/mlir/compiler/optimization/performance.md)

</details>

<details id="chapter-mlir-69" class="outline-chapter" data-keys="动态窗口、可扩展的编译路径">
<summary><span>69</span><strong>独立设计　音频窗口的编译路径与接口扩展</strong><small>正文</small></summary>
<p class="chapter-points">从两类窗口调用者定义接口 · 选择现有操作或新语义，保留能观察错误的参照 · 给出一个此前没见过的使用者，报告扩展涉及哪些组件 · 向外部调用者交付可运行结果与拒绝条件 · 开放设计题</p>

- 正文　[独立设计　音频窗口的编译路径与接口扩展](../../book/courses/mlir/research/windows.md)

</details>

<p id="topic-mlir-14" class="outline-topic"><span>独立贯通的算子实践</span><a href="#course-mlir">回到课首 ↑</a></p>

<details id="chapter-mlir-70" class="outline-chapter" data-keys="">
<summary><span>70</span><strong>Softmax 的归约、重算与中间存储</strong><small>正文</small></summary>
<p class="chapter-points">从最大值、指数和归约初值恢复数值约定 · 对照全张量、行内暂存与重算 · 调用者再索取中间结果时比较用途、分配和失效条件 · 在特殊输入与行长变化下核对结果和存储</p>

- 正文　[按行 Softmax 的数值约定与两次归约](../../book/courses/mlir/kernels/softmax.md)
- 正文　[从 linalg.softmax 分解出四段结构化计算](../../book/courses/mlir/kernels/decompose.md)
- 正文　[指数表的生存期与行内重算](../../book/courses/mlir/kernels/lifetime.md)
- 正文　[借用输出缓冲区与返回第二个结果](../../book/courses/mlir/kernels/outputs.md)
- 正文　[Softmax 的分配记录与变长行实践](../../book/courses/mlir/kernels/softmax-lab.md)

参阅　[归约与 Softmax 的结构化表示](../../notes/compile/mlir/tutorials/kernels/reduction_softmax.md) · [Softmax 的存储与融合](../../notes/compile/mlir/tutorials/kernels/softmax_storage.md)

</details>

<details id="chapter-mlir-71" class="outline-chapter" data-keys="矩阵乘法">
<summary><span>71</span><strong>矩阵乘加的分块、微内核与指令选择</strong><small>正文</small></summary>
<p class="chapter-points">从非零初值和 K 余块检查归约 · 比较两份分块或展开调度 · 跟踪累加器和操作数到目标代码 · 分离非整除尺寸、输入布局与指令选择对结果和成本的影响</p>

- 正文　[矩阵乘加的非零初值与 K 余块](../../book/courses/mlir/kernels/panel.md)
- 正文　[单行与双行微内核如何共享 B 的向量](../../book/courses/mlir/kernels/microkernel.md)
- 正文　[从循环携带值追到 x86 累加寄存器](../../book/courses/mlir/kernels/registers.md)
- 正文　[输入布局与目标特性怎样改变指令选择](../../book/courses/mlir/kernels/layout.md)
- 正文　[矩阵乘内核的差分试验与列尾实践](../../book/courses/mlir/kernels/panel-lab.md)

参阅　[Matmul 的分块、累加与复用](../../notes/compile/mlir/tutorials/kernels/matmul.md)

</details>

<details id="chapter-mlir-72" class="outline-chapter" data-keys="">
<summary><span>72</span><strong>Attention 的分数矩阵与在线归一化</strong><small>正文</small></summary>
<p class="chapter-points">从完整分数矩阵和掩码重建一次归一化 · 推导最大值变化时旧分母和向量累加器的重标度 · 将状态落实到循环和存储 · 空块与全遮蔽行的约定 · 给调用者增加一项可见结果，再核对数值、空间与实现选择</p>

- 正文　[Attention 的分数、掩码与完整概率表](../../book/courses/mlir/kernels/scores.md)
- 正文　[在线归一化的合并律与向量重标度](../../book/courses/mlir/kernels/online.md)
- 正文　[在 SCF 循环里维护在线 Attention 状态](../../book/courses/mlir/kernels/stream.md)
- 正文　[完整概率表与在线算法的浮点差异](../../book/courses/mlir/kernels/precision.md)
- 正文　[返回注意力权重以后还能省掉哪些存储](../../book/courses/mlir/kernels/observable.md)
- 正文　[从在线 Softmax 读到两代 FlashAttention](../../book/courses/mlir/kernels/papers.md)
- 正文　[独立实践　为 Attention 增加区间概率查询](../../book/courses/mlir/kernels/attention-lab.md)

参阅　[Attention 的计算与中间存储](../../notes/compile/mlir/tutorials/kernels/attention.md) · [在线 Softmax 与分块 Attention](../../notes/compile/mlir/tutorials/kernels/online_attention.md)

</details>

</details>

<details id="course-llvm-middle-end" class="outline-course" data-keys="LLVM 中端、LLVM中端、LLVM IR、MemorySSA、向量化、ScalarEvolution、LCSSA、SLP、自动向量化、LTO、自动并行化">
<summary>LLVM 中端与优化管线 <small>· 18 章</small></summary>

LLVM IR、分析维护、循环和自动向量化、跨过程优化。用 Clang 到对象文件的完整调用检验一次中端改动

<nav class="topic-jumps" aria-label="LLVM 中端与优化管线的专题"><a href="#topic-llvm-middle-end-1">从表示到优化管线</a><a href="#topic-llvm-middle-end-2">循环分析与自动向量化</a><a href="#topic-llvm-middle-end-3">过程与模块边界</a><a href="#topic-llvm-middle-end-4">从源语言承诺到机器程序</a></nav>

<p id="topic-llvm-middle-end-1" class="outline-topic"><span>从表示到优化管线</span><a href="#course-llvm-middle-end">回到课首 ↑</a></p>

<details id="chapter-llvm-middle-end-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>LLVM IR 与观测工具</strong><small>规划中</small></summary>
<p class="chapter-points">模块和函数 · SSA、类型与内存 · 数据布局和语义标记 · 逐 Pass 查看 IR</p>

</details>

<details id="chapter-llvm-middle-end-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>LLVM 的溢出、poison 与 freeze</strong><small>规划中</small></summary>
<p class="chapter-points">整型溢出约定 · poison、undef 与 freeze · 指针和对象范围 · 约束如何经由一条指令传给后续变换</p>

</details>

<details id="chapter-llvm-middle-end-3" class="outline-chapter" data-keys="new pass manager">
<summary><span>3</span><strong>中端管线与分析管理</strong><small>规划中</small></summary>
<p class="chapter-points">函数、循环和模块管线 · 分析请求与缓存 · 保留与失效 · 定位第一处变化</p>

</details>

<details id="chapter-llvm-middle-end-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从栈槽到标量</strong><small>规划中</small></summary>
<p class="chapter-points">局部对象的分解 · mem2reg · 指令合并 · 常量传播与删除</p>

</details>

<details id="chapter-llvm-middle-end-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>别名分析与内存优化</strong><small>规划中</small></summary>
<p class="chapter-points">别名信息 · MemorySSA · 冗余读取与无用写入 · 跨调用效果</p>

</details>

<details id="chapter-llvm-middle-end-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>MemorySSA 的查询、更新与重建</strong><small>规划中</small></summary>
<p class="chapter-points">沿一个读取反查干扰写 · 插入、克隆或删除内存操作时修复版本关系 · 比较增量维护与重建的结果</p>

</details>

<p id="topic-llvm-middle-end-2" class="outline-topic"><span>循环分析与自动向量化</span><a href="#course-llvm-middle-end">回到课首 ↑</a></p>

<details id="chapter-llvm-middle-end-7" class="outline-chapter" data-keys="scev">
<summary><span>7</span><strong>循环规范化和标量演化 ScalarEvolution</strong><small>规划中</small></summary>
<p class="chapter-points">自然循环、前置块与 LCSSA · 归纳变量和 SCEV 递推 · 回边次数与实际执行次数 · 无符号回绕和多出口</p>

</details>

<details id="chapter-llvm-middle-end-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>依赖和循环版本化</strong><small>可参阅</small></summary>
<p class="chapter-points">同址方程、GCD 与 Banerjee 检验的适用条件 · 无法排除的别名 · 运行时检查与双版本 · 检查成本与失败路径</p>

参阅　[循环向量化与运行时检查](../../book/courses/traditional-compiler/optimization/vectorization.md)

</details>

<details id="chapter-llvm-middle-end-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>从不变量外提到循环重构</strong><small>规划中</small></summary>
<p class="chapter-points">可投机执行 · 强度削弱、展开与分布 · 归约与循环携带依赖 · 前一项变换使后一项成为可能的反例</p>

</details>

<details id="chapter-llvm-middle-end-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>循环向量化</strong><small>规划中</small></summary>
<p class="chapter-points">跨迭代组合、步长与访问组 · 依赖距离 · 规约和掩码 · 标量余项与向量尾部 · 版本检查和目标代价</p>

</details>

<details id="chapter-llvm-middle-end-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>SLP 与直线代码</strong><small>规划中</small></summary>
<p class="chapter-points">识别同构操作和构造打包树 · 调整元素顺序、广播与插取 · 访存束和调度合法性 · 收益不足时怎样拒绝</p>

</details>

<details id="chapter-llvm-middle-end-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>从向量化到自动并行化</strong><small>规划中</small></summary>
<p class="chapter-points">依赖的方向与距离 · 归约识别、私有化和合并 · 运行时消歧 · 并行区粒度、调度开销和串行回退 · 区分自动发现并行性与已有的显式并行</p>

</details>

<details id="chapter-llvm-middle-end-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>一次向量化决定的全程复核</strong><small>规划中</small></summary>
<p class="chapter-points">从分析报告到向量 IR、标量回退和机器指令 · 输入命中哪个版本 · 区分合法、盈利和后端拆分 · 对比循环向量化与 SLP各自能看见的并行性</p>

</details>

<p id="topic-llvm-middle-end-3" class="outline-topic"><span>过程与模块边界</span><a href="#course-llvm-middle-end">回到课首 ↑</a></p>

<details id="chapter-llvm-middle-end-14" class="outline-chapter" data-keys="ipa">
<summary><span>14</span><strong>跨过程优化</strong><small>规划中</small></summary>
<p class="chapter-points">调用图和属性推断 · 内联与特化 · 链接时优化 LTO · 自定义管线的取舍</p>

</details>

<details id="chapter-llvm-middle-end-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>内联、标量化与向量化的次序</strong><small>规划中</small></summary>
<p class="chapter-points">更改内联、标量化和向量化次序 · 对照模块摘要、链接可见性与函数属性 · 将错过的优化定位到信息丢失、代价判断或预算</p>

</details>

<p id="topic-llvm-middle-end-4" class="outline-topic"><span>从源语言承诺到机器程序</span><a href="#course-llvm-middle-end">回到课首 ↑</a></p>

<details id="chapter-llvm-middle-end-16" class="outline-chapter" data-keys="clang">
<summary><span>16</span><strong>Clang 把哪些事实交给中端</strong><small>规划中</small></summary>
<p class="chapter-points">从声明、类型、别名约定到初始 LLVM IR · 比较两份访问契约 · 区分前端生成和优化推断的属性 · 检查实际驱动参数和目标布局</p>

</details>

<details id="chapter-llvm-middle-end-17" class="outline-chapter" data-keys="noalias">
<summary><span>17</span><strong>从优化报告追到运行路径</strong><small>规划中</small></summary>
<p class="chapter-points">对照向量化报告、重叠检查、标量后备和尾部 · 从目标文件找出对应分支 · 链接独立调用者，验证分离和允许重叠的输入 · 保留合法性与性能的证据界限</p>

</details>

<details id="chapter-llvm-middle-end-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>修改中端后重新交付</strong><small>规划中</small></summary>
<p class="chapter-points">只改一个可识别的变换条件 · 用最小 IR 对照命中和拒绝 · 重查分析失效、对象文件、链接符号和调用结果 · 防止独立 opt 试验与实际驱动走不同管线</p>

</details>

</details>

<details id="course-compiler-performance" class="outline-course" data-keys="编译器性能、编译时间、编译延迟、编译缓存、增量编译、并行编译、编译成本、并发编译、编译预算">
<summary>编译器自身的性能与扩展性 <small>· 7 章</small></summary>

编译时间、峰值内存、管线复杂度、编译缓存与失效、增量与并发编译、分层预算与服务延迟

<p id="topic-compiler-performance-1" class="outline-topic"><span>编译开销的测量与增长</span></p>

<details id="chapter-compiler-performance-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>一次编译的成本</strong><small>规划中</small></summary>
<p class="chapter-points">冷启动与热路径 · 分阶段计时 · 峰值内存、分配量与代码体积</p>

</details>

<details id="chapter-compiler-performance-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>编译工作量为何增长</strong><small>规划中</small></summary>
<p class="chapter-points">分别改变节点数、扇出与调用层次 · 数遍历、重复匹配和内联特化产生的新节点 · 推导增长量级 · 用逐 Pass 计数和耗时找出增长最快的一段</p>

</details>

<details id="chapter-compiler-performance-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>怎样限制优化器的工作量</strong><small>规划中</small></summary>
<p class="chapter-points">把全图重扫改为只重查受影响的使用者 · 维护失效信息 · 限制内联深度、克隆规模与特化版本数 · 用上一章的输入重测，找出被预算挡住的有益优化</p>

</details>

<p id="topic-compiler-performance-2" class="outline-topic"><span>缓存、增量与并发</span></p>

<details id="chapter-compiler-performance-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>缓存与增量编译</strong><small>规划中</small></summary>
<p class="chapter-points">缓存键和环境依赖 · 最小失效范围 · 依赖图上的重编译 · 失效错误 · 比较整函数重编、依赖驱动的局部失效与多版本命中</p>

</details>

<details id="chapter-compiler-performance-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>并发编译</strong><small>规划中</small></summary>
<p class="chapter-points">独立工作单元 · 串行瓶颈和调度 · 内存峰值 · 编译与运行重叠</p>

</details>

<p id="topic-compiler-performance-3" class="outline-topic"><span>编译服务与优化预算</span></p>

<details id="chapter-compiler-performance-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>编译请求的排队、失效与尾延迟</strong><small>规划中</small></summary>
<p class="chapter-points">复用并发请求、排队与内存上限 · 抖动、缓存淘汰和长尾形状 · 失效风暴与冷启动 · 编译和执行争用同一批资源</p>

</details>

<details id="chapter-compiler-performance-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>有限编译预算下的收益</strong><small>规划中</small></summary>
<p class="chapter-points">程序热度和复用次数 · 选择优化级别 · 分层编译 · 尾延迟与长期收益</p>

</details>

</details>

<details id="course-llvm-codegen" class="outline-course" data-keys="LLVM 后端、指令选择、机器调度、ABI、JIT、指令调度、图着色、线性扫描、模调度、RecMII、ResMII">
<summary>LLVM 与目标代码生成 <small>· 12 章</small></summary>

指令选择与合法化、机器调度与模调度、图着色和区间分配、向量后端、ABI、对象与 JIT

<p id="topic-llvm-codegen-1" class="outline-topic"><span>进入机器表示</span></p>

<details id="chapter-llvm-codegen-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>低层语义与目标描述</strong><small>规划中</small></summary>
<p class="chapter-points">数据布局 · 指令、寄存器和寻址方式 · 目标特性 · TableGen 与生成代码</p>

</details>

<details id="chapter-llvm-codegen-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>SelectionDAG 与 GlobalISel 的合法化和指令选择</strong><small>规划中</small></summary>
<p class="chapter-points">不支持的类型与操作 · DAG 和通用机器 IR · 匹配、合并与指令约束 · 在支持同一目标的配置上比较 SelectionDAG 与 GlobalISel 的合法化位置与回退</p>

</details>

<details id="chapter-llvm-codegen-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从匹配树到共享 DAG</strong><small>规划中</small></summary>
<p class="chapter-points">树覆盖的动态规划 · 共享子表达式与复制 · 多结果和隐式约束 · 选择失败应在何处合法化 · 为小 DAG 枚举全局覆盖，对照树形动态规划与局部合并</p>

</details>

<p id="topic-llvm-codegen-2" class="outline-topic"><span>调度和物理寄存器</span></p>

<details id="chapter-llvm-codegen-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>机器指令调度</strong><small>规划中</small></summary>
<p class="chapter-points">真依赖与名字依赖 · 延迟和执行资源 · 列表调度 · 调度前后的寄存器压力</p>

</details>

<details id="chapter-llvm-codegen-5" class="outline-chapter" data-keys="modulo scheduling">
<summary><span>5</span><strong>模调度的下界</strong><small>规划中</small></summary>
<p class="chapter-points">循环依赖的延迟与迭代距离 · 环上的递推下界 RecMII · 资源容量下界 ResMII · 为什么取较大者仍可能排不出周期表</p>

</details>

<details id="chapter-llvm-codegen-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>模预约表与周期排程</strong><small>规划中</small></summary>
<p class="chapter-points">模预约表、资源冲突与回溯 · 提高启动间隔 · 跨迭代活跃值与重命名 · 生成序言和排空，核算短循环收益</p>

</details>

<details id="chapter-llvm-codegen-7" class="outline-chapter" data-keys="寄存器分配">
<summary><span>7</span><strong>干涉图与图着色</strong><small>规划中</small></summary>
<p class="chapter-points">活跃性、预着色和寄存器类 · 简化与合并 · 保守合并标准 · 选择溢出与插入重装</p>

</details>

<details id="chapter-llvm-codegen-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>活跃区间、线性扫描与驱逐</strong><small>规划中</small></summary>
<p class="chapter-points">线性扫描、空洞与区间分裂 · 驱逐、重物化和调用破坏 · 分配后调度怎样改变关键路径 · 用相同冲突图检验学习型驱逐与启发式的差异</p>

</details>

<details id="chapter-llvm-codegen-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>CPU 向量后端</strong><small>规划中</small></summary>
<p class="chapter-points">向量宽度和谓词 · 访存合法化 · 目标代价 · 循环到汇编</p>

</details>

<p id="topic-llvm-codegen-3" class="outline-topic"><span>二进制与工具链</span></p>

<details id="chapter-llvm-codegen-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>函数、二进制与装载</strong><small>规划中</small></summary>
<p class="chapter-points">栈帧和 ABI · 对象文件、符号与重定位 · 静态链接、动态链接和 JIT</p>

</details>

<details id="chapter-llvm-codegen-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>延迟编译、调试位置与栈展开</strong><small>规划中</small></summary>
<p class="chapter-points">符号解析、重定位、延迟生成和代码生命周期 · 调试位置与栈展开信息 · 调用约定出错时从实参追到寄存器</p>

</details>

<details id="chapter-llvm-codegen-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>扩展一个目标</strong><small>规划中</small></summary>
<p class="chapter-points">加入一条指令 · 选择规则和调度描述 · 编码、反汇编和测试 · 评估扩展收益</p>

</details>

</details>

<details id="course-gpu-backend" class="outline-course" data-keys="GPU 后端、PTX、AMD GPU、NVVM、AMDGPU、ROCDL、设备二进制">
<summary>GPU 后端构造 <small>· 11 章</small></summary>

并行 IR 到设备二进制、控制分歧、内存和矩阵指令、资源分配、NVIDIA 与 AMD 两条后端、指令匹配的修改与回归

<p id="topic-gpu-backend-1" class="outline-topic"><span>执行模型与并行值的表示</span></p>

<details id="chapter-gpu-backend-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>设备程序的边界</strong><small>规划中</small></summary>
<p class="chapter-points">内核签名和启动参数 · 地址空间 · 工作组和线程标识 · 主机与设备分离</p>

</details>

<details id="chapter-gpu-backend-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>并行值的降低</strong><small>规划中</small></summary>
<p class="chapter-points">每线程持有的值 · 掩码与谓词 · 跨线程交换 · 屏障的目标语义</p>

</details>

<details id="chapter-gpu-backend-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>分歧、掩码与会合</strong><small>规划中</small></summary>
<p class="chapter-points">从分支到活跃线程集合 · 结构化和非结构化控制 · 何处允许执行组通信 · 对照掩码为空、部分参与和全组执行</p>

</details>

<p id="topic-gpu-backend-2" class="outline-topic"><span>设备指令、同步与资源调度</span></p>

<details id="chapter-gpu-backend-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>选择设备指令</strong><small>规划中</small></summary>
<p class="chapter-points">向量访存与对齐 · 矩阵指令和操作数 · 特殊函数 · 目标能力与替代实现</p>

</details>

<details id="chapter-gpu-backend-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>异步与目标内存模型</strong><small>规划中</small></summary>
<p class="chapter-points">地址空间和可见范围 · 搬运完成、等待与同步指令的组合 · 证明临时区不会过早覆写 · 缺失一种目标能力时如何回退</p>

</details>

<details id="chapter-gpu-backend-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>资源分配与调度</strong><small>规划中</small></summary>
<p class="chapter-points">寄存器类和压力 · 共享空间 · 溢出与驻留 · 指令依赖</p>

</details>

<p id="topic-gpu-backend-3" class="outline-topic"><span>NVIDIA、AMD 目标链与性能归因</span></p>

<details id="chapter-gpu-backend-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>NVIDIA 目标链</strong><small>规划中</small></summary>
<p class="chapter-points">从选定的设备 IR 到 PTX 与设备对象 · 核入口元数据 · 中间虚拟指令和最终指令的差异 · 用固定版本追一个访存和矩阵操作</p>

</details>

<details id="chapter-gpu-backend-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>AMD 目标链</strong><small>可参阅</small></summary>
<p class="chapter-points">从目标操作到 AMDGPU 代码对象 · wave 模式、LDS 与寄存器资源 · 对照相同并行语义在哪一层变成不同实现</p>

参阅　[AMD 后端：Wave、LDS 与 MFMA](../../notes/compile/triton/backends/amd.md)

</details>

<details id="chapter-gpu-backend-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>装载与性能归因</strong><small>规划中</small></summary>
<p class="chapter-points">启动参数检查 · 代码缓存和装载 · 对照 IR、汇编和设备记录 · 找到资源变化的来源</p>

</details>

<p id="topic-gpu-backend-4" class="outline-topic"><span>改变一条设备指令的选择</span></p>

<details id="chapter-gpu-backend-10" class="outline-chapter" data-keys="设备指令选择">
<summary><span>10</span><strong>从指令匹配追到设备对象</strong><small>规划中</small></summary>
<p class="chapter-points">在一条能构建的 NVIDIA 或 AMD 路径上缩减并行输入 · 按地址空间、对齐和目标特征找到匹配依据 · 追到目标对象与内核参数</p>

</details>

<details id="chapter-gpu-backend-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>目标特性变化后的回退与验证</strong><small>规划中</small></summary>
<p class="chapter-points">修改目标特征或匹配谓词 · 检查保守实现、诊断与回归 · 核实实际加载的对象、资源和结果 · 换厂商时从其合法输入重新开始</p>

</details>

</details>

<details id="course-accelerator-backend" class="outline-course" data-keys="AscendNPU-IR、AscendNpuIR、NPU IR、昇腾、NPU 后端、AscendNPU IR、HFusion、HIVM、Store 与 InsertSlice">
<summary>专用加速器后端与 AscendNPU IR <small>· 19 章</small></summary>

目标 IR 构造、HFusion 合法性与代价、核间切分、HIVM、片上规划、事件、Store 与 InsertSlice、生成后端与交付，在算能 TPU-MLIR 修改分组并重建制品　[进入现有材料](../../notes/compile/npu-ir/index.md)

<nav class="topic-jumps" aria-label="专用加速器后端与 AscendNPU IR的专题"><a href="#topic-accelerator-backend-1">从机器能力到目标 IR</a><a href="#topic-accelerator-backend-2">融合的候选、证明和选择</a><a href="#topic-accelerator-backend-3">切分、存储和异步执行</a><a href="#topic-accelerator-backend-4">从手写后端到自动生成</a><a href="#topic-accelerator-backend-5">算能 TPU-MLIR 的模型交付</a><a href="#topic-accelerator-backend-6">在算能后端改变一次分组</a></nav>

<p id="topic-accelerator-backend-1" class="outline-topic"><span>从机器能力到目标 IR</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>目标机器的编译接口</strong><small>可参阅</small></summary>
<p class="chapter-points">核与计算单元 · 片上容量和地址空间 · 搬运、对齐与同步 · 能力描述</p>

参阅　[AscendNPU-IR 源码与案例](../../notes/compile/npu-ir/index.md)

</details>

<details id="chapter-accelerator-backend-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>AscendNPU IR 的软件组织</strong><small>可参阅</small></summary>
<p class="chapter-points">工程入口与注册管线 · 主要方言及职责 · 导入边界 · 独立追踪 Triton-Ascend 的地址与视图</p>

参阅　[HFusion IR](../../notes/compile/npu-ir/hfusion.md) · [沿 HIVM 向量加法追踪定义与消费](../../notes/compile/npu-ir/source_path.md)

</details>

<details id="chapter-accelerator-backend-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>形状、类型与存储限制</strong><small>规划中</small></summary>
<p class="chapter-points">符号尺寸到目标约束 · 数据格式、对齐与片上空间 · 何处保留高层结构 · 区分地址恢复和后续设备映射</p>

</details>

<p id="topic-accelerator-backend-2" class="outline-topic"><span>融合的候选、证明和选择</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>形成候选子图</strong><small>规划中</small></summary>
<p class="chapter-points">沿生产消费关系扩张 · 多输出、共享使用与边界 · 目标允许的入口和拒绝原因</p>

</details>

<details id="chapter-accelerator-backend-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>融合合法性与后端可实现性</strong><small>规划中</small></summary>
<p class="chapter-points">形状、布局、效果和拓扑 · 外部结果仍须交付 · 局部等价但后端无法合法化</p>

</details>

<details id="chapter-accelerator-backend-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>融合收益与资源预算</strong><small>规划中</small></summary>
<p class="chapter-points">省掉的中间搬运 · 额外重算、临时区和并行度 · 合法但不划算的合并 · 容量变化后重选方案</p>

</details>

<details id="chapter-accelerator-backend-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>在 Pass 中落实决定</strong><small>规划中</small></summary>
<p class="chapter-points">从候选枚举到模式匹配、代价筛选与替换 · 保持外部使用 · 失败诊断和负例回归</p>

</details>

<p id="topic-accelerator-backend-3" class="outline-topic"><span>切分、存储和异步执行</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>核间切分与片上分配</strong><small>规划中</small></summary>
<p class="chapter-points">迭代域、核数和尾块 · 容量与存活区间 · 分块回写 · 多级存储的约束</p>

</details>

<details id="chapter-accelerator-backend-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>搬运与流水</strong><small>规划中</small></summary>
<p class="chapter-points">读写依赖和事件方向 · 双缓冲与复用 · 并发进展 · 数据搬运和计算的重叠</p>

</details>

<details id="chapter-accelerator-backend-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>Store 与 InsertSlice 之间的冗余读取</strong><small>可参阅</small></summary>
<p class="chapter-points">从比赛中的写回路径复原问题 · 从 HFusion 到 HIVM 追写回和组装 · 找到引入多余 Load 的位置 · 由切片一致、旧值使用和写入效果判断能否只改一条消费边 · 多使用者与拒绝实例 · 回归输入和性能证据</p>

参阅　[Store 与 InsertSlice：冗余搬运的源头预防](../../notes/compile/npu-ir/insert_slice_transfer.md)

</details>

<details id="chapter-accelerator-backend-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>从目标表示到设备调用</strong><small>规划中</small></summary>
<p class="chapter-points">低层搬运与计算 · 工作区、流和装载 · 与 Ascend C 实现对照 · 失败与回退</p>

</details>

<p id="topic-accelerator-backend-4" class="outline-topic"><span>从手写后端到自动生成</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>构造一个小型后端</strong><small>规划中</small></summary>
<p class="chapter-points">扩展目标指令 · 手写规则与目标描述 · 附加存储或同步约束 · 用不同容量重审调度</p>

</details>

<details id="chapter-accelerator-backend-13" class="outline-chapter" data-keys="自动后端生成">
<summary><span>13</span><strong>由机器描述导出匹配器</strong><small>规划中</small></summary>
<p class="chapter-points">描述指令、可用布局和资源 · 生成模式与选择条件 · 处理多义匹配与覆盖缺口 · 将失败输入归还给手写回退</p>

</details>

<details id="chapter-accelerator-backend-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>换一个存储约束重新生成</strong><small>规划中</small></summary>
<p class="chapter-points">更改容量或同步语义 · 验证哪些规则需要重建 · 和手写后端比较覆盖、非法匹配、生成成本与运行质量 · 与 体系结构仿真与软硬件协同设计 共用目标描述的边界</p>

</details>

<p id="topic-accelerator-backend-5" class="outline-topic"><span>算能 TPU-MLIR 的模型交付</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-15" class="outline-chapter" data-keys="tpu-mlir、sophgo、算能">
<summary><span>15</span><strong>从模型进入目标方言</strong><small>规划中</small></summary>
<p class="chapter-points">固定算能芯片与模型 · 对照导入后的高层操作和目标操作 · 形状与量化信息在哪一层确定 · 检查中间值</p>

</details>

<details id="chapter-accelerator-backend-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>TPU-MLIR 的片上分组与切分</strong><small>规划中</small></summary>
<p class="chapter-points">由容量、分块和使用者选择分组 · 对照中间搬运、局部布局和边缘块 · 给组内结果增加外部使用者后重查边界</p>

</details>

<details id="chapter-accelerator-backend-17" class="outline-chapter" data-keys="bmodel">
<summary><span>17</span><strong>从目标程序交付到 BModel</strong><small>规划中</small></summary>
<p class="chapter-points">编译、检查制品、装载与输入输出 · 在浮点与量化路径对齐首次偏差 · 对照昇腾后端允许观察的阶段与仍缺的设备证据</p>

</details>

<p id="topic-accelerator-backend-6" class="outline-topic"><span>在算能后端改变一次分组</span><a href="#course-accelerator-backend">回到课首 ↑</a></p>

<details id="chapter-accelerator-backend-18" class="outline-chapter" data-keys="layergroup">
<summary><span>18</span><strong>从中间搬运定位分组边界</strong><small>规划中</small></summary>
<p class="chapter-points">固定芯片与精度 · 对照 Top、Tpu 和分组前后产物 · 查算子支持条件、局部存储估计与分块 · 缩减到一个外部使用者改变分组的输入</p>

</details>

<details id="chapter-accelerator-backend-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>修改限制并重建制品</strong><small>规划中</small></summary>
<p class="chapter-points">只改一处分组或降低条件 · 对照合法、容量不足和量化边缘输入 · 检查分组变化、实际搬运与 BModel 交付 · 分开记录中间执行、仿真和设备证据</p>

</details>

</details>

## 4　模型编译与训练

<details id="course-graph-capture" class="outline-course" data-keys="动态形状、动态 shape、dynamic shape、守卫、Guard、特化、形状类型、符号形状、断图、约束求解">
<summary>程序捕获与动态形状 <small>· 9 章</small></summary>

宿主语言与捕获、分支和断图、符号形状与类型约束、数据依赖尺寸、可变状态、守卫生成与缓存

<p id="topic-graph-capture-1" class="outline-topic"><span>宿主执行与图边界</span></p>

<details id="chapter-graph-capture-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>宿主语言与张量计算</strong><small>规划中</small></summary>
<p class="chapter-points">函数和对象访问 · 算子拦截 · 符号跟踪与字节码变换 · 显式导出</p>

</details>

<details id="chapter-graph-capture-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>图边界与控制流</strong><small>规划中</small></summary>
<p class="chapter-points">遇到外部调用 · 依赖张量内容的分支 · 断图与恢复执行 · 显式表达控制流 · 用同一数据相关分支比较观察执行路径、把两支写进 IR 和显式留在宿主</p>

</details>

<p id="topic-graph-capture-2" class="outline-topic"><span>符号形状、守卫与动态输出</span></p>

<details id="chapter-graph-capture-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>符号形状</strong><small>规划中</small></summary>
<p class="chapter-points">静态参数与维度符号 · 广播的分支条件 · 范围与相等约束 · 由数据决定的长度</p>

</details>

<details id="chapter-graph-capture-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>形状类型与约束求解</strong><small>规划中</small></summary>
<p class="chapter-points">存在尺寸与调用者可见的参数 · 统一相等类 · 区间、仿射不等式与整除 · 并集约束与广播分支 · 已证、矛盾和无法判定</p>

</details>

<details id="chapter-graph-capture-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>从约束构造守卫</strong><small>规划中</small></summary>
<p class="chapter-points">哪些条件只影响特定实现 · 推导必要的检查和检查位置 · 冗余守卫与漏检 · 构造形状相同而步长失配的输入</p>

</details>

<details id="chapter-graph-capture-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>数据相关的动态输出与分配协议</strong><small>规划中</small></summary>
<p class="chapter-points">筛选、去重和路由 · 尺寸何时可用 · 延迟分配、上界缓冲和两段调用 · 空结果及交给下一张图的表示</p>

</details>

<p id="topic-graph-capture-3" class="outline-topic"><span>状态变化与编译结果复用</span></p>

<details id="chapter-graph-capture-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>状态、视图与原地修改</strong><small>规划中</small></summary>
<p class="chapter-points">效果如何进入图 · 函数式化 · 恢复输入写入和返回别名 · 保留宿主可见行为</p>

</details>

<details id="chapter-graph-capture-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>检查、缓存和再编译</strong><small>规划中</small></summary>
<p class="chapter-points">守卫的位置 · 特化和泛化 · 多版本选择 · 失败、回退和重新编译</p>

</details>

<details id="chapter-graph-capture-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>在输入序列上比较捕获与特化策略</strong><small>规划中</small></summary>
<p class="chapter-points">覆盖范围 · 冷启动和稳态 · 变化频率与版本数量 · 动态控制流的代价</p>

</details>

</details>

<details id="course-interoperability" class="outline-course" data-keys="ONNX、模型交换、导出、StableHLO、程序交换、互操作、DLPack">
<summary>程序交换与互操作 <small>· 9 章</small></summary>

交换语义、版本、导入与合法化、ONNX 和 StableHLO、Torch-MLIR 与 ONNX-MLIR 导入、独立消费

<p id="topic-interoperability-1" class="outline-topic"><span>规范与合法化</span></p>

<details id="chapter-interoperability-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>操作规范与接口</strong><small>规划中</small></summary>
<p class="chapter-points">形状、轴和广播 · 数值与越界 · 参数、常量和外部状态 · 控制流与资源</p>

</details>

<details id="chapter-interoperability-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>导入与合法化</strong><small>规划中</small></summary>
<p class="chapter-points">逐项映射 · 分解与替代 · 传递形状约束 · 必须拒绝的程序</p>

</details>

<p id="topic-interoperability-2" class="outline-topic"><span>ONNX 与 StableHLO 交付</span></p>

<details id="chapter-interoperability-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>一份 ONNX 模型的交付</strong><small>规划中</small></summary>
<p class="chapter-points">操作集与版本选择 · 符号尺寸和外部权重 · 形状推断和自定义算子 · 消费者行为差异如何定位</p>

</details>

<details id="chapter-interoperability-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>一份 StableHLO 程序的交付</strong><small>规划中</small></summary>
<p class="chapter-points">形状细化、控制流和常量 · 导出接口与可移植表示 · 版本和运行时约定 · 在独立环境核对签名</p>

</details>

<p id="topic-interoperability-3" class="outline-topic"><span>数据交换与兼容性</span></p>

<details id="chapter-interoperability-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>DLPack 的所有权、步长与同步</strong><small>规划中</small></summary>
<p class="chapter-points">张量描述符、设备与步长 · DLPack 一类接口的所有权与流同步 · 序列化和共享缓冲的差异 · 跨框架别名</p>

</details>

<details id="chapter-interoperability-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>独立消费与兼容性</strong><small>规划中</small></summary>
<p class="chapter-points">同环境往返 · 新进程装载 · 换一个消费者 · 合法输入、拒绝输入与状态变化</p>

</details>

<p id="topic-interoperability-4" class="outline-topic"><span>从两种模型表示进入 MLIR</span></p>

<details id="chapter-interoperability-7" class="outline-chapter" data-keys="torch-mlir">
<summary><span>7</span><strong>从 Torch-MLIR 入口恢复框架语义</strong><small>规划中</small></summary>
<p class="chapter-points">用 Torch-MLIR 追一种框架入口 · 可选参数、标量和张量类型 · 哪些语义已由导出方处理 · 从目标操作回查诊断</p>

</details>

<details id="chapter-interoperability-8" class="outline-chapter" data-keys="onnx-mlir">
<summary><span>8</span><strong>沿 ONNX-MLIR 追踪导入与执行</strong><small>规划中</small></summary>
<p class="chapter-points">用 ONNX-MLIR 追一次导入、形状推断、降低和调用 · 改动算子集版本或动态维，区分不支持与错误翻译</p>

</details>

<details id="chapter-interoperability-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>同一计算跨两个入口</strong><small>规划中</small></summary>
<p class="chapter-points">固定广播、空维与类型转换的语义 · 独立导入并运行各自支持的路径 · 对齐第一个出现分歧的值与当时可用的形状信息</p>

</details>

</details>

<details id="course-autodiff" class="outline-course" data-keys="AD、Autodiff、反向传播、自动微分、线性化、反向模式、残余值、转置程序">
<summary>自动微分与程序变换 <small>· 13 章</small></summary>

微分与 JVP、线性化、残余与转置、VJP、控制流和状态、程序变换组合、高阶与自定义微分、Enzyme 低层求导

<p id="topic-autodiff-1" class="outline-topic"><span>线性化与正反向模式</span></p>

<details id="chapter-autodiff-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>局部线性化</strong><small>规划中</small></summary>
<p class="chapter-points">方向导数和微分 · Jacobian 的形状 · 链式法则 · 完整矩阵与矩阵向量积</p>

</details>

<details id="chapter-autodiff-2" class="outline-chapter" data-keys="jvp">
<summary><span>2</span><strong>正向模式与雅可比向量积</strong><small>规划中</small></summary>
<p class="chapter-points">双数和切向量 · 原语的 JVP · 复合函数和循环 · 多个输入方向的成本</p>

</details>

<details id="chapter-autodiff-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>部分求值与反向所需的残余值</strong><small>规划中</small></summary>
<p class="chapter-points">原值计算与线性作用 · 哪些量依赖求导点 · 保存残余与部分求值 · 反向程序的输入契约</p>

</details>

<details id="chapter-autodiff-4" class="outline-chapter" data-keys="vjp">
<summary><span>4</span><strong>反向模式与向量雅可比积</strong><small>规划中</small></summary>
<p class="chapter-points">从线性程序到转置程序 · VJP 与余切向量 · 逆拓扑遍历 · 共用输入的贡献累加</p>

</details>

<p id="topic-autodiff-2" class="outline-topic"><span>重复索引与微分规则的实现</span></p>

<details id="chapter-autodiff-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>索引和复用的伴随</strong><small>规划中</small></summary>
<p class="chapter-points">通过内积恒等式推导广播、切片、gather、scatter 和收缩的反向 · 同一位置多次贡献和空原像 · 对偶与转置的坐标条件</p>

</details>

<details id="chapter-autodiff-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>实现一套微分规则</strong><small>规划中</small></summary>
<p class="chapter-points">保存哪些原值 · 反向闭包与执行记录 · 源到源变换 · 自定义导数</p>

</details>

<p id="topic-autodiff-3" class="outline-topic"><span>控制流、高阶微分与变换组合</span></p>

<details id="chapter-autodiff-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>沿哪条执行路径求导</strong><small>规划中</small></summary>
<p class="chapter-points">固定一次执行，展开分支、递归和循环 · 路径切换处的可微性与导数约定 · 视图写入前后各引用哪一版值 · 固定随机样本时求的是什么导数 · 由反向公式列出需要的历史信息</p>

</details>

<details id="chapter-autodiff-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>生成反向循环与恢复旧值</strong><small>规划中</small></summary>
<p class="chapter-points">把上一章列出的信息变成执行记录 · 保存实际迭代次数与必要的分支决定 · 逆序生成循环，恢复被覆盖的旧值 · 比较记录随机样本和可确定重放的条件 · 用零次循环和别名写入检验生成代码</p>

</details>

<details id="chapter-autodiff-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>批处理与高阶微分</strong><small>规划中</small></summary>
<p class="chapter-points">逐样本梯度和批量梯度 · 批处理与求导的次序 · Hessian 向量积 · 展开和求导的次序</p>

</details>

<details id="chapter-autodiff-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>验证新原语的微分规则</strong><small>规划中</small></summary>
<p class="chapter-points">用方向导数、切向量与余切量的配对交叉检验 · 有限差分的步长与跨分支误判 · 自定义规则和高阶变换的相容性</p>

</details>

<p id="topic-autodiff-4" class="outline-topic"><span>在更低的表示上求导</span></p>

<details id="chapter-autodiff-11" class="outline-chapter" data-keys="低层微分">
<summary><span>11</span><strong>LLVM IR 中的活动性分析</strong><small>规划中</small></summary>
<p class="chapter-points">明确活动输入与结果 · 常量、只影响控制的值、切向量与伴随量 · 在 LLVM IR 上沿循环和函数调用分析活动性</p>

</details>

<details id="chapter-autodiff-12" class="outline-chapter" data-keys="enzyme">
<summary><span>12</span><strong>Enzyme 如何处理原地更新</strong><small>规划中</small></summary>
<p class="chapter-points">读 Enzyme 的原函数与导数函数 · 分离原值和影子存储 · 覆盖前的值该保存还是重算 · 指针别名与无法分析的调用</p>

</details>

<details id="chapter-autodiff-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>优化和微分的次序</strong><small>规划中</small></summary>
<p class="chapter-points">在数学等价且前提明确的程序上先外提再求导与先求导再外提 · 检查循环工作量、保留状态与舍入 · 再与高层线性化对照</p>

</details>

</details>

<details id="course-graph-compiler" class="outline-course" data-keys="图优化、图融合、融合、计算图、分区、等价饱和、e-graph、同余闭包、DAG 抽取、张量图优化">
<summary>图编译与全局优化 <small>· 17 章</small></summary>

图语义、改写和融合、布局与实现的全局选择、子图分区、e-graph 与等价饱和、共享 DAG 抽取、规则发现与搜索

<nav class="topic-jumps" aria-label="图编译与全局优化的专题"><a href="#topic-graph-compiler-1">重写与图边界</a><a href="#topic-graph-compiler-2">全图选择与分区</a><a href="#topic-graph-compiler-3">等价饱和与程序抽取</a><a href="#topic-graph-compiler-4">从哪里得到重写规则</a></nav>

<p id="topic-graph-compiler-1" class="outline-topic"><span>重写与图边界</span><a href="#course-graph-compiler">回到课首 ↑</a></p>

<details id="chapter-graph-compiler-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>图的结构与合法次序</strong><small>规划中</small></summary>
<p class="chapter-points">有向无环图和区域 · 数据、控制与效果边 · 支配和后支配 · 切割边界与多结果</p>

</details>

<details id="chapter-graph-compiler-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>代数改写与规范化</strong><small>规划中</small></summary>
<p class="chapter-points">常量传播与分解 · 公共子表达式与死代码 · 两条规则相遇 · 次序敏感性</p>

</details>

<details id="chapter-graph-compiler-3" class="outline-chapter" data-keys="graph fusion">
<summary><span>3</span><strong>图融合的候选范围</strong><small>规划中</small></summary>
<p class="chapter-points">生产者消费者、横向和多输出融合 · 菱形依赖 · 归约与同步 · 分组合并后的环</p>

</details>

<details id="chapter-graph-compiler-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>融合的收益与实现</strong><small>规划中</small></summary>
<p class="chapter-points">分开、内联与重算 · 库和生成代码的边界 · 资源超限与回退 · 从负收益反查代价模型</p>

</details>

<details id="chapter-graph-compiler-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>将在线归约接入图改写</strong><small>规划中</small></summary>
<p class="chapter-points">用 张量算法与高性能算子 的在线归约规则替换一处依赖归约 · 权重若有第二位使用者怎么办 · 新状态、输出类型和精度 · 追踪后端是否接受</p>

</details>

<p id="topic-graph-compiler-2" class="outline-topic"><span>全图选择与分区</span><a href="#course-graph-compiler">回到课首 ↑</a></p>

<details id="chapter-graph-compiler-6" class="outline-chapter" data-keys="全局布局优化">
<summary><span>6</span><strong>布局与实现的联合选择</strong><small>规划中</small></summary>
<p class="chapter-points">布局转换边 · 一条链上的递推 · 树与共享子图 · 库、精度和设备限制</p>

</details>

<details id="chapter-graph-compiler-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>共享子图怎样改变最优布局</strong><small>规划中</small></summary>
<p class="chapter-points">相同生产者被两种布局消费 · 共享转换、重算与临时空间的冲突 · 写出链上动态规划的前提和破坏前提的最小 DAG</p>

</details>

<details id="chapter-graph-compiler-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>带容量约束的全图实现选择</strong><small>规划中</small></summary>
<p class="chapter-points">为图节点、转换边和共享副本设变量 · 加入不支持的组合、容量与峰值限制 · 小图精确解、剪枝与可解释的次优方案</p>

</details>

<details id="chapter-graph-compiler-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>子图分区</strong><small>规划中</small></summary>
<p class="chapter-points">候选区域与合法切点 · 不同设备之间交接 · 编译预算 · 从局部选择到全图成本</p>

</details>

<p id="topic-graph-compiler-3" class="outline-topic"><span>等价饱和与程序抽取</span><a href="#course-graph-compiler">回到课首 ↑</a></p>

<details id="chapter-graph-compiler-10" class="outline-chapter" data-keys="egraph、equality saturation、egg">
<summary><span>10</span><strong>从等价关系构造 e-graph</strong><small>规划中</small></summary>
<p class="chapter-points">项、e-node 和 e-class · 同余闭包与并查集 · 结构共享与哈希去重 · 合并后为何还要重建父节点关系</p>

</details>

<details id="chapter-graph-compiler-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>匹配、分析和饱和</strong><small>规划中</small></summary>
<p class="chapter-points">替换环境与 e-matching · 类上的形状与常量信息 · 附前提的规则 · 规范形、饱和点和资源截止 · 不安全合并如何污染结果</p>

</details>

<details id="chapter-graph-compiler-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>树上的最低成本表达式</strong><small>规划中</small></summary>
<p class="chapter-points">正代价下的递推与收敛 · 等价类中的环 · 重复出现的子式怎样计价 · 恢复一份可执行表达式</p>

</details>

<details id="chapter-graph-compiler-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>共享 DAG 的抽取</strong><small>规划中</small></summary>
<p class="chapter-points">一次选取多处复用 · 构造局部最优却全图更差的反例 · 用约束排除循环 · 把布局转换、内存和实现放回成本</p>

</details>

<details id="chapter-graph-compiler-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>研究一种新的图优化</strong><small>规划中</small></summary>
<p class="chapter-points">对读 Tensat 与 Mirage · 在小图上穷举校验 · 区分候选缺失、估价失误和搜索失败 · 未见图上的验证</p>

</details>

<p id="topic-graph-compiler-4" class="outline-topic"><span>从哪里得到重写规则</span><a href="#course-graph-compiler">回到课首 ↑</a></p>

<details id="chapter-graph-compiler-15" class="outline-chapter" data-keys="taso">
<summary><span>15</span><strong>枚举与验证图替换</strong><small>规划中</small></summary>
<p class="chapter-points">对照 TASO 从小子图产生候选 · 用形状、数值规格与反例筛选 · 固定规则集之前哪些知识已经写入系统</p>

</details>

<details id="chapter-graph-compiler-16" class="outline-chapter" data-keys="tensat">
<summary><span>16</span><strong>固定规则次序、候选搜索与等价饱和</strong><small>规划中</small></summary>
<p class="chapter-points">在带共享的图上比较固定次序、受预算限制的候选搜索和 Tensat 式等价饱和 · 分开度量发现、表示与抽取的损失</p>

</details>

<details id="chapter-graph-compiler-17" class="outline-chapter" data-keys="lingodb">
<summary><span>17</span><strong>从张量收缩到数据库连接排序</strong><small>规划中</small></summary>
<p class="chapter-points">对读 LingoDB 一类查询编译系统 · 用连接次序反看收缩顺序与基数估计 · 由重复行、空值与数据相关基数指出类比失效的地方</p>

</details>

</details>

<details id="course-training-compiler" class="outline-course" data-keys="训练、重算、优化器、梯度累积、训练编译、检查点、Checkmate、训练步">
<summary>训练编译 <small>· 15 章</small></summary>

联合图、重算与卸载、随机和跨步状态、混合精度、分片训练。沿 FSDP2 和 TorchTitan 追梯度与下一步，对读 Megatron Core

<p id="topic-training-compiler-1" class="outline-topic"><span>联合图与激活保存</span></p>

<details id="chapter-training-compiler-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>联合图与前反向边界</strong><small>可参阅</small></summary>
<p class="chapter-points">损失到梯度 · 反向需要的原值 · 联合图中的共享 · 分割位置</p>

参阅　[AOT 与联合图优化](../../notes/compile/pytorch-compiler/inductor/02_aot_joint.md)

</details>

<details id="chapter-training-compiler-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>反向所需的残余值与存活期</strong><small>规划中</small></summary>
<p class="chapter-points">按反向需求计算最早产生和最后消费 · 峰值、复用和返回约束 · 哪些前向结果可从其他值恢复</p>

</details>

<details id="chapter-training-compiler-3" class="outline-chapter" data-keys="重物化、激活重算">
<summary><span>3</span><strong>激活检查点与图上的重算</strong><small>规划中</small></summary>
<p class="chapter-points">链式分段与时间空间递推 · 共享 DAG 上的一次重算影响谁 · 枚举小图并建立容量约束 · 以 Checkmate 对照固定间距、按图联合求解和在线选择，加入随机状态限制后重算</p>

</details>

<details id="chapter-training-compiler-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>卸载、预取和可重放性</strong><small>规划中</small></summary>
<p class="chapter-points">传输占用和取回截止时间 · 随机数、训练态更新和别名 · 一次额外执行怎样改变下一步 · 与 内存规划与资源管理 对齐存储模型</p>

</details>

<p id="topic-training-compiler-2" class="outline-topic"><span>跨步状态与训练验证</span></p>

<details id="chapter-training-compiler-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>参数更新与跨步状态</strong><small>规划中</small></summary>
<p class="chapter-points">梯度累积 · 优化器状态 · 共享参数与别名 · 步间依赖和捕获边界</p>

</details>

<details id="chapter-training-compiler-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>混合精度训练</strong><small>规划中</small></summary>
<p class="chapter-points">主参数、计算精度与累加 · 损失缩放 · 非有限值检查 · 跳过更新的语义</p>

</details>

<details id="chapter-training-compiler-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>分布式训练中的编译</strong><small>规划中</small></summary>
<p class="chapter-points">参数与梯度分片 · 梯度何时就绪 · 通信与反向重叠 · 微批流水和状态一致性</p>

</details>

<details id="chapter-training-compiler-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>完整训练步的验证</strong><small>规划中</small></summary>
<p class="chapter-points">对齐损失、梯度与更新 · 检查随机状态 · 多步偏差 · 吞吐与内存的联合测量</p>

</details>

<p id="topic-training-compiler-3" class="outline-topic"><span>分片训练中的一次真实更新</span></p>

<details id="chapter-training-compiler-9" class="outline-chapter" data-keys="分布式训练">
<summary><span>9</span><strong>先分数据还是先分参数</strong><small>规划中</small></summary>
<p class="chapter-points">同一个线性层、两份局部样本 · 从全局损失推梯度的和与平均 · 分清数据并行、全量副本与状态分片 · 样本数或有效 token 数不等时的权重</p>

</details>

<details id="chapter-training-compiler-10" class="outline-chapter" data-keys="fsdp2、fully_shard、dtensor">
<summary><span>10</span><strong>跟踪一份参数分片</strong><small>规划中</small></summary>
<p class="chapter-points">以 PyTorch FSDP2 的 fully_shard 为入口 · 模块边界与 DTensor 放置 · 跟踪一行权重从本地分片、聚合、前向重分片到反向 · 对照保留完整参数时的生存期</p>

</details>

<details id="chapter-training-compiler-11" class="outline-chapter" data-keys="gloo">
<summary><span>11</span><strong>一份梯度为什么多了一倍</strong><small>规划中</small></summary>
<p class="chapter-points">梯度就绪和 ReduceScatter · 把归约从训练框架中取出单测 · 分开核对本地损失、归约算子、进程组实现与缩放位置 · 梯度、动量、参数和下一次输出</p>

</details>

<p id="topic-training-compiler-4" class="outline-topic"><span>多层训练、流水与断点恢复</span></p>

<details id="chapter-training-compiler-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>从一层扩展到一组层</strong><small>规划中</small></summary>
<p class="chapter-points">改变分组、前向重分片和预取时机 · 沿层间依赖计算参数峰值 · 累积微批的同步条件 · 比较真实通信轨迹与数学上的最少通信</p>

</details>

<details id="chapter-training-compiler-13" class="outline-chapter" data-keys="torchtitan">
<summary><span>13</span><strong>在 TorchTitan 中组合编译和并行</strong><small>规划中</small></summary>
<p class="chapter-points">从一份配置进入模型构造 · 哪些变换实际启用，包裹顺序如何影响图边界 · 追一个训练步的损失、反向、裁剪与更新 · 改变编译范围或分组后比对第二步</p>

</details>

<details id="chapter-training-compiler-14" class="outline-chapter" data-keys="megatron core">
<summary><span>14</span><strong>流水划分改变了什么</strong><small>规划中</small></summary>
<p class="chapter-points">以 Megatron Core 对照同一批次的微批次序、激活与梯度交接 · 选择有无阶段交错的排程 · 检查损失缩放和参数版本 · 不把两套框架串成一次运行</p>

</details>

<details id="chapter-training-compiler-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>从训练检查点恢复状态</strong><small>规划中</small></summary>
<p class="chapter-points">哪些状态属于参数、优化器、随机源和数据进度 · 比较连续运行与中途恢复 · 在允许的条件下更改分片数 · 定位首个分叉并做回归</p>

</details>

</details>

<details id="course-pytorch-compiler" class="outline-course" data-keys="torch.compile、Dynamo、AOTAutograd、Inductor、PyTorch、端到端、PyTorch Compiler、GraphLowering、Scheduler、AOTInductor">
<summary>PyTorch Compiler 与 Inductor <small>· 23 章</small></summary>

Dynamo 捕获、AOTAutograd、Inductor 高层改写及 IR、调度与内核、包装和重放、训练、导出与独立部署　[进入现有材料](../../notes/compile/pytorch-compiler/index.md)

<nav class="topic-jumps" aria-label="PyTorch Compiler 与 Inductor的专题"><a href="#topic-pytorch-compiler-1">框架如何捕获一段程序</a><a href="#topic-pytorch-compiler-2">图在前向和反向之间的变化</a><a href="#topic-pytorch-compiler-3">Inductor 中间表示和实现选择</a><a href="#topic-pytorch-compiler-4">目标代码和运行程序</a><a href="#topic-pytorch-compiler-5">训练、导出与完整模型</a><a href="#topic-pytorch-compiler-6">反向执行能捕获多大范围</a></nav>

<p id="topic-pytorch-compiler-1" class="outline-topic"><span>框架如何捕获一段程序</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>一次 torch.compile 调用</strong><small>可参阅</small></summary>
<p class="chapter-points">创建可调用对象 · 第一次执行 · 实际编译回调 · 第二次执行与缓存</p>

参阅　[从 PyTorch 函数到编译执行](../../notes/compile/pytorch-compiler/01_execution.md)

</details>

<details id="chapter-pytorch-compiler-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>Dynamo 与 FX</strong><small>可参阅</small></summary>
<p class="chapter-points">字节码和符号执行 · Python 对象与 FX 节点 · 图输入、图输出和断图 · 图外代码怎样继续</p>

参阅　[Dynamo 图捕获与 FX 数据流](../../notes/compile/pytorch-compiler/02_capture.md)

</details>

<details id="chapter-pytorch-compiler-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>Guard 与动态输入</strong><small>可参阅</small></summary>
<p class="chapter-points">尺寸、步长和对象身份 · 符号形状 · 特化与重编译 · 从日志定位版本失效</p>

参阅　[特化、动态形状与编译缓存](../../notes/compile/pytorch-compiler/03_specialization.md)

</details>

<details id="chapter-pytorch-compiler-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>对齐捕获图、编译日志与执行轨迹</strong><small>可参阅</small></summary>
<p class="chapter-points">图、调试日志、生成目录与运行轨迹 · 区分首次编译和运行 · 单一内核带宽与整图耗时</p>

参阅　[编译流程与优化位置](../../notes/compile/pytorch-compiler/inductor/pipeline.md) · [U0：观察工具链与 GPU 带宽测量基准](../../notes/compile/pytorch-compiler/inductor/00_observability_and_measurement.md)

</details>

<p id="topic-pytorch-compiler-2" class="outline-topic"><span>图在前向和反向之间的变化</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>Pre-grad 的高层语义</strong><small>可参阅</small></summary>
<p class="chapter-points">原始操作和模式前提 · 光看相邻形状会误判的改写 · 换到分解之后是否还能识别</p>

参阅　[Pre-grad：高层图改写](../../notes/compile/pytorch-compiler/inductor/01_pre_grad.md)

</details>

<details id="chapter-pytorch-compiler-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>函数式化与算子分解</strong><small>可参阅</small></summary>
<p class="chapter-points">把对输入的可见写入和视图关系传过 AOT 边界 · ATen 原语与分解 · 推理路径与训练路径在此分开</p>

参阅　[AOT 编译交接、函数式化与算子分解](../../notes/compile/pytorch-compiler/04_normalization.md)

</details>

<details id="chapter-pytorch-compiler-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>AOTAutograd 与联合图</strong><small>可参阅</small></summary>
<p class="chapter-points">哪些前向值会被反向消费 · 分区、保存与重算 · 输入突变和附加输出 · 检查两张实际函数的签名 · 接运行时反向捕获比较边界 · 对照运行时捕获的反向程序与前向编译时可见的边界</p>

参阅　[AOT 与联合图优化](../../notes/compile/pytorch-compiler/inductor/02_aot_joint.md)

</details>

<details id="chapter-pytorch-compiler-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>Post-grad 交给后端的图</strong><small>可参阅</small></summary>
<p class="chapter-points">目标相关的重写、模式顺序与失败条件 · 把同一表达式放到三个阶段对照可见信息</p>

参阅　[Post-grad：面向后端的图优化](../../notes/compile/pytorch-compiler/inductor/03_post_grad.md)

</details>

<p id="topic-pytorch-compiler-3" class="outline-topic"><span>Inductor 中间表示和实现选择</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>GraphLowering 与 Inductor IR</strong><small>可参阅</small></summary>
<p class="chapter-points">从 FX 节点选择 lowering · 逐元素循环体 · 归约的输出轴和归约轴 · 索引表达式 · 延迟求值、内联与物化 · 从图值追到缓冲区</p>

参阅　[GraphLowering：计算与存储选择](../../notes/compile/pytorch-compiler/inductor/04_lowering.md) · [Inductor 的表达式、存储与 Scheduler 融合](../../notes/compile/pytorch-compiler/05_inductor_ir.md)

</details>

<details id="chapter-pytorch-compiler-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>视图、布局和存储依赖</strong><small>规划中</small></summary>
<p class="chapter-points">尺寸与步长 · 视图的读写 · 固定与待定布局 · 别名和修改顺序</p>

</details>

<details id="chapter-pytorch-compiler-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>现成库、模板与生成内核</strong><small>规划中</small></summary>
<p class="chapter-points">外部调用 · 算法候选与适用条件 · 矩阵模板和后处理 · 自动选择与缓存</p>

</details>

<details id="chapter-pytorch-compiler-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>Inductor 调度器的读写依赖</strong><small>规划中</small></summary>
<p class="chapter-points">读写集合、索引关系与内部缓冲区 · 修改、外部实现和不能重排的边 · 从节点回到原始 FX 操作</p>

</details>

<details id="chapter-pytorch-compiler-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>Scheduler 的融合决定</strong><small>可参阅</small></summary>
<p class="chapter-points">纵向和横向组合 · 归约和模板融合 · 拒绝、评分、调度次序与峰值 · 一条规则的修改怎样影响其他候选</p>

参阅　[Scheduler：调度与组合优化](../../notes/compile/pytorch-compiler/inductor/05_scheduler.md)

</details>

<details id="chapter-pytorch-compiler-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>全图布局与多消费者</strong><small>规划中</small></summary>
<p class="chapter-points">在两个消费者上改变格式需求和临时空间 · 对照可行的替代实现、实际决定和程序速度 · 将全局算法与当前实现能力分开</p>

</details>

<p id="topic-pytorch-compiler-4" class="outline-topic"><span>目标代码和运行程序</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>CPU 生成路径</strong><small>规划中</small></summary>
<p class="chapter-points">迭代域、并行分区和 C++ 向量循环 · 目标宽度、索引和尾部 · 追到宿主调用</p>

</details>

<details id="chapter-pytorch-compiler-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>GPU 生成路径</strong><small>可参阅</small></summary>
<p class="chapter-points">逐点与归约、范围树和分块 · 掩码、公共表达式和 Triton 配置 · 对比模板、专用库和生成内核</p>

参阅　[Kernel 生成与调优](../../notes/compile/pytorch-compiler/inductor/06_kernel_codegen.md)

</details>

<details id="chapter-pytorch-compiler-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>包装、内存与缓存</strong><small>可参阅</small></summary>
<p class="chapter-points">代码缓存和异步编译 · 分配、复用、内存池和调用顺序 · 追踪一次旧值的最后读取</p>

参阅　[存储规划与运行集成](../../notes/compile/pytorch-compiler/inductor/07_memory_runtime.md)

</details>

<details id="chapter-pytorch-compiler-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>CUDA Graph 捕获与重放的条件</strong><small>规划中</small></summary>
<p class="chapter-points">输入地址、异步流和可变状态 · 不能复用一次重放时怎样切回普通执行 · 端到端轨迹中的间隙</p>

</details>

<p id="topic-pytorch-compiler-5" class="outline-topic"><span>训练、导出与完整模型</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>连续训练步</strong><small>可参阅</small></summary>
<p class="chapter-points">前向、反向、优化器更新和再次调用 · 核对梯度、更新与下一步状态 · 共享参数、随机性和图外更新</p>

参阅　[AOTAutograd 与前向反向图的协作](../../notes/compile/pytorch-compiler/08_training.md)

</details>

<details id="chapter-pytorch-compiler-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>导出的程序契约</strong><small>可参阅</small></summary>
<p class="chapter-points">显式参数、缓冲与签名 · 动态形状范围 · 状态更新及非法输入 · 从宿主进程脱离后仍须成立的约束</p>

参阅　[Export 契约与 AOTInductor 部署](../../notes/compile/pytorch-compiler/07_export_aot.md)

</details>

<details id="chapter-pytorch-compiler-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>AOTInductor 与部署</strong><small>规划中</small></summary>
<p class="chapter-points">编译产物、运行依赖和装载入口 · 新进程调用 · 契约内输入、拒绝和版本不相容 · 分开导出成功与部署成功</p>

</details>

<details id="chapter-pytorch-compiler-22" class="outline-chapter" data-keys="">
<summary><span>22</span><strong>追踪一次完整的模型执行</strong><small>规划中</small></summary>
<p class="chapter-points">从模型入口到切图位置 · 逐段辨认外部库、生成内核和专用算子 · 图外逻辑、词表分数与采样 · 运行轨迹与预期的差异 · 改变一项返回要求，重查编译决策、生成代码、外部调用与数值结果。服务中的分批与跨请求状态另见 vLLM</p>

</details>

<p id="topic-pytorch-compiler-6" class="outline-topic"><span>反向执行能捕获多大范围</span><a href="#course-pytorch-compiler">回到课首 ↑</a></p>

<details id="chapter-pytorch-compiler-23" class="outline-chapter" data-keys="compiled autograd">
<summary><span>23</span><strong>Compiled Autograd 能捕获多大的反向图</strong><small>规划中</small></summary>
<p class="chapter-points">用两个前向区域和一个钩子标出普通 Autograd、AOTAutograd 与 Compiled Autograd 的不同观察位置 · 记录反向图与断点 · 改变钩子和梯度需求，检查执行顺序及再次调用</p>

</details>

</details>

<details id="course-jax-openxla" class="outline-course" data-keys="JAX、XLA、Jaxpr、StableHLO、HLO、端到端、OpenXLA、PJRT">
<summary>JAX 与 OpenXLA <small>· 14 章</small></summary>

Jaxpr、抽象求值与函数变换、StableHLO、XLA 高层优化与目标执行、SPMD 分区和 PJRT、Pallas 内核、修改 HLO 后重验调用

<p id="topic-jax-openxla-1" class="outline-topic"><span>Jaxpr、函数变换与原语</span></p>

<details id="chapter-jax-openxla-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>抽象求值与 Jaxpr</strong><small>规划中</small></summary>
<p class="chapter-points">抽象值和原语 · 闭包、常量与参数 · 方程和多结果 · 宿主分支与程序内控制流</p>

</details>

<details id="chapter-jax-openxla-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>函数变换的组合</strong><small>规划中</small></summary>
<p class="chapter-points">原语批处理 · grad、vmap 和 jit · 逐样本与跨样本计算 · 调换变换次序</p>

</details>

<details id="chapter-jax-openxla-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>扩展一项原语</strong><small>规划中</small></summary>
<p class="chapter-points">形状与类型规则、批处理和微分 · 如何在没有真实数组的阶段报告错误 · 比较几种变换组合 · 传给后端的实现约定</p>

</details>

<p id="topic-jax-openxla-2" class="outline-topic"><span>从 StableHLO 到目标程序</span></p>

<details id="chapter-jax-openxla-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>分阶段计算与 StableHLO 导出</strong><small>规划中</small></summary>
<p class="chapter-points">静态参数与缓存 · lowering 产物 · StableHLO 与正式导出 · 版本和调用约定</p>

</details>

<details id="chapter-jax-openxla-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>HLO 图优化</strong><small>规划中</small></summary>
<p class="chapter-points">读取指令和计算 · 代数化简 · 分解与融合 · 如何定位实际运行过的管线</p>

</details>

<details id="chapter-jax-openxla-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>布局、调度与缓冲分配</strong><small>规划中</small></summary>
<p class="chapter-points">从 HLO 操作的形状到物理布局 · 融合后形成的调度依赖 · 缓冲别名与输入捐赠 · 从编译产物追查一次复制</p>

</details>

<details id="chapter-jax-openxla-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>目标代码与库选择</strong><small>规划中</small></summary>
<p class="chapter-points">在一条可复现的设备路径上定位库调用、生成代码与执行序列 · 比较不同目标的支持范围 · 对照未被选择的实现</p>

</details>

<p id="topic-jax-openxla-3" class="outline-topic"><span>分片、装载与执行</span></p>

<details id="chapter-jax-openxla-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>分片与分区</strong><small>规划中</small></summary>
<p class="chapter-points">设备网格与逻辑轴 · 分片传播 · 局部计算与通信 · 对照分区前后的程序</p>

</details>

<details id="chapter-jax-openxla-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>PJRT 装载与重复执行</strong><small>规划中</small></summary>
<p class="chapter-points">PJRT 与设备缓冲区 · 数据传递和完成 · 换形状再次执行 · 同一工作负载在两套系统中的约束</p>

</details>

<p id="topic-jax-openxla-4" class="outline-topic"><span>把自定义内核放回函数变换</span></p>

<details id="chapter-jax-openxla-10" class="outline-chapter" data-keys="pallas">
<summary><span>10</span><strong>用 Pallas 表达分块</strong><small>规划中</small></summary>
<p class="chapter-points">从网格、BlockSpec 和引用到输入输出块 · 显式读写和余块 · 同一程序与普通 JAX 表达的差别</p>

</details>

<details id="chapter-jax-openxla-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>内核能参与哪些变换</strong><small>规划中</small></summary>
<p class="chapter-points">分别检验编译、批处理与求导的支持范围 · 记录自定义规则、目标限制和失败位置 · 在支持的设备路径核对真实降低</p>

</details>

<p id="topic-jax-openxla-5" class="outline-topic"><span>从一次 HLO 改写回到调用者</span></p>

<details id="chapter-jax-openxla-12" class="outline-chapter" data-keys="xla 后端">
<summary><span>12</span><strong>从 JAX 程序提取可重放的 HLO</strong><small>规划中</small></summary>
<p class="chapter-points">从单个 JAX 收缩得到中间产物 · 查清固定构建和目标选项 · 将最小 HLO 从宿主程序独立出来 · 复现优化前后的差异</p>

</details>

<details id="chapter-jax-openxla-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>HLO 改写如何影响调度和缓冲区</strong><small>规划中</small></summary>
<p class="chapter-points">追一项代数或融合规则的匹配、拒绝与测试 · 增加第二个使用者 · 沿调度、缓冲分配和目标执行任务寻找影响 · 对照库调用或生成代码</p>

</details>

<details id="chapter-jax-openxla-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>改过的编译器真的运行了吗</strong><small>规划中</small></summary>
<p class="chapter-points">确认 JAX 加载的后端与改动一致 · 对齐编译日志、可执行对象、设备缓冲和完成信号 · 控制缓存并重复调用 · 比对边界输入和未触发路径</p>

</details>

</details>

## 5　算子算法与编译

<details id="course-tensor-algorithms" class="outline-course" data-keys="算子优化、矩阵乘、卷积、Attention、Softmax、FlashAttention、算法生成、张量收缩优化、收缩路径、在线归一化、在线算法">
<summary>张量算法与高性能算子 <small>· 18 章</small></summary>

矩阵乘、张量收缩、卷积、归约与 Attention、在线算法的推导和自动生成、oneDNN 原语与 cuDNN 执行计划

<nav class="topic-jumps" aria-label="张量算法与高性能算子的专题"><a href="#topic-tensor-algorithms-1">从数学表达选择算法</a><a href="#topic-tensor-algorithms-2">在线算法与数据移动</a><a href="#topic-tensor-algorithms-3">由编译器导出新算法</a><a href="#topic-tensor-algorithms-4">计算交给算子库以后</a></nav>

<p id="topic-tensor-algorithms-1" class="outline-topic"><span>从数学表达选择算法</span><a href="#course-tensor-algorithms">回到课首 ↑</a></p>

<details id="chapter-tensor-algorithms-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>点积、矩阵向量与矩阵乘</strong><small>规划中</small></summary>
<p class="chapter-points">内积和外积两种展开 · 计算量和复用方向 · 从一列到一批 · 张量收缩次序</p>

</details>

<details id="chapter-tensor-algorithms-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从矩阵链到一般收缩图的次序优化</strong><small>规划中</small></summary>
<p class="chapter-points">矩阵链的区间动态规划 · 从 einsum 的自由与求和指标建立一般收缩图 · 比较运算量、最大中间量与活跃峰值 · 切分指标后增加的工作</p>

</details>

<details id="chapter-tensor-algorithms-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>高性能矩阵乘法</strong><small>规划中</small></summary>
<p class="chapter-points">多级分块 · 面板打包 · 寄存器微内核 · 切分归约轴与合并部分和 · 尾部</p>

</details>

<details id="chapter-tensor-algorithms-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>卷积算法</strong><small>规划中</small></summary>
<p class="chapter-points">直接滑窗 · 显式与隐式展开 · 分组和深度可分离卷积 · 变换域方法与额外代价</p>

</details>

<details id="chapter-tensor-algorithms-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>归约与归一化</strong><small>规划中</small></summary>
<p class="chapter-points">极值及其位置 · 可合并的均值与方差 · LayerNorm 与 RMSNorm · 空段和掩码</p>

</details>

<p id="topic-tensor-algorithms-2" class="outline-topic"><span>在线算法与数据移动</span><a href="#course-tensor-algorithms">回到课首 ↑</a></p>

<details id="chapter-tensor-algorithms-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>稳定 Softmax 与在线算法</strong><small>规划中</small></summary>
<p class="chapter-points">平移不变性 · 从两遍读取到分段状态 · 合并两个不同基准的部分和 · 数值误差</p>

</details>

<details id="chapter-tensor-algorithms-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>注意力的分块推导</strong><small>规划中</small></summary>
<p class="chapter-points">分数矩阵的空间代价 · 归一化与输出向量一起修正 · 因果掩码 · 前向与反向中的重算 · 按块合并时的归一化因子、空块与全掩码行</p>

</details>

<details id="chapter-tensor-algorithms-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>变长与解码算子</strong><small>规划中</small></summary>
<p class="chapter-points">长度分布和无效工作 · 分组查询 · 归约范围切分 · 读取历史键值的带宽</p>

</details>

<details id="chapter-tensor-algorithms-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>算法的数据移动量与临时空间</strong><small>规划中</small></summary>
<p class="chapter-points">固定快存容量、头维度、因果边界与重算假设 · 数出分块造成的重复读取 · 与 并行算法 的访问下界对照 · 能否把流量结论推广到其他尺寸</p>

</details>

<p id="topic-tensor-algorithms-3" class="outline-topic"><span>由编译器导出新算法</span><a href="#course-tensor-algorithms">回到课首 ↑</a></p>

<details id="chapter-tensor-algorithms-10" class="outline-chapter" data-keys="算法级自动变换">
<summary><span>10</span><strong>识别相互依赖的归约</strong><small>规划中</small></summary>
<p class="chapter-points">从先求最大值再求和的图找到迭代域、依赖和外部使用者 · 区分稳定化、普通融合与改变递推关系</p>

</details>

<details id="chapter-tensor-algorithms-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>推导可合并的状态</strong><small>规划中</small></summary>
<p class="chapter-points">对有限非空分块推公共最大值、归一化分母与加权分子 · 旧状态整体缩放的代数条件 · 证明合并两块与直接求值一致 · 单独定义空块</p>

</details>

<details id="chapter-tensor-algorithms-12" class="outline-chapter" data-keys="flashlight">
<summary><span>12</span><strong>构造在线变换规则</strong><small>规划中</small></summary>
<p class="chapter-points">从输入表达式匹配允许的函数族 · 生成状态类型、初始化、更新、合并与最终输出 · 推断新形状 · 换一个无法统一修正的函数测试拒绝</p>

</details>

<details id="chapter-tensor-algorithms-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>返回注意力权重时还能省下什么</strong><small>规划中</small></summary>
<p class="chapter-points">额外输出、掩码、全空行和数值约定 · 保留部分计算、第二次计算或回退 · 由返回要求重算空间收益</p>

</details>

<details id="chapter-tensor-algorithms-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>算法生成、模式匹配与库选择</strong><small>规划中</small></summary>
<p class="chapter-points">为同一图提供通用实现、专用库与代数变换 · 检验候选确实由程序构造 · 扫描支持域和失配边界 · 追到真实内核</p>

</details>

<details id="chapter-tensor-algorithms-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>CPU、GPU 与显式搬运机器上的实现</strong><small>规划中</small></summary>
<p class="chapter-points">CPU 缓存与向量微内核 · GPU 手写、生成和库实现 · 显式搬运机器的片上容量 · 同一算法的适用区间</p>

</details>

<p id="topic-tensor-algorithms-4" class="outline-topic"><span>计算交给算子库以后</span><a href="#course-tensor-algorithms">回到课首 ↑</a></p>

<details id="chapter-tensor-algorithms-16" class="outline-chapter" data-keys="算子库、onednn">
<summary><span>16</span><strong>从框架调用到 oneDNN 原语</strong><small>规划中</small></summary>
<p class="chapter-points">固定一次 CPU 卷积 · 前端参数、逻辑张量、内存描述和实现选择 · 将框架入口、原语创建和执行记录一一对应</p>

</details>

<details id="chapter-tensor-algorithms-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>为什么调用库还要重排</strong><small>规划中</small></summary>
<p class="chapter-points">保持数值不变，改变输入步长与权重格式 · 区分算子外预转换、库内重排与输出恢复 · 跟到相邻算子，比较一次运行和重复使用</p>

</details>

<details id="chapter-tensor-algorithms-18" class="outline-chapter" data-keys="cudnn">
<summary><span>18</span><strong>从单算子调用到 cuDNN 执行计划</strong><small>规划中</small></summary>
<p class="chapter-points">独立查 cuDNN 操作图、候选计划、工作区和执行条件 · 与单算子调用和编译器生成内核比较 · 让一个输入越过支持范围，查实际替代路径</p>

</details>

</details>

<details id="course-inference-kernels" class="outline-course" data-keys="推理算子">
<summary>大模型推理算子与 GPU 优化 <small>· 42 章</small></summary>

GPU 执行与测量、矩阵与逐行算子、注意力、稀疏与递推状态、MoE 和低精度的推导、实现与整轮验证　[进入课程](../courses/inference-kernels/index.md)

<nav class="topic-jumps" aria-label="大模型推理算子与 GPU 优化的专题"><a href="#topic-inference-kernels-1">一次推理在 GPU 上怎样执行</a><a href="#topic-inference-kernels-2">矩阵乘法与小批量解码</a><a href="#topic-inference-kernels-3">逐行算子与融合边界</a><a href="#topic-inference-kernels-4">注意力的分块算法与硬件流水</a><a href="#topic-inference-kernels-5">变长解码、分页与可编程注意力</a><a href="#topic-inference-kernels-6">压缩历史与稀疏访问</a><a href="#topic-inference-kernels-7">递推状态、扫描与分块并行</a><a href="#topic-inference-kernels-8">MoE 路由与专家矩阵乘法</a><a href="#topic-inference-kernels-9">低精度表示与真实执行代价</a><a href="#topic-inference-kernels-10">新负载上的优化验证与跨设备执行条件</a></nav>

<p id="topic-inference-kernels-1" class="outline-topic"><span>一次推理在 GPU 上怎样执行</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从一次解码追到 GPU 内核</strong><small>正文</small></summary>
<p class="chapter-points"><b>模型调用</b>　预填充、单步与多行验证 · 有效输入与词表投影行 · 一层的张量形状和存储</p>
<p class="chapter-points"><b>设备轨迹</b>　主机提交、流与内核 · 八条请求合批与分批时的内核选择 · 内核启动记录能解释哪些数值差异</p>

- 正文　[解码一步，GPU 要读写哪些张量](../../book/courses/inference-kernels/gpu/decode.md)
- 正文　[从 PyTorch 注意力调用追到 GPU 内核](../../book/courses/inference-kernels/gpu/trace.md)

</details>

<details id="chapter-inference-kernels-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>线程、线程块与 SM 的执行分工</strong><small>正文</small></summary>
<p class="chapter-points"><b>给输出元素分配线程</b>　CUDA 启动与线程索引 · Triton 程序实例与块内元素 · 尾部谓词</p>
<p class="chapter-points"><b>从线程束到指令</b>　活跃线程与分歧 · 线程块调度 · 就绪线程束与指令发射</p>

- 正文　[从一行一个线程到一行一个线程块](../../book/courses/inference-kernels/gpu/threads.md)
- 正文　[线程束怎样在 SM 上执行指令](../../book/courses/inference-kernels/gpu/issue.md)
- 正文　[Triton 怎样把一行元素交给一组线程](../../book/courses/inference-kernels/gpu/block.md)

</details>

<details id="chapter-inference-kernels-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从线程地址推导全局内存事务</strong><small>正文</small></summary>
<p class="chapter-points">步长、首地址与向量宽度 · 一个 warp 访问哪些扇区 · 同样字节数下的错位与跨行 · 从生成指令核对元素归属 · 重复读取、L1、L2 与显存流量</p>

- 正文　[从线程地址计算一次访存需要多少个扇区](../../book/courses/inference-kernels/gpu/sectors.md)
- 正文　[从 Triton 布局和加载指令还原每个线程的地址](../../book/courses/inference-kernels/gpu/layout.md)

</details>

<details id="chapter-inference-kernels-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>片上数据共享与并行归约</strong><small>正文</small></summary>
<p class="chapter-points">寄存器局部和 · shuffle 的参与集合 · 跨 warp 的共享内存与屏障 · bank 冲突和广播 · 非二次幂长度、空片与归约顺序 · 改变 num_warps 后核对归约代码</p>

- 正文　[用 warp shuffle 合并线程的部分和](../../book/courses/inference-kernels/gpu/shuffle.md)
- 正文　[跨 warp 归约如何使用共享内存和屏障](../../book/courses/inference-kernels/gpu/shared.md)

</details>

<details id="chapter-inference-kernels-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>资源限制、驻留与尾波</strong><small>正文</small></summary>
<p class="chapter-points"><b>一个 SM 能接受几个块</b>　寄存器与分配粒度 · 共享内存、线程和块上限 · 占用率、溢出与延迟隐藏</p>
<p class="chapter-points"><b>整个网格能否铺开</b>　并行任务不足 · 整波和尾波 · 长短任务的完工时间</p>

- 正文　[一个 SM 能同时驻留多少个线程块](../../book/courses/inference-kernels/gpu/residency.md)
- 正文　[网格规模、尾波与长短不一的任务](../../book/courses/inference-kernels/gpu/waves.md)

</details>

<details id="chapter-inference-kernels-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>GPU 性能剖析、计时与硬件计数器</strong><small>正文</small></summary>
<p class="chapter-points">流内事件和端到端墙钟 · 预热、首次加载和测量扰动 · 从整份报告确定目标区间 · PyTorch Profiler、Nsight Systems 与 NVTX · 重叠与跨轨道时间误差</p>
<p class="chapter-points"><b>从指令到硬件计数</b>　Nsight Compute 的全局加载、L2 与显存计数 · 占用率、就绪与发射 · 每行指令数和屏障等待</p>

- 正文　[GPU 计时里的执行时间、提交间隙与同步等待](../../book/courses/inference-kernels/gpu/timing.md)
- 正文　[从一份 GPU 性能报告定位值得优化的执行区间](../../book/courses/inference-kernels/gpu/report.md)
- 正文　[用 PyTorch Profiler 与 Nsight Systems 分析内核提交间隙](../../book/courses/inference-kernels/gpu/profiling.md)
- 正文　[用 Nsight Compute 核对全局加载、L2 读取和显存流量](../../book/courses/inference-kernels/gpu/counters.md)
- 正文　[理论占用率提高后，行归约为什么反而变慢](../../book/courses/inference-kernels/gpu/occupancy.md)

</details>

<details id="chapter-inference-kernels-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>用 Roofline 估计推理算子的时间下界</strong><small>正文</small></summary>
<p class="chapter-points"><b>选定边界</b>　有效运算与实际发出的指令 · 算术强度与最低读写量 · 同精度同形状的带宽和算力校准</p>
<p class="chapter-points"><b>模型的失效条件</b>　小网格、依赖链、特殊函数与提交开销 · 更换输入检验瓶颈解释 · 清缓存与应用复放 · 单次采样和连续区间的 L2 对照</p>

- 正文　[Roofline 如何从运算量和访存量估计时间下界](../../book/courses/inference-kernels/gpu/roofline.md)
- 正文　[把行数增加一半，归约时间会怎样变化](../../book/courses/inference-kernels/gpu/scale.md)
- 正文　[用 Nsight Compute 测量连续运行时的 L2 缓存行为](../../book/courses/inference-kernels/gpu/cache.md)
- 正文　[七条请求填充到八条，注意力为什么换了内核](../../book/courses/inference-kernels/gpu/attention.md)
- 阶段实践一　[为变长输入实现逐行平方和](../../book/courses/inference-kernels/gpu/practice.md)

</details>

<p id="topic-inference-kernels-2" class="outline-topic"><span>矩阵乘法与小批量解码</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>线性层从 GEMV 到 GEMM 的复用变化</strong><small>正文</small></summary>
<p class="chapter-points">投影的 M、N、K 来自哪些模型维度 · 融合 QKV 和门控投影 · 权重、激活与输出流量 · 有效行与填充行 · 算术强度的交点</p>
<p class="chapter-points"><b>直接实现</b>　逐输出点积与重复取数 · 从一行解码换到多行投影 · 按有效输出核算 FP32 指令与计算吞吐</p>

- 正文　[从一层解码器的执行轨迹找出七次线性投影](../../book/courses/inference-kernels/matrix/projections.md)
- 正文　[从 GEMV 到 GEMM，权重能被多少行复用](../../book/courses/inference-kernels/matrix/reuse.md)
- 正文　[一个输出一个线程，直接点积重复读了多少数据](../../book/courses/inference-kernels/matrix/dot.md)

</details>

<details id="chapter-inference-kernels-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>从分块矩阵乘法到 Tensor Core 内核</strong><small>正文</small></summary>
<p class="chapter-points"><b>从点积构造分块内核</b>　CTA 协作搬运与共享复用 · 线程级输出小块与多路累加 · 尾块与同步</p>
<p class="chapter-points"><b>从线程到矩阵指令</b>　warp 分块与操作数片段 · 共享布局与指令约束 · 累加器分布</p>
<p class="chapter-points"><b>从同步实现到流水</b>　生产、等待、消费和释放 · 多缓冲的资源上限 · 写回重排、类型转换和尾处理融合</p>
<p class="chapter-points"><b>核对瓶颈</b>　矩阵通路与发射 · 长短记分牌等待的依赖来源 · 寄存器与共享存储压力</p>

- 正文　[共享分块矩阵乘法怎样减少全局加载](../../book/courses/inference-kernels/matrix/cooperate.md)
- 正文　[每线程计算 4 × 4 个输出，寄存器和共享存储怎样配合](../../book/courses/inference-kernels/matrix/registers.md)
- 正文　[一条 Tensor Core 指令的输入和累加器分给了哪些线程](../../book/courses/inference-kernels/matrix/fragments.md)
- 正文　[用 cp.async 双缓冲隐藏下一块矩阵的搬运](../../book/courses/inference-kernels/matrix/pipeline.md)
- 正文　[累加器怎样写回矩阵，哪些运算能并入尾处理](../../book/courses/inference-kernels/matrix/epilogue.md)
- 正文　[如何从长短记分牌等待追到加载指令](../../book/courses/inference-kernels/matrix/dependencies.md)

</details>

<details id="chapter-inference-kernels-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>小矩阵的 Split-K 与 Stream-K 调度</strong><small>正文</small></summary>
<p class="chapter-points">切输出维与切归约维 · 局部和、工作区及二次归约 · 按 K 迭代分配整网格工作 · 尾波、跨块依赖与确定性 · 用时间线分开尾波、局部计算与合并 · 找出增加并行度反而变慢的形状</p>

- 正文　[Split-K 怎样把一条长点积分给多个线程块](../../book/courses/inference-kernels/matrix/split.md)
- 正文　[Stream-K 怎样在输出块之间均分归约工作](../../book/courses/inference-kernels/matrix/stream.md)

</details>

<details id="chapter-inference-kernels-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>从 cuBLASLt 到定制矩阵内核的选择</strong><small>正文</small></summary>
<p class="chapter-points"><b>库能看见的输入</b>　布局、步长、对齐、精度、工作区和尾处理 · 候选算法与测量</p>
<p class="chapter-points"><b>内核选择与复用</b>　Triton 分组与 CUTLASS 分块 · 统一比较手写 CUDA、分段、模板和库 · 用留出形状检验选择 · 预打包的摊销</p>

- 正文　[怎样向 cuBLASLt 描述投影并实测候选算法](../../book/courses/inference-kernels/matrix/library.md)
- 正文　[Triton 的任务顺序与 CUTLASS 的矩阵分块](../../book/courses/inference-kernels/matrix/selection.md)
- 正文　[定制矩阵内核何时值得替代库实现](../../book/courses/inference-kernels/matrix/contest.md)
- 正文　[矩阵内核的选择能否迁移到新的行数](../../book/courses/inference-kernels/matrix/transfer.md)
- 正文　[合并 QKV 和门控投影，预打包权重多久能回本](../../book/courses/inference-kernels/matrix/packing.md)

</details>

<p id="topic-inference-kernels-3" class="outline-topic"><span>逐行算子与融合边界</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>残差连接、RMSNorm 与门控激活的融合</strong><small>正文</small></summary>
<p class="chapter-points">归约前后谁还需要原值 · 保留残差输出时的最低读写量 · 实测节省的流量与新增寄存器、溢出 · 行宽超过片上空间时重读还是分段 · SwiGLU 的逐元素部分能否并入投影尾部</p>

- 正文　[残差相加与 RMSNorm 融合后，为什么还要写两份输出](../../book/courses/inference-kernels/fusion/residual.md)
- 正文　[宽行归一化中，保存整行和重读一遍哪个更省](../../book/courses/inference-kernels/fusion/spill.md)
- 正文　[SwiGLU 能否直接并入矩阵乘法的尾处理](../../book/courses/inference-kernels/fusion/gate.md)

</details>

<details id="chapter-inference-kernels-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>旋转位置编码与 KV 写入的地址计算</strong><small>正文</small></summary>
<p class="chapter-points">相邻与分半旋转 · 位置、头编号和页内偏移 · QK 归一化的先后次序 · 向量化与非连续视图 · 写入融合后如何用下一次查询检查历史</p>

- 正文　[Qwen3 的 RoPE 通道配对与 QK 归一化顺序](../../book/courses/inference-kernels/fusion/rotation.md)
- 正文　[从批内行号到 KV Cache 的物理写入地址](../../book/courses/inference-kernels/fusion/pages.md)
- 正文　[用下一次真实查询区分 KV 错写和旋转舍入误差](../../book/courses/inference-kernels/fusion/consume.md)

</details>

<details id="chapter-inference-kernels-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>词表投影、归一化与采样的访存开销</strong><small>正文</small></summary>
<p class="chapter-points"><b>所需输出决定计算范围</b>　末行选择、逐位置计分和候选验证 · 全词表写出与分片投影</p>
<p class="chapter-points"><b>能保留哪些统计量</b>　目标分数和归一化常数 · 分块 Top-k 与并列规则 · 精确采样、截断和跨块合并的条件</p>

- 正文　[词表投影应该选哪些行，少算位置能省下多少工作](../../book/courses/inference-kernels/fusion/rows.md)
- 正文　[分片词表投影怎样只写出目标对数概率所需的统计量](../../book/courses/inference-kernels/fusion/normalizer.md)
- 正文　[分块 Top-k 和精确采样各需要保留什么信息](../../book/courses/inference-kernels/fusion/sampling.md)
- 阶段实践二　[为跨页请求实现按需词元计分](../../book/courses/inference-kernels/fusion/practice.md)

</details>

<p id="topic-inference-kernels-4" class="outline-topic"><span>注意力的分块算法与硬件流水</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>精确注意力的中间矩阵与 I/O 复杂度</strong><small>正文</small></summary>
<p class="chapter-points"><b>计算图和存储模型</b>　分数与概率矩阵 · 输入输出的必需访问 · 两级存储中的分块上界</p>
<p class="chapter-points"><b>下界的前提</b>　标准矩阵乘法、快存容量和头维 · 大小缓存的不同区间 · 单行精确解码的读写下界 · 返回注意力权重的代价</p>

- 正文　[精确注意力必须读取多少键和值](../../book/courses/inference-kernels/attention/traffic.md)
- 正文　[两级存储中的注意力分块与 I/O 上界](../../book/courses/inference-kernels/attention/tiling.md)
- 正文　[精确注意力的 I/O 下界为什么在头维平方处分界](../../book/courses/inference-kernels/attention/lower.md)

</details>

<details id="chapter-inference-kernels-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>在线 Softmax 与分块注意力的合并公式</strong><small>正文</small></summary>
<p class="chapter-points">局部最大值、指数和与加权和 · 合并算子的单位元和结合律 · 已归一化输出与 LSE 的转换 · 整块不可见、整行为空和对数底 · 舍入误差的传播</p>

- 正文　[在线 Softmax 如何同时累加注意力的值向量](../../book/courses/inference-kernels/attention/online.md)
- 正文　[并行合并注意力的两种状态与空行约定](../../book/courses/inference-kernels/attention/combine.md)
- 正文　[LSE 的对数底与注意力的浮点误差](../../book/courses/inference-kernels/attention/accuracy.md)

</details>

<details id="chapter-inference-kernels-17" class="outline-chapter" data-keys="flashattention">
<summary><span>17</span><strong>FlashAttention 的循环次序与并行分工</strong><small>正文</small></summary>
<p class="chapter-points"><b>从递推到实现</b>　片上容量约束 · 选择驻留的张量 · 因果对角与尾块</p>
<p class="chapter-points"><b>FlashAttention-2</b>　沿查询行并行 · 切 K 与切 Q 的 warp 通信 · 延迟归一化 · 从标量参照写出分块前向</p>

- 正文　[FlashAttention 的两种循环次序怎样分配输出行](../../book/courses/inference-kernels/attention/loops.md)
- 正文　[切 K 与切 Q，哪些注意力结果要跨 warp 交换](../../book/courses/inference-kernels/attention/warps.md)
- 正文　[用 Triton 实现因果分块前向，核对实际矩阵指令](../../book/courses/inference-kernels/attention/forward.md)

</details>

<details id="chapter-inference-kernels-18" class="outline-chapter" data-keys="hopper tma">
<summary><span>18</span><strong>FlashAttention-3 与 4 的异步流水和瓶颈变化</strong><small>正文</small></summary>
<p class="chapter-points"><b>FlashAttention-3 与 Hopper</b>　线程束分工与 TMA 搬运 · WGMMA 与 Softmax 的重叠 · 缓冲区何时能覆盖</p>
<p class="chapter-points"><b>FlashAttention-4 与 Blackwell</b>　累加结果与张量内存 · 指数吞吐、搬运和重缩放 · 双查询块与 TMEM 生存期 · 对照源码交接和论文消融</p>

- 正文　[Hopper 的 TMA 搬运、WGMMA 与共享内存缓冲](../../book/courses/inference-kernels/attention/hopper.md)
- 正文　[FlashAttention-3 如何重叠矩阵运算与 Softmax](../../book/courses/inference-kernels/attention/overlap.md)
- 正文　[FlashAttention-4 在 Blackwell 上怎样分配张量内存和指数计算](../../book/courses/inference-kernels/attention/blackwell.md)
- 正文　[FlashAttention-4 的双查询块流水与 TMEM 生存期](../../book/courses/inference-kernels/attention/tmem.md)

</details>

<p id="topic-inference-kernels-5" class="outline-topic"><span>变长解码、分页与可编程注意力</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-19" class="outline-chapter" data-keys="split-kv">
<summary><span>19</span><strong>GQA 解码的头间复用与 Split-KV 并行</strong><small>正文</small></summary>
<p class="chapter-points">一行查询能分给多少块 · 共享 KV 头与查询行打包 · 长历史的拆分和局部结果布局 · 额外的合并读写 · 给定切分数估计可用并行度与合并成本</p>

- 正文　[GQA 解码怎样让多个查询头共用一份键值](../../book/courses/inference-kernels/decoding/group.md)
- 正文　[Split-KV 怎样划分历史、保存局部输出并合并](../../book/courses/inference-kernels/decoding/split.md)

</details>

<details id="chapter-inference-kernels-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>怎样为解码注意力选择更快的 Split-KV 分段数</strong><small>正文</small></summary>
<p class="chapter-points"><b>固定输入改变分段</b>　强制选择与实际启动 · 段内计算、工作区和合并的代价 · 从局部统计量定位首个数值差异</p>
<p class="chapter-points"><b>设计与检验分派策略</b>　PyTorch 默认选择与可行候选实测 · 时间模型与选择成本 · 用留出形状检验收益和退化 · 排序化简和含分派的整段计时</p>

- 正文　[固定输入时，Split-KV 分段数怎样影响执行时间](../../book/courses/inference-kernels/decoding/fixed.md)
- 正文　[从局部 LSE 重放合并，定位分段计算的数值差异](../../book/courses/inference-kernels/decoding/replay.md)
- 正文　[从最长历史段、尾波与工作区建立选段模型](../../book/courses/inference-kernels/decoding/policy.md)
- 正文　[用未参与拟合的形状检验选段收益和分派开销](../../book/courses/inference-kernels/decoding/heldout.md)
- 正文　[如何把 Split-KV 时间预测器化成整数选段规则](../../book/courses/inference-kernels/decoding/integer.md)

</details>

<details id="chapter-inference-kernels-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>变长分页注意力的索引与因果边界</strong><small>正文</small></summary>
<p class="chapter-points">查询行边界和 KV 页边界 · 右下对齐因果掩码 · 末页、共享前缀和离散物理页 · 收集后调用与原地按页读取 · 用错误分组检验参照</p>

- 正文　[变长分页注意力的查询边界、页表与右下因果掩码](../../book/courses/inference-kernels/decoding/indices.md)
- 正文　[收集连续 KV 与直接按页读取，计算和搬运各花多少](../../book/courses/inference-kernels/decoding/gather.md)
- 正文　[用后继查询检验 KV 写入，再把算子放回 Qwen3](../../book/courses/inference-kernels/decoding/successor.md)

</details>

<details id="chapter-inference-kernels-22" class="outline-chapter" data-keys="flashinfer">
<summary><span>22</span><strong>FlashInfer 的批次计划、工作区和内核执行</strong><small>正文</small></summary>
<p class="chapter-points"><b>沿源码读一条路径</b>　后端条件 · 长短请求分工和分段元数据 · 暂存、执行和合并</p>
<p class="chapter-points"><b>计划的有效范围</b>　跨层复用 · 换批、换页和尾长变化 · 固定切分与图重放的不同条件</p>

- 正文　[从 FlashInfer 的 plan 追到分页前向与合并网格](../../book/courses/inference-kernels/decoding/plan.md)
- 正文　[FlashInfer 的计划何时能复用，哪些索引必须更新](../../book/courses/inference-kernels/decoding/workspace.md)
- 正文　[修改 FlashInfer 的分段决策，比较计划、执行和整轮开销](../../book/courses/inference-kernels/decoding/variant.md)

</details>

<details id="chapter-inference-kernels-23" class="outline-chapter" data-keys="">
<summary><span>23</span><strong>FlexAttention 的掩码表达与块稀疏执行</strong><small>正文</small></summary>
<p class="chapter-points">score_mod 和 mask_mod 的语义 · 全空、全满和部分可见块 · BlockMask 构造与更新成本 · 将页映射带入索引 · 由生成循环推算指令并采集验证 · 模板生成与专用内核的对照</p>

- 正文　[FlexAttention 的分数修改、可见性与分页坐标](../../book/courses/inference-kernels/decoding/flex.md)
- 正文　[BlockMask 如何把可见位置变成可跳过的块](../../book/courses/inference-kernels/decoding/blockmask.md)
- 正文　[从 BlockMask 推导 FlexAttention 内层循环和矩阵指令数](../../book/courses/inference-kernels/decoding/counts.md)
- 正文　[分页滑窗注意力的三种实现与 BlockMask 构建成本](../../book/courses/inference-kernels/decoding/templates.md)
- 阶段实践三　[为共享前缀和滑窗追加实现一条可验证的注意力路径](../../book/courses/inference-kernels/decoding/practice.md)

</details>

<p id="topic-inference-kernels-6" class="outline-topic"><span>压缩历史与稀疏访问</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-24" class="outline-chapter" data-keys="">
<summary><span>24</span><strong>MLA 的投影吸收与恢复键值的成本分界</strong><small>正文</small></summary>
<p class="chapter-points"><b>两条等价路径</b>　低秩历史、解耦位置项和原始缩放 · 吸收到查询和输出的矩阵结合律</p>
<p class="chapter-points"><b>哪些维度决定选择</b>　查询行、历史长度、潜在维和头数 · 新生成与常驻中间量 · 预填充和解码的分界</p>

- 正文　[MLA 的键投影和值投影为什么能分别吸收](../../book/courses/inference-kernels/history/absorb.md)
- 正文　[恢复键值与直接读潜向量的计算分界](../../book/courses/inference-kernels/history/boundary.md)
- 正文　[用 DeepSeek-V2-Lite 首层检验四条 MLA 计算路径](../../book/courses/inference-kernels/history/routes.md)

</details>

<details id="chapter-inference-kernels-25" class="outline-chapter" data-keys="flashmla">
<summary><span>25</span><strong>FlashMLA 的稠密解码与分段合并</strong><small>正文</small></summary>
<p class="chapter-points">从模型张量到实际缓存格式 · 头分组、页宽与类型限制 · 调度元数据和跨请求工作划分 · 单段直接写出与多段合并 · 用不支持的形状验证路径边界</p>

- 正文　[FlashMLA 稠密解码的缓存布局与查询头重排](../../book/courses/inference-kernels/history/dense.md)
- 正文　[FlashMLA 怎样把长短请求分给同一批线程块](../../book/courses/inference-kernels/history/schedule.md)
- 正文　[稠密 MLA 的页内流水、局部输出与分段合并](../../book/courses/inference-kernels/history/reduce.md)
- 正文　[在 Triton 中实现 576 维 MLA 分段读取](../../book/courses/inference-kernels/history/kernel.md)

</details>

<details id="chapter-inference-kernels-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>稀疏注意力的索引生成与 FlashMLA 稀疏内核</strong><small>正文</small></summary>
<p class="chapter-points"><b>谁决定读哪些位置</b>　索引得分、Top-k、重复与无效位 · 与原模型的等价条件</p>
<p class="chapter-points"><b>不规则搬运</b>　逻辑位置到物理槽位 · 相同选择数下的局部性 · 独立版本的打包格式、附加缓存和执行限制</p>

- 正文　[稀疏注意力怎样从索引分数得到物理槽号](../../book/courses/inference-kernels/history/selection.md)
- 正文　[索引排序、紧凑搬运与稀疏注意力的完整成本](../../book/courses/inference-kernels/history/locality.md)
- 正文　[从矩阵指令计数发现稀疏读取中的重复计算](../../book/courses/inference-kernels/history/tiles.md)
- 正文　[FlashMLA 如何同时读取 FP8 局部缓存与 FP4 全局缓存](../../book/courses/inference-kernels/history/packed.md)
- 正文　[FlashMLA 如何调度、搬运和消费两组稀疏索引](../../book/courses/inference-kernels/history/sparse.md)

</details>

<details id="chapter-inference-kernels-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>滑动窗口与压缩组的增量更新</strong><small>正文</small></summary>
<p class="chapter-points">环形缓冲和跨界窗口 · 尚未凑满的压缩组 · 原始与压缩历史并存 · 覆盖前最后一个读者 · 对分支、回退和下一次查询做边界检验</p>

- 正文　[滑动窗口批量追加时，环形槽何时可以覆盖](../../book/courses/inference-kernels/history/ring.md)
- 正文　[未完成的压缩组需要保存哪些中间量](../../book/courses/inference-kernels/history/pool.md)
- 正文　[从一次分叉和回退检验历史状态是否完整](../../book/courses/inference-kernels/history/branch.md)
- 阶段实践四　[为分支续写设计可回退的窗口与压缩状态](../../book/courses/inference-kernels/history/practice.md)

</details>

<p id="topic-inference-kernels-7" class="outline-topic"><span>递推状态、扫描与分块并行</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>从线性递推到并行前缀扫描</strong><small>正文</small></summary>
<p class="chapter-points">仿射状态变换和保序复合 · 工作量、跨度与临时空间 · 选择性扫描和分段重置 · 稠密状态转移为何可能抵消并行收益</p>

- 正文　[从状态递推到分段扫描](../../book/courses/inference-kernels/scan/compose.md)
- 正文　[前缀扫描的上扫、下扫与并行代价](../../book/courses/inference-kernels/scan/tree.md)
- 正文　[跨线程块扫描的三次内核启动](../../book/courses/inference-kernels/scan/hierarchy.md)
- 正文　[并行扫描中保存与重算块内前缀的代价](../../book/courses/inference-kernels/scan/traffic.md)

</details>

<details id="chapter-inference-kernels-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>Mamba-2 的块内计算与跨块状态传递</strong><small>正文</small></summary>
<p class="chapter-points">半可分矩阵与因果分块 · 块内乘法、块末状态和跨块贡献 · 序列边界与变长块 · 增量更新还需保留的卷积历史</p>

- 正文　[Mamba-2 的半可分矩阵与边界状态](../../book/courses/inference-kernels/scan/ssd.md)
- 正文　[SSD 的块内矩阵乘法与跨块读出](../../book/courses/inference-kernels/scan/pieces.md)
- 正文　[变长预填充的块边界与请求末态](../../book/courses/inference-kernels/scan/varlen.md)
- 正文　[vLLM 的 SSD 内核怎样传递状态](../../book/courses/inference-kernels/scan/passing.md)

</details>

<details id="chapter-inference-kernels-30" class="outline-chapter" data-keys="">
<summary><span>30</span><strong>Gated DeltaNet 的三角求解与逐步更新内核</strong><small>正文</small></summary>
<p class="chapter-points"><b>从 rank-one 更新到分块求解</b>　门控前缀积、残差与三角依赖 · 恢复每行输出和末态 · 下溢与重缩放</p>
<p class="chapter-points"><b>沿 Flash Linear Attention 读代码</b>　块内计算、状态传播和输出 · 单步融合与原地覆盖 · 不完整块和请求复用</p>

- 正文　[Gated DeltaNet 的写入量为什么依赖旧状态](../../book/courses/inference-kernels/scan/correction.md)
- 正文　[Gated DeltaNet 的块内三角求解与入口状态分离](../../book/courses/inference-kernels/scan/solve.md)
- 正文　[门控前缀积的下溢、重缩放与零门](../../book/courses/inference-kernels/scan/precision.md)
- 正文　[FLA 分块前向的五个内核与三种状态](../../book/courses/inference-kernels/scan/fla.md)
- 正文　[Gated DeltaNet 单步递推内核的值列分工与原地更新](../../book/courses/inference-kernels/scan/update.md)
- 正文　[递推与分块前向的计算量、工作区和实测分界](../../book/courses/inference-kernels/scan/choice.md)
- 正文　[Qwen3.5 的中断续写要恢复哪两份状态](../../book/courses/inference-kernels/scan/resume.md)
- 阶段实践五　[为可中断的变长预填充安排有限的状态空间](../../book/courses/inference-kernels/scan/practice.md)

</details>

<p id="topic-inference-kernels-8" class="outline-topic"><span>MoE 路由与专家矩阵乘法</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-31" class="outline-chapter" data-keys="">
<summary><span>31</span><strong>从 Top-k 路由构造专家输入</strong><small>正文</small></summary>
<p class="chapter-points">路由对的计数、前缀和与散布 · 一条输入的多个副本 · 空专家与尾部对齐 · 逆置换、门控权重和确定性合并</p>

- 正文　[MoE 的一次 Top-k 选择怎样变成多行矩阵输入](../../book/courses/inference-kernels/moe/routes.md)
- 正文　[从专家计数到 GPU 上的分派表](../../book/courses/inference-kernels/moe/scatter.md)
- 正文　[逆置换能恢复分派顺序，怎样再合成一行输出](../../book/courses/inference-kernels/moe/combine.md)

</details>

<details id="chapter-inference-kernels-32" class="outline-chapter" data-keys="">
<summary><span>32</span><strong>专家负载分布与 Grouped GEMM 的并行度</strong><small>正文</small></summary>
<p class="chapter-points">有效行、预留容量与实际计算块 · 固定填充、分组调度和块稀疏表示 · 负载偏斜、整波与长尾 · 从路由直方图预测工作分配</p>
<p class="chapter-points"><b>设计任务调度器</b>　静态映射 · 持久线程块与动态领取 · 任务粒度、领取代价和最后一个专家的完工时间 · 从任务记录核对长尾</p>

- 正文　[Grouped GEMM 的计算块数怎样取决于专家负载](../../book/courses/inference-kernels/moe/tiles.md)
- 正文　[固定容量、变长分组与 MegaBlocks 的块稀疏乘法](../../book/courses/inference-kernels/moe/sparse.md)
- 正文　[持久线程块怎样分配专家矩阵任务](../../book/courses/inference-kernels/moe/workers.md)
- 正文　[Grouped GEMM 的 CUDA 任务时间线与调度长尾](../../book/courses/inference-kernels/moe/trace.md)

</details>

<details id="chapter-inference-kernels-33" class="outline-chapter" data-keys="deepgemm">
<summary><span>33</span><strong>DeepGEMM 的分组布局与设备调度</strong><small>正文</small></summary>
<p class="chapter-points"><b>读一个 FP8 分组内核</b>　编码、分组尺度和累加语义 · 连续、前缀和与掩码布局 · 尺度与操作数地址</p>
<p class="chapter-points"><b>调度与选型</b>　实际行数和预期行数 · 按块定位专家及权重 · 调度器与手写映射对照 · 无效位置、对齐约定与回退</p>

- 正文　[FP8 专家矩阵乘法为什么要分组累加](../../book/courses/inference-kernels/moe/scales.md)
- 正文　[DeepGEMM 的三种专家布局与尺度地址](../../book/courses/inference-kernels/moe/layouts.md)
- 正文　[预期专家行数怎样影响 DeepGEMM 的内核选型](../../book/courses/inference-kernels/moe/config.md)
- 正文　[DeepGEMM 的持久调度器如何定位下一块权重](../../book/courses/inference-kernels/moe/scheduler.md)
- 正文　[DeepGEMM 的 FP8 搬运、WGMMA 累加与尾块写回](../../book/courses/inference-kernels/moe/wgmma.md)

</details>

<details id="chapter-inference-kernels-34" class="outline-chapter" data-keys="">
<summary><span>34</span><strong>MoE 整层执行中的重排、融合与等待</strong><small>正文</small></summary>
<p class="chapter-points">路由、门控投影、下投影与合并 · 同一排序能否跨两次乘法复用 · 重排和反向散布开销 · 专家批次分段到达时的就绪条件 · 交给专家并行课的输入</p>

- 正文　[两次专家矩阵乘法怎样复用同一张分派表](../../book/courses/inference-kernels/moe/chain.md)
- 正文　[MoE 专家尾块为什么会让矩阵指令增加五成](../../book/courses/inference-kernels/moe/counters.md)
- 正文　[显式重排与间接寻址的 MoE 整层开销](../../book/courses/inference-kernels/moe/replay.md)
- 正文　[Qwen3.6 的两行输入如何通过 vLLM 的专家内核](../../book/courses/inference-kernels/moe/qwen.md)
- 正文　[专家输入分批到达时，何时启动计算与交付结果](../../book/courses/inference-kernels/moe/arrival.md)
- 阶段实践六　[在有限工作区中处理分批到达的专家输入](../../book/courses/inference-kernels/moe/practice.md)

</details>

<p id="topic-inference-kernels-9" class="outline-topic"><span>低精度表示与真实执行代价</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-35" class="outline-chapter" data-keys="分组量化、marlin、w4a16、速度交点">
<summary><span>35</span><strong>权重量化的分组、打包与反量化矩阵乘法</strong><small>正文</small></summary>
<p class="chapter-points">对称与非对称编码 · INT4 位序、分组轴、尺度字节和尾部 · 融合解包与提前还原 · Marlin 的访存与工作划分 · 小批量交点</p>

- 正文　[INT4 权重的分组、零点与实际存储量](../../book/courses/inference-kernels/precision/groups.md)
- 正文　[INT4 的半字节顺序与 Marlin 权重重排](../../book/courses/inference-kernels/precision/packing.md)
- 正文　[Marlin 如何在寄存器中解包 INT4 并执行 FP16 乘法](../../book/courses/inference-kernels/precision/marlin.md)
- 正文　[Marlin 何时快过 FP16，单行展开权重为何受缓冲复用影响](../../book/courses/inference-kernels/precision/turning.md)

</details>

<details id="chapter-inference-kernels-36" class="outline-chapter" data-keys="w8a8">
<summary><span>36</span><strong>激活异常值与逐行动态量化</strong><small>正文</small></summary>
<p class="chapter-points">等价的通道缩放与校准范围 · SmoothQuant 的误差迁移 · 每行归约、量化和重读 · TileKernels 的尺度布局与设备分支 · INT8 乘加、溢出和精度回退</p>

- 正文　[激活异常值如何挤占 INT8 的表示范围](../../book/courses/inference-kernels/precision/balance.md)
- 正文　[用真实投影分离 SmoothQuant 的激活误差和权重误差](../../book/courses/inference-kernels/precision/smooth.md)
- 正文　[逐行 INT8 量化的归约开销与整数累加上界](../../book/courses/inference-kernels/precision/int8.md)
- 正文　[量化矩阵乘法的后端回退与尺度张量布局](../../book/courses/inference-kernels/precision/cast.md)

</details>

<details id="chapter-inference-kernels-37" class="outline-chapter" data-keys="nvfp4">
<summary><span>37</span><strong>块缩放 FP8 与 FP4 矩阵内核</strong><small>正文</small></summary>
<p class="chapter-points">数值格式和饱和 · 尺度粒度及布局变换 · 沿归约维变化的尺度为何不能移到最后 · 分段累加、指令支持与模拟路径 · 回到专家矩阵乘法</p>

- 正文　[FP8 与 FP4 的可表示数、舍入和饱和](../../book/courses/inference-kernels/precision/float.md)
- 正文　[MXFP4 与 NVFP4 怎样表示每一组的尺度](../../book/courses/inference-kernels/precision/scale.md)
- 正文　[块缩放矩阵乘法的归约分段与尺度地址](../../book/courses/inference-kernels/precision/layout.md)
- 正文　[从 Triton 的块缩放点积追到 GPU 矩阵指令](../../book/courses/inference-kernels/precision/mma.md)

</details>

<details id="chapter-inference-kernels-38" class="outline-chapter" data-keys="低精度 kv、kv 量化、kv 分组量化、kivi">
<summary><span>38</span><strong>低精度 KV Cache 的追加与注意力读取</strong><small>正文</small></summary>
<p class="chapter-points">键和值的量化轴 · 残留高精度区和跨页尺度组 · 逐步追加与重编码 · 融合解量化与中间张量 · 在固定显存下重算有效容量</p>

- 正文　[键和值的量化轴为什么要分开选](../../book/courses/inference-kernels/precision/axes.md)
- 正文　[两位 KV Cache 的逐步追加与高精度残留区](../../book/courses/inference-kernels/precision/append.md)
- 正文　[融合解量化怎样改变注意力内核的工作量](../../book/courses/inference-kernels/precision/decode.md)
- 正文　[低精度 KV Cache 的有效容量与追加峰值](../../book/courses/inference-kernels/precision/capacity.md)

</details>

<details id="chapter-inference-kernels-39" class="outline-chapter" data-keys="">
<summary><span>39</span><strong>从单层数值偏差追到生成质量</strong><small>正文</small></summary>
<p class="chapter-points">固定前缀和相同激活 · 分别替换权重、激活、历史与通信格式 · 异常层定位与选择性回退 · 分布距离、采样轨迹与任务指标 · 与实际调用路径核对</p>

- 正文　[在同一份模型上分离权重、激活、历史与传输误差](../../book/courses/inference-kernels/precision/controls.md)
- 正文　[量化敏感层的定位与选择性回退](../../book/courses/inference-kernels/precision/layer.md)
- 正文　[从词表分布到任务得分，怎样验证低精度策略](../../book/courses/inference-kernels/precision/scores.md)
- 正文　[分开替换激活、权重和历史后，哪些预测发生变化](../../book/courses/inference-kernels/precision/intervention.md)
- 正文　[生成序列从哪一步开始分叉](../../book/courses/inference-kernels/precision/branch.md)
- 阶段实践七　[在存储预算内选择投影精度并检验生成结果](../../book/courses/inference-kernels/precision/practice.md)

</details>

<p id="topic-inference-kernels-10" class="outline-topic"><span>新负载上的优化验证与跨设备执行条件</span><a href="#course-inference-kernels">回到课首 ↑</a></p>

<details id="chapter-inference-kernels-40" class="outline-chapter" data-keys="">
<summary><span>40</span><strong>批次不变性与浮点归约的可复现性</strong><small>正文</small></summary>
<p class="chapter-points">同批重复、变批对齐与跨平台容差 · 固定分段、树形归约和原子更新 · 接续第 22 章的交叉替换，定位第一处层间偏差与后继分布变化 · 逐层排除索引错误 · 确定性实现的代价</p>

- 正文　[批次不变性要求哪些计算结果保持不变](../../book/courses/inference-kernels/capstone/invariance.md)
- 正文　[浮点归约树的误差界与原子累加的顺序](../../book/courses/inference-kernels/capstone/tree.md)
- 正文　[分页注意力的分段策略怎样改变换批结果](../../book/courses/inference-kernels/capstone/batch.md)
- 正文　[从注意力位差定位到下一轮读取的 KV Cache](../../book/courses/inference-kernels/capstone/localize.md)
- 正文　[缓存扰动如何经 BF16 词表投影改变概率](../../book/courses/inference-kernels/capstone/margin.md)

</details>

<details id="chapter-inference-kernels-41" class="outline-chapter" data-keys="tma">
<summary><span>41</span><strong>从内核访存与流水推导硬件需求</strong><small>正文</small></summary>
<p class="chapter-points">分层流量、资源时序与实测上限 · 只改一个硬件参数的敏感性分析 · 另一代 GPU 或另一种加速器的指令、布局与回退 · 硬件预测怎样被推翻</p>

- 正文　[从一轮解码反推并行度、带宽与计算吞吐](../../book/courses/inference-kernels/capstone/demand.md)
- 正文　[用硬件计数区分逻辑读取、L2 请求与显存流量](../../book/courses/inference-kernels/capstone/traffic.md)
- 正文　[硬件参数敏感性分析与性能预测的反证](../../book/courses/inference-kernels/capstone/model.md)
- 正文　[从搬运延迟与消费间隔推导流水缓冲容量](../../book/courses/inference-kernels/capstone/pipeline.md)
- 正文　[同一页键值在 Ada 与 Hopper 上怎样搬入共享内存](../../book/courses/inference-kernels/capstone/tma.md)

</details>

<details id="chapter-inference-kernels-42" class="outline-chapter" data-keys="">
<summary><span>42</span><strong>替换一个推理算子并验证整层与整轮收益</strong><small>正文</small></summary>
<p class="chapter-points">在未调过的形状上预报分派和瓶颈 · 在实验副本改库的分段决策或自写内核的工作划分 · 保持历史和输出要求不变 · 计入计划与转换 · 用多流依赖与关键路径判断整层和整轮是否值得采用</p>

- 正文　[从请求长度分布预测分页注意力的分段收益](../../book/courses/inference-kernels/capstone/forecast.md)
- 正文　[在 FlashInfer 的计划入口替换分段决策](../../book/courses/inference-kernels/capstone/patch.md)
- 正文　[检查分页输出、归一化常数和后继状态](../../book/courses/inference-kernels/capstone/acceptance.md)
- 正文　[从热态内核到整层和整轮的配对计时](../../book/courses/inference-kernels/capstone/delivery.md)
- 正文　[跨层切换 KV Cache 地址如何削弱分段收益](../../book/courses/inference-kernels/capstone/addresses.md)
- 正文　[多流执行中的完成事件与关键路径转移](../../book/courses/inference-kernels/capstone/join.md)
- 阶段实践八　[在未见过的请求分布上决定是否替换一个算子](../../book/courses/inference-kernels/capstone/practice.md)

</details>

</details>

<details id="course-polyhedral" class="outline-course" data-keys="循环优化、多面体、Polyhedral、依赖分析、多面体编译、仿射调度、整数集合、调度树">
<summary>循环变换与多面体编译 <small>· 10 章</small></summary>

整数多面体与仿射关系、精确依赖、自动调度约束、分块和代码生成、动态边界与间接访问

<p id="topic-polyhedral-1" class="outline-topic"><span>迭代域、访问与精确依赖</span></p>

<details id="chapter-polyhedral-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>循环与整数集合</strong><small>规划中</small></summary>
<p class="chapter-points">语句实例与迭代域 · 参数、维度和约束 · 投影、整除和分段边界</p>

</details>

<details id="chapter-polyhedral-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>访问关系与依赖</strong><small>规划中</small></summary>
<p class="chapter-points">读写关系复合 · 原顺序与最后一次写入 · 流依赖、反依赖和输出依赖 · 保守近似</p>

</details>

<details id="chapter-polyhedral-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>沿执行次序寻找最近写入</strong><small>规划中</small></summary>
<p class="chapter-points">同址关系与原始次序组成候选 · 排除被覆盖的旧写 · 字典序极值与分段条件 · 归约、反依赖和私有化</p>

</details>

<p id="topic-polyhedral-2" class="outline-topic"><span>调度合法性与仿射约束</span></p>

<details id="chapter-polyhedral-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>时间戳与合法变换</strong><small>规划中</small></summary>
<p class="chapter-points">字典序 · 交换、反转与偏斜 · 融合和分裂 · 从依赖关系构造反例</p>

</details>

<details id="chapter-polyhedral-5" class="outline-chapter" data-keys="farkas">
<summary><span>5</span><strong>用仿射 Farkas 引理构造有限约束</strong><small>规划中</small></summary>
<p class="chapter-points">参数域和待定调度系数 · 仿射 Farkas 引理的对偶证书 · 消去实例变量 · 比较整数点、整数包与实数放松 · 从线性规划对偶引入非负乘子与可行域非空的前提</p>

</details>

<details id="chapter-polyhedral-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>自动构造仿射调度</strong><small>规划中</small></summary>
<p class="chapter-points">合法性约束 · 仿射不等式与对偶 · 并行、局部性和波前 · 多目标之间的冲突</p>

</details>

<p id="topic-polyhedral-3" class="outline-topic"><span>调度树、分块与代码生成</span></p>

<details id="chapter-polyhedral-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>多维时间与调度树</strong><small>规划中</small></summary>
<p class="chapter-points">尚未严格满足的依赖怎样进入下一维 · 排序、并置和可交换带 · 波前、融合与局部性的冲突</p>

</details>

<details id="chapter-polyhedral-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>分块与代码生成</strong><small>规划中</small></summary>
<p class="chapter-points">分块后的整数点 · 生成新循环边界 · 剩余区域和保护条件 · 覆盖、唯一性与顺序</p>

</details>

<p id="topic-polyhedral-4" class="outline-topic"><span>编译实践与适用边界</span></p>

<details id="chapter-polyhedral-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>一次端到端的仿射编译</strong><small>规划中</small></summary>
<p class="chapter-points">选带参数和余数的模板更新 · 枚举小域对照关系运算和生成循环 · 放大规模定位调度构造或代码增长的瓶颈</p>

</details>

<details id="chapter-polyhedral-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>多面体方法的适用范围</strong><small>规划中</small></summary>
<p class="chapter-points">isl 与 MLIR Affine · 间接索引和动态边界 · 运行时检查与特化 · 求解精度与编译时间</p>

</details>

</details>

<details id="course-tensor-scheduling" class="outline-course" data-keys="Schedule、分块、调度语言、张量化、自动张量化、Tensorization、软件流水、自动软件流水、Warp Specialization、张量调度">
<summary>张量调度与代码生成 <small>· 13 章</small></summary>

分块、计算位置与缓存、线程映射、自动张量化、软件流水生成、执行组分工、Halide、Transform 与 Exo 的调度表达

<p id="topic-tensor-scheduling-1" class="outline-topic"><span>循环、计算位置和存储</span></p>

<details id="chapter-tensor-scheduling-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>调度的基本对象</strong><small>规划中</small></summary>
<p class="chapter-points">迭代域与计算块 · 循环绑定和谓词 · 读写区域 · 合法调度的前提</p>

</details>

<details id="chapter-tensor-scheduling-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>循环组织</strong><small>规划中</small></summary>
<p class="chapter-points">切分、合并与重排 · 展开与向量化 · 余块 · 归约分解和并行化</p>

</details>

<details id="chapter-tensor-scheduling-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>计算位置与融合</strong><small>规划中</small></summary>
<p class="chapter-points">从消费范围反推生产范围 · 内联与局部生成 · 缓存复用与重算 · 多消费者</p>

</details>

<details id="chapter-tensor-scheduling-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>缓存、显式搬运与写回</strong><small>规划中</small></summary>
<p class="chapter-points">读缓存与写缓存 · 搬运范围和冗余 · 空间层次与布局 · 容量和生存期</p>

</details>

<p id="topic-tensor-scheduling-2" class="outline-topic"><span>从线程映射到自动张量化</span></p>

<details id="chapter-tensor-scheduling-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>线程映射与张量化</strong><small>规划中</small></summary>
<p class="chapter-points">并行循环到执行者 · 跨线程交换 · 匹配矩阵操作的形状、布局和初值 · 指令选择失败</p>

</details>

<details id="chapter-tensor-scheduling-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>张量指令的计算契约与匹配</strong><small>规划中</small></summary>
<p class="chapter-points">给出目标计算、访问与初始化契约 · 匹配迭代变量和访问关系 · 转置、布局改写与填充能否修复失配 · 多组映射候选的剪枝</p>

</details>

<details id="chapter-tensor-scheduling-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>生成指令周围的程序</strong><small>规划中</small></summary>
<p class="chapter-points">操作数准备、累加器初始化与写回 · 非整块的标量或掩码回退 · 检查新旧程序覆盖 · 成功命中却因搬运失去收益的例子</p>

</details>

<p id="topic-tensor-scheduling-3" class="outline-topic"><span>自动构造软件流水</span></p>

<details id="chapter-tensor-scheduling-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>从依赖图选择阶段</strong><small>规划中</small></summary>
<p class="chapter-points">区分可提前的读与跨次依赖 · 由延迟、资源和距离限制启动间隔 · 对照 LLVM 与目标代码生成 的模调度 · 为同一循环构造两种阶段分配</p>

</details>

<details id="chapter-tensor-scheduling-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>从阶段表生成软件流水循环</strong><small>规划中</small></summary>
<p class="chapter-points">序言、稳态、短循环和排空 · 循环携带值的重新编号 · 按最后使用确定缓冲槽数量 · 生成等待、释放和回绕协议</p>

</details>

<details id="chapter-tensor-scheduling-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>执行组分工与联合排程</strong><small>规划中</small></summary>
<p class="chapter-points">Warp Specialization 将搬运、计算和写回分给不同参与者 · 队列容量、寄存器与进展 · 生产者快于消费者时的反压 · 对照 Triton 的具体实现</p>

</details>

<p id="topic-tensor-scheduling-4" class="outline-topic"><span>调度写在哪里</span></p>

<details id="chapter-tensor-scheduling-11" class="outline-chapter" data-keys="halide">
<summary><span>11</span><strong>计算与调度可以怎样分开</strong><small>规划中</small></summary>
<p class="chapter-points">给生产者和消费者各写一次定义 · 由 Halide 的计算和存储位置推导复用窗口 · 与 TensorIR 对同一循环树的显式变换比较</p>

</details>

<details id="chapter-tensor-scheduling-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>MLIR Transform 与 TensorIR 如何定位调度对象</strong><small>规划中</small></summary>
<p class="chapter-points">用 Transform 句柄定位和替换一组操作 · 与 TensorIR 原语的定位和失效方式对照 · 部分失败后哪些决定仍然有效</p>

</details>

<details id="chapter-tensor-scheduling-13" class="outline-chapter" data-keys="exo">
<summary><span>13</span><strong>让使用者扩展调度</strong><small>规划中</small></summary>
<p class="chapter-points">用 Exo 的过程改写和游标组合调度 · 在变换库中加入指令匹配 · 对照直接写 TileLang 的搬运与分块 · 同一失败能定位到哪一步</p>

</details>

</details>

<details id="course-data-layout" class="outline-course" data-keys="数据布局、地址、步长、Layout、视图、地址映射、物理重排">
<summary>数据布局与地址映射 <small>· 7 章</small></summary>

张量存储、视图的地址集合、格式与填充、无复制重塑、重排算法和跨操作传播

<p id="topic-data-layout-1" class="outline-topic"><span>地址映射与可写视图</span></p>

<details id="chapter-data-layout-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从下标到字节地址</strong><small>规划中</small></summary>
<p class="chapter-points">基址和元素宽度 · 偏移与步长 · 逻辑大小、跨度与分配范围</p>

</details>

<details id="chapter-data-layout-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>视图与地址集合</strong><small>可参阅</small></summary>
<p class="chapter-points">切片和转置 · 广播的零步长 · 视图复合 · 重叠与可写性</p>

参阅　[视图、地址与旧值](../../book/courses/traditional-compiler/storage/views.md)

</details>

<details id="chapter-data-layout-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>视图是否安全且可写</strong><small>规划中</small></summary>
<p class="chapter-points">零步长、空轴与反向视图 · 由有界整系数方程推自重叠与两视图相交 · 包围区间相交仍可能没有共同元素 · 保守拒绝和运行时检查</p>

</details>

<p id="topic-data-layout-2" class="outline-topic"><span>格式、物理重排与布局传播</span></p>

<details id="chapter-data-layout-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>分块、通道打包与填充</strong><small>规划中</small></summary>
<p class="chapter-points">分块寻址 · 通道打包 · 填充和交错 · 非整块的有效区域 · 整数分块、零步长和填充的地址像 · 在 CuTe 中用布局复合写出相同映射</p>

</details>

<details id="chapter-data-layout-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>重塑是否需要复制</strong><small>规划中</small></summary>
<p class="chapter-points">逻辑枚举次序 · 连续区间与轴合并 · 元数据变换的条件 · 强制物理重排的消费者</p>

</details>

<details id="chapter-data-layout-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>物理重排的访存与实现</strong><small>规划中</small></summary>
<p class="chapter-points">从置换到循环 · 原地置换的环分解与临时空间 · 非双射映射的复制与填充 · 缓存友好分块和通道打包代价</p>

</details>

<details id="chapter-data-layout-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>布局在程序中的传播</strong><small>规划中</small></summary>
<p class="chapter-points">算子的格式约束 · 多个消费者的冲突 · 重排放在哪里 · 计算转换成本</p>

</details>

</details>

<details id="course-bufferization" class="outline-course" data-keys="Bufferization、原地更新、所有权、缓冲化、复制消除">
<summary>缓冲化与存储语义 <small>· 8 章</small></summary>

值与存储更新、别名与冲突、One-Shot 分析及接口、复制消除、控制流与跨函数所有权

<p id="topic-bufferization-1" class="outline-topic"><span>值语义与原地更新</span></p>

<details id="chapter-bufferization-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>值更新与内存更新</strong><small>规划中</small></summary>
<p class="chapter-points">局部更新前后的两个值 · 目的操作数 · 读取旧值的路径 · 视图重叠</p>

</details>

<details id="chapter-bufferization-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>原地执行的条件</strong><small>规划中</small></summary>
<p class="chapter-points">读后写冲突 · 完整覆盖与部分更新 · 重叠搬运 · 只读参数</p>

</details>

<details id="chapter-bufferization-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>新分配与复制</strong><small>规划中</small></summary>
<p class="chapter-points">完整覆盖和部分更新的差别 · 需要独立存储却无需复制旧值的情形 · 移动一次复制会怎样影响旧值 · 先构造总是复制的实现，再比较显式输出参数与分析后复用</p>

</details>

<p id="topic-bufferization-2" class="outline-topic"><span>缓冲化算法与接口</span></p>

<details id="chapter-bufferization-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>One-Shot Bufferize 的分析与改写</strong><small>规划中</small></summary>
<p class="chapter-points">候选别名 · 等价关系与冲突分析 · 改写成缓冲区操作 · 追查一次保守复制</p>

</details>

<details id="chapter-bufferization-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>分析顺序与接口精度</strong><small>可参阅</small></summary>
<p class="chapter-points">可写、可能别名与必然等价 · 一个自定义操作如何报告读写 · 比较两种遍历顺序和保守复制</p>

参阅　[自定义操作接入 Bufferization](../../notes/compile/mlir/compiler/memory/custom_operations.md) · [One-Shot Bufferization 的决策](../../notes/compile/mlir/compiler/memory/one_shot.md)

</details>

<p id="topic-bufferization-3" class="outline-topic"><span>控制流与跨函数存储</span></p>

<details id="chapter-bufferization-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>路径与最后使用</strong><small>规划中</small></summary>
<p class="chapter-points">分支互斥与循环回边 · 视图逃逸 · 部分覆盖和仍在进行的异步读 · 在多条路径上重建一份逻辑旧值</p>

</details>

<details id="chapter-bufferization-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>跨函数的所有权</strong><small>规划中</small></summary>
<p class="chapter-points">借用与返回别名 · 转移释放责任 · 分支和循环的退出路径 · 与异步使用的衔接</p>

</details>

<details id="chapter-bufferization-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>切片更新还需要一次搬运吗</strong><small>可参阅</small></summary>
<p class="chapter-points">已经写入目标切片时，结果张量的其余部分从哪来 · 改为写入另一个缓冲区后重新判断 · 给旧值增加一个使用者，检查什么条件失效 · 回到完整返回值，分别列出必须保留的旧区间与可覆盖区间</p>

参阅　[Store 与切片更新的两种含义](../../notes/compile/npu-ir/insert_slice_transfer.md#_2-张量值更新与实际内存写入)

</details>

</details>

<details id="course-parallel-layout" class="outline-course" data-keys="线性布局、布局转换、伪逆、二元域">
<summary>并行布局与数据转换 <small>· 8 章</small></summary>

执行者与元素的关系、整数分解与二元域线性映射、逆像和副本、通信与同步、转换传播与消除

<p id="topic-parallel-layout-1" class="outline-topic"><span>执行者、数据与布局代数</span></p>

<details id="chapter-parallel-layout-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>把张量分给执行者</strong><small>规划中</small></summary>
<p class="chapter-points">寄存器槽、lane、warp 与线程块 · 分布与复制 · 一个坐标的全部持有者</p>

</details>

<details id="chapter-parallel-layout-2" class="outline-chapter" data-keys="布局代数">
<summary><span>2</span><strong>从位置表到布局映射</strong><small>规划中</small></summary>
<p class="chapter-points">区分硬件位置集合和有效的逻辑坐标集合 · 从两张小表找出缺项和副本 · 由映射的像和逆像解释覆盖与复制 · 写出两次重排的复合 · 哪些映射没有通常的逆 · 用商和余数拆分含三列的块，给出不依赖二元域的持有关系</p>

</details>

<details id="chapter-parallel-layout-3" class="outline-chapter" data-keys="linear layouts、linear layout、gf(2)">
<summary><span>3</span><strong>在 GF(2) 上用基向量构造布局</strong><small>可参阅</small></summary>
<p class="chapter-points">什么条件下只看基向量就能还原整张表 · 在二元域 GF(2) 上用异或和位矩阵构造布局 · 核、像和秩分别揭示哪些元素重复或缺失 · Swizzle 的复合 · 用带进位加法检验线性边界</p>

参阅　[Linear Layout 的映射与组合](../../notes/compile/triton/layouts/linear.md)

</details>

<p id="topic-parallel-layout-2" class="outline-topic"><span>从逆像推导通信</span></p>

<details id="chapter-parallel-layout-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>逆像与多个合法来源</strong><small>规划中</small></summary>
<p class="chapter-points">源布局 S、目标布局 D 从硬件位置映向逻辑坐标 · 为目标位置 p 解 S(C(p)) = D(p) · 从像的包含关系判断能否求解 · 由一个特解和核空间列出全部来源 · 伪逆选出的代表与最低通信代价有何关系 · 一般情形回到原像关系逐点选来源，比较整数分割与按位求解</p>

</details>

<details id="chapter-parallel-layout-5" class="outline-chapter" data-keys="layout conversion">
<summary><span>5</span><strong>从两份布局推导通信范围</strong><small>规划中</small></summary>
<p class="chapter-points">线程内重排 · 组内交换 · 跨组共享空间 · 需要同步的边界</p>

</details>

<details id="chapter-parallel-layout-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>布局转换怎样实现</strong><small>规划中</small></summary>
<p class="chapter-points">源与目的坐标对齐 · 选择传输粒度 · 共享布局与冲突 · 复制和通信成本</p>

</details>

<p id="topic-parallel-layout-3" class="outline-topic"><span>传输计划与转换消除</span></p>

<details id="chapter-parallel-layout-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>传输计划的选择</strong><small>规划中</small></summary>
<p class="chapter-points">固定元素对应，改变副本、向量宽度和暂存布局 · 枚举小布局的最低通信范围 · 检验同步和资源限制 · 找到估价失败的情形</p>

</details>

<details id="chapter-parallel-layout-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>传播和消除转换</strong><small>规划中</small></summary>
<p class="chapter-points">操作允许哪些输入布局 · 向前与向后传播 · 多使用者冲突 · 何时保留一次转换 · 到 Triton 的布局修改检查一次传播是否真的消除了搬运</p>

</details>

</details>

<details id="course-tensorir" class="outline-course" data-keys="TensorIR、TVM、TIR、PrimFunc、调度原语">
<summary>TensorIR 与张量编译器构造 <small>· 17 章</small></summary>

计算块和访问域、算术分析、调度状态与原语实现、张量化、目标生成、搜索空间与变换扩展

<nav class="topic-jumps" aria-label="TensorIR 与张量编译器构造的专题"><a href="#topic-tensorir-1">循环树背后的计算</a><a href="#topic-tensorir-2">调度器怎样修改程序</a><a href="#topic-tensorir-3">从计算模式到目标实现</a><a href="#topic-tensorir-4">让新变换成为可搜索的选择</a></nav>

<p id="topic-tensorir-1" class="outline-topic"><span>循环树背后的计算</span><a href="#course-tensorir">回到课首 ↑</a></p>

<details id="chapter-tensorir-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从函数到存储对象</strong><small>规划中</small></summary>
<p class="chapter-points">IRModule 与 PrimFunc · 参数、Buffer、句柄与地址空间 · 打印的名字、节点身份和结构相等 · 读写一个最小函数</p>

</details>

<details id="chapter-tensorir-2" class="outline-chapter" data-keys="blockrealize">
<summary><span>2</span><strong>Block 与 BlockRealize 的迭代绑定</strong><small>规划中</small></summary>
<p class="chapter-points">Block 与 BlockRealize · 循环坐标到块坐标的绑定 · 空间轴和归约轴 · 谓词、初始化次数与更新顺序</p>

</details>

<details id="chapter-tensorir-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>读写区域能说明什么</strong><small>规划中</small></summary>
<p class="chapter-points">从访问表达式得到点集 · 每个实例与整个作用域的区域 · 矩形包围和带空洞的真实集合 · 多写者、完整块与归约块</p>

</details>

<details id="chapter-tensorir-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>在编译器里证明一个下标安全</strong><small>规划中</small></summary>
<p class="chapter-points">符号范围、整除与取模 · arith.Analyzer 与整数集合 · 带条件的化简 · 证明失败时保留边界保护</p>

</details>

<details id="chapter-tensorir-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>遍历与重建程序</strong><small>规划中</small></summary>
<p class="chapter-points">语句与表达式访问器 · 带作用域的替换和变量捕获 · 从检查器写到 PrimFuncPass · 用结构检查和执行结果分别定位错误</p>

</details>

<p id="topic-tensorir-2" class="outline-topic"><span>调度器怎样修改程序</span><a href="#course-tensorir">回到课首 ↑</a></p>

<details id="chapter-tensorir-6" class="outline-chapter" data-keys="schedulestate、stmtsref">
<summary><span>6</span><strong>ScheduleState 与调度引用的维护</strong><small>规划中</small></summary>
<p class="chapter-points">ScheduleState、StmtSRef 与块和循环的引用 · 作用域和依赖图 · 节点替换后的维护与失效 · 追一条失效引用</p>

</details>

<details id="chapter-tensorir-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>切分、重排和并行化</strong><small>规划中</small></summary>
<p class="chapter-points">原语的前提与索引替换 · 余块谓词 · 归约分解 · 无依赖却不满足特定原语前提的情形</p>

</details>

<details id="chapter-tensorir-8" class="outline-chapter" data-keys="compute_at">
<summary><span>8</span><strong>从需求反推生产循环</strong><small>规划中</small></summary>
<p class="chapter-points">compute_at 的作用域和使用者检查 · 消费区域向外求并 · 反求块变量范围 · 重建循环与插入点 · 更换计算位置后重复了多少工作</p>

</details>

<details id="chapter-tensorir-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>移动写回与引入缓存</strong><small>规划中</small></summary>
<p class="chapter-points">reverse_compute_at 的依赖方向 · cache_read、cache_write 新增的块与访问替换 · 写回顺序 · 跨线程可见性</p>

</details>

<details id="chapter-tensorir-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>记录、重放和定位拒绝</strong><small>规划中</small></summary>
<p class="chapter-points">Trace 里的指令与采样决定 · 重放的输入条件 · 从错误报告还原原语前提 · 只改一处消费者验证失效原因</p>

</details>

<p id="topic-tensorir-3" class="outline-topic"><span>从计算模式到目标实现</span><a href="#course-tensorir">回到课首 ↑</a></p>

<details id="chapter-tensorir-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>用 blockize 分离内外迭代空间</strong><small>规划中</small></summary>
<p class="chapter-points">blockize 的内外坐标 · 迭代子空间和归约初值 · 变换前后的作用域读写</p>

</details>

<details id="chapter-tensorir-12" class="outline-chapter" data-keys="tensorintrin">
<summary><span>12</span><strong>TensorIntrin 的描述、匹配与张量化</strong><small>规划中</small></summary>
<p class="chapter-points"><b>描述与实现</b>　用 TensorIntrin 写出要识别的计算和替代它的实现 · 缓冲区、步长、对齐与存储作用域</p>
<p class="chapter-points"><b>张量化</b>　tensorize 的匹配和替换 · 计算相同但缓冲区约束不满足的反例 · 处理尾部或明确拒绝</p>

</details>

<details id="chapter-tensorir-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>存储怎样落到目标地址</strong><small>规划中</small></summary>
<p class="chapter-points">逻辑索引与物理布局 · 变换访问和分配 · 压缩临时缓冲 · 展平前后逐个核对偏移</p>

</details>

<details id="chapter-tensorir-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>生成线程程序</strong><small>规划中</small></summary>
<p class="chapter-points">执行轴绑定 · 跨线程归约与共享空间 · 同步的插入依据 · 主机和设备函数分离 · 沿目标生成物追一条实际访问</p>

</details>

<p id="topic-tensorir-4" class="outline-topic"><span>让新变换成为可搜索的选择</span><a href="#course-tensorir">回到课首 ↑</a></p>

<details id="chapter-tensorir-15" class="outline-chapter" data-keys="metaschedule">
<summary><span>15</span><strong>从手写调度到生成候选</strong><small>规划中</small></summary>
<p class="chapter-points">MetaSchedule 中的规则、采样和后处理 · 目标约束提前剪枝与生成后拒绝 · 找回测量记录实际应用的 Trace</p>

</details>

<details id="chapter-tensorir-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>扩展调度器</strong><small>规划中</small></summary>
<p class="chapter-points">为窗口计算加入一种受限变换 · 登记输入、维护引用、构造失败诊断和重放测试 · 核对生成代码与原程序</p>

</details>

<details id="chapter-tensorir-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>表示精度与优化空间</strong><small>规划中</small></summary>
<p class="chapter-points">为含间隙的需求建立精确枚举基线 · 对比矩形覆盖和分段表示 · 分开统计合法性、重复工作、编译成本及收益</p>

</details>

</details>

<details id="course-triton" class="outline-course" data-keys="Triton、算子编译、TTIR、TTGIR、Coalesce、AxisInfo、Warp Specialization、Triton-Ascend、Grouped GEMM、MoE 执行、设备端通信、块程序">
<summary>Triton 算子编译器 <small>· 64 章</small></summary>

独立的块语言与编译器实现，含 TTIR、布局代数与传播、AxisInfo、存储、流水、后端、调优、源码研究、MoE 与 Gluon 显式编程　[进入现有材料](../../notes/compile/triton/index.md)

<nav class="topic-jumps" aria-label="Triton 算子编译器的专题"><a href="#topic-triton-1">块程序和可观察行为</a><a href="#topic-triton-2">从 Python 到一段可分析的程序</a><a href="#topic-triton-3">分布式布局与布局代数</a><a href="#topic-triton-4">分析如何改变访存与通信</a><a href="#topic-triton-5">并行原语与片上空间</a><a href="#topic-triton-6">矩阵计算与自动流水</a><a href="#topic-triton-7">设备代码与不同后端</a><a href="#topic-triton-8">运行、调优与编译器开发</a><a href="#topic-triton-9">三条贯通的内核实现</a><a href="#topic-triton-10">从条件计算到跨设备回收</a><a href="#topic-triton-11">用 Gluon 控制线程与存储</a></nav>

<p id="topic-triton-1" class="outline-topic"><span>块程序和可观察行为</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>算子编译器留下哪些选择</strong><small>可参阅</small></summary>
<p class="chapter-points">算法、程序实例和线程分工 · 显式线程、块级语言与张量调度 · 一个算法拆成几个内核的限制</p>

参阅　[算子编译器的任务与编译过程](../../notes/compile/triton/design/compiler_tasks.md) · [DSL 与编程模型的设计](../../notes/compile/triton/design/programming_models.md) · [算法划分、融合与不规则工作](../../notes/compile/triton/design/algorithm_boundaries.md)

</details>

<details id="chapter-triton-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>第一次完整调用</strong><small>可参阅</small></summary>
<p class="chapter-points">从宿主分配、网格、program_id 到块加法和尾部 · 改变元素数检查覆盖 · 与手写 CUDA 的工作划分对读</p>

参阅　[Triton 的块级编程模型](../../notes/compile/triton/design/block_programming_model.md)

</details>

<details id="chapter-triton-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>块值的语义</strong><small>可参阅</small></summary>
<p class="chapter-points">签名和编译期常量 · 标量、张量、广播与类型提升 · 同形数据能否直接互换</p>

参阅　[块值、类型与广播](../../notes/compile/triton/semantics/values_types.md)

</details>

<details id="chapter-triton-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>地址与内存效果</strong><small>可参阅</small></summary>
<p class="chapter-points">指针张量、块指针与描述符的用途 · 变长行的掩码与填充值 · 无效地址和未定义结果 · 步长并不决定所有合法访问</p>

参阅　[地址、掩码与边界访问](../../notes/compile/triton/semantics/addresses_masks.md)

</details>

<details id="chapter-triton-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>并发与局部性</strong><small>可参阅</small></summary>
<p class="chapter-points">原子读改写、作用域和次序 · 线程块之间的协调 · 缓存策略与数据复用 · 缓存提示无法保证何种同步</p>

参阅　[原子操作、作用域与内存顺序](../../notes/compile/triton/semantics/memory_model.md) · [缓存策略与访问局部性](../../notes/compile/triton/semantics/cache_policy.md)

</details>

<details id="chapter-triton-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>归约与数学函数</strong><small>可参阅</small></summary>
<p class="chapter-points">数学实现、Fast Math 和 FTZ · 浮点求和次序 · 可复现性与误差承诺 · 点积输入、缩放和累加精度</p>

参阅　[数学函数、Fast Math 与 FTZ](../../notes/compile/triton/semantics/math_functions.md) · [浮点归约与可重复性](../../notes/compile/triton/semantics/reduction_numerics.md) · [矩阵计算的混合精度与缩放](../../notes/compile/triton/semantics/mixed_precision.md)

</details>

<p id="topic-triton-2" class="outline-topic"><span>从 Python 到一段可分析的程序</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>JIT 与特化</strong><small>可参阅</small></summary>
<p class="chapter-points">函数签名、特化属性与缓存身份 · 比较形状、对齐和常量不同的调用 · 哪些差异要求重新生成程序</p>

参阅　[JIT 特化与编译缓存](../../notes/compile/triton/frontend/specialization.md)

</details>

<details id="chapter-triton-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>AST 到 TTIR</strong><small>可参阅</small></summary>
<p class="chapter-points">编译期求值、变量环境和内建调用 · 构造值、控制流和源位置 · 同一个 Python 分支的不同去向</p>

参阅　[从 Python AST 生成 TTIR](../../notes/compile/triton/frontend/ast_to_ir.md)

</details>

<details id="chapter-triton-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>读一段完整的 TTIR</strong><small>可参阅</small></summary>
<p class="chapter-points">SSA 与块值 · 地址计算、读写与掩码 · 归约区域、分支和循环携带值 · 逐项对照输入签名</p>

参阅　[TTIR 的块值与类型](../../notes/compile/triton/frontend/ttir_values.md) · [TTIR 的访存与可观察效果](../../notes/compile/triton/frontend/ttir_memory.md) · [TTIR 的归约、Region 与控制流](../../notes/compile/triton/frontend/ttir_control.md)

</details>

<details id="chapter-triton-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>规范化与阶段交接</strong><small>可参阅</small></summary>
<p class="chapter-points">常量与组合模式 · 冗余删除 · Pass 顺序决定哪种模式能匹配 · 目标管线和前端交接</p>

参阅　[规范化、组合改写与冗余消除](../../notes/compile/triton/frontend/canonicalization.md) · [Pass 顺序与阶段交接](../../notes/compile/triton/frontend/pipelines.md)

</details>

<p id="topic-triton-3" class="outline-topic"><span>分布式布局与布局代数</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>TTGIR 中谁拥有一个值</strong><small>可参阅</small></summary>
<p class="chapter-points">从逻辑块到线程、lane 和寄存器槽 · 初始布局和第一处转换 · 类型相同但持有者不同的两个值</p>

参阅　[TTGIR 与分布式值](../../notes/compile/triton/layouts/ttgir.md)

</details>

<details id="chapter-triton-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>Blocked 与 Slice</strong><small>可参阅</small></summary>
<p class="chapter-points">逐坐标枚举执行者 · 被消去的维如何影响副本 · 尺寸不整齐与有效域</p>

参阅　[Blocked 与 Slice 布局的元素分布](../../notes/compile/triton/layouts/blocked_slice.md)

</details>

<details id="chapter-triton-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>Linear Layout 的实现</strong><small>可参阅</small></summary>
<p class="chapter-points">从 Blocked 和 Slice 属性追到源码中的基向量与维名 · 对照原生接口返回的位矩阵和逐点枚举 · 用 XOR Swizzle 检查组合方向</p>

参阅　[Linear Layout 的映射与组合](../../notes/compile/triton/layouts/linear.md)

</details>

<details id="chapter-triton-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>布局的伪逆与副本选择</strong><small>可参阅</small></summary>
<p class="chapter-points">用同一份重复布局分别调用伪逆和 invert_and_compose · 追踪哪些输入维被优先保留 · 把实际选择与手算的合法来源逐项对照 · 检查能省去哪次跨 warp 传递</p>

参阅　[来源表与本地副本](../../notes/compile/triton/layouts/linear.md#_6-重复元素与伪逆)

</details>

<details id="chapter-triton-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>共享存储布局</strong><small>可参阅</small></summary>
<p class="chapter-points">从线程持有到片上地址 · Bank 映射、向量化与 Swizzle · 喂给矩阵单元的额外限制</p>

参阅　[Shared 布局、Bank 与 Swizzle](../../notes/compile/triton/layouts/shared.md)

</details>

<details id="chapter-triton-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>矩阵操作数与累加器</strong><small>可参阅</small></summary>
<p class="chapter-points">一条矩阵指令的输入片段、结果片段和线程组 · 转换和供数 · 保留独立的坐标推导</p>

参阅　[矩阵操作数与累加器片段](../../notes/compile/triton/layouts/matrix_fragments.md)

</details>

<details id="chapter-triton-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>显式选择布局</strong><small>可参阅</small></summary>
<p class="chapter-points">用 Gluon 改一次布局 · 解释插入转换的位置与代价 · 对照编译器选择的默认路径 · 可转入完整 Gluon 专题</p>

参阅　[用 Gluon 显式控制布局](../../notes/compile/triton/layouts/explicit_layouts.md)

</details>

<p id="topic-triton-4" class="outline-topic"><span>分析如何改变访存与通信</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>AxisInfo 的抽象状态</strong><small>可参阅</small></summary>
<p class="chapter-points">连续长度、组起点整除性、常量段和已知值 · 分清整数下标与指针字节量 · 逐式推导广播、偏移与掩码</p>

参阅　[AxisInfo：从索引表达式推导地址事实](../../notes/compile/triton/analysis/axis_info.md)

</details>

<details id="chapter-triton-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>AxisInfo 在分支和循环中丢失哪些信息</strong><small>可参阅</small></summary>
<p class="chapter-points">以两条路径推导共同分组 · 连续四项变为两项一组时要重算起点整除性 · 对比 select 和区域合流 · 循环回边、提示和未知输入 · 读原生分析输出</p>

参阅　[分支合流和循环回边](../../notes/compile/triton/analysis/axis_info.md#_5-分支、循环与数据流求解)

</details>

<details id="chapter-triton-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>Coalesce 消费哪些保证</strong><small>可参阅</small></summary>
<p class="chapter-points">起始对齐、相邻元素、线程分工和合并访问 · 推导可选宽度 · 对照改变偏移前后的布局</p>

参阅　[Coalesce：把地址连续性变成访存布局](../../notes/compile/triton/analysis/coalescing.md)

</details>

<details id="chapter-triton-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>从 load 到实际设备读取</strong><small>可参阅</small></summary>
<p class="chapter-points">掩码分组和向量宽度 · 低层地址与谓词 · 找到最终内存指令 · 静态指令和实际事务的差别</p>

参阅　[全局访存的向量化与指令选择](../../notes/compile/triton/codegen/load_store.md) · [修改访存宽度](../../notes/compile/triton/guides/local_changes.md#t2-native)

</details>

<details id="chapter-triton-22" class="outline-chapter" data-keys="">
<summary><span>22</span><strong>布局转换需要哪些通信</strong><small>可参阅</small></summary>
<p class="chapter-points">寄存器重排、组内交换和共享暂存 · 识别执行者变化 · 临时容量与同步范围 · 区分有多个合法来源与必须跨线程交换</p>

参阅　[布局转换的通信与成本](../../notes/compile/triton/layouts/conversions.md)

</details>

<details id="chapter-triton-23" class="outline-chapter" data-keys="">
<summary><span>23</span><strong>布局转换的传播与消除</strong><small>可参阅</small></summary>
<p class="chapter-points">对照优化前后的 TTGIR · 从使用者追到传播、向后切片和直接折叠的源码 · 多使用者与分支冲突 · 重算的边界和失败定位</p>

参阅　[布局传播、转换消除与重算](../../notes/compile/triton/analysis/layout_propagation.md)

</details>

<p id="topic-triton-5" class="outline-topic"><span>并行原语与片上空间</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-24" class="outline-chapter" data-keys="">
<summary><span>24</span><strong>并行归约</strong><small>可参阅</small></summary>
<p class="chapter-points">局部组合、warp 内交换、跨 warp 合并 · 改归约轴后重新定位部分结果 · 跟到临时空间与等待</p>

参阅　[并行归约的分层实现](../../notes/compile/triton/scheduling/reduction.md) · [检查归约的 lane 交换](../../notes/compile/triton/guides/local_changes.md#t3-native)

</details>

<details id="chapter-triton-25" class="outline-chapter" data-keys="">
<summary><span>25</span><strong>扫描</strong><small>可参阅</small></summary>
<p class="chapter-points">前缀的有序性 · 跨组传递部分前缀 · 尾部与长序列 · 不能任意交换操作数的反例</p>

参阅　[并行扫描与有序前缀](../../notes/compile/triton/scheduling/scan.md)

</details>

<details id="chapter-triton-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>别名与生命周期</strong><small>可参阅</small></summary>
<p class="chapter-points">显式分配、临时区、切片和共享对象 · 跨块与跨区域活跃性 · 最后使用的计算</p>

参阅　[存储别名、访问区域与生命周期](../../notes/compile/triton/analysis/alias_liveness.md)

</details>

<details id="chapter-triton-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>共享存储分配</strong><small>可参阅</small></summary>
<p class="chapter-points">临时区和显式分配 · 别名与活跃区间 · 初始地址方案 · 检查冲突与修正偏移 · 合并区域和总容量 · 对照实际生成的屏障</p>

参阅　[片上空间分配与复用](../../notes/compile/triton/memory/allocation.md)

</details>

<details id="chapter-triton-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>从共享存储冲突推导屏障</strong><small>可参阅</small></summary>
<p class="chapter-points">读后写、写后读和写后写 · 跨分支和循环 · 异步完成与复用 · 从具体屏障回溯冲突</p>

参阅　[依赖、屏障与异步完成](../../notes/compile/triton/analysis/synchronization.md)

</details>

<details id="chapter-triton-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>从片上走到全局临时存储</strong><small>可参阅</small></summary>
<p class="chapter-points">跨块结果和临时区 · 生命周期归属与清理 · 同步范围超出一个线程块时的执行边界</p>

参阅　[跨块结果与临时全局存储](../../notes/compile/triton/memory/global_scratch.md)

</details>

<details id="chapter-triton-30" class="outline-chapter" data-keys="">
<summary><span>30</span><strong>寄存器压力与驻留</strong><small>可参阅</small></summary>
<p class="chapter-points">活跃块值、展开、多级缓冲和溢出 · 静态资源上限与实际发射 · 反查改变资源用量的变换</p>

参阅　[寄存器压力、占用与溢出](../../notes/compile/triton/memory/registers.md)

</details>

<p id="topic-triton-6" class="outline-topic"><span>矩阵计算与自动流水</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-31" class="outline-chapter" data-keys="">
<summary><span>31</span><strong>从 dot 到矩阵指令</strong><small>可参阅</small></summary>
<p class="chapter-points">选择指令族 · 操作数布局 · 共享存储供数 · 累加、转换和后处理</p>

参阅　[矩阵指令选择与操作数准备](../../notes/compile/triton/codegen/matrix.md)

</details>

<details id="chapter-triton-32" class="outline-chapter" data-keys="">
<summary><span>32</span><strong>循环组织与计算位置</strong><small>可参阅</small></summary>
<p class="chapter-points">切分迭代、移动读写和重算 · 归约状态与计算次序 · 哪些循环能进入流水</p>

参阅　[分块、循环变换与计算位置](../../notes/compile/triton/scheduling/loops.md)

</details>

<details id="chapter-triton-33" class="outline-chapter" data-keys="">
<summary><span>33</span><strong>描述符和块搬运</strong><small>可参阅</small></summary>
<p class="chapter-points">构造数据描述符 · 目标支持与回退 · 异步批量搬运要保留的元数据</p>

参阅　[Tensor Descriptor 与异步块搬运](../../notes/compile/triton/backends/descriptors.md)

</details>

<details id="chapter-triton-34" class="outline-chapter" data-keys="">
<summary><span>34</span><strong>软件流水的阶段调度</strong><small>可参阅</small></summary>
<p class="chapter-points">依赖距离、等待延迟与资源约束 · 一次加载应提前几轮 · 同一消费者需要多条供数路径</p>

参阅　[软件流水的依赖与阶段调度](../../notes/compile/triton/scheduling/pipeline_schedule.md)

</details>

<details id="chapter-triton-35" class="outline-chapter" data-keys="">
<summary><span>35</span><strong>从阶段表展开流水循环</strong><small>可参阅</small></summary>
<p class="chapter-points">循环携带的值和槽位 · 序言、稳态、排空和短循环 · 对照一次尾部等待的来源</p>

参阅　[流水展开、尾部与等待](../../notes/compile/triton/scheduling/pipeline_expansion.md)

</details>

<details id="chapter-triton-36" class="outline-chapter" data-keys="">
<summary><span>36</span><strong>多缓冲的正确性</strong><small>可参阅</small></summary>
<p class="chapter-points">生产与消费协议 · 就绪和最后使用 · 回绕覆盖与等待的位置 · 改变深度后证明仍安全</p>

参阅　[数据搬运与多缓冲协议](../../notes/compile/triton/memory/buffering.md)

</details>

<details id="chapter-triton-37" class="outline-chapter" data-keys="">
<summary><span>37</span><strong>Warp Specialization 的实现</strong><small>可参阅</small></summary>
<p class="chapter-points">生产组和消费组 · 信号、队列和反压 · 寄存器再分配与进展 · 比较分工前后的临界路径</p>

参阅　[Warp 专职分工与生产消费协议](../../notes/compile/triton/scheduling/warp_specialization.md)

</details>

<details id="chapter-triton-38" class="outline-chapter" data-keys="">
<summary><span>38</span><strong>实例排序、常驻内核与 Split-K</strong><small>可参阅</small></summary>
<p class="chapter-points">program 顺序、分组、persistent 和 split-K · 不均匀任务的尾波 · 静态划分和动态领任务</p>

参阅　[Program 调度、Persistent 与负载均衡](../../notes/compile/triton/scheduling/work_distribution.md)

</details>

<p id="topic-triton-7" class="outline-topic"><span>设备代码与不同后端</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-39" class="outline-chapter" data-keys="">
<summary><span>39</span><strong>分布式值到线程本地程序</strong><small>可参阅</small></summary>
<p class="chapter-points">标量化后的局部值 · 线程间交换和目标内建操作 · 从逻辑下标回查低层 SSA 值</p>

参阅　[从分布式块值到线程局部代码](../../notes/compile/triton/codegen/local_values.md)

</details>

<details id="chapter-triton-40" class="outline-chapter" data-keys="">
<summary><span>40</span><strong>目标工具链</strong><small>可参阅</small></summary>
<p class="chapter-points">LLVM 翻译、汇编与二进制形成 · 源位置、元数据和反汇编 · 识别后端在何处完成最终选择</p>

参阅　[LLVM、目标代码与二进制生成](../../notes/compile/triton/codegen/toolchain.md)

</details>

<details id="chapter-triton-41" class="outline-chapter" data-keys="">
<summary><span>41</span><strong>NVIDIA 矩阵路径</strong><small>可参阅</small></summary>
<p class="chapter-points">对照 Hopper 和 Blackwell 的片段、搬运、累加和生命周期 · 目标代际改变时哪些选择必须重做</p>

参阅　[Hopper 与 Blackwell 的矩阵流水](../../notes/compile/triton/backends/hopper_blackwell.md)

</details>

<details id="chapter-triton-42" class="outline-chapter" data-keys="">
<summary><span>42</span><strong>AMD 的另一套映射</strong><small>可参阅</small></summary>
<p class="chapter-points">wave 级分布、LDS 与 MFMA · 相同块程序和目标约束 · 对照资源与指令</p>

参阅　[AMD 后端：Wave、LDS 与 MFMA](../../notes/compile/triton/backends/amd.md)

</details>

<details id="chapter-triton-43" class="outline-chapter" data-keys="">
<summary><span>43</span><strong>Triton-Ascend 的入口</strong><small>可参阅</small></summary>
<p class="chapter-points">后端注册和分支 · 地址块到视图与切片 · 合法性、HFusion、片上空间和事件 · 与独立 AscendNPU IR 工程的交接</p>

参阅　[Triton-Ascend 与 NPU 编译职责](../../notes/compile/triton/backends/npu.md)

</details>

<details id="chapter-triton-44" class="outline-chapter" data-keys="">
<summary><span>44</span><strong>昇腾从编译对象到启动</strong><small>规划中</small></summary>
<p class="chapter-points">核实固定版本传给外部编译器的元数据和选项 · 核名、签名、参数打包与 launcher · 从代码路径到实际启动所缺的证据</p>

</details>

<p id="topic-triton-8" class="outline-topic"><span>运行、调优与编译器开发</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-45" class="outline-chapter" data-keys="">
<summary><span>45</span><strong>装载和启动</strong><small>可参阅</small></summary>
<p class="chapter-points">设备对象、参数打包、工作区和启动元数据 · 编译身份与可复用的装载结果</p>

参阅　[装载、参数打包与 Kernel 启动](../../notes/compile/triton/tuning_runtime/runtime.md)

</details>

<details id="chapter-triton-46" class="outline-chapter" data-keys="">
<summary><span>46</span><strong>静态选择和配置空间</strong><small>可参阅</small></summary>
<p class="chapter-points">编译器内部的启发式 · 改变配置会生成哪些不同的程序 · 候选合法性、资源剪枝与模型假设</p>

参阅　[静态编译决策与配置搜索](../../notes/compile/triton/tuning_runtime/static_search.md) · [代价模型与性能假设](../../notes/compile/triton/tuning_runtime/cost_models.md)

</details>

<details id="chapter-triton-47" class="outline-chapter" data-keys="">
<summary><span>47</span><strong>Autotune 的结果能用多久</strong><small>可参阅</small></summary>
<p class="chapter-points">计时、调优键、缓存、冷启动与输入分布 · 一个形状的最优配置在下一个输入上为何失效</p>

参阅　[配置搜索、计时与结果缓存](../../notes/compile/triton/tuning_runtime/autotuning.md)

</details>

<details id="chapter-triton-48" class="outline-chapter" data-keys="">
<summary><span>48</span><strong>从完整编译中提取最小复现</strong><small>可参阅</small></summary>
<p class="chapter-points">核对工具、源码和安装包是否来自预期版本 · 比较两条管线找到第一处差异 · 保留触发条件，将失败缩减到单个 Pass</p>

参阅　[源码与实验版本基线](../../notes/compile/triton/guides/version_baseline.md) · [构建 triton-opt 与运行单 Pass](../../notes/compile/triton/guides/source_build.md) · [观察产物、缩减输入与定位 Pass](../../notes/compile/triton/guides/debugging.md)

</details>

<details id="chapter-triton-49" class="outline-chapter" data-keys="">
<summary><span>49</span><strong>一项布局优化的源码研究</strong><small>可参阅</small></summary>
<p class="chapter-points">最小复现 · 定位首次多余转换 · 修改传播或消除条件 · 回归与性能验证 · 目标变化后的边界 · 回装构建，核对改动命中的内核确实被第 45 章的调用者装载，排除旧缓存</p>

参阅　[局部源码修改与正反例](../../notes/compile/triton/guides/local_changes.md) · [综合项目：布局与通信优化的完整评估](../../notes/compile/triton/cases/project.md) · [教材验证与参考结果](../../notes/compile/triton/guides/validation.md)

</details>

<p id="topic-triton-9" class="outline-topic"><span>三条贯通的内核实现</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-50" class="outline-chapter" data-keys="">
<summary><span>50</span><strong>一行 Softmax</strong><small>可参阅</small></summary>
<p class="chapter-points">分块、填充值和归约次序 · 跨 warp 暂存与屏障 · 对照 CUDA 和块级程序的实现责任</p>

参阅　[Softmax：从块表达式到并行归约](../../notes/compile/triton/cases/softmax.md)

</details>

<details id="chapter-triton-51" class="outline-chapter" data-keys="">
<summary><span>51</span><strong>GEMM 的分块、流水与矩阵指令</strong><small>可参阅</small></summary>
<p class="chapter-points">块级算法、操作数布局、矩阵指令、流水、尾块和整卡分工 · 固定输入比较一次调度变化</p>

参阅　[GEMM：布局、矩阵指令与流水贯通](../../notes/compile/triton/cases/gemm.md)

</details>

<details id="chapter-triton-52" class="outline-chapter" data-keys="">
<summary><span>52</span><strong>Attention 的分块与在线更新</strong><small>可参阅</small></summary>
<p class="chapter-points">在线状态 · 变长边界、精度与存储代价 · 从算法要求追到布局和生成物 · 区分算法瓶颈、编译瓶颈与设备瓶颈</p>

参阅　[Attention：在线归约、融合与存储代价](../../notes/compile/triton/cases/attention.md)

</details>

<p id="topic-triton-10" class="outline-topic"><span>从条件计算到跨设备回收</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-53" class="outline-chapter" data-keys="">
<summary><span>53</span><strong>模型为何产生不规则工作</strong><small>可参阅</small></summary>
<p class="chapter-points">从 Transformer 的 FFN 到专家选择 · 路由、负载与结果语义 · 逐项追踪同一批 token</p>

参阅　[大模型中的 Transformer 层与 FFN](../../notes/compile/triton/irregular/01_transformer_ffn.md) · [MoE 的路由、专家与条件计算](../../notes/compile/triton/irregular/02_moe_semantics.md)

</details>

<details id="chapter-triton-54" class="outline-chapter" data-keys="">
<summary><span>54</span><strong>从索引语义到分发</strong><small>可参阅</small></summary>
<p class="chapter-points">Gather、Scatter、重复目标与合并 · 逆置换和权重 · 验证没有遗漏或错误重复</p>

参阅　[Gather、Scatter 与索引语义](../../notes/compile/triton/irregular/03_gather_scatter.md) · [MoE 的 Token 分发与结果合并](../../notes/compile/triton/irregular/04_dispatch_combine.md)

</details>

<details id="chapter-triton-55" class="outline-chapter" data-keys="">
<summary><span>55</span><strong>不规则地址的降低</strong><small>可参阅</small></summary>
<p class="chapter-points">连续性如何丢失 · 间接读取和写冲突 · 局部排序与重排的代价</p>

参阅　[不规则访存的分析与 Lowering](../../notes/compile/triton/irregular/05_indirect_lowering.md)

</details>

<details id="chapter-triton-56" class="outline-chapter" data-keys="">
<summary><span>56</span><strong>专家计算与稀疏块</strong><small>可参阅</small></summary>
<p class="chapter-points">Grouped GEMM 的动态任务、尾波与负载 · 另读块稀疏计算，分清结构稀疏和条件路由</p>

参阅　[Grouped GEMM 与专家负载调度](../../notes/compile/triton/irregular/06_grouped_gemm.md) · [稀疏表示与块稀疏计算](../../notes/compile/triton/irregular/07_block_sparse.md)

</details>

<details id="chapter-triton-57" class="outline-chapter" data-keys="">
<summary><span>57</span><strong>整层实现与现代路由</strong><small>可参阅</small></summary>
<p class="chapter-points">单核和整层测量 · 共享专家、粒度与均衡 · 找出优化一个内核后总时间变化很小的原因</p>

参阅　[完整 MoE 层的实现与性能归因](../../notes/compile/triton/irregular/08_moe_layer.md) · [现代 MoE：专家粒度、共享计算与路由平衡](../../notes/compile/triton/irregular/09_modern_moe.md)

</details>

<details id="chapter-triton-58" class="outline-chapter" data-keys="">
<summary><span>58</span><strong>从单卡分组到专家并行</strong><small>可参阅</small></summary>
<p class="chapter-points">token 跨设备分发与回收 · 交换与计算重叠 · 分布和容量改变通信的尾部</p>

参阅　[专家并行：Token 交换、负载与通信计算重叠](../../notes/compile/triton/irregular/10_expert_parallelism.md)

</details>

<details id="chapter-triton-59" class="outline-chapter" data-keys="">
<summary><span>59</span><strong>设备端通信与计算融合</strong><small>可参阅</small></summary>
<p class="chapter-points">缓冲区和信号 · 槽位回收与进展 · 对照主机编排和设备侧协作的可用条件</p>

参阅　[设备端通信与计算融合：缓冲、信号与流水](../../notes/compile/triton/irregular/11_device_communication.md)

</details>

<p id="topic-triton-11" class="outline-topic"><span>用 Gluon 控制线程与存储</span><a href="#course-triton">回到课首 ↑</a></p>

<details id="chapter-triton-60" class="outline-chapter" data-keys="gluon">
<summary><span>60</span><strong>Gluon 与经典 Triton 中的布局选择</strong><small>规划中</small></summary>
<p class="chapter-points">固定负载与线程数，分别读 triton.language 和 Gluon 的参数与结果 · 显式布局、推导和转换各在哪里发生</p>

</details>

<details id="chapter-triton-61" class="outline-chapter" data-keys="">
<summary><span>61</span><strong>自己安排共享空间</strong><small>规划中</small></summary>
<p class="chapter-points">从分布式值写到共享描述符再读回 · 片上排列、跨线程交换和同步 · 用转置核验映射</p>

</details>

<details id="chapter-triton-62" class="outline-chapter" data-keys="">
<summary><span>62</span><strong>异步搬运与计算的交接</strong><small>规划中</small></summary>
<p class="chapter-points">在支持的目标上安排异步复制、完成和等待 · 两个缓冲槽的回绕 · 只有一轮时的边界</p>

</details>

<details id="chapter-triton-63" class="outline-chapter" data-keys="">
<summary><span>63</span><strong>显式安排矩阵与执行组</strong><small>规划中</small></summary>
<p class="chapter-points">选择矩阵操作和片段 · Warp Specialization 的角色、参与者与交接 · 比较同一任务在经典管线中的自动选择</p>

</details>

<details id="chapter-triton-64" class="outline-chapter" data-keys="">
<summary><span>64</span><strong>显式选择之后的编译器</strong><small>规划中</small></summary>
<p class="chapter-points">哪些优化仍然有自由度 · 换目标后哪些约定必须重写 · 与 TileLang 比较同一布局冲突的处理位置</p>

</details>

</details>

<details id="course-tilelang" class="outline-course" data-keys="TileLang">
<summary>TileLang 算子编译器 <small>· 17 章</small></summary>

显式分块与数据搬运、前端和 IR、片段布局推断、流水与同步、目标管线、完整内核和规则扩展

<nav class="topic-jumps" aria-label="TileLang 算子编译器的专题"><a href="#topic-tilelang-1">从一块数据到一段 Tile 程序</a><a href="#topic-tilelang-2">把复制与计算的布局接起来</a><a href="#topic-tilelang-3">从流水循环到同步协议</a><a href="#topic-tilelang-4">检查和改变一次 Tile 编译</a></nav>

<p id="topic-tilelang-1" class="outline-topic"><span>从一块数据到一段 Tile 程序</span><a href="#course-tilelang">回到课首 ↑</a></p>

<details id="chapter-tilelang-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>线程组共同完成什么</strong><small>规划中</small></summary>
<p class="chapter-points">由输出区域推网格与边界 · 区分一个 Tile、一条指令与一个线程的工作 · 用带余块的复制核查覆盖</p>

</details>

<details id="chapter-tilelang-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>数据经过哪些存储</strong><small>规划中</small></summary>
<p class="chapter-points">全局缓冲、共享缓冲和 Fragment · 同一逻辑元素的不同副本 · 分配作用域、初值与最后一次使用</p>

</details>

<details id="chapter-tilelang-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从 Python 构造内核</strong><small>规划中</small></summary>
<p class="chapter-points">编译时参数、符号形状、Kernel 与循环 · 从语言构造查到 PrimFunc 的节点、属性与作用域 · 静态展开与运行时控制</p>

</details>

<details id="chapter-tilelang-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>并行和归约的含义</strong><small>规划中</small></summary>
<p class="chapter-points">T.Parallel 的迭代空间 · 归约初值、局部结果与跨线程合并 · 条件执行、掩码与未写位置 · 行归一化</p>

</details>

<p id="topic-tilelang-2" class="outline-topic"><span>把复制与计算的布局接起来</span><a href="#course-tilelang">回到课首 ↑</a></p>

<details id="chapter-tilelang-5" class="outline-chapter" data-keys="t.copy">
<summary><span>5</span><strong>一次复制由哪些线程完成</strong><small>规划中</small></summary>
<p class="chapter-points">T.copy 的源域与目的域 · 线程划分和向量宽度 · 与显式并行循环对照 · 非连续步长与末尾处理</p>

</details>

<details id="chapter-tilelang-6" class="outline-chapter" data-keys="fragment">
<summary><span>6</span><strong>Fragment 在线程间的分布</strong><small>规划中</small></summary>
<p class="chapter-points">从形状到线程及局部槽 · 复制和缺项 · 累加器与输出的对应 · 从每线程写回还原逻辑矩阵</p>

</details>

<details id="chapter-tilelang-7" class="outline-chapter" data-keys="t.gemm">
<summary><span>7</span><strong>矩阵原语的操作数</strong><small>规划中</small></summary>
<p class="chapter-points">T.gemm 的形状、数据类型、转置与累加语义 · 指令对输入和结果的布局要求 · 指令匹配失败时查哪一层</p>

</details>

<details id="chapter-tilelang-8" class="outline-chapter" data-keys="layoutinference">
<summary><span>8</span><strong>LayoutInference 如何协调布局约束</strong><small>规划中</small></summary>
<p class="chapter-points">从矩阵操作反推共享布局 · 传播到复制、逐点运算和写回 · LayoutInference 与显式标注 · 冲突、重排和无法满足的组合</p>

</details>

<details id="chapter-tilelang-9" class="outline-chapter" data-keys="tma">
<summary><span>9</span><strong>选择搬运指令</strong><small>规划中</small></summary>
<p class="chapter-points">连续度、对齐、描述符与目标能力 · 普通加载存储、异步复制和 TMA 的适用条件 · 变一处步长再看实际生成物</p>

</details>

<p id="topic-tilelang-3" class="outline-topic"><span>从流水循环到同步协议</span><a href="#course-tilelang">回到课首 ↑</a></p>

<details id="chapter-tilelang-10" class="outline-chapter" data-keys="t.pipelined">
<summary><span>10</span><strong>流水循环的语义</strong><small>规划中</small></summary>
<p class="chapter-points">T.Pipelined 表达的循环与阶段参数 · 跨次读写依赖 · 对比串行循环 · 哪些控制流阻止流水改写</p>

</details>

<details id="chapter-tilelang-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>规划阶段与改写循环</strong><small>规划中</small></summary>
<p class="chapter-points">从依赖到阶段和次序 · 引入多版本缓冲 · 序言、短循环、稳态和尾声 · 最后一次读取与下一轮覆盖</p>

</details>

<details id="chapter-tilelang-12" class="outline-chapter" data-keys="warp specialization">
<summary><span>12</span><strong>生产者与消费者分工</strong><small>规划中</small></summary>
<p class="chapter-points">哪些线程负责发起和等待 · 缓冲回绕、屏障的代次与参与人数 · 分工后的资源预算和进展 · 固定目标下核查自动与显式分工</p>

</details>

<p id="topic-tilelang-4" class="outline-topic"><span>检查和改变一次 Tile 编译</span><a href="#course-tilelang">回到课首 ↑</a></p>

<details id="chapter-tilelang-13" class="outline-chapter" data-keys="lowertileop">
<summary><span>13</span><strong>从 Tile 操作生成目标代码</strong><small>规划中</small></summary>
<p class="chapter-points">语义检查与目标管线 · LowerTileOp 前后的访问 · 主机与设备模块 · 目标源代码、工具链产物与启动参数</p>

</details>

<details id="chapter-tilelang-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>沿完整 GEMM 反查决定</strong><small>规划中</small></summary>
<p class="chapter-points">对齐和带尾块两组输入 · 从指令回查片段和共享排列 · 从等待回查生产者 · 检验精度、资源与时间</p>

</details>

<details id="chapter-tilelang-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>在线计算 Attention 时，哪些中间结果还要保存</strong><small>规划中</small></summary>
<p class="chapter-points"><b>分块 Attention</b>　在线状态、掩码与更新顺序 · 让外部请求一个中间量后重新安排存储 · 分别核对只交回输出和同时返回权重时的最低写回量</p>
<p class="chapter-points"><b>换成线性注意力</b>　由新的计算式重新推导递推状态 · 比较状态形状、更新顺序和需要读取的历史</p>

</details>

<details id="chapter-tilelang-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>面对变长与不均匀负载</strong><small>规划中</small></summary>
<p class="chapter-points">分组矩阵乘与专家路由 · 空专家、极短归约和分块浪费 · 改变程序到任务的映射 · 核对索引和尾延迟</p>

</details>

<details id="chapter-tilelang-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>改动一条编译规则</strong><small>规划中</small></summary>
<p class="chapter-points">缩减一次布局冲突或搬运降级 · 改一条推断或匹配规则 · 正例、拒绝例和跨目标回归 · 比较显式限制前后可生成的程序 · 在固定的 TileLang 和配套 TVM 构建上回到原始 DSL，核对命中与未命中程序</p>

</details>

</details>

<details id="course-cute" class="outline-course" data-keys="CuTe、布局代数、Layout Algebra、MMA Atom、Copy Atom">
<summary>CuTe 与高性能 GPU 算子构造 <small>· 14 章</small></summary>

布局复合与分割、Copy 和 MMA 原语、CuTe DSL 内核、CUTLASS 分层实现及布局选择

<p id="topic-cute-1" class="outline-topic"><span>从整数坐标构造布局</span></p>

<details id="chapter-cute-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从坐标到偏移</strong><small>规划中</small></summary>
<p class="chapter-points">Shape、Stride、Layout 与 Tensor · (2,3) 形状配 (4,1) 步长时的六个偏移 · 元素数量、空洞与所需地址范围</p>

</details>

<details id="chapter-cute-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>分层形状与坐标</strong><small>规划中</small></summary>
<p class="chapter-points">一维序号与多层坐标 · 同一位置的多种分解 · 静态与动态参数 · 合并相邻模式的条件</p>

</details>

<details id="chapter-cute-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>把两次映射复合</strong><small>规划中</small></summary>
<p class="chapter-points">复合顺序与定义域 · 由枚举结果构造等价布局 · 哪些复合需要额外表示 · 零步长、重复与逆</p>

</details>

<details id="chapter-cute-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>乘积与分割</strong><small>规划中</small></summary>
<p class="chapter-points">块内和块间坐标 · 从重复铺排推导布局乘积 · 用 tiler 做逻辑分割 · 整除条件、余块谓词与分区</p>

</details>

<details id="chapter-cute-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>整数步长布局与异或布局的表达边界</strong><small>规划中</small></summary>
<p class="chapter-points">在同一张位置表上对照整数步长与按位异或 · 给出可互译的例子和进位反例 · 冲突来自映射能力还是编码方式 · 标出坐标域和重复映射，避免只比较两个布局的形状</p>

</details>

<p id="topic-cute-2" class="outline-topic"><span>从一条指令铺到整块数据</span></p>

<details id="chapter-cute-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>Copy Atom 的线程与数据约定</strong><small>规划中</small></summary>
<p class="chapter-points">Copy Atom、参与线程和每线程值 · 源与目标的逻辑对应 · 对齐和向量宽度 · 由指令反推分工</p>

</details>

<details id="chapter-cute-7" class="outline-chapter" data-keys="tiledcopy">
<summary><span>7</span><strong>把复制原语铺到整个块</strong><small>规划中</small></summary>
<p class="chapter-points">TiledCopy、线程切片与分区 · 追踪一个线程的全部访问 · 用转置验证覆盖、冲突和同步</p>

</details>

<details id="chapter-cute-8" class="outline-chapter" data-keys="tiledmma">
<summary><span>8</span><strong>从 MMA Atom 到 TiledMMA</strong><small>规划中</small></summary>
<p class="chapter-points">MMA Atom 的 A、B、C 分布 · TiledMMA 的重复与排列 · 由输出片段反查输入坐标 · 区分重复读取与重复累加</p>

</details>

<details id="chapter-cute-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>对齐复制和矩阵分工</strong><small>规划中</small></summary>
<p class="chapter-points">从共享布局连接两张线程表 · 直接衔接、重新分区和真实数据交换 · Swizzle 的收益与边界</p>

</details>

<p id="topic-cute-3" class="outline-topic"><span>从构造内核到选择实现</span></p>

<details id="chapter-cute-10" class="outline-chapter" data-keys="cute dsl">
<summary><span>10</span><strong>用 CuTe DSL 生成内核</strong><small>规划中</small></summary>
<p class="chapter-points">装饰器与编译期值 · 张量参数和布局特化 · 核对从 Python 到设备代码的一条复制与一次矩阵操作</p>

</details>

<details id="chapter-cute-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>主循环中的协作</strong><small>规划中</small></summary>
<p class="chapter-points">预取、阶段交替与最后一次读 · 异步完成和执行组分工 · 由存储预算选择可行配置</p>

</details>

<details id="chapter-cute-12" class="outline-chapter" data-keys="epilogue">
<summary><span>12</span><strong>从累加片段到输出</strong><small>规划中</small></summary>
<p class="chapter-points">Epilogue 的线程重排 · 缩放、偏置、激活和转换 · 与单独内核比较流量、精度和寄存器压力</p>

</details>

<details id="chapter-cute-13" class="outline-chapter" data-keys="cutlass">
<summary><span>13</span><strong>沿 CUTLASS 读一套分层实现</strong><small>规划中</small></summary>
<p class="chapter-points">从设备适配器到 Kernel 和 Collective · 实例选择与主循环特化 · 从模板参数回查实际原语 · 不支持配置的诊断</p>

</details>

<details id="chapter-cute-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>研究一个布局选择器</strong><small>规划中</small></summary>
<p class="chapter-points">给定复制与矩阵约束枚举小布局 · 用独立位置表排除错误候选 · 分开估算交换、访存和资源 · 换一个目标检验可迁移性 · 在独立的 DSL 或 C++ 路径应用选择结果，核对实际指令与输出</p>

</details>

</details>

<details id="course-sparse-compilation" class="outline-course" data-keys="稀疏编译、Sparse、索引表示、MoE、不规则计算、稀疏迭代、合并格、SpGEMM、间接访问">
<summary>稀疏与不规则计算编译 <small>· 14 章</small></summary>

默认值、稀疏格式与层级、合并格、循环生成与输出装配、不规则并行、格式选择、MoE、TACO 与 MLIR SparseTensor　[进入现有材料](../../notes/compile/triton/irregular/index.md)

<p id="topic-sparse-compilation-1" class="outline-topic"><span>从语义与格式产生循环</span></p>

<details id="chapter-sparse-compilation-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>稀疏计算的语义</strong><small>规划中</small></summary>
<p class="chapter-points">默认值与支持集 · 单位元和吸收元 · 重复项与显式零 · 特殊浮点值</p>

</details>

<details id="chapter-sparse-compilation-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>存储格式与能力</strong><small>规划中</small></summary>
<p class="chapter-points">COO、CSR、CSC 和分块格式 · 轴与存储层级 · 有序遍历、定位和追加</p>

</details>

<details id="chapter-sparse-compilation-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>候选支持集</strong><small>规划中</small></summary>
<p class="chapter-points">在零为乘法吸收元等前提下推 A×B+D 的候选坐标 · 交并关系 · 显式零、抵消、重复项和 NaN · 改变缺省值后重新推导</p>

</details>

<details id="chapter-sparse-compilation-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>联合迭代空间</strong><small>规划中</small></summary>
<p class="chapter-points">两个向量的交与并 · 合并格 · 嵌套稀疏循环 · 格式如何限制算法</p>

</details>

<details id="chapter-sparse-compilation-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>将合并格变成执行代码</strong><small>规划中</small></summary>
<p class="chapter-points">为各输入选择迭代、定位或稠密扫描 · 推游标前进、终止和余项 · 证明恰好覆盖应处理的坐标 · 嵌套层级改变合法的循环次序</p>

</details>

<details id="chapter-sparse-compilation-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>稀疏输出的装配</strong><small>规划中</small></summary>
<p class="chapter-points">符号与数值阶段 · 计数、扫描和预分配 · 增量写入 · 排序与去重</p>

</details>

<details id="chapter-sparse-compilation-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>典型张量运算</strong><small>规划中</small></summary>
<p class="chapter-points">SpMV、SpMM 与 SpGEMM · 不同收缩次序 · 格式转换和复用次数 · 临时空间</p>

</details>

<details id="chapter-sparse-compilation-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>格式与计算联合选择</strong><small>可参阅</small></summary>
<p class="chapter-points">插入代价、排序与去重 · 工作区累加及压缩 · 格式转换要被多少次复用摊销 · 映射到稀疏 IR</p>

参阅　[稀疏编码与按存储坐标生成循环](../../notes/compile/mlir/dialects/extensions/sparse.md) · [稀疏表示与块稀疏计算](../../notes/compile/triton/irregular/07_block_sparse.md)

</details>

<p id="topic-sparse-compilation-2" class="outline-topic"><span>不规则并行与实际系统</span></p>

<details id="chapter-sparse-compilation-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>不规则并行与动态负载</strong><small>规划中</small></summary>
<p class="chapter-points">按行与按非零元分工 · 分段归约和原子冲突 · 长尾与工作队列 · 图聚合和 MoE</p>

</details>

<details id="chapter-sparse-compilation-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>输入分布决定工作量</strong><small>可参阅</small></summary>
<p class="chapter-points">固定非零元总数，改变长行和热点 · 行切分、分段归约、原子冲突与预处理 · 同一稠密算子为何也会遇到不规则工作</p>

参阅　[不规则访存的分析与 Lowering](../../notes/compile/triton/irregular/05_indirect_lowering.md) · [Grouped GEMM 与专家负载调度](../../notes/compile/triton/irregular/06_grouped_gemm.md)

</details>

<details id="chapter-sparse-compilation-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>稀疏编译系统研究</strong><small>规划中</small></summary>
<p class="chapter-points">TACO、MLIR 稀疏表示与 Scorch · 构造两输入遍历器 · 缺失的格式能力 · 固定非零数改变分布</p>

</details>

<p id="topic-sparse-compilation-3" class="outline-topic"><span>从格式声明到两套遍历器</span></p>

<details id="chapter-sparse-compilation-12" class="outline-chapter" data-keys="taco">
<summary><span>12</span><strong>从 TACO 格式能力推导遍历</strong><small>规划中</small></summary>
<p class="chapter-points">依据 TACO 格式抽象 为交集和并集选取遍历、定位与追加操作 · 将有序输入改为无序后重建合法循环</p>

</details>

<details id="chapter-sparse-compilation-13" class="outline-chapter" data-keys="sparsetensor">
<summary><span>13</span><strong>从 MLIR SparseTensor 编码追到稀疏循环</strong><small>规划中</small></summary>
<p class="chapter-points">从 MLIR SparseTensor 的维度和存储层级追踪稀疏化、输出装配与实际缓冲 · 对照原坐标表和两套循环</p>

</details>

<details id="chapter-sparse-compilation-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>什么时候先转换格式</strong><small>规划中</small></summary>
<p class="chapter-points">对同一结构重复应用不同数值 · 比较每次动态合并、一次预处理后复用、分块稠密化与手写不规则内核 · 把转换时间纳入盈亏点</p>

</details>

</details>

## 6　并行计算与体系结构

<details id="course-computer-architecture" class="outline-course" data-keys="计算机组成原理、计算机体系结构">
<summary>计算机组成与体系结构基础 <small>· 30 章</small></summary>

从位和电路构造能执行程序的处理器，核对流水、缓存、虚拟存储与 DMA，解释并行机器的正确性、时间和资源限制　[进入课程](../courses/computer-architecture/index.md)

<nav class="topic-jumps" aria-label="计算机组成与体系结构基础的专题"><a href="#topic-computer-architecture-1">数字电路与运算部件</a><a href="#topic-computer-architecture-2">指令集与处理器构造</a><a href="#topic-computer-architecture-3">流水执行与程序顺序</a><a href="#topic-computer-architecture-4">存储层次与数据移动</a><a href="#topic-computer-architecture-5">地址空间与设备访问</a><a href="#topic-computer-architecture-6">并行机器与定量分析</a></nav>

<p id="topic-computer-architecture-1" class="outline-topic"><span>数字电路与运算部件</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-1" class="outline-chapter" data-keys="补码">
<summary><span>1</span><strong>位串、字节和地址</strong><small>正文</small></summary>
<p class="chapter-points"><b>位权、字宽与整数范围</b>　由开关组合数推可表示范围 · 同一位串的无符号值与补码值 · 最小负数取反再加一</p>
<p class="chapter-points"><b>改变位宽</b>　零扩展、符号扩展和截断 · 逻辑移位、算术移位与舍弃的低位</p>
<p class="chapter-points"><b>内存中的一个字</b>　从连续字节恢复整数 · 大小端和位编号 · 数组下标、字节偏移与对齐</p>

- 正文　[无符号整数与补码的位权](../../book/courses/computer-architecture/circuits/bits.md)
- 正文　[整数扩展、截断与移位](../../book/courses/computer-architecture/circuits/width.md)
- 正文　[字节序、数组地址与对齐](../../book/courses/computer-architecture/circuits/bytes.md)

</details>

<details id="chapter-computer-architecture-2" class="outline-chapter" data-keys="数字逻辑">
<summary><span>2</span><strong>从布尔函数到组合电路</strong><small>正文</small></summary>
<p class="chapter-points"><b>数字抽象</b>　从连续电压到两个允许区间 · 反相器、噪声容限和扇出</p>
<p class="chapter-points"><b>真值表与逻辑等价</b>　与或非、异或 · 从输出为真的行构造函数 · 化简前后的穷举核对</p>
<p class="chapter-points"><b>数据选择与控制</b>　多路选择器、译码器和使能 · 将一位选择扩成字通路 · 多个输出共享中间结果</p>
<p class="chapter-points"><b>传播延迟</b>　同一函数的串接和树形实现 · 扇入、扇出和最长路径 · 瞬时变化与稳定输出</p>

- 正文　[数字信号、电平恢复与噪声容限](../../book/courses/computer-architecture/circuits/voltage.md)
- 正文　[真值表与布尔函数化简](../../book/courses/computer-architecture/circuits/logic.md)
- 正文　[多路选择器、译码器与共享通路](../../book/courses/computer-architecture/circuits/select.md)
- 正文　[传播延迟、关键路径与组合逻辑毛刺](../../book/courses/computer-architecture/circuits/delay.md)

</details>

<details id="chapter-computer-architecture-3" class="outline-chapter" data-keys="加法器、超前进位加法器、先行进位">
<summary><span>3</span><strong>加法器与整数运算单元</strong><small>正文</small></summary>
<p class="chapter-points"><b>从一位到一个字</b>　半加与全加 · 生成、传递与进位递推 · 分组前瞻的深度和代价</p>
<p class="chapter-points"><b>加减与比较</b>　用同一个加法器做减法 · 进位、借位和有符号溢出 · 有符号比较为什么不能只取差的最高位</p>
<p class="chapter-points"><b>乘法的部分积</b>　无符号移位加法和结果宽度 · 串行累加与树形压缩 · 只需低半部时可以省去什么</p>

- 正文　[全加器与逐位进位](../../book/courses/computer-architecture/circuits/adder.md)
- 正文　[分组前瞻与并行前缀加法器](../../book/courses/computer-architecture/circuits/prefix.md)
- 正文　[共用加法器完成减法、比较与溢出判断](../../book/courses/computer-architecture/circuits/subtract.md)
- 正文　[整数乘法的部分积与结果位宽](../../book/courses/computer-architecture/circuits/partial.md)

</details>

<details id="chapter-computer-architecture-4" class="outline-chapter" data-keys="浮点加法、非规格化数">
<summary><span>4</span><strong>浮点数据通路</strong><small>正文</small></summary>
<p class="chapter-points"><b>表示与间距</b>　符号、指数、有效数 · 正规数与次正规数的衔接 · 有符号零、无穷和 NaN</p>
<p class="chapter-points"><b>浮点加法的硬件步骤</b>　对阶与相消 · 规格化 · 保护位、舍入位、粘滞位与舍入到最近偶数</p>
<p class="chapter-points"><b>乘法与融合乘加</b>　中间积保留多少位 · 一次与两次舍入的可观察差别 · 拆成多级对结果和吞吐的不同影响</p>

- 正文　[浮点数的有效数、指数与表示间距](../../book/courses/computer-architecture/circuits/float.md)
- 正文　[有符号零、无穷与 NaN 的运算规则](../../book/courses/computer-architecture/circuits/special.md)
- 正文　[浮点加法的对阶、规格化与最近偶数舍入](../../book/courses/computer-architecture/circuits/round.md)
- 正文　[浮点乘法与融合乘加的舍入位置](../../book/courses/computer-architecture/circuits/fused.md)

</details>

<details id="chapter-computer-architecture-5" class="outline-chapter" data-keys="时序电路、关键路径、时钟偏斜">
<summary><span>5</span><strong>寄存器、时钟与状态机</strong><small>正文</small></summary>
<p class="chapter-points"><b>从反馈到状态</b>　锁存器、边沿触发和寄存器使能 · 读懂时钟沿前后的两份状态</p>
<p class="chapter-points"><b>寄存器堆与存储阵列</b>　译码、选行和读写口 · 同拍读写约定 · 组合读和同步读</p>
<p class="chapter-points"><b>建立与保持</b>　从发射沿到捕获沿 · 最慢路径限制周期，最快路径也可能出错 · 时钟偏差如何改变余量</p>
<p class="chapter-points"><b>多拍乘法器</b>　由部分积不变量推寄存器传送 · 数据通路和状态机 · 启动间隔</p>
<p class="chapter-points"><b>第一次读 RTL 波形</b>　组合赋值与沿触发更新 · 在忙和结果未取走时加入第二次请求</p>

- 正文　[从锁存器到边沿触发的寄存器](../../book/courses/computer-architecture/circuits/state.md)
- 正文　[寄存器堆的读写端口与同址访问](../../book/courses/computer-architecture/circuits/registers.md)
- 正文　[建立时间、保持时间与时钟周期](../../book/courses/computer-architecture/circuits/clock.md)
- 正文　[多拍乘法器的状态、不变量与握手](../../book/courses/computer-architecture/circuits/multiply.md)
- 正文　[从 RTL 波形核对两次连续乘法](../../book/courses/computer-architecture/circuits/trace.md)
- 阶段实践一　[改进乘法器的单次延迟或整批吞吐率](../../book/courses/computer-architecture/circuits/practice.md)

</details>

<p id="topic-computer-architecture-2" class="outline-topic"><span>指令集与处理器构造</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-6" class="outline-chapter" data-keys="指令集体系结构">
<summary><span>6</span><strong>程序可见的机器状态</strong><small>正文</small></summary>
<p class="chapter-points"><b>指令的可见效果</b>　PC、整数寄存器与字节内存 · 先读旧值再计算写入 · 顺序地址和控制转移</p>
<p class="chapter-points"><b>一次迭代改变了什么</b>　加载、运算、地址递增与剩余次数 · 入口检查与向后分支 · 这段循环在长度为零时为何仍有一次写</p>
<p class="chapter-points"><b>指令集的设计选择</b>　寄存器数量、指令长度与读写次数 · 比较显式加载和内存操作数 · 区分 ISA 与执行环境</p>

- 正文　[从一段求和程序认识 PC、寄存器与内存](../../book/courses/computer-architecture/machine/machine-state.md)
- 正文　[一条指令的状态转移与故障](../../book/courses/computer-architecture/machine/effects.md)
- 正文　[循环回边、执行次数与循环不变量](../../book/courses/computer-architecture/machine/loop.md)
- 正文　[指令集、执行环境与微架构的分工](../../book/courses/computer-architecture/machine/isa.md)

</details>

<details id="chapter-computer-architecture-7" class="outline-chapter" data-keys="rv32i、指令编码">
<summary><span>7</span><strong>RV32I 的指令编码与寻址</strong><small>正文</small></summary>
<p class="chapter-points"><b>从字段恢复指令</b>　操作码、功能位、源与目的寄存器 · R、I、S 型和符号扩展 · 指令字节序</p>
<p class="chapter-points"><b>目标地址的来历</b>　手拼 B、J 型位移 · 负位移与当前 PC · JALR 的低位和目标对齐</p>
<p class="chapter-points"><b>从文本到映像</b>　伪指令展开 · 符号与重定位 · 对读目标文件和最终反汇编 · 识别教学子集以外的合法指令</p>

- 正文　[小端字节序与指令字段](../../book/courses/computer-architecture/machine/fields.md)
- 正文　[立即数的符号扩展与基址寻址](../../book/courses/computer-architecture/machine/immediate.md)
- 正文　[分支与跳转的目标地址](../../book/courses/computer-architecture/machine/targets.md)
- 正文　[从汇编、重定位到可装入的程序](../../book/courses/computer-architecture/machine/link.md)

</details>

<details id="chapter-computer-architecture-8" class="outline-chapter" data-keys="受检加法">
<summary><span>8</span><strong>函数调用与二进制接口</strong><small>正文</small></summary>
<p class="chapter-points"><b>调用指令与返回地址的保存</b>　直接调用、间接跳转与返回 · 第二次调用覆盖了什么</p>
<p class="chapter-points"><b>调用约定与栈帧</b>　参数、局部值和保存责任 · 栈对齐 · 在嵌套调用中追踪旧返回地址和活跃值</p>
<p class="chapter-points"><b>选读　两种指令集的溢出处理</b>　同一份受检整数加法 · 机器回绕与语言错误 · 寄存器约定和运行环境分别决定什么</p>

- 正文　[调用与返回的两条地址通路](../../book/courses/computer-architecture/machine/links.md)
- 正文　[栈帧与跨调用活跃值](../../book/courses/computer-architecture/machine/frame.md)
- 正文　[二进制接口与寄存器的保存责任](../../book/courses/computer-architecture/machine/abi.md)
- 正文　[选读　RV32I 与 x86-64 怎样实现受检加法](../../book/courses/computer-architecture/machine/checked.md)

</details>

<details id="chapter-computer-architecture-9" class="outline-chapter" data-keys="数据通路">
<summary><span>9</span><strong>单周期处理器的数据通路</strong><small>正文</small></summary>
<p class="chapter-points"><b>从加载指令画出通路</b>　取指和寄存器读取 · 立即数和有效地址 · 数据读出及写回选择</p>
<p class="chapter-points"><b>共享硬件</b>　加入算术、存储和分支 · 从状态转移填控制表 · 端口数量与不关心项的使用条件</p>
<p class="chapter-points"><b>时钟下的整机</b>　选择信号与数据的最迟到达时间 · 计算最慢路径 · 单步对照参考执行</p>

- 正文　[从一次加载构造单周期数据通路](../../book/courses/computer-architecture/machine/datapath.md)
- 正文　[数据选择与写使能的控制表](../../book/courses/computer-architecture/machine/control.md)
- 正文　[下一 PC 的选择与单步正确性](../../book/courses/computer-architecture/machine/next-pc.md)
- 正文　[从信号到达时间求整机时钟周期](../../book/courses/computer-architecture/machine/timing.md)

</details>

<details id="chapter-computer-architecture-10" class="outline-chapter" data-keys="数据通路与控制器">
<summary><span>10</span><strong>多周期控制与存储握手</strong><small>正文</small></summary>
<p class="chapter-points"><b>跨拍保存的值</b>　复用加法器 · 指令寄存器、旧 PC、有效地址与待写数据 · 状态转移和控制字</p>
<p class="chapter-points"><b>可变延迟端口</b>　请求、授权与回应 · 等待时保持有效载荷 · 同拍回应和失败</p>
<p class="chapter-points"><b>一次存储何时生效</b>　区分请求被接受、获知成功和提交写入 · 识别重复生效与漏写</p>
<p class="chapter-points"><b>RTL 的一条指令</b>　沿前采样与沿后状态 · 在不同等待脚本下核对提交 · 哪些时间不能由功能仿真得出</p>

- 正文　[多周期控制与跨拍存活的值](../../book/courses/computer-architecture/machine/phases.md)
- 正文　[存储端口的请求、接受与回应](../../book/courses/computer-architecture/machine/protocol.md)
- 正文　[一次存储在哪个时钟沿生效](../../book/courses/computer-architecture/machine/store.md)
- 正文　[从 RTL 波形辨认一次加载](../../book/courses/computer-architecture/machine/rtl.md)
- 正文　[按提交次序核对不同的处理器](../../book/courses/computer-architecture/machine/compare.md)
- 正文　[指令数、CPI 与处理器执行时间](../../book/courses/computer-architecture/machine/cycles.md)
- 阶段实践二　[用自写程序对照单周期机与多周期机](../../book/courses/computer-architecture/machine/practice.md)

</details>

<p id="topic-computer-architecture-3" class="outline-topic"><span>流水执行与程序顺序</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-11" class="outline-chapter" data-keys="五级流水线、流水线加速比">
<summary><span>11</span><strong>流水分级与运行时间</strong><small>正文</small></summary>
<p class="chapter-points"><b>五级流水的分界与级间寄存器</b>　组合逻辑的拆分 · 数据和控制信号的逐级传递 · 有效位与空操作</p>
<p class="chapter-points"><b>一串独立指令</b>　填充、稳态和排空 · 首条延迟与启动间隔 · 有限长度的周期数</p>
<p class="chapter-points"><b>重新分级</b>　不平衡的阶段与寄存器开销 · 比较单周期、多周期和流水的运行时间</p>

- 正文　[从多周期处理器到五级流水线](../../book/courses/computer-architecture/pipeline/overlap.md)
- 正文　[级间寄存器、有效位与数据通路](../../book/courses/computer-architecture/pipeline/registers.md)
- 正文　[填充、稳态、排空与有限批次的 CPI](../../book/courses/computer-architecture/pipeline/rate.md)
- 正文　[流水分级、寄存器开销与运行时间](../../book/courses/computer-architecture/pipeline/partition.md)

</details>

<details id="chapter-computer-architecture-12" class="outline-chapter" data-keys="数据冒险、加载使用冒险、数据前递">
<summary><span>12</span><strong>操作数就绪与数据冒险</strong><small>正文</small></summary>
<p class="chapter-points"><b>先找最近一次定义</b>　双写同一寄存器 · 真依赖与名称复用 · 无效字段和零寄存器</p>
<p class="chapter-points"><b>由使用时刻推导旁路</b>　算术结果、加载结果与分支比较 · 写存储的地址和数据可在不同级使用</p>
<p class="chapter-points"><b>加载使用冒险与气泡插入</b>　冻结取指和译码，让加载继续前进 · 停顿期间旧写回离开流水</p>
<p class="chapter-points"><b>指令次序与发射时间</b>　调动第二次加载的前提 · 从各操作数的最早就绪时刻推出两份时间表</p>

- 正文　[寄存器依赖与最近一次有效写入](../../book/courses/computer-architecture/pipeline/definitions.md)
- 正文　[旁路网络与操作数的最早使用时刻](../../book/courses/computer-architecture/pipeline/bypass.md)
- 正文　[加载使用冒险与气泡插入](../../book/courses/computer-architecture/pipeline/load-use.md)
- 正文　[分支、存储地址与存储数据的使用点](../../book/courses/computer-architecture/pipeline/consumers.md)
- 正文　[指令重排与最早发射时间](../../book/courses/computer-architecture/pipeline/schedule.md)

</details>

<details id="chapter-computer-architecture-13" class="outline-chapter" data-keys="控制冒险、分支代价">
<summary><span>13</span><strong>控制冒险和错误路径</strong><small>正文</small></summary>
<p class="chapter-points"><b>下一条指令何时确定</b>　顺序取指与等待判定 · 分支方向、目标和重定向代价</p>
<p class="chapter-points"><b>冲刷与取消</b>　有效位怎样挡住错误写 · 错误路径取到结束标记或故障 · 从目标重新填充</p>
<p class="chapter-points"><b>提前判定的代价</b>　少冲刷一条和多等一个操作数 · 改变判定位置对周期的影响</p>

- 正文　[分支方向、目标地址与顺序取指](../../book/courses/computer-architecture/pipeline/direction.md)
- 正文　[冲刷、有效位与错误路径上的写入](../../book/courses/computer-architecture/pipeline/squash.md)
- 正文　[错误路径上的取指故障与结束标记](../../book/courses/computer-architecture/pipeline/markers.md)
- 正文　[提前判定分支的收益与代价](../../book/courses/computer-architecture/pipeline/early-branch.md)

</details>

<details id="chapter-computer-architecture-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>结构冲突和可变延迟</strong><small>正文</small></summary>
<p class="chapter-points"><b>共享资源</b>　单一端口上的取指和访存 · 乘法器的忙周期与接受间隔</p>
<p class="chapter-points"><b>从局部等待到整条流水</b>　授权前后需要保持的状态 · 前级冻结、后级排空 · 写提交和下一次数据请求争用</p>
<p class="chapter-points"><b>多种控制同时成立</b>　分支遇到更老的未完成访存 · 重放成功与失败回应 · 解释不能简单相加的停顿</p>

- 正文　[结构冒险与存储端口仲裁](../../book/courses/computer-architecture/pipeline/ports.md)
- 正文　[资源预约与启动间隔的下界](../../book/courses/computer-architecture/pipeline/resources.md)
- 正文　[访存背压、流水保持与控制优先级](../../book/courses/computer-architecture/pipeline/backpressure.md)
- 正文　[从提交空拍核算流水线的周期数](../../book/courses/computer-architecture/pipeline/account.md)

</details>

<details id="chapter-computer-architecture-15" class="outline-chapter" data-keys="精确异常、按序提交">
<summary><span>15</span><strong>提交顺序与精确异常</strong><small>正文</small></summary>
<p class="chapter-points"><b>架构前缀</b>　从逐拍记录恢复每条指令的更新 · 取指地址与架构下一 PC · 动态编号与提交序号</p>
<p class="chapter-points"><b>故障现场</b>　老指令完成、出错指令不写、年轻指令取消 · 跳转未对齐与目标取指失败</p>
<p class="chapter-points"><b>流水线与顺序机的对应及进展条件</b>　用一次状态更新作归纳 · 最终数组会漏掉哪些错误 · 进展的外部条件 · 指令重排的异常边界</p>

- 正文　[从提交记录恢复程序状态](../../book/courses/computer-architecture/pipeline/prefix.md)
- 正文　[精确异常与故障指令的归属](../../book/courses/computer-architecture/pipeline/fault.md)
- 正文　[按序提交的正确性证明](../../book/courses/computer-architecture/pipeline/proof.md)
- 正文　[有限等待与流水线的进展](../../book/courses/computer-architecture/pipeline/progress.md)
- 正文　[指令重排的异常边界与可观察状态](../../book/courses/computer-architecture/pipeline/motion.md)
- 阶段实践三　[修改五级流水线并检验提交顺序](../../book/courses/computer-architecture/pipeline/practice.md)

</details>

<p id="topic-computer-architecture-4" class="outline-topic"><span>存储层次与数据移动</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-16" class="outline-chapter" data-keys="存储层次、sram、时间局部性">
<summary><span>16</span><strong>存储阵列、局部性与传输单位</strong><small>正文</small></summary>
<p class="chapter-points"><b>一位数据保存在何处</b>　寄存器、SRAM 与 DRAM 的读写和刷新 · 阵列、行列选择、端口与容量</p>
<p class="chapter-points"><b>搬运的单位</b>　从字节地址到行内偏移 · 时间、空间局部性 · 有效字节与跨层传输字节</p>
<p class="chapter-points"><b>三种读流</b>　顺序读取、固定步长和指针追逐 · 已知地址、依赖地址与可提前发出的请求</p>

- 正文　[存储阵列的行列选择与多端口读写](../../book/courses/computer-architecture/storage/array.md)
- 正文　[SRAM 与 DRAM 的读出、恢复和刷新](../../book/courses/computer-architecture/storage/cells.md)
- 正文　[字节地址、缓存行与突发传输](../../book/courses/computer-architecture/storage/units.md)
- 正文　[局部性与缓存行的有效利用](../../book/courses/computer-architecture/storage/locality.md)
- 正文　[顺序访问、固定步长与指针追逐](../../book/courses/computer-architecture/storage/streams.md)

</details>

<details id="chapter-computer-architecture-17" class="outline-chapter" data-keys="缓存、cache、组相联、lru、复用距离">
<summary><span>17</span><strong>缓存映射与替换</strong><small>正文</small></summary>
<p class="chapter-points"><b>一次命中需要哪些证据</b>　行号、组号、标记、有效位 · 并行标签比较和数据选择</p>
<p class="chapter-points"><b>映射与替换</b>　直接映射、组相联与全相联 · 替换状态的更新 · 总字节相同时的冲突反例</p>
<p class="chapter-points"><b>缺失归因</b>　冷启动、容量和冲突 · 用同容量全相联 LRU 重放作参照 · 怎样区分步长和工作集效应</p>

- 正文　[由字节地址推导组索引、标签与命中条件](../../book/courses/computer-architecture/storage/mapping.md)
- 正文　[相联度与组冲突的硬件代价](../../book/courses/computer-architecture/storage/ways.md)
- 正文　[LRU 替换与复用距离的命中判据](../../book/courses/computer-architecture/storage/replacement.md)
- 正文　[首次、容量与冲突未命中怎样区分](../../book/courses/computer-architecture/storage/causes.md)

</details>

<details id="chapter-computer-architecture-18" class="outline-chapter" data-keys="写分配、amat、写回缓存">
<summary><span>18</span><strong>写策略与多级缓存</strong><small>正文</small></summary>
<p class="chapter-points"><b>写命中与写缺失</b>　写直达、写回 · 写分配与绕过 · 部分写如何保留同一行的其他字</p>
<p class="chapter-points"><b>比对多个副本</b>　脏行逐出 · 写缓冲与可见值 · 结束时主动排空的额外流量</p>
<p class="chapter-points"><b>多级访问代价</b>　逐层条件未命中率 · 从互斥路径推平均时间 · 串行查找公式在哪里失效</p>

- 正文　[写直达与写回，写分配与绕过](../../book/courses/computer-architecture/storage/writes.md)
- 正文　[写缓冲中的先写后读依赖与字节合并](../../book/courses/computer-architecture/storage/forwarding.md)
- 正文　[脏行逐出与程序可见的内存](../../book/courses/computer-architecture/storage/dirty.md)
- 正文　[多级缓存的局部未命中率与平均访问时间](../../book/courses/computer-architecture/storage/average.md)
- 正文　[把阻塞缓存接回五级流水线](../../book/courses/computer-architecture/storage/port.md)

</details>

<details id="chapter-computer-architecture-19" class="outline-chapter" data-keys="访存并行性、mshr、dram、little 定律、内存级并行性">
<summary><span>19</span><strong>从缓存缺失到主存回应</strong><small>正文</small></summary>
<p class="chapter-points"><b>未命中在等什么</b>　记录缺失的行和等待者 · 同行请求合并、填充与唤醒 · 阻塞与非阻塞缓存</p>
<p class="chapter-points"><b>存储体的行缓冲</b>　打开、列访问与预充电 · 行命中和行冲突</p>
<p class="chapter-points"><b>从一个存储体到多个通道</b>　地址交织与共享总线 · 突发传输、排队和返回路径</p>
<p class="chapter-points"><b>在途数量与带宽</b>　独立请求和依赖链 · 从请求占用时间推所需并发 · 服务能力和返回路径的限制</p>

- 正文　[非阻塞缓存与缺失状态寄存器 MSHR](../../book/courses/computer-architecture/storage/misses.md)
- 正文　[DRAM 行缓冲与激活、列访问、预充电](../../book/courses/computer-architecture/storage/dram.md)
- 正文　[地址交织、存储体并行与通道仲裁](../../book/courses/computer-architecture/storage/banks.md)
- 正文　[从在途请求数推导带宽上限](../../book/courses/computer-architecture/storage/bandwidth.md)
- 正文　[独立请求和指针链的完成时间](../../book/courses/computer-architecture/storage/chains.md)

</details>

<details id="chapter-computer-architecture-20" class="outline-chapter" data-keys="分块优化">
<summary><span>20</span><strong>分块、步长与真实工作集</strong><small>正文</small></summary>
<p class="chapter-points"><b>二维程序的地址流</b>　从行距和访问次序算复用距离 · 边界块与同时活跃的行</p>
<p class="chapter-points"><b>分块的两个限制</b>　按容量选择块 · 分组占用和相联度 · 改变填充能否消除冲突</p>
<p class="chapter-points"><b>把地址交回执行模型</b>　相同提交次数下的等待 · 缓存重放和真实依赖 · 用独立流对照串行访问</p>

- 正文　[矩阵行距与组内复用距离](../../book/courses/computer-architecture/storage/stride.md)
- 正文　[分块工作集、边界与行尾填充](../../book/courses/computer-architecture/storage/tiles.md)
- 正文　[分块循环的指令数、流水气泡与填充等待](../../book/courses/computer-architecture/storage/machine.md)
- 正文　[用填充延迟推导分块选择的临界点](../../book/courses/computer-architecture/storage/tradeoff.md)
- 阶段实践四　[区分容量、映射与请求并发的限制](../../book/courses/computer-architecture/storage/practice.md)

</details>

<p id="topic-computer-architecture-5" class="outline-topic"><span>地址空间与设备访问</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>特权边界与异常入口</strong><small>规划中</small></summary>
<p class="chapter-points"><b>谁可以改变机器状态</b>　用户态与特权态 · 受保护的控制状态 · 系统调用和返回</p>
<p class="chapter-points"><b>如何进入处理程序</b>　同步异常与异步中断 · 保存原因、故障地址和恢复点 · 精确边界与外部请求</p>
<p class="chapter-points"><b>返回还是重试</b>　修复映射后重做一次访问 · 已经生效的操作能否再执行 · 处理器与操作系统的分工</p>

</details>

<details id="chapter-computer-architecture-22" class="outline-chapter" data-keys="页表、虚拟存储、缺页">
<summary><span>22</span><strong>页表、翻译与访问权限</strong><small>规划中</small></summary>
<p class="chapter-points"><b>地址翻译</b>　页号和页内偏移 · 两个虚拟页对应同一物理页 · 由映射决定保护与共享</p>
<p class="chapter-points"><b>多级页表</b>　单级表的空间 · 实算两级索引、页表项地址和叶子权限 · 稀疏分配和大页</p>
<p class="chapter-points"><b>翻译失败</b>　未映射、权限不足和可修复缺页 · 页表遍历本身的访存</p>
<p class="chapter-points"><b>对读 Sv32</b>　叶子位置与页大小 · 虚拟与物理地址的不同位宽 · 一份真实格式的两条翻译路径</p>

</details>

<details id="chapter-computer-architecture-23" class="outline-chapter" data-keys="tlb">
<summary><span>23</span><strong>TLB 与缓存的配合</strong><small>规划中</small></summary>
<p class="chapter-points"><b>一次加载的两条查找</b>　TLB 标签、权限和覆盖范围 · TLB 未命中、缺页与数据未命中的区别</p>
<p class="chapter-points"><b>并行翻译与索引</b>　哪些地址位不受翻译影响 · 别名和同名 · 地址空间切换、失效与旧映射</p>
<p class="chapter-points"><b>跨页访问的对照</b>　行边界和页边界 · 固定组分布改变页数 · 改变页大小时还改变了什么</p>

</details>

<details id="chapter-computer-architecture-24" class="outline-chapter" data-keys="存储器映射 i/o">
<summary><span>24</span><strong>外设、总线与通知</strong><small>规划中</small></summary>
<p class="chapter-points"><b>设备寄存器</b>　存储器映射 I/O · 有副作用的读写为什么不能随意重复 · 命令与状态</p>
<p class="chapter-points"><b>一次总线传输</b>　主设备与从设备 · 仲裁、背压与队列 · 请求接受、设备执行与完成记录</p>
<p class="chapter-points"><b>轮询和中断</b>　从通知回查完成队列 · 合并通知与批处理 · 延迟和处理器开销</p>

</details>

<details id="chapter-computer-architecture-25" class="outline-chapter" data-keys="dma">
<summary><span>25</span><strong>DMA 与缓冲区所有权</strong><small>规划中</small></summary>
<p class="chapter-points"><b>三个地址空间</b>　CPU 虚拟地址、物理页与 DMA 地址 · IOMMU 和设备可达范围 · 映射与解除映射</p>
<p class="chapter-points"><b>交接数据和描述符</b>　一致与流式映射的使用条件 · 缓存维护、写入次序与门铃 · 设备能看到哪一份内容</p>
<p class="chapter-points"><b>回收缓冲区</b>　读写完成的证据 · 多个在途请求与描述符世代</p>
<p class="chapter-points"><b>迟到的完成通知</b>　超时和取消时仍须保留的对象 · 识别旧通知与阻止旧写入</p>

</details>

<p id="topic-computer-architecture-6" class="outline-topic"><span>并行机器与定量分析</span><a href="#course-computer-architecture">回到课首 ↑</a></p>

<details id="chapter-computer-architecture-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>指令、数据与线程并行</strong><small>规划中</small></summary>
<p class="chapter-points"><b>独立指令链</b>　展开与交错 · 延迟隐藏和寄存器需求 · 并行度怎样受供数限制</p>
<p class="chapter-points"><b>数据并行和线程并行</b>　向量通道、掩码与尾部 · 工作切分与归并 · 稀疏的活跃通道</p>
<p class="chapter-points"><b>从通用核到专用阵列</b>　相同点积的元素流、广播和部分和 · 片上复用与显式搬运 · 后续机器各自解决的问题</p>

</details>

<details id="chapter-computer-architecture-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>共享内存里的值与次序</strong><small>规划中</small></summary>
<p class="chapter-points"><b>同一行的多个副本</b>　读共享、获得写权限与失效 · 独立数据落在同一行 · 原子读改写</p>
<p class="chapter-points"><b>从一个位置到两个位置</b>　同址一致性不能决定跨址顺序 · 数据和标志的消息传递 · 观察者实际读到了哪次写</p>
<p class="chapter-points"><b>同步保证的范围</b>　发布与获取的配对 · 完成等待与可见性的不同职责 · 语言、指令与设备作用域</p>

</details>

<details id="chapter-computer-architecture-28" class="outline-chapter" data-keys="延迟与吞吐">
<summary><span>28</span><strong>延迟、吞吐与加速比</strong><small>规划中</small></summary>
<p class="chapter-points"><b>运行时间的三项来源</b>　动态指令数、CPI 与周期时间 · 区分首项延迟、稳态吞吐和整批完成时间</p>
<p class="chapter-points"><b>性能界</b>　关键路径与资源需求 · 计算和传输的重叠范围 · 固定工作量下的串行比例和加速比</p>
<p class="chapter-points"><b>从周期反查代价</b>　同时发生的等待如何归因 · 等待减少而总时间增加的实例</p>

</details>

<details id="chapter-computer-architecture-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>功耗、能量与面积预算</strong><small>规划中</small></summary>
<p class="chapter-points"><b>能量从哪里来</b>　电容充放电、活动率、电压与频率 · 漏电和运行时间 · 功率、总能量与每项工作能耗</p>
<p class="chapter-points"><b>固定预算的选择</b>　扩宽执行、加缓存或复制核心 · 有效利用率和数据搬运 · 面积、功耗限制及敏感性</p>
<p class="chapter-points"><b>模型需要哪些测量</b>　分清假设参数、仿真活动与实测功率 · 未测部分如何影响比较</p>

</details>

<details id="chapter-computer-architecture-30" class="outline-chapter" data-keys="">
<summary><span>30</span><strong>从执行记录检验机器模型</strong><small>规划中</small></summary>
<p class="chapter-points"><b>解释一台可控的机器</b>　同一程序的结果、提交、数据端口与总时间 · 从首次预测偏差回查假设</p>
<p class="chapter-points"><b>对照主机上的真实程序</b>　核对生成指令和输入 · 区分冷启动与重复执行 · 为两种解释构造相反预测</p>
<p class="chapter-points"><b>在新程序上检验预测</b>　换步长或依赖关系以前写下预测 · 说明误差范围与尚不能区分的原因</p>
<p class="chapter-points"><b>结课实践</b>　独立修改一项机器设计 · 用自选程序检验效果 · 给出迁移到另一台机器时需要重查的条件</p>

</details>

</details>

<details id="course-parallel-algorithms" class="outline-course" data-keys="工作与跨度、Scan、扫描、通信下界、并行算法、跨度、红蓝石子、I/O 复杂度、通信规避">
<summary>并行算法 <small>· 11 章</small></summary>

并行工作量、跨度与调度，归约扫描和不规则算法，存储层次、红蓝石子模型与通信下界

<p id="topic-parallel-algorithms-1" class="outline-topic"><span>从依赖图到并行算法</span></p>

<details id="chapter-parallel-algorithms-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>并行程序的工作量与跨度</strong><small>规划中</small></summary>
<p class="chapter-points">任务和依赖图 · 关键路径 · 处理器数量与执行时间界 · 贪心调度</p>

</details>

<details id="chapter-parallel-algorithms-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从下界构造调度</strong><small>规划中</small></summary>
<p class="chapter-points">工作量和最长链各自限制什么 · 按处理器数量推贪心调度界 · 加入同步和任务粒度后哪些假设不再成立</p>

</details>

<details id="chapter-parallel-algorithms-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>归约与扫描</strong><small>规划中</small></summary>
<p class="chapter-points">串行、倍增和树形算法 · 上扫与下扫 · 保持非交换运算的次序 · 分段扫描</p>

</details>

<details id="chapter-parallel-algorithms-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从扫描到数据重排</strong><small>规划中</small></summary>
<p class="chapter-points">稳定压缩 · 分桶与直方图 · 热点、私有化和合并 · 稀疏结果装配</p>

</details>

<details id="chapter-parallel-algorithms-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>分治与不规则并行</strong><small>规划中</small></summary>
<p class="chapter-points">递归任务 · 图遍历和动态前沿 · 静态划分与工作窃取 · 负载分布 · 把工作窃取与预先计算划分边界的代价放到同一输入族</p>

</details>

<details id="chapter-parallel-algorithms-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>图计算中的并行前沿</strong><small>规划中</small></summary>
<p class="chapter-points">广度优先搜索和稀疏前沿 · push 与 pull 的工作、冲突与局部性 · 同一问题上比较总工作和可扩展性</p>

</details>

<p id="topic-parallel-algorithms-2" class="outline-topic"><span>数据移动的复杂度</span></p>

<details id="chapter-parallel-algorithms-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>局部性与通信下界</strong><small>规划中</small></summary>
<p class="chapter-points">两层存储模型 · 容量、块大小与复用上界 · 矩阵乘的数据移动 · 算法能否接近下界</p>

</details>

<details id="chapter-parallel-algorithms-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>红蓝石子模型与分阶段计数</strong><small>规划中</small></summary>
<p class="chapter-points">固定计算 DAG、快存容量和初末条件 · 慢存访问与算术分开计数 · 阶段间能带走多少值 · 允许重算和禁止重算是两个问题</p>

</details>

<details id="chapter-parallel-algorithms-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>经典矩阵乘的数据移动下界</strong><small>规划中</small></summary>
<p class="chapter-points">将乘加映到三个坐标投影 · 由投影规模限制阶段内的工作量 · 加上必读写数据 · 构造接近该界的分块算法 · 说明经典计算假设</p>

</details>

<details id="chapter-parallel-algorithms-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>注意力的存储容量与 I/O 复杂度</strong><small>规划中</small></summary>
<p class="chapter-points">固定输出和允许的运算 · 区分某实现的访问上界与一类算法的下界 · 头维度和快存容量改变时重查证明前提 · 返回权重时的必写量</p>

</details>

<details id="chapter-parallel-algorithms-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>从局部存储到并行通信</strong><small>规划中</small></summary>
<p class="chapter-points">复用、复制和冗余计算 · 每个参与者的本地容量 · 消息字节量、消息数与关键路径 · 对照通信规避算法</p>

</details>

</details>

<details id="course-concurrency" class="outline-course" data-keys="内存模型、Memory Model、弱内存、原子、同步、happens-before、进展、数据竞争">
<summary>并发语义与内存模型 <small>· 7 章</small></summary>

事件与弱内存、作用域、原子与同步、进展、并发程序验证与编译映射

<p id="topic-concurrency-1" class="outline-topic"><span>交错、原子性与弱内存</span></p>

<details id="chapter-concurrency-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>交错执行与原子性</strong><small>规划中</small></summary>
<p class="chapter-points">事件与程序次序 · 读改写拆分 · 顺序一致执行 · 数据竞争</p>

</details>

<details id="chapter-concurrency-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>弱内存模型</strong><small>规划中</small></summary>
<p class="chapter-points">读从关系与修改顺序 · 消息传递 · 宽松原子与发布获取 · happens-before</p>

</details>

<details id="chapter-concurrency-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>从内存执行图枚举允许的结果</strong><small>规划中</small></summary>
<p class="chapter-points">选定一个内存模型 · 消息传递、存储缓冲和跨对象观察 · 建候选读从边和顺序边 · 找出禁止某个结果的约束</p>

</details>

<p id="topic-concurrency-2" class="outline-topic"><span>同步范围与异步完成</span></p>

<details id="chapter-concurrency-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>同步原语及其参与范围</strong><small>规划中</small></summary>
<p class="chapter-points">原子与互斥 · 栅栏与屏障 · 异步操作的完成 · 线程组、设备与系统作用域</p>

</details>

<details id="chapter-concurrency-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>异步操作的参与者</strong><small>规划中</small></summary>
<p class="chapter-points">发起指令、数据可见、全部参与者到达与允许复用 · 一次 barrier 不能证明哪些事 · 比较 CPU 锁交接与设备分代协议</p>

</details>

<p id="topic-concurrency-3" class="outline-topic"><span>跨层实现与进展</span></p>

<details id="chapter-concurrency-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>从语言内存模型到硬件指令</strong><small>规划中</small></summary>
<p class="chapter-points">编译器允许的重排 · 指令和缓存行为 · 短并发程序的允许结果集 · 编译映射的正确性</p>

</details>

<details id="chapter-concurrency-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>进展与调度</strong><small>规划中</small></summary>
<p class="chapter-points">有限驻留资源 · 等待环和死锁 · 活锁、饥饿与公平 · 同步开销的测量 · 将就绪的理想调度和有限工作槽的运行逐步对照，连接通信程序的进展 · 区分内存次序允许的结果与等待者最终能否继续</p>

</details>

</details>

<details id="course-cpu" class="outline-course" data-keys="CPU 架构、乱序、SIMD、NUMA、CPU 体系结构、乱序执行、缓存一致性">
<summary>CPU 体系结构 <small>· 10 章</small></summary>

ISA、流水线、乱序执行、存储层次、地址翻译、SIMD 与矩阵扩展、一致性、多核与 NUMA

<p id="topic-cpu-1" class="outline-topic"><span>指令执行与吞吐</span></p>

<details id="chapter-cpu-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>指令集与程序接口</strong><small>规划中</small></summary>
<p class="chapter-points">体系结构状态 · 编码与寻址 · 调用约定 · 异常和特权边界</p>

</details>

<details id="chapter-cpu-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>流水线与控制预测</strong><small>规划中</small></summary>
<p class="chapter-points">数据通路 · 旁路和停顿 · 分支预测 · 错误路径的恢复</p>

</details>

<details id="chapter-cpu-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>乱序执行</strong><small>规划中</small></summary>
<p class="chapter-points">寄存器重命名 · 发射与执行端口 · 重排序和提交 · 延迟与吞吐</p>

</details>

<details id="chapter-cpu-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从依赖链到吞吐上限</strong><small>规划中</small></summary>
<p class="chapter-points">重命名、保留站与提交窗口 · 端口竞争和发射宽度 · 一条长链与多条独立链 · 对照展开前后的机器代码</p>

</details>

<p id="topic-cpu-2" class="outline-topic"><span>存储层次与数据并行</span></p>

<details id="chapter-cpu-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>缓存和并行访存</strong><small>规划中</small></summary>
<p class="chapter-points">缓存行、组和替换 · 写策略、预取和并发未命中 · 加载存储队列 · 内存消歧</p>

</details>

<details id="chapter-cpu-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>虚拟地址与主存</strong><small>规划中</small></summary>
<p class="chapter-points">地址转换和 TLB · 页表与缺页 · 内存控制器 · DRAM 组织</p>

</details>

<details id="chapter-cpu-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>向量与矩阵扩展</strong><small>规划中</small></summary>
<p class="chapter-points">打包 SIMD · 谓词与可伸缩向量 · 矩阵状态 · 向量循环的实际执行 · 在固定宽度与运行时选择向量长度的两条路径上核对尾部和访存</p>

</details>

<p id="topic-cpu-3" class="outline-topic"><span>多核共享与微体系结构测量</span></p>

<details id="chapter-cpu-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>一致性与跨核共享</strong><small>规划中</small></summary>
<p class="chapter-points">以缓存行为单位推状态转移 · 所有权和失效 · 一致性与内存一致性模型分别保证什么 · 伪共享和真共享</p>

</details>

<details id="chapter-cpu-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>多核与 NUMA</strong><small>规划中</small></summary>
<p class="chapter-points">共享缓存 · 监听与目录一致性 · 伪共享和原子操作 · 核间网络与跨节点访问</p>

</details>

<details id="chapter-cpu-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>从程序测量微体系结构</strong><small>规划中</small></summary>
<p class="chapter-points">反汇编 · 相依链和吞吐实验 · 性能计数器与模拟 · 对照不同数据布置 · 用相同输出的两次卷积设计区分指令变化与额外搬运的测量</p>

</details>

</details>

<details id="course-gpu" class="outline-course" data-keys="GPU 架构、SIMT、Tensor Core、异步流水、发射、驻留、GPU 存储、GPU 体系结构、异步搬运">
<summary>GPU 体系结构 <small>· 30 章</small></summary>

GPU 整机与 ISA、SM/CU、访存层次和一致性、独立的 Tensor Core 与异步流水、设备调度与系统测量　[进入现有材料](../../notes/hardware/gpu/index.md)

<nav class="topic-jumps" aria-label="GPU 体系结构的专题"><a href="#topic-gpu-1">吞吐处理器与指令执行</a><a href="#topic-gpu-2">地址、数据与并发</a><a href="#topic-gpu-3">Tensor Core 与矩阵执行</a><a href="#topic-gpu-4">异步搬运与流水</a><a href="#topic-gpu-5">设备系统与架构研究</a></nav>

<p id="topic-gpu-1" class="outline-topic"><span>吞吐处理器与指令执行</span><a href="#course-gpu">回到课首 ↑</a></p>

<details id="chapter-gpu-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>GPU 的设计目标与芯片组织</strong><small>可参阅</small></summary>
<p class="chapter-points">图形管线与通用计算 · 吞吐、延迟与面积预算 · 计算簇、SM 或 CU · 缓存切片、内存控制器和专用引擎</p>

参阅　[GPU 总体架构与执行模型](../../notes/hardware/gpu/execution.md)

</details>

<details id="chapter-gpu-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从一次启动到线程组</strong><small>规划中</small></summary>
<p class="chapter-points">上下文与队列 · 网格和工作组 · warp、wave 与执行通道 · 逻辑线程与物理执行宽度</p>

</details>

<details id="chapter-gpu-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>SIMT 与控制流</strong><small>规划中</small></summary>
<p class="chapter-points">活跃掩码和谓词 · 分歧与重汇合 · 循环、提前退出与协作 · 两种执行模型的对读</p>

</details>

<details id="chapter-gpu-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>虚拟指令与机器指令</strong><small>规划中</small></summary>
<p class="chapter-points">从一段计算读 PTX · 目标反汇编 · 标量与向量路径 · 语义、编码和实际执行的区别</p>

</details>

<details id="chapter-gpu-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>SM 与 CU 内部</strong><small>可参阅</small></summary>
<p class="chapter-points">从取指到可发射的指令 · 记分牌和就绪判断 · 发射限制 · 寄存器文件与操作数供给 · 算术、特殊函数和访存通路 · 用相依链与独立流分离延迟和吞吐</p>

参阅　[Warp 发射与数据依赖](../../notes/hardware/gpu/microarch/warp_issue.md)

</details>

<details id="chapter-gpu-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>线程组驻留、指令发射与工作调度</strong><small>可参阅</small></summary>
<p class="chapter-points">线程块的资源需求和分配粒度 · 并发上限 · 尾波与负载不均 · 驻留、实际发射和有效吞吐 · 区分已驻留、就绪和实际发射的 warp</p>

参阅　[片上资源怎样限制 CTA 驻留](../../notes/hardware/gpu/microarch/residency.md)

</details>

<p id="topic-gpu-2" class="outline-topic"><span>地址、数据与并发</span><a href="#course-gpu">回到课首 ↑</a></p>

<details id="chapter-gpu-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>从线程地址到一次访存</strong><small>可参阅</small></summary>
<p class="chapter-points">每个 lane 的地址 · 合并、扇区和缓存行 · 未命中合并 · 指令请求量与实际流量</p>

参阅　[从 warp 请求到 sector、缓存与显存](../../notes/hardware/gpu/microarch/global_access.md)

</details>

<details id="chapter-gpu-8" class="outline-chapter" data-keys="bank conflict">
<summary><span>8</span><strong>寄存器交换和共享存储</strong><small>可参阅</small></summary>
<p class="chapter-points">shuffle 与局部存储 · 共享内存和 LDS 的 bank · 冲突、广播与转置 · padding 和 swizzle</p>

参阅　[从 warp 归约到跨线程的数据交接](../../notes/hardware/gpu/microarch/handoff.md)

</details>

<details id="chapter-gpu-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>共享存储的分组与冲突</strong><small>可参阅</small></summary>
<p class="chapter-points">从每个线程的地址到 bank 和服务批次 · 广播、宽访问和多次事务 · 用真实访问粒度检验 padding 与 swizzle</p>

参阅　[转置中的 shared bank 与宽访存](../../notes/hardware/gpu/microarch/shared_banks.md)

</details>

<details id="chapter-gpu-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>缓存、片上网络与显存</strong><small>可参阅</small></summary>
<p class="chapter-points">L1 和 L2 · 分区热点与路由 · 控制器、DRAM 行与 HBM 通道 · 工作集和并发请求</p>

参阅　[存储系统与线程协作](../../notes/hardware/gpu/memory.md)

</details>

<details id="chapter-gpu-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>虚拟存储与主机访问</strong><small>规划中</small></summary>
<p class="chapter-points">页表与 TLB · 缺页和迁移 · 固定页与映射 · 统一寻址、驻留和一致可见</p>

</details>

<details id="chapter-gpu-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>原子、同步与内存序</strong><small>规划中</small></summary>
<p class="chapter-points">竞争与原子更新 · 屏障到达和数据可见 · 跨块交接 · 跨设备作用域与进展</p>

</details>

<details id="chapter-gpu-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>缓存和互连的竞争</strong><small>规划中</small></summary>
<p class="chapter-points">合并后的请求如何在层级间传播 · 工作集、替换和并发请求 · 分区与热点 · 区分请求字节、缓存传输与显存流量</p>

</details>

<p id="topic-gpu-3" class="outline-topic"><span>Tensor Core 与矩阵执行</span><a href="#course-gpu">回到课首 ↑</a></p>

<details id="chapter-gpu-14" class="outline-chapter" data-keys="张量核">
<summary><span>14</span><strong>从标量乘加到矩阵操作</strong><small>可参阅</small></summary>
<p class="chapter-points">外积与分块 · 指令形状和参与线程 · 乘法与累加精度 · 指令、物理阵列和峰值计数</p>

参阅　[矩阵计算与数值格式](../../notes/hardware/gpu/matrix.md)

</details>

<details id="chapter-gpu-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>矩阵片段在寄存器中的分布</strong><small>可参阅</small></summary>
<p class="chapter-points">以 SM80 的一条指令为例 · 追踪一个输入和一个累加元素 · 转置与片段装载 · 结果写回</p>

参阅　[SM80 Tensor Core 的供数、乘加与写回](../../notes/hardware/gpu/tensor_core/sm80_fragment.md)

</details>

<details id="chapter-gpu-16" class="outline-chapter" data-keys="wgmma">
<summary><span>16</span><strong>Hopper 的共享存储描述符与异步矩阵计算</strong><small>可参阅</small></summary>
<p class="chapter-points">Hopper 的 warpgroup · 共享存储中的输入 · 提交、完成和累加器使用 · 供数与计算的依赖</p>

参阅　[Hopper 矩阵描述符与 shared 输入布局](../../notes/hardware/gpu/tensor_core/hopper_layout.md)

</details>

<details id="chapter-gpu-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>矩阵指令的完成与数据交接</strong><small>可参阅</small></summary>
<p class="chapter-points">分组、提交和等待 · 异步矩阵计算最后读取输入的时间 · 输入槽与累加器何时分别可用</p>

参阅　[WGMMA 分组与输入槽的最后一次使用](../../notes/hardware/gpu/tensor_core/wgmma_groups.md)

</details>

<details id="chapter-gpu-18" class="outline-chapter" data-keys="tmem">
<summary><span>18</span><strong>Blackwell 的 TMEM 与跨 CTA 协作</strong><small>可参阅</small></summary>
<p class="chapter-points">Blackwell 特定目标上的 TMEM · 累加结果的存储与生命周期 · 跨 CTA 协作 · 从矩阵累加切换到向量后处理 · 如何读 Rubin 公开的操作数和尺度约定</p>

参阅　[SM100 的 TMEM 结果与双 CTA 分区](../../notes/hardware/gpu/tensor_core/blackwell_tmem.md)

</details>

<details id="chapter-gpu-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>低精度矩阵的数值路径</strong><small>可参阅</small></summary>
<p class="chapter-points">输入转换、乘积、分段累加与最终舍入 · 块尺度放在哪里 · 相同标称精度的不同数值结果 · 结构化稀疏与元数据</p>

参阅　[低精度点积的缩放、截断与分段累加](../../notes/hardware/gpu/tensor_core/low_precision.md)

</details>

<details id="chapter-gpu-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>矩阵通路的比较</strong><small>规划中</small></summary>
<p class="chapter-points">AMD MFMA 的独立推演 · 参与范围与供数 · 块缩放、低精度和结构化稀疏 · 按相同逻辑工作量比较 · 用同一操作数位置表检查不同厂商矩阵原语的参与者和副本，对读 CuTe</p>

</details>

<p id="topic-gpu-4" class="outline-topic"><span>异步搬运与流水</span><a href="#course-gpu">回到课首 ↑</a></p>

<details id="chapter-gpu-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>一块缓冲区何时可以重用</strong><small>可参阅</small></summary>
<p class="chapter-points">同步拷贝基线 · 填充与就绪 · 最后一次读取 · 覆盖下一块数据的条件</p>

参阅　[双缓冲中的数据就绪与槽位复用](../../notes/hardware/gpu/async_pipeline/slot_lifetime.md)

</details>

<details id="chapter-gpu-22" class="outline-chapter" data-keys="cp.async">
<summary><span>22</span><strong>从线程拷贝、cp.async 到 TMA</strong><small>可参阅</small></summary>
<p class="chapter-points"><b>一条线程发起的复制</b>　同步 load 与 store · cp.async 拷贝组的提交和等待 · 发起线程等完后，其他线程何时能读结果</p>
<p class="chapter-points"><b>由描述符指定搬运范围</b>　TMA 的地址描述 · 事务完成与屏障 · 对比两种方式下发起者和消费者各自的责任</p>

参阅　[Ampere 异步拷贝组与两层供数流水](../../notes/hardware/gpu/async_pipeline/copy_groups.md)

</details>

<details id="chapter-gpu-23" class="outline-chapter" data-keys="tma">
<summary><span>23</span><strong>批量搬运与分代交接</strong><small>可参阅</small></summary>
<p class="chapter-points"><b>一块数据何时就绪</b>　TMA 二维描述符 · 传输字节数与参与者到达 · 谁声明工作量，谁报告完成</p>
<p class="chapter-points"><b>同一块缓冲区再次使用</b>　到达、完成和归还属于谁 · 相位回绕 · 跨块分发时每个消费者的进度</p>

参阅　[Hopper TMA 的二维搬运与分代交接](../../notes/hardware/gpu/async_pipeline/tma_barrier.md)

</details>

<details id="chapter-gpu-24" class="outline-chapter" data-keys="">
<summary><span>24</span><strong>多级流水的启动、稳态与排空</strong><small>规划中</small></summary>
<p class="chapter-points">两次迭代之间的真实依赖和复用依赖 · 环形槽位 · 屏障相位与到达计数 · 事务完成 · 少等一次和提前归还 · 短循环的排空</p>

</details>

<details id="chapter-gpu-25" class="outline-chapter" data-keys="">
<summary><span>25</span><strong>执行角色和跨块协作</strong><small>可参阅</small></summary>
<p class="chapter-points">生产者与消费者 · 线程束分工（Warp Specialization） · 线程块簇与跨块分发 · 矩阵完成和输入释放的不同条件</p>

参阅　[流水级数与生产、消费线程的分工](../../notes/hardware/gpu/async_pipeline/warp_roles.md)

</details>

<details id="chapter-gpu-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>流水深度与性能边界</strong><small>可参阅</small></summary>
<p class="chapter-points">供给速率和消费速率 · 阶段数与容量 · 寄存器压力与同步 · 在长短负载上检验预测</p>

参阅　[异步执行与现代 GPU 设计](../../notes/hardware/gpu/pipeline.md)

</details>

<p id="topic-gpu-5" class="outline-topic"><span>设备系统与架构研究</span><a href="#course-gpu">回到课首 ↑</a></p>

<details id="chapter-gpu-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>整卡执行与资源共享</strong><small>可参阅</small></summary>
<p class="chapter-points">并发内核与协同启动 · 常驻队列和工作窃取 · 上下文与隔离 · 多租户负载</p>

参阅　[专家 GEMM 的尾波与提交间隔](../../notes/hardware/gpu/device_scheduling/grouped_gemm.md)

</details>

<details id="chapter-gpu-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>并发、隔离与服务质量</strong><small>规划中</small></summary>
<p class="chapter-points">多内核共存、流间依赖与拷贝引擎 · 计算资源和带宽竞争 · 分区与共享的边界 · 单独运行和混跑的差异</p>

</details>

<details id="chapter-gpu-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>GPU 在系统中的位置</strong><small>规划中</small></summary>
<p class="chapter-points">复制引擎 · 主机与设备重叠 · 封装内通信与设备直连 · 从提交到结果可见的时间线</p>

</details>

<details id="chapter-gpu-30" class="outline-chapter" data-keys="">
<summary><span>30</span><strong>微体系结构实验</strong><small>规划中</small></summary>
<p class="chapter-points">指令相关链与独立流 · 指针追逐和容量拐点 · 计数器与相互竞争的解释 · 区分公开结构、测量和模型 · 从一段已确认装载的代码回查执行限制，用独立输入检验解释能否迁移</p>

</details>

</details>

<details id="course-gpu-architectures" class="outline-course" data-keys="GPU 架构、Ampere、Hopper、Blackwell、CDNA、Volta、架构演进">
<summary>GPU 架构演进与比较 <small>· 15 章</small></summary>

早期 GPGPU、Volta、Ampere、Hopper、Blackwell、Rubin、AMD CDNA 各自的整机组织、代际迁移和比较方法

<p id="topic-gpu-architectures-1" class="outline-topic"><span>从图形管线到现代 SIMT</span></p>

<details id="chapter-gpu-architectures-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从图形处理器到通用并行机器</strong><small>规划中</small></summary>
<p class="chapter-points">固定功能与可编程阶段 · 统一着色器 · 早期通用计算 · Fermi 到 Pascal 的资源和缓存变化</p>

</details>

<details id="chapter-gpu-architectures-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>Volta 与现代执行模型</strong><small>规划中</small></summary>
<p class="chapter-points">整颗芯片与计算簇 · 控制流和调度 · 矩阵通路的引入 · 软件迁移与测量</p>

</details>

<p id="topic-gpu-architectures-2" class="outline-topic"><span>Ampere 的组织与数据供给</span></p>

<details id="chapter-gpu-architectures-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>Ampere 的 SM、存储层次与整卡组织</strong><small>规划中</small></summary>
<p class="chapter-points">GA100 的组织和资源划分 · SM 与矩阵通路 · 缓存、显存和异步拷贝 · 互连、隔离与典型负载</p>

</details>

<details id="chapter-gpu-architectures-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从一条 SM80 路径推到整卡</strong><small>可参阅</small></summary>
<p class="chapter-points">矩阵片段、异步拷贝组与访存 · 保持工作量更换供数路径 · 与带宽主导的操作对比 · 分析整卡分区后资源假设怎样改变</p>

参阅　[Ampere 异步拷贝组与两层供数流水](../../notes/hardware/gpu/async_pipeline/copy_groups.md) · [SM80 Tensor Core 的供数、乘加与写回](../../notes/hardware/gpu/tensor_core/sm80_fragment.md)

</details>

<p id="topic-gpu-architectures-3" class="outline-topic"><span>Hopper 的执行协作</span></p>

<details id="chapter-gpu-architectures-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>Hopper 的线程块簇与数据通路</strong><small>规划中</small></summary>
<p class="chapter-points">芯片与工作分配 · 簇和分布式共享内存 · 数据搬运、矩阵与标量协作 · 非矩阵负载和设备互连</p>

</details>

<details id="chapter-gpu-architectures-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>簇、搬运和异步矩阵的配合</strong><small>可参阅</small></summary>
<p class="chapter-points">比较直接读取、批量搬运与跨块复用 · 区分线程块簇、生产者和矩阵指令各自的参与者 · 找出非矩阵负载不会使用的能力</p>

参阅　[Hopper TMA 的二维搬运与分代交接](../../notes/hardware/gpu/async_pipeline/tma_barrier.md) · [Hopper 矩阵描述符与 shared 输入布局](../../notes/hardware/gpu/tensor_core/hopper_layout.md)

</details>

<p id="topic-gpu-architectures-4" class="outline-topic"><span>Blackwell 的计算与存储</span></p>

<details id="chapter-gpu-architectures-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>Blackwell 的计算组织、存储与互连</strong><small>可参阅</small></summary>
<p class="chapter-points">选定型号的封装与计算组织 · 存储和累加通路 · 低精度与后处理 · 跨设备扩展和同代型号差别</p>

参阅　[Blackwell SM100：矩阵计算、TMEM 与协作执行](../../notes/hardware/gpu/blackwell.md)

</details>

<details id="chapter-gpu-architectures-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>跨计算单元的组织选择</strong><small>可参阅</small></summary>
<p class="chapter-points">选定支持的目标研究累加结果怎样交给后处理 · 单 CTA 与协作分区 · 数据格式、带宽和供数要求 · 跨型号比较先核实目标能力</p>

参阅　[SM100 的 TMEM 结果与双 CTA 分区](../../notes/hardware/gpu/tensor_core/blackwell_tmem.md)

</details>

<p id="topic-gpu-architectures-5" class="outline-topic"><span>Rubin 的芯片、软件与系统</span></p>

<details id="chapter-gpu-architectures-9" class="outline-chapter" data-keys="rubin">
<summary><span>9</span><strong>Rubin 的芯片组织、数据通路与系统扩展</strong><small>规划中</small></summary>
<p class="chapter-points">从公开芯片图辨认计算单元与存储层次 · 封装内数据路径 · 指令描述、精度与矩阵工作量 · 专家负载的资源变化 · 设备互连和机架级扩展 · 分开核对规格、工具支持与测量</p>

</details>

<details id="chapter-gpu-architectures-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>从公开接口复原一条计算</strong><small>规划中</small></summary>
<p class="chapter-points">从目标说明取一个可核对的精度和指令组合 · 辨认输入、缩放数据、输出与参与范围 · 分别验证编译器可表达、目标可生成和设备可执行</p>

</details>

<details id="chapter-gpu-architectures-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>从专家负载读系统设计</strong><small>规划中</small></summary>
<p class="chapter-points">将专家参数读取、本地计算、路由和跨机交换分开 · 已知带宽与未公开细节分别建模 · 比较固定工作负载和扩大模型两种实验</p>

</details>

<p id="topic-gpu-architectures-6" class="outline-topic"><span>AMD CDNA 的执行和互连</span></p>

<details id="chapter-gpu-architectures-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>AMD CDNA 的芯粒、CU 与互连</strong><small>可参阅</small></summary>
<p class="chapter-points">芯粒与 CU · wave、标量与向量执行 · LDS、MFMA 和显存 · 跨芯粒和跨卡通信 · 软件栈</p>

参阅　[AMD CDNA：Chiplet、Wavefront 与矩阵数据通路](../../notes/hardware/gpu/cdna.md)

</details>

<details id="chapter-gpu-architectures-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>另一个生态中的完整负载</strong><small>规划中</small></summary>
<p class="chapter-points">从选定 CDNA 型号的内存分布与计算单元到一项矩阵或带宽负载 · 访存、矩阵与互连各自限制哪一段 · 同一逻辑程序换目标时重新做映射 · 在两种生态各追一次非矩阵内核，分开判断语言约定、编译选择和硬件限制</p>

</details>

<p id="topic-gpu-architectures-7" class="outline-topic"><span>跨代架构的可比性</span></p>

<details id="chapter-gpu-architectures-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>跨代架构研究</strong><small>规划中</small></summary>
<p class="chapter-points">固定工作量与数值要求 · 归一化资源和吞吐 · 单卡瓶颈向系统瓶颈的转移 · 用负载反查设计假设</p>

</details>

<details id="chapter-gpu-architectures-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>换架构时怎样重做实验</strong><small>规划中</small></summary>
<p class="chapter-points">同一数学任务、同一源程序和各自最优实现分别比较 · 控制精度、容量、功耗与并行规模 · 比较软件支持改变前后的结论</p>

</details>

</details>

<details id="course-npu" class="outline-course" data-keys="NPU 架构、TPU、昇腾、Ascend、数据流架构、NPU 体系结构、脉动阵列、数据流映射、Cube、UB">
<summary>NPU 与专用加速器体系结构 <small>· 13 章</small></summary>

专用阵列、数据流与片上网络、异步控制、TPU、昇腾的独立机器研究、可配置加速器　[进入现有材料](../../notes/hardware/npu/index.md)

<p id="topic-npu-1" class="outline-topic"><span>专用阵列和数据通路</span></p>

<details id="chapter-npu-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>乘加阵列和向量单元</strong><small>可参阅</small></summary>
<p class="chapter-points">运算量与复用维度 · PE 与阵列 · 空间展开和时间复用 · 标量、向量与矩阵协作</p>

参阅　[NPU 总体架构与设计目标](../../notes/hardware/npu/architecture.md)

</details>

<details id="chapter-npu-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>数据流与映射</strong><small>可参阅</small></summary>
<p class="chapter-points">输入、权重和部分和驻留 · 脉动阵列 · 折叠和边界浪费 · 利用率</p>

参阅　[计算阵列与数据流](../../notes/hardware/npu/arrays.md)

</details>

<details id="chapter-npu-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>二维阵列的时空展开</strong><small>规划中</small></summary>
<p class="chapter-points">把迭代坐标分配到阵列位置与时钟步 · 数据驻留方式、归约和广播 · 边缘空闲、填充与排空 · 从时间表算利用率</p>

</details>

<details id="chapter-npu-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>片上存储与网络</strong><small>可参阅</small></summary>
<p class="chapter-points">多级 SRAM · bank、端口和带宽 · 多播、路由与归约网络 · 能耗与搬运次数</p>

参阅　[存储、互连与执行控制](../../notes/hardware/npu/memory.md)

</details>

<details id="chapter-npu-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>控制与异步执行</strong><small>规划中</small></summary>
<p class="chapter-points">指令队列与 DMA · 描述符和事件 · 双缓冲 · 容量、等待与进展</p>

</details>

<p id="topic-npu-2" class="outline-topic"><span>TPU 与多芯片程序</span></p>

<details id="chapter-npu-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>TPU 的计算阵列、存储与系统组织</strong><small>可参阅</small></summary>
<p class="chapter-points">选定一代芯片 · 矩阵单元与向量处理 · 本地存储和数据供给 · 系统扩展与编译接口</p>

参阅　[现代 TPU：TensorCore、显式存储与多芯片执行](../../notes/hardware/npu/tpu.md)

</details>

<details id="chapter-npu-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>阵列的上游与下游</strong><small>规划中</small></summary>
<p class="chapter-points">选择资料可核对的同一代 TPU · 逐步追踪矩阵、向量、片上缓冲与主存之间的数据 · 解释小批量与跨芯片分片如何改变供数需求</p>

</details>

<p id="topic-npu-3" class="outline-topic"><span>昇腾计算、存储与交接</span></p>

<details id="chapter-npu-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>昇腾的计算单元、存储层次与数据流</strong><small>可参阅</small></summary>
<p class="chapter-points">核内计算和数据通路 · 片上层次和搬运 · 矩阵与向量协作 · 从手写算子回看硬件约束</p>

参阅　[昇腾 A2/A3：分离计算、存储交接与系统互连](../../notes/hardware/npu/ascend.md)

</details>

<details id="chapter-npu-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>从 L1 到 Cube</strong><small>可参阅</small></summary>
<p class="chapter-points">矩阵分块、内层格式和供数 · 跟踪一个输入分量与累加位置 · 比较对齐和非整块输入</p>

参阅　[一个矩阵元素穿过 L1、L0 与 Cube 的过程](../../notes/hardware/npu/ascend_mechanisms/cube_layout.md)

</details>

<details id="chapter-npu-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>向量计算与 UB 预算</strong><small>可参阅</small></summary>
<p class="chapter-points">逐项列出暂存和有效长度 · 多次归约的临时数据 · 单缓冲与双缓冲容量 · 分块选择对搬运次数的影响</p>

参阅　[一行 Softmax 的向量地址与 UB 预算](../../notes/hardware/npu/ascend_mechanisms/softmax_ub.md)

</details>

<details id="chapter-npu-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>跨执行单元的事件</strong><small>可参阅</small></summary>
<p class="chapter-points">从读写依赖推事件方向 · 生产完成与消费结束 · 复用同一空间时的等待 · 对照显式程序和编译器自动插入</p>

参阅　[同一块 UB 的生产、消费与归还](../../notes/hardware/npu/ascend_mechanisms/events.md)

</details>

<p id="topic-npu-4" class="outline-topic"><span>专用化的代价</span></p>

<details id="chapter-npu-12" class="outline-chapter" data-keys="gemmini">
<summary><span>12</span><strong>可配置与专用化</strong><small>规划中</small></summary>
<p class="chapter-points">可重构数据通路 · 用 Gemmini 的一组固定阵列、存储和数据流参数推分块、供数与执行次序 · 说明哪些能力必须暴露给软件 · 让同一程序在容量临界处失效</p>

</details>

<details id="chapter-npu-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>同一矩阵怎样交付</strong><small>可参阅</small></summary>
<p class="chapter-points">GPU、昇腾和 TPU 的数据持有者、供数路径与交接 · 改形状或精度后重算片上需求 · 将模型交给 体系结构仿真与软硬件协同设计</p>

参阅　[同一块矩阵在 GPU、昇腾与 TPU 上如何交付](../../notes/hardware/npu/block_delivery.md)

</details>

</details>

<details id="course-interconnects" class="outline-course" data-keys="互连、拓扑、集合通信、拥塞、通信算法">
<summary>互连与多设备系统 <small>· 7 章</small></summary>

互连拓扑、排队与网络争用、节点内外数据通路、集合算法、拓扑映射与扩展效率

<p id="topic-interconnects-1" class="outline-topic"><span>链路、排队与拓扑</span></p>

<details id="chapter-interconnects-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>网络与排队</strong><small>规划中</small></summary>
<p class="chapter-points">链路和交换结构 · 路由、拥塞和背压 · 带宽时延积 · 关键割与双向流量</p>

</details>

<details id="chapter-interconnects-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>节点内拓扑</strong><small>规划中</small></summary>
<p class="chapter-points">主机、PCIe 和设备直连 · 内存亲和性 · 复制引擎 · 多条路径同时传输</p>

</details>

<details id="chapter-interconnects-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>跨节点数据通路</strong><small>规划中</small></summary>
<p class="chapter-points">网络接口与 RDMA · 控制与数据路径 · 多轨和分层网络 · 主机、设备与网络之间的同步</p>

</details>

<p id="topic-interconnects-2" class="outline-topic"><span>集合通信与拓扑感知调度</span></p>

<details id="chapter-interconnects-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>集合通信算法</strong><small>规划中</small></summary>
<p class="chapter-points">广播与归约 · AllGather、ReduceScatter 和 AllReduce · 环、树与分层算法 · AllToAll</p>

</details>

<details id="chapter-interconnects-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>沿消息追踪一次 AllReduce</strong><small>规划中</small></summary>
<p class="chapter-points">逐轮列出各设备持有的片段 · 一种分块管线的启动、吞吐和排空 · 进度、同步和缓冲需求 · 改变包长后树与环何时互换优势</p>

</details>

<details id="chapter-interconnects-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>拓扑感知的调度</strong><small>规划中</small></summary>
<p class="chapter-points">为同一次集合通信选择设备分组、路由和并行通道 · 对分层网络分别估计注入、链路和切割带宽 · 消息热点与背景流量 · 从固定算法选择路由，再将约束交给算法综合</p>

</details>

<details id="chapter-interconnects-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>通信怎样影响一次作业</strong><small>规划中</small></summary>
<p class="chapter-points">消息大小及分块 · 梯度桶与专家路由 · 并发、争用和尾部 · 用时间线对照成本模型</p>

</details>

</details>

## 7　执行系统与分布式编译

<details id="course-memory-planning" class="outline-course" data-keys="内存复用、存储规划、峰值内存、内存规划、碎片、存储复用、卸载">
<summary>内存规划与资源管理 <small>· 8 章</small></summary>

从生命周期与别名到静态地址规划、分配器、异步回收、重物化和多级存储联合选择

<p id="topic-memory-planning-1" class="outline-topic"><span>生命周期、地址放置与峰值</span></p>

<details id="chapter-memory-planning-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>内存属于谁</strong><small>规划中</small></summary>
<p class="chapter-points">值、视图和别名集合 · 工作区与持久状态 · 外部持有的输出 · 顺序执行的峰值曲线</p>

</details>

<details id="chapter-memory-planning-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>静态内存规划</strong><small>规划中</small></summary>
<p class="chapter-points">生存区间与不相容关系 · 对齐和地址放置 · 空洞和内部碎片 · 小规模精确解与启发式</p>

</details>

<details id="chapter-memory-planning-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>执行次序怎样改变峰值内存</strong><small>规划中</small></summary>
<p class="chapter-points">固定依赖图比较合法拓扑序 · 存活字节下界和对齐后的实际地址跨度 · 允许重算怎样改变问题 · 保留外部输出与共享视图 · 在同一张图上分别改变调度与地址放置</p>

</details>

<p id="topic-memory-planning-2" class="outline-topic"><span>动态分配与多流回收</span></p>

<details id="chapter-memory-planning-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>动态形状与内存分配器</strong><small>规划中</small></summary>
<p class="chapter-points">内存池与分级 · 拆分、合并和复用 · 变化的申请次序 · 长期碎片与内存压力 · 固定上界的预留、按尺寸分桶与按需扩展 · 比较可接受输入和碎片</p>

</details>

<details id="chapter-memory-planning-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>多流执行与安全回收</strong><small>规划中</small></summary>
<p class="chapter-points">从全序到偏序 · 多个最后使用者 · 事件与延迟归还 · 以空间换并发</p>

</details>

<p id="topic-memory-planning-3" class="outline-topic"><span>重算、卸载与联合规划</span></p>

<details id="chapter-memory-planning-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>重算、卸载与预取</strong><small>规划中</small></summary>
<p class="chapter-points">分层存储 · 传输时间窗口 · 计算与容量预算 · 峰值位置的移动</p>

</details>

<details id="chapter-memory-planning-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>多层存储的联合计划</strong><small>规划中</small></summary>
<p class="chapter-points">把容量、传输窗口、重算和执行先后写成约束 · 加入工作区与持久状态 · 用小图精确求解检验启发式 · 传输延迟和碎片变化后重放</p>

</details>

<details id="chapter-memory-planning-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>实现一个规划器</strong><small>规划中</small></summary>
<p class="chapter-points">从任务图生成偏移和回收计划 · 晚到的读取 · 部分重叠的视图 · 复原一次错误复用</p>

</details>

</details>

<details id="course-runtime" class="outline-course" data-keys="Runtime、异步执行、执行计划、运行时、异步调度、执行器、图重放、设备端通信">
<summary>运行时与异步调度 <small>· 12 章</small></summary>

装载与调用、事件和异步执行器、执行计划与重放、NCCL 的通信任务和完成条件、跨调用状态与故障处理

<p id="topic-runtime-1" class="outline-topic"><span>调用接口与异步完成</span></p>

<details id="chapter-runtime-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>编译产物怎样被调用</strong><small>规划中</small></summary>
<p class="chapter-points">模块与符号 · 函数签名和描述符 · 输入检查与错误 · 解释器、VM 和原生入口</p>

</details>

<details id="chapter-runtime-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>任务图与时间线</strong><small>规划中</small></summary>
<p class="chapter-points">主机发出命令 · 进入队列和资源就绪 · 设备开始与完成 · 调用者何时能读结果 · 回收最早能发生在何时</p>

</details>

<details id="chapter-runtime-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>异步编程接口</strong><small>规划中</small></summary>
<p class="chapter-points">流与事件 · future 和回调 · 跨队列同步 · 失败传播与取消</p>

</details>

<p id="topic-runtime-2" class="outline-topic"><span>依赖驱动的调度</span></p>

<details id="chapter-runtime-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>从依赖到可执行队列</strong><small>规划中</small></summary>
<p class="chapter-points">就绪计数与事件 · 流间等待、回调和轮询 · 跨设备完成与资源归还 · 迟到的读者怎样暴露一次错误复用 · 在 IREE 中回查等待是编译时插入还是提交时决定</p>

</details>

<details id="chapter-runtime-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>调度器的组织</strong><small>规划中</small></summary>
<p class="chapter-points">就绪队列与线程池 · 关键路径和局部性 · 优先级、工作窃取与反压 · 并发资源预约</p>

</details>

<details id="chapter-runtime-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>静态执行与动态调度</strong><small>规划中</small></summary>
<p class="chapter-points">编译时排程 · 捕获与图重放 · 地址和状态的稳定性 · 常驻内核与设备任务队列</p>

</details>

<p id="topic-runtime-3" class="outline-topic"><span>图重放与事件驱动的执行器</span></p>

<details id="chapter-runtime-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>执行图的捕获、实例化与重放</strong><small>规划中</small></summary>
<p class="chapter-points">记录静态调用图 · 缓冲地址、参数和流的绑定 · 动态批次、更新与重新捕获 · 重放失败时的普通执行路径</p>

</details>

<details id="chapter-runtime-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>主机提交与设备端任务推进</strong><small>可参阅</small></summary>
<p class="chapter-points">主机提交与设备端推进 · 信号协议、队列容量和共同进展 · 有等待环的反例 · 取消、异常和在途任务清理</p>

参阅　[设备端通信与计算融合：缓冲、信号与流水](../../notes/compile/triton/irregular/11_device_communication.md)

</details>

<details id="chapter-runtime-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>事件驱动的执行器</strong><small>规划中</small></summary>
<p class="chapter-points">实现提交、通知与回收 · 改变完成次序 · 发现等待环路 · 选择性重放和调度粒度</p>

</details>

<p id="topic-runtime-4" class="outline-topic"><span>集合调用的实际执行</span></p>

<details id="chapter-runtime-10" class="outline-chapter" data-keys="通信运行时">
<summary><span>10</span><strong>从框架到一组参与者</strong><small>规划中</small></summary>
<p class="chapter-points">先写出操作、参与者、顺序与缓冲区 · 检查进程组、设备绑定、数据类型和归约选项 · 对照小规模独立通信与框架调用</p>

</details>

<details id="chapter-runtime-11" class="outline-chapter" data-keys="nccl">
<summary><span>11</span><strong>从 NCCL 请求到设备任务</strong><small>规划中</small></summary>
<p class="chapter-points">选定集合操作，从通信器和调用参数到任务、算法与通道 · 查一次分组提交、内核启动及实际数据路径 · 记录强制选择与默认策略的区别</p>

</details>

<details id="chapter-runtime-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>返回之后谁可以读结果</strong><small>规划中</small></summary>
<p class="chapter-points">调用返回、入队、事件、等待与实际完成 · 在相邻计算流上追读写与复用 · 诊断顺序不一致和进展停滞 · 比较通信局部时间与作业关键路径</p>

</details>

</details>

<details id="course-iree" class="outline-course" data-keys="IREE、异步程序编译">
<summary>IREE 与异步程序编译 <small>· 12 章</small></summary>

输入与分派、设备实现和主机程序、Flow、Stream 资源与时间点、HAL 命令、VM 装载及异步调度优化

<p id="topic-iree-1" class="outline-topic"><span>从输入模型到设备工作</span></p>

<details id="chapter-iree-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>一次完整的本地调用</strong><small>规划中</small></summary>
<p class="chapter-points">固定一个受支持的输入方言、形状和本地目标 · 编译、装载、输入绑定与结果检查 · 分别定位导入失败和设备选择失败</p>

</details>

<details id="chapter-iree-2" class="outline-chapter" data-keys="flow、dispatch">
<summary><span>2</span><strong>Flow 如何划出 Dispatch</strong><small>规划中</small></summary>
<p class="chapter-points">由张量值和多个使用者决定 Dispatch 的输入输出 · 工作量与动态尺寸 · 比较融合和独立分派后的接口</p>

</details>

<details id="chapter-iree-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>分派的工作组、参数与设备入口</strong><small>规划中</small></summary>
<p class="chapter-points">从主机侧的一次调用查找目标入口 · 设备可执行对象与变体 · 工作组数、参数与绑定 · 沿设备侧检查一条实际访问</p>

</details>

<p id="topic-iree-2" class="outline-topic"><span>把时间依赖写进程序</span></p>

<details id="chapter-iree-4" class="outline-chapter" data-keys="stream ir">
<summary><span>4</span><strong>Stream 中的资源、范围与大小</strong><small>规划中</small></summary>
<p class="chapter-points">值与存储的身份 · 资源大小、偏移与范围 · 同一资源的两个子区间 · 形状信息怎样决定字节数</p>

</details>

<details id="chapter-iree-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>让执行顺序显式化</strong><small>规划中</small></summary>
<p class="chapter-points">异步操作的输入输出和完成条件 · 数据依赖、资源冲突与队列约束 · 由偏序列出可重叠的候选任务</p>

</details>

<details id="chapter-iree-6" class="outline-chapter" data-keys="时间点">
<summary><span>6</span><strong>两个读者何时都已结束</strong><small>规划中</small></summary>
<p class="chapter-points">timepoint 的等待与合并 · 两条互不支配的完成路径 · 删除已有顺序保证的等待 · 慢读者引发的覆盖</p>

</details>

<details id="chapter-iree-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>把计划变成分配和传输</strong><small>规划中</small></summary>
<p class="chapter-points">临时资源打包、复用与跨设备传输 · 缩小空间和提前启动的冲突 · 控制流汇合处的回收责任</p>

</details>

<details id="chapter-iree-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>改变一次异步调度</strong><small>规划中</small></summary>
<p class="chapter-points">保留同一计算，分别让两个消费者串行和独立 · 比较事件图、峰值与必要同步 · 在 IR 快照中找到决定形成的位置</p>

</details>

<p id="topic-iree-3" class="outline-topic"><span>从设备命令回到调用者</span></p>

<details id="chapter-iree-9" class="outline-chapter" data-keys="hal">
<summary><span>9</span><strong>HAL 队列上的等待和信号</strong><small>规划中</small></summary>
<p class="chapter-points">HAL 设备、缓冲区与命令缓冲 · 绑定和分派 · 队列提交与 fence · 从设备事件反查来源</p>

</details>

<details id="chapter-iree-10" class="outline-chapter" data-keys="vmfb">
<summary><span>10</span><strong>VM 函数、导入调用与 VMFB</strong><small>规划中</small></summary>
<p class="chapter-points">主机侧 VM 函数与导入调用 · VMFB、可执行代码与常量 · 模块、上下文和运行时驱动 · 返回值与外部所有权</p>

</details>

<details id="chapter-iree-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>换一个执行目标</strong><small>规划中</small></summary>
<p class="chapter-points">在相同输入上比较两种后端的设备实现与主机调度 · 区分支持范围、编译选择与运行时行为 · 记录缺失的设备证据</p>

</details>

<details id="chapter-iree-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>建立和验证一条优化</strong><small>规划中</small></summary>
<p class="chapter-points">用精确范围或传递依赖消去一个多余等待 · 编写拒绝例 · 注入延迟并检查错误复用 · 与保守调度比较峰值和时间</p>

</details>

</details>

<details id="course-heterogeneous-deployment" class="outline-course" data-keys="AOT、异构编译、异构部署、外部代码生成">
<summary>异构编译与部署 <small>· 19 章</small></summary>

独立走通 ONNX Runtime 的分区与执行、TensorRT 的构建与交付、ExecuTorch 的端侧委托、TVM BYOC 的外部代码生成，再研究跨系统集成

<nav class="topic-jumps" aria-label="异构编译与部署的专题"><a href="#topic-heterogeneous-deployment-1">后端能力与子图边界</a><a href="#topic-heterogeneous-deployment-2">异构实现、回退与交付</a><a href="#topic-heterogeneous-deployment-3">哪些子图能交给加速后端</a><a href="#topic-heterogeneous-deployment-4">TensorRT 的构建与交付</a><a href="#topic-heterogeneous-deployment-5">端侧内存预算与后端委托</a><a href="#topic-heterogeneous-deployment-6">一次真正的外部代码生成</a></nav>

<p id="topic-heterogeneous-deployment-1" class="outline-topic"><span>后端能力与子图边界</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>目标支持范围</strong><small>规划中</small></summary>
<p class="chapter-points">类型、形状和布局 · 效果与工作区 · 库接口、复合模式和子图 · 部分支持与拒绝</p>

</details>

<details id="chapter-heterogeneous-deployment-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>子图划分与设备选择</strong><small>规划中</small></summary>
<p class="chapter-points">合法切点 · 复制、格式转换和同步 · 跨区域共享 · 整段、局部与主机执行的比较</p>

</details>

<details id="chapter-heterogeneous-deployment-3" class="outline-chapter" data-keys="byoc">
<summary><span>3</span><strong>TVM BYOC 的标注、提取与外部实现</strong><small>可参阅</small></summary>
<p class="chapter-points">TVM BYOC 的子图边界 · 外部代码生成器 · 符号和运行时模块 · 查验实际执行者</p>

参阅　[自动调度、测量数据库与外部实现](../../notes/compile/tvm/06_implementation_selection.md)

</details>

<details id="chapter-heterogeneous-deployment-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>跨边界交接哪些对象</strong><small>规划中</small></summary>
<p class="chapter-points">函数签名、设备张量和所有权 · 同步与流的约定 · 工作区和形状信息 · 以失败签名区分构建、装载和执行错误</p>

</details>

<p id="topic-heterogeneous-deployment-2" class="outline-topic"><span>异构实现、回退与交付</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>部署引擎与专用实现</strong><small>规划中</small></summary>
<p class="chapter-points">把交付物和运行状态分开 · 输入范围、内存上限与工作区 · 专用实现、插件和宿主保留的条件 · 用一个超出约定的输入区分拒绝与合法回退</p>

</details>

<details id="chapter-heterogeneous-deployment-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>加入一种不受支持的操作</strong><small>规划中</small></summary>
<p class="chapter-points">分解、插件或保留在宿主的三种路径 · 序列化和独立进程恢复 · 跨域切分后丢失的融合与额外复制</p>

</details>

<details id="chapter-heterogeneous-deployment-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>交付、版本与升级</strong><small>规划中</small></summary>
<p class="chapter-points">AOT 和 JIT · 目标相关二进制和兼容范围 · 编译缓存 · 独立进程装载与错误报告</p>

</details>

<details id="chapter-heterogeneous-deployment-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>多目标系统的代价</strong><small>规划中</small></summary>
<p class="chapter-points">扩展第二个后端 · 切分成本和端到端时间 · 不支持输入的正确处理 · 跨版本回归</p>

</details>

<p id="topic-heterogeneous-deployment-3" class="outline-topic"><span>哪些子图能交给加速后端</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-9" class="outline-chapter" data-keys="onnx runtime、execution provider、ort">
<summary><span>9</span><strong>ONNX Runtime 如何为执行提供程序划分子图</strong><small>规划中</small></summary>
<p class="chapter-points">从 ONNX 模型、执行提供程序注册到会话初始化 · 图优化、GetCapability 与候选冲突 · 对照 TVM BYOC 的显式标注、提取和模块返回</p>

</details>

<details id="chapter-heterogeneous-deployment-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>选中区域怎样执行</strong><small>规划中</small></summary>
<p class="chapter-points">单节点内核注册和整段编译的不同处理 · 追分区、编译入口、执行计划、设备副本和输出 · 用一次真实请求辨认实际执行者</p>

</details>

<details id="chapter-heterogeneous-deployment-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>改动一个后端的支持条件</strong><small>规划中</small></summary>
<p class="chapter-points">缩小类型或形状域 · 检查分区碎片与新增复制 · 区分分区时未被接管、会话初始化失败和执行失败 · 对照正确性和端到端时间</p>

</details>

<p id="topic-heterogeneous-deployment-4" class="outline-topic"><span>TensorRT 的构建与交付</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-12" class="outline-chapter" data-keys="tensorrt">
<summary><span>12</span><strong>TensorRT 的动态形状配置与引擎构建</strong><small>规划中</small></summary>
<p class="chapter-points">网络定义、优化配置与动态形状范围 · 候选实现、构建预算、计时记录、工作区与序列化 · 从公开记录判断实际选中了什么</p>

</details>

<details id="chapter-heterogeneous-deployment-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>TensorRT 的反序列化与执行上下文</strong><small>规划中</small></summary>
<p class="chapter-points">新进程反序列化 · 选择配置与执行上下文 · 形状、缓冲、流与完成 · 检验范围边界、插件缺失和不匹配版本</p>

</details>

<details id="chapter-heterogeneous-deployment-14" class="outline-chapter" data-keys="tensorrt ep">
<summary><span>14</span><strong>运行与回退的代价</strong><small>规划中</small></summary>
<p class="chapter-points">比较直接调用和经 TensorRT EP 接入 · 引擎缓存、重建和实际切分 · 加入一项不支持的操作，分别记录替代执行、跨设备复制或明确失败</p>

</details>

<p id="topic-heterogeneous-deployment-5" class="outline-topic"><span>端侧内存预算与后端委托</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-15" class="outline-chapter" data-keys="executorch">
<summary><span>15</span><strong>从 ExecuTorch 导出图到委托区域</strong><small>规划中</small></summary>
<p class="chapter-points">在 ExecuTorch 中追分区器、委托区域和剩余图 · 表示降级与不支持算子 · 核对端侧实际包含哪些实现</p>

</details>

<details id="chapter-heterogeneous-deployment-16" class="outline-chapter" data-keys="端侧编译">
<summary><span>16</span><strong>按符号上界安排空间</strong><small>规划中</small></summary>
<p class="chapter-points">从尺寸范围推导字节上限 · 依据生命周期复用 · 对比样例尺寸、允许上界和按需分配 · 计算超预算及超出范围的后果</p>

</details>

<details id="chapter-heterogeneous-deployment-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>有限资源下交付模型</strong><small>规划中</small></summary>
<p class="chapter-points">固定内存与程序体积限制 · 把委托后端私有工作区和跨边界副本计入总量 · 比较整段委托、局部委托与缩小支持范围</p>

</details>

<p id="topic-heterogeneous-deployment-6" class="outline-topic"><span>一次真正的外部代码生成</span><a href="#course-heterogeneous-deployment">回到课首 ↑</a></p>

<details id="chapter-heterogeneous-deployment-18" class="outline-chapter" data-keys="tvm byoc">
<summary><span>18</span><strong>从 Relax 区域到外部运行时模块</strong><small>规划中</small></summary>
<p class="chapter-points">在 TVM Relax 中对照已注册函数的直接调用与外部代码生成 · 核实编译入口、子图签名、调用符号和模块注册 · 让独立消费者完成一次调用</p>

</details>

<details id="chapter-heterogeneous-deployment-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>接管条件改变之后</strong><small>规划中</small></summary>
<p class="chapter-points">改一个形状条件，让相邻子图分别命中和拒绝 · 查外部生成器确实被调用 · 检查模块缺失、输入输出和后备路径 · 核对额外的布局转换</p>

</details>

</details>

<details id="course-distributed-programs" class="outline-course" data-keys="分布式编译、Sharding、分片、通信生成、SPMD、分布式程序生成、分片传播、MPMD、再分片">
<summary>分布式程序与通信生成 <small>· 13 章</small></summary>

分片代数、约束传播、局部程序与通信推导、控制流、分布式微分、验证、Shardy 与 GSPMD

<p id="topic-distributed-programs-1" class="outline-topic"><span>分片、复制与部分结果</span></p>

<details id="chapter-distributed-programs-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>全局值与局部片段</strong><small>规划中</small></summary>
<p class="chapter-points">设备网格和坐标 · 切分、复制和部分和 · 全局索引到本地下标 · 不均匀分片</p>

</details>

<details id="chapter-distributed-programs-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>分片怎样经过一个操作</strong><small>规划中</small></summary>
<p class="chapter-points">逐点运算和广播 · 转置与重塑 · 矩阵收缩 · 归约与窗口的边界交换</p>

</details>

<details id="chapter-distributed-programs-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>部分结果何时成为全局值</strong><small>规划中</small></summary>
<p class="chapter-points">收缩与归约轴被切开时的局部语义 · 哪些线性操作能推迟合并 · 用非线性与重复偏置检查错误的通信消除</p>

</details>

<p id="topic-distributed-programs-2" class="outline-topic"><span>分片约束的传播</span></p>

<details id="chapter-distributed-programs-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>跨图传播与冲突</strong><small>规划中</small></summary>
<p class="chapter-points">前向和反向传播 · 多消费者 · 控制流与循环 · 布局改变的重分布</p>

</details>

<details id="chapter-distributed-programs-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>传播有多个解时</strong><small>规划中</small></summary>
<p class="chapter-points">前向和逆向约束、未指定维与冲突格 · 多消费者下传播次序的影响 · 可行分片与最低代价选择交给不同算法 · 把每个可行方案交给同一个重分布代价模型比较</p>

</details>

<p id="topic-distributed-programs-3" class="outline-topic"><span>局部程序与通信生成</span></p>

<details id="chapter-distributed-programs-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>生成局部程序</strong><small>规划中</small></summary>
<p class="chapter-points">SPMD 与 MPMD · 参数和结果签名 · 设备编号 · 尾部、掩码与局部形状</p>

</details>

<details id="chapter-distributed-programs-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>从语义推导通信</strong><small>规划中</small></summary>
<p class="chapter-points">从部分和推导 AllReduce · 切片、聚合与 AllGather · 归约与分片怎样合并 · 用 AllToAll 改变切分轴 · 参与者集合和通信次序 · 用局部程序还原全局结果</p>

</details>

<details id="chapter-distributed-programs-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>分支、循环和不均匀切分</strong><small>规划中</small></summary>
<p class="chapter-points">比较填充、变长分片和重分布 · 参与组的程序次序和通信配对 · 让某一设备跳过集合通信的反例</p>

</details>

<p id="topic-distributed-programs-4" class="outline-topic"><span>反向分区与正确性检验</span></p>

<details id="chapter-distributed-programs-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>反向与验证</strong><small>规划中</small></summary>
<p class="chapter-points">集合通信的伴随 · 梯度贡献与副本 · 对照单机参考 · 错误分片和重复归约</p>

</details>

<details id="chapter-distributed-programs-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>分区器的实现与研究</strong><small>规划中</small></summary>
<p class="chapter-points">显式标注与自动补全 · 传播规则和代价驱动选择 · 核对生成的通信 · 传播冲突的最小实例</p>

</details>

<p id="topic-distributed-programs-5" class="outline-topic"><span>分别实现传播和分区</span></p>

<details id="chapter-distributed-programs-11" class="outline-chapter" data-keys="shardy">
<summary><span>11</span><strong>Shardy 中的分片传播与冲突</strong><small>规划中</small></summary>
<p class="chapter-points">用 Shardy 表达网格轴、开放维与已有约束 · 对扇出图手推传播 · 改变冲突约束并检查实际 IR · 传播停止后哪些选择仍然开放</p>

</details>

<details id="chapter-distributed-programs-12" class="outline-chapter" data-keys="gspmd">
<summary><span>12</span><strong>用 GSPMD 推导局部程序</strong><small>规划中</small></summary>
<p class="chapter-points">对照 GSPMD 论文中的分区问题 · 对非整除收缩生成局部下标、填充、切片与通信 · 用局部结果重组出全局结果</p>

</details>

<details id="chapter-distributed-programs-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>追踪一次不同的通信选择</strong><small>规划中</small></summary>
<p class="chapter-points">保持布局约束，分别改变传播策略和分区实现 · 对比实际程序中的重分布与可延迟的归约 · 分清传播损失和代价模型误判</p>

</details>

</details>

<details id="course-collectives" class="outline-course" data-keys="集合通信编译、通信编译、通信算法综合">
<summary>集合通信编译与算法综合 <small>· 12 章</small></summary>

从集合通信规格到局部程序、有限缓冲和验证、MSCCLang、拓扑约束、TACCL、算法综合与执行

<p id="topic-collectives-1" class="outline-topic"><span>通信的结果和执行代价</span></p>

<details id="chapter-collectives-1" class="outline-chapter" data-keys="allreduce">
<summary><span>1</span><strong>给每个贡献编号</strong><small>规划中</small></summary>
<p class="chapter-points">Rank、参与组、逻辑块和副本 · 写出 AllGather、ReduceScatter、AllReduce、AllToAll 的输入与结果所有者 · 变长和空块</p>

</details>

<details id="chapter-collectives-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>从规格构造两种算法</strong><small>规划中</small></summary>
<p class="chapter-points">两阶段归约与收集、树上归并与广播 · 手推每一轮的块来源 · 非二次幂设备数、余块和原地输入</p>

</details>

<details id="chapter-collectives-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>拓扑给出的限制</strong><small>规划中</small></summary>
<p class="chapter-points">方向、容量、启动延迟和端口 · 区分逻辑边与共享物理链路 · 切割与注入下界 · 区分小消息轮次和大消息吞吐</p>

</details>

<p id="topic-collectives-2" class="outline-topic"><span>把块的流动编成局部程序</span></p>

<details id="chapter-collectives-4" class="outline-chapter" data-keys="mscclang">
<summary><span>4</span><strong>从分块语言生成局部程序</strong><small>规划中</small></summary>
<p class="chapter-points">MSCCLang 的块引用、复制与归约 · 展开参与者和轮次 · 从全局算法投影出各设备的工作与依赖</p>

</details>

<details id="chapter-collectives-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>组织传输与计算</strong><small>规划中</small></summary>
<p class="chapter-points">数据就绪与传输匹配 · 多通道排序 · 合并相邻操作 · 边收边归约的前提 · 失序时哪些操作仍可执行</p>

</details>

<details id="chapter-collectives-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>有限缓冲下的进展</strong><small>规划中</small></summary>
<p class="chapter-points">临时槽、复用和确认 · 从最后一次读取确定覆盖时刻 · 环形等待和阻塞发送 · 改变一个通道顺序修复停滞</p>

</details>

<details id="chapter-collectives-7" class="outline-chapter" data-keys="集合通信验证">
<summary><span>7</span><strong>独立检查一份候选</strong><small>规划中</small></summary>
<p class="chapter-points">按块累加各来源出现次数 · 检查重复、遗漏和错误目的地 · 枚举小规模就绪顺序 · 分开检查浮点顺序和终止性</p>

</details>

<p id="topic-collectives-3" class="outline-topic"><span>在给定拓扑上寻找算法</span></p>

<details id="chapter-collectives-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>小拓扑上的集合通信算法综合</strong><small>规划中</small></summary>
<p class="chapter-points">为小拓扑定义状态、合法动作和完成条件 · 对称性与剪枝 · 对照已知算法、下界与最优值</p>

</details>

<details id="chapter-collectives-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>由路由得到可执行时序</strong><small>规划中</small></summary>
<p class="chapter-points">分块与路径变量 · 前驱、端口、共享容量和互斥约束 · 连续流解到离散传输的差距 · 联合与分阶段求解</p>

</details>

<details id="chapter-collectives-10" class="outline-chapter" data-keys="taccl、通信草图">
<summary><span>10</span><strong>用 TACCL 通信草图约束搜索</strong><small>规划中</small></summary>
<p class="chapter-points">TACCL 中的拓扑知识与人为限制 · 哪些候选被排除 · 搜索成本、可扩展性和最优性声明的范围</p>

</details>

<details id="chapter-collectives-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>从合成结果到执行</strong><small>规划中</small></summary>
<p class="chapter-points">调度表、运行接口和缓冲绑定 · 检查生成后的程序 · 与库实现在相同消息、拓扑和并发下比较 · 区分模型时间与计时</p>

</details>

<details id="chapter-collectives-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>当目标变成作业完成时间</strong><small>规划中</small></summary>
<p class="chapter-points">梯度块到达时刻和下一步消费时刻 · 专家交换的流量偏斜 · 与计算争用 · 单独最快的算法何时拖慢训练步</p>

</details>

</details>

<details id="course-auto-parallelism" class="outline-course" data-keys="分布式编译、自动并行、专家并行、流水并行、重分布代价、阶段划分">
<summary>自动并行与分布式执行 <small>· 10 章</small></summary>

混合并行、状态分片、重分布代价、流水阶段划分、Alpa 与策略求解、专家并行、计算与通信联合调度和作业恢复

<p id="topic-auto-parallelism-1" class="outline-topic"><span>给定并行方案怎样执行</span></p>

<details id="chapter-auto-parallelism-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>并行策略的分解</strong><small>规划中</small></summary>
<p class="chapter-points">数据、张量、序列与上下文并行 · 模型和优化器状态的分布 · 混合并行与设备网格</p>

</details>

<details id="chapter-auto-parallelism-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>训练状态和临时聚合</strong><small>规划中</small></summary>
<p class="chapter-points">参数、梯度和优化器状态由谁持有 · 前向前后的聚合与释放 · 下一次更新何时可见 · 比较峰值、重算和重复传输</p>

</details>

<details id="chapter-auto-parallelism-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>流水并行</strong><small>规划中</small></summary>
<p class="chapter-points">层与阶段划分 · 微批与前反向次序 · 空泡和激活峰值 · 不均匀阶段</p>

</details>

<details id="chapter-auto-parallelism-4" class="outline-chapter" data-keys="通信重叠">
<summary><span>4</span><strong>通信与计算重叠</strong><small>规划中</small></summary>
<p class="chapter-points">梯度桶和分块 · 通信最早开始时间 · 资源争用 · 从时间线识别被隐藏的通信</p>

</details>

<details id="chapter-auto-parallelism-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>专家并行</strong><small>可参阅</small></summary>
<p class="chapter-points">从路由得到消息大小 · AllToAll 与局部计算 · 偏斜、容量与热专家复制 · 拓扑感知映射</p>

参阅　[专家并行：Token 交换、负载与通信计算重叠](../../notes/compile/triton/irregular/10_expert_parallelism.md)

</details>

<p id="topic-auto-parallelism-2" class="outline-topic"><span>从策略表示到自动求解</span></p>

<details id="chapter-auto-parallelism-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>算子内的分片候选与重分布代价</strong><small>规划中</small></summary>
<p class="chapter-points">固定设备网格，为每个算子列出输入、输出和部分结果的分片方式 · 由分布式程序与通信生成推出相邻候选所需的通信 · 构造重分布代价矩阵 · 剔除不支持的组合与超出容量的方案</p>

</details>

<details id="chapter-auto-parallelism-7" class="outline-chapter" data-keys="alpa">
<summary><span>7</span><strong>从链上的最优分片到流水阶段划分</strong><small>规划中</small></summary>
<p class="chapter-points">枚举校验与链式动态规划 · 共享结果怎样破坏递推前提 · 用整数规划联立算子选择与边上转换 · 为连续层区间和设备组建立候选表 · 联合确定流水阶段、阶段内分片与微批数 · 对读 Alpa 的算子内与算子间两层选择 · 用分叉后重新合流的反例检查能否独立给每条链选解</p>

</details>

<details id="chapter-auto-parallelism-8" class="outline-chapter" data-keys="计算通信联合调度">
<summary><span>8</span><strong>计算与通信联合调度</strong><small>规划中</small></summary>
<p class="chapter-points">消息分块与合并 · 各块就绪时间和消费者截止时间 · 链路、执行单元与缓冲竞争 · 改变优先级后关键路径是否缩短</p>

</details>

<details id="chapter-auto-parallelism-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>分开选择分片和调度会损失什么</strong><small>规划中</small></summary>
<p class="chapter-points">先分阶段再选阶段内策略 · 全局小图精确解 · 分层搜索截掉的可行解与估价误差分别造成多少损失 · 对突发负载保留容量余量 · 在未见拓扑和路由分布上复查 · 用通信综合的分块代价替换固定通信时间，再解同一计划</p>

</details>

<details id="chapter-auto-parallelism-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>作业级执行与恢复</strong><small>规划中</small></summary>
<p class="chapter-points">进展与超时 · 异常传播 · 分布式检查点 · 改变设备数后的状态重分布</p>

</details>

</details>

<details id="course-inference-systems" class="outline-course" data-keys="推理系统、LLM">
<summary>大模型推理原理 <small>· 51 章</small></summary>

多请求与性能模型、在线调度、混合状态恢复、跨轮依赖、约束生成与投机证明、推理预算　[进入课程](../courses/inference-systems/index.md)

<nav class="topic-jumps" aria-label="大模型推理原理的专题"><a href="#topic-inference-systems-1">自回归生成与推理引擎</a><a href="#topic-inference-systems-2">推理性能模型</a><a href="#topic-inference-systems-3">分页存储与跨请求共享</a><a href="#topic-inference-systems-4">迭代调度与资源竞争</a><a href="#topic-inference-systems-5">长上下文的访问、压缩与状态恢复</a><a href="#topic-inference-systems-6">异步推理的状态管理与正确性</a><a href="#topic-inference-systems-7">采样、搜索与结构化生成</a><a href="#topic-inference-systems-8">投机解码的理论与算法</a><a href="#topic-inference-systems-9">推理时计算扩展与答案质量</a><a href="#topic-inference-systems-10">跨模型的推理分析</a></nav>

<p id="topic-inference-systems-1" class="outline-topic"><span>自回归生成与推理引擎</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>自回归生成与推理请求</strong><small>正文</small></summary>
<p class="chapter-points">文本、编号和请求参数 · 联合概率分解与并行计分 · 模型、执行器和引擎的职责 · 采样与可见文字</p>

- 正文　[从生成请求到第一段可见输出](../../book/courses/inference-systems/requests/first-token.md)
- 正文　[自回归生成与序列计分](../../book/courses/inference-systems/requests/scores.md)

</details>

<details id="chapter-inference-systems-2" class="outline-chapter" data-keys="prefill、decode">
<summary><span>2</span><strong>增量推理与 KV Cache</strong><small>正文</small></summary>
<p class="chapter-points">提示与生成的计算边界 · 已知输入、可读前缀与交付进度 · 前缀复用时的末行预测 · 抢占后的恢复起点</p>

- 正文　[Prefill、Decode 与 KV Cache 的更新](../../book/courses/inference-systems/requests/progress.md)
- 正文　[前缀复用与末位重计算](../../book/courses/inference-systems/requests/replay.md)

</details>

<details id="chapter-inference-systems-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>变长批处理与模型执行</strong><small>正文</small></summary>
<p class="chapter-points">变长分段与因果掩码 · 输出索引与请求归属 · RoPE 位置编号与跨轮缓存 · 按需词表投影与峰值显存</p>

- 正文　[Prefill 与 Decode 的混合批处理](../../book/courses/inference-systems/requests/batch.md)
- 正文　[混合批次的输出索引与请求归属](../../book/courses/inference-systems/requests/routing.md)
- 正文　[RoPE 位置编号与 KV Cache 的跨轮一致性](../../book/courses/inference-systems/requests/positions.md)
- 正文　[按需词表投影与峰值显存优化](../../book/courses/inference-systems/requests/projection.md)

</details>

<details id="chapter-inference-systems-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>请求调度与流式返回</strong><small>正文</small></summary>
<p class="chapter-points">连续批处理与选择性组批 · 推理引擎的请求表和输出队列 · 取消与缓存释放 · TTFT、ITL 与流式交付 · vLLM 的同步执行记录</p>

- 正文　[推理引擎的一轮执行与请求状态更新](../../book/courses/inference-systems/requests/turns.md)
- 正文　[请求取消、输出交付与资源回收](../../book/courses/inference-systems/requests/delivery.md)
- 正文　[流式推理的延迟指标与测量方法](../../book/courses/inference-systems/requests/latency.md)
- 正文　[vLLM 的混批执行与请求生命周期](../../book/courses/inference-systems/requests/vllm.md)

</details>

<p id="topic-inference-systems-2" class="outline-topic"><span>推理性能模型</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>Transformer 的计算量与显存流量</strong><small>正文</small></summary>
<p class="chapter-points">稠密层的参数量与 FLOPs · 因果注意力的三角区域 · 权重、激活与 KV 的读写量 · MoE 的激活参数和驻留参数</p>

- 正文　[Transformer 前向的矩阵计算量](../../book/courses/inference-systems/performance/work.md)
- 正文　[权重、激活与 KV Cache 的显存流量](../../book/courses/inference-systems/performance/traffic.md)

</details>

<details id="chapter-inference-systems-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>批量、上下文长度与 Roofline 模型</strong><small>正文</small></summary>
<p class="chapter-points">批内权重复用 · 历史 KV 流量随长度增长 · 算术强度与机器平衡点 · 理论下界与实测偏差</p>

- 正文　[批量和上下文长度怎样影响解码成本](../../book/courses/inference-systems/performance/batching.md)
- 正文　[用 Roofline 估计推理时间下界](../../book/courses/inference-systems/performance/roofline.md)
- 正文　[Qwen3 连续 KV 前向的验证与计时方法](../../book/courses/inference-systems/performance/forward.md)
- 正文　[解码延迟实测与 CUDA Graph 对照](../../book/courses/inference-systems/performance/timing.md)
- 正文　[相同任务下 Prefill 与 Decode 合批和分开执行的代价](../../book/courses/inference-systems/performance/mixing.md)

</details>

<details id="chapter-inference-systems-7" class="outline-chapter" data-keys="kv cache">
<summary><span>7</span><strong>KV Cache 的容量与并发上限</strong><small>正文</small></summary>
<p class="chapter-points">逐层每位置字节数 · MHA、GQA 与 MLA 的差异 · 工作区峰值与容量边界 · 可驻留与能继续推进的条件</p>

- 正文　[MHA、GQA 与 MLA 的 KV Cache 容量](../../book/courses/inference-systems/performance/state.md)
- 正文　[从模型加载到 KV Cache 的显存预算](../../book/courses/inference-systems/performance/memory.md)
- 正文　[整页分配下的 KV 驻留上限与追加条件](../../book/courses/inference-systems/performance/admission.md)

</details>

<p id="topic-inference-systems-3" class="outline-topic"><span>分页存储与跨请求共享</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-8" class="outline-chapter" data-keys="kv 缓存">
<summary><span>8</span><strong>连续分配与分页 KV Cache</strong><small>正文</small></summary>
<p class="chapter-points">内外部碎片与预留 · 逻辑块、物理页与槽位 · 页池的分配与回收 · 追加写入的提交与撤销</p>

- 正文　[连续分配的外部碎片与 KV 页池](../../book/courses/inference-systems/pages/allocation.md)
- 正文　[KV Cache 的页表映射与页内寻址](../../book/courses/inference-systems/pages/table.md)
- 正文　[KV 页池的分配、写入与提交](../../book/courses/inference-systems/pages/pool.md)

</details>

<details id="chapter-inference-systems-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>PagedAttention 的分页寻址与计算</strong><small>正文</small></summary>
<p class="chapter-points"><b>分页寻址</b>　逻辑位置到物理地址 · 跨块读取与尾页掩码</p>
<p class="chapter-points"><b>分块注意力的等价性</b>　局部最大值与分母 · 跨块归约与数值稳定 · 页次序和位置语义</p>
<p class="chapter-points"><b>GPU 分页执行</b>　先拼接 KV 与按页直接读取 · 页表转换和临时空间</p>

- 正文　[变长批次的页表、尾页与因果掩码](../../book/courses/inference-systems/pages/visible.md)
- 正文　[跨页 softmax 的稳定归约](../../book/courses/inference-systems/pages/merge.md)
- 正文　[FlashInfer 如何按页表读取 KV](../../book/courses/inference-systems/pages/device.md)
- 正文　[收集 KV 与直接按页读取的实测代价](../../book/courses/inference-systems/pages/latency.md)

</details>

<details id="chapter-inference-systems-10" class="outline-chapter" data-keys="radixattention">
<summary><span>10</span><strong>前缀缓存的匹配与复用</strong><small>正文</small></summary>
<p class="chapter-points">模型、适配器与输入身份 · 分块哈希与压缩前缀树 · 最长连续匹配与删除 · 命中后仍需计算的行</p>

- 正文　[跨请求复用 KV 的条件与前缀标识](../../book/courses/inference-systems/pages/identity.md)
- 正文　[前缀索引的查找、分裂与失效](../../book/courses/inference-systems/pages/indexing.md)
- 正文　[整页命中后，哪些输入仍需重算](../../book/courses/inference-systems/pages/reuse.md)

</details>

<details id="chapter-inference-systems-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>分支生成与写时复制</strong><small>正文</small></summary>
<p class="chapter-points">共享尾页的写权限 · 已提交表与临时表的联合计数 · 提交次序、峰值与失败回滚 · 后继查询与分支隔离</p>

- 正文　[分支生成中的共享尾页与写时复制](../../book/courses/inference-systems/pages/fork.md)
- 正文　[多分支写时复制的峰值容量与失败恢复](../../book/courses/inference-systems/pages/ownership.md)
- 正文　[用下一步预测检查分支的 KV 是否被覆盖](../../book/courses/inference-systems/pages/corruption.md)

</details>

<details id="chapter-inference-systems-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>缓存准入、驱逐与多级存储</strong><small>正文</small></summary>
<p class="chapter-points">准入与驱逐的在线规则 · 等代价替换的交换证明 · 加权缺失与离线最优 · 异步预取、重算与在途释放</p>

- 正文　[前缀缓存的准入与驱逐策略](../../book/courses/inference-systems/pages/policy.md)
- 正文　[缓存替换的离线最优与准入的价值](../../book/courses/inference-systems/pages/optimum.md)
- 正文　[从主存取回 KV，还是重新计算前缀](../../book/courses/inference-systems/pages/tiers.md)
- 正文　[请求取消后，KV 页何时可以重新分配](../../book/courses/inference-systems/pages/lifetime.md)

</details>

<p id="topic-inference-systems-4" class="outline-topic"><span>迭代调度与资源竞争</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-13" class="outline-chapter" data-keys="连续批处理">
<summary><span>13</span><strong>静态批处理与连续批处理</strong><small>正文</small></summary>
<p class="chapter-points">静态批次的空槽与晚到工作的时间下界 · 迭代级调度 · 从段长构造变长批次、分页参数与输出索引</p>

- 正文　[静态批处理与连续批处理的执行时间线](../../book/courses/inference-systems/schedule/members.md)
- 正文　[从调度决定构造变长批次与输出索引](../../book/courses/inference-systems/schedule/packing.md)

</details>

<details id="chapter-inference-systems-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>Token 预算与请求准入</strong><small>正文</small></summary>
<p class="chapter-points">计算预算与最大输入段 · 共享尾页与前缀复用 · 物理余量与峰值承诺 · 未知输出长度与超额承诺</p>

- 正文　[一轮能算多少个 token，需再分配几页 KV Cache](../../book/courses/inference-systems/schedule/budgets.md)
- 正文　[请求准入与 KV Cache 预留](../../book/courses/inference-systems/schedule/admit.md)

</details>

<details id="chapter-inference-systems-15" class="outline-chapter" data-keys="分块预填充">
<summary><span>15</span><strong>分块预填充与混合批次</strong><small>正文</small></summary>
<p class="chapter-points">跨块因果掩码与计分 · 分块前后的有效配对 · 由短请求间隔约束选择块长 · 实测延迟与贪心分叉</p>

- 正文　[分块预填充的绝对位置、因果掩码与提示计分](../../book/courses/inference-systems/schedule/chunks.md)
- 正文　[混合批次中，块长怎样影响首个输出与解码停顿](../../book/courses/inference-systems/schedule/mixed.md)
- 正文　[分块预填充实测中的首词延迟与解码停顿](../../book/courses/inference-systems/schedule/interrupt.md)

</details>

<details id="chapter-inference-systems-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>内存压力下的调度与单机推理引擎</strong><small>正文</small></summary>
<p class="chapter-points"><b>抢占、恢复与完成保证</b>　等待、换出与重计算 · 三条请求的页表与交付 · 安全状态与可完成顺序</p>
<p class="chapter-points"><b>单机推理引擎的实现与验证</b>　调度提案、进展保证与活锁 · 真实模型恢复、取消与页复用 · 持续到达下的提案对照与重算代价</p>

- 正文　[KV Cache 不足时的等待、换出与重计算](../../book/courses/inference-systems/schedule/preempt.md)
- 正文　[五页 KV Cache 中的抢占、重算与输出交付](../../book/courses/inference-systems/schedule/five.md)
- 正文　[从暂时缺页到停滞，怎样判断请求能否全部完成](../../book/courses/inference-systems/schedule/safety.md)
- 正文　[单机推理引擎的调度循环与策略接口](../../book/courses/inference-systems/schedule/engine.md)
- 正文　[Qwen3 分页生成中的抢占恢复与逐行核对](../../book/courses/inference-systems/schedule/recovery.md)
- 正文　[流式交付、取消确认与旧页复用](../../book/courses/inference-systems/schedule/cancel.md)
- 正文　[持续到达下的批量、页池压力与重算成本](../../book/courses/inference-systems/schedule/load.md)

</details>

<details id="chapter-inference-systems-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>未知输出长度下的在线调度</strong><small>正文</small></summary>
<p class="chapter-points">完成时间与流式停顿 · FCFS、SJF、SRPT、LAS 与多级反馈队列 · 条件长度与试探价值 · 对抗到达、重启保证与错峰排程</p>

- 正文　[请求的完成时间、总流时间与流式停顿](../../book/courses/inference-systems/online/flow.md)
- 正文　[经典调度算法中的作业长度、已获服务与抢占](../../book/courses/inference-systems/online/classic.md)
- 正文　[剩余生成长度的条件期望与试探价值](../../book/courses/inference-systems/online/length.md)
- 正文　[KV Cache 约束下的在线竞争比下界](../../book/courses/inference-systems/online/arrival.md)
- 正文　[几何分段的总流时间保证与错峰启动](../../book/courses/inference-systems/online/restart.md)

</details>

<details id="chapter-inference-systems-18" class="outline-chapter" data-keys="sglang">
<summary><span>18</span><strong>前缀局部性和租户公平性</strong><small>正文</small></summary>
<p class="chapter-points">虚拟计数与空闲租户回归 · 持续积压的服务差 · 命中与重算的计量 · 局部性、饥饿与截止时间</p>

- 正文　[多租户推理的服务计量与虚拟计数调度](../../book/courses/inference-systems/online/service.md)
- 正文　[持续积压下的 VTC 公平性保证](../../book/courses/inference-systems/online/bound.md)
- 正文　[前缀缓存命中和抢占重算的服务计量](../../book/courses/inference-systems/online/accounting.md)
- 正文　[前缀命中优先、请求老化与截止时间](../../book/courses/inference-systems/online/locality.md)

</details>

<details id="chapter-inference-systems-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>MoE 预填充的按层调度</strong><small>正文</small></summary>
<p class="chapter-points">路由与矩阵形状 · 混批的增量成本 · 按层执行与边界恢复 · 从专家分派到层组划分与停顿约束</p>

- 正文　[MoE 预填充的专家路由、行分组与权重复用](../../book/courses/inference-systems/online/experts.md)
- 正文　[MoE 混批的矩阵形状与预填充增量成本](../../book/courses/inference-systems/online/mixed-cost.md)
- 正文　[按位置分块与按层预填充的执行依赖](../../book/courses/inference-systems/online/layers.md)
- 正文　[按层执行器的暂停、恢复与前缀发布](../../book/courses/inference-systems/online/executor.md)
- 正文　[层组划分的动态规划与首项延迟约束](../../book/courses/inference-systems/online/partition.md)

</details>

<details id="chapter-inference-systems-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>从同一份到达记录比较调度策略</strong><small>正文</small></summary>
<p class="chapter-points"><b>比较与仿真</b>　工作负载、控制变量与独立排程 · 离散事件仿真与可见信息</p>
<p class="chapter-points"><b>预测与检验</b>　执行时间建模 · 轮时校准与未见形状 · 决策分歧 · 逐项停顿和设备实测</p>

- 正文　[推理调度策略的比较方法](../../book/courses/inference-systems/online/reschedule.md)
- 正文　[调度策略的离散事件仿真](../../book/courses/inference-systems/online/simulation.md)
- 正文　[从批次形状到推理迭代的执行时间](../../book/courses/inference-systems/online/timing.md)
- 正文　[轮时模型的校准与泛化验证](../../book/courses/inference-systems/online/calibration.md)
- 正文　[调度仿真的时间误差与决策分歧](../../book/courses/inference-systems/online/divergence.md)
- 正文　[Qwen3 调度实测与仿真结果的检验](../../book/courses/inference-systems/online/comparison.md)

</details>

<p id="topic-inference-systems-5" class="outline-topic"><span>长上下文的访问、压缩与状态恢复</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>KV 量化与注意力误差传播</strong><small>正文</small></summary>
<p class="chapter-points">键误差怎样改变相对分数 · 值误差的加权传播 · 分组尺度与近期高精度区 · 容量收益和长序列质量</p>

- 正文　[KV 量化如何改变注意力分布和输出](../../book/courses/inference-systems/state/error.md)
- 正文　[KV 分组量化的尺度、整数打包与高精度尾部](../../book/courses/inference-systems/state/groups.md)
- 正文　[同位宽、同容量和同等误差要求下的 KV 量化比较](../../book/courses/inference-systems/state/budget.md)
- 正文　[一次键读取误差怎样进入后续位置的 KV Cache](../../book/courses/inference-systems/state/pulse.md)

</details>

<details id="chapter-inference-systems-22" class="outline-chapter" data-keys="">
<summary><span>22</span><strong>历史淘汰与按查询选择 KV 页</strong><small>正文</small></summary>
<p class="chapter-points">丢弃、保留与按需读 · 页内键的坐标界 · 选择代价和漏掉的概率质量 · 固定后续输入的误差比较</p>

- 正文　[按查询选择 KV 页与页内键的点积上界](../../book/courses/inference-systems/state/bounds.md)
- 正文　[遗漏的注意力概率质量与输出误差上界](../../book/courses/inference-systems/state/mass.md)
- 正文　[按需读取、永久淘汰与 KV 页索引的开销](../../book/courses/inference-systems/state/access.md)
- 正文　[LongBench 段落检索中的固定输入与自由生成](../../book/courses/inference-systems/state/retrieval.md)
- 正文　[Qwen3 长历史的缓存驻留、显存峰值与解码时间](../../book/courses/inference-systems/state/cost.md)

</details>

<details id="chapter-inference-systems-23" class="outline-chapter" data-keys="mla">
<summary><span>23</span><strong>MLA 的潜向量缓存与两阶段计算</strong><small>正文</small></summary>
<p class="chapter-points">低秩投影与位置分量 · 解压和权重吸收的等式 · 预填充和解码的不同中间量 · KV 字节与实际读放大</p>

- 正文　[MLA 解码如何用一份缓存提供键和值](../../book/courses/inference-systems/state/absorption.md)
- 正文　[分块预填充如何合并旧历史与新输入](../../book/courses/inference-systems/state/split.md)
- 正文　[MLA 预填充与解码的计算量和重复读取](../../book/courses/inference-systems/state/tiling.md)

</details>

<details id="chapter-inference-systems-24" class="outline-chapter" data-keys="">
<summary><span>24</span><strong>滑动窗口与跨层共享的重放范围</strong><small>正文</small></summary>
<p class="chapter-points">局部感受野怎样跨层扩张 · 已保存的中间表示 · 共享源层和截断边界 · 反向追踪仍需重放的行</p>

- 正文　[重算末行与恢复滑动窗口需要哪些输入](../../book/courses/inference-systems/recovery/targets.md)
- 正文　[跨层共享时，怎样确定每一份 KV 的保留范围](../../book/courses/inference-systems/recovery/sources.md)
- 正文　[滑动窗口缓存支持哪些前缀恢复位置](../../book/courses/inference-systems/recovery/intervals.md)

</details>

<details id="chapter-inference-systems-25" class="outline-chapter" data-keys="">
<summary><span>25</span><strong>递推快照与未完成的压缩组</strong><small>正文</small></summary>
<p class="chapter-points">可寻址历史和递推状态 · 短卷积、部分组与边界索引 · 快照恢复所需的输入 · 错用更新状态的反例</p>

- 正文　[递推状态的续算、回退与末行读出](../../book/courses/inference-systems/recovery/state.md)
- 正文　[短卷积、未满压缩组与快照的完整性](../../book/courses/inference-systems/recovery/partial.md)
- 正文　[Qwen3.5 快照恢复实验与首个错误层的定位](../../book/courses/inference-systems/recovery/probe.md)

</details>

<details id="chapter-inference-systems-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>混合模型的共同恢复点</strong><small>正文</small></summary>
<p class="chapter-points">各层可继续的位置集合 · 页对齐与最长交集 · 候选缩短的终止性和最优性 · 直接命中和重放后恢复</p>

- 正文　[混合模型为何需要共同恢复点](../../book/courses/inference-systems/recovery/common.md)
- 正文　[用前驱查询寻找最大的共同恢复点](../../book/courses/inference-systems/recovery/meet.md)
- 正文　[vLLM 的混合缓存查找与命中后的精确重放](../../book/courses/inference-systems/recovery/lookup.md)

</details>

<details id="chapter-inference-systems-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>有限容量下的快照放置</strong><small>正文</small></summary>
<p class="chapter-points"><b>从成本到最优算法</b>　匹配深度与区间代价 · 动态规划和最优位置回溯 · 单调凸包加速</p>
<p class="chapter-points"><b>哪些假设会改变结果</b>　末位分数与可用起点 · 负载漂移、在线准入与驱逐 · 精确恢复与近似后缀重放</p>

- 正文　[快照放置的成本模型与等距放置的最优条件](../../book/courses/inference-systems/recovery/placement.md)
- 正文　[用区间动态规划求最小重放量并回溯快照位置](../../book/courses/inference-systems/recovery/dp.md)
- 正文　[用单调凸包将快照放置算法加速到 O(kn)](../../book/courses/inference-systems/recovery/hull.md)
- 正文　[末行分数如何改变快照的最优位置](../../book/courses/inference-systems/recovery/output.md)
- 正文　[前缀匹配分布的变化与快照准入、驱逐策略](../../book/courses/inference-systems/recovery/drift.md)
- 正文　[按重放行数和按实测时间放置快照](../../book/courses/inference-systems/recovery/time.md)
- 正文　[从截断误差到 SuffixReplay 的分组重放](../../book/courses/inference-systems/recovery/suffix.md)
- 正文　[Qwen3.5 后缀重放的状态误差与预测质量](../../book/courses/inference-systems/recovery/anchors.md)

</details>

<p id="topic-inference-systems-6" class="outline-topic"><span>异步推理的状态管理与正确性</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>异步调度的依赖与占位输入</strong><small>正文</small></summary>
<p class="chapter-points">宿主准备与设备执行的偏序 · 已知形状和未知编号 · 依赖上一轮的掩码 · 最早可启动的工作</p>

- 正文　[异步调度能提前到哪一步](../../book/courses/inference-systems/inflight/dependencies.md)
- 正文　[占位输入如何取得上一批的采样结果](../../book/courses/inference-systems/inflight/placeholder.md)

</details>

<details id="chapter-inference-systems-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>取消、迟到写入与安全回收</strong><small>正文</small></summary>
<p class="chapter-points">请求世代和批次快照 · 逻辑撤销与物理排空 · 最后读者和晚到写入 · 错误复用的最短事件序列</p>

- 正文　[取消请求后，谁还持有缓存页](../../book/courses/inference-systems/inflight/cancel.md)
- 正文　[迟到写入与缓存页的安全回收](../../book/courses/inference-systems/inflight/orders.md)
- 正文　[用两条 CUDA 流复现取消后的 KV 覆盖](../../book/courses/inference-systems/inflight/streams.md)

</details>

<details id="chapter-inference-systems-30" class="outline-chapter" data-keys="批次不变性">
<summary><span>30</span><strong>批次不变性与随机采样的复现</strong><small>正文</small></summary>
<p class="chapter-points">固定输入和自由生成 · 行号、随机数流与归约次序 · 逐位一致、数值接近与同分布 · 训练端重算对照</p>

- 正文　[批次不变性与浮点计算次序](../../book/courses/inference-systems/inflight/invariance.md)
- 正文　[随机数流怎样跟随请求与生成位置](../../book/courses/inference-systems/inflight/draws.md)
- 正文　[从首次采样分叉到训练端的对数概率重算](../../book/courses/inference-systems/inflight/replay.md)

</details>

<details id="chapter-inference-systems-31" class="outline-chapter" data-keys="">
<summary><span>31</span><strong>如何验证推理结果与缓存状态</strong><small>正文</small></summary>
<p class="chapter-points">逐行重算与首个分歧 · 可见范围和写入历史 · 乱序、分叉和回退 · 仅看末词或缓存会遗漏什么</p>

- 正文　[逐行分数、缓存内容与后继查询能发现哪些错误](../../book/courses/inference-systems/inflight/observations.md)
- 正文　[从事件记录验证请求交付与页的安全交接](../../book/courses/inference-systems/inflight/audit.md)

</details>

<p id="topic-inference-systems-7" class="outline-topic"><span>采样、搜索与结构化生成</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-32" class="outline-chapter" data-keys="">
<summary><span>32</span><strong>采样分布与随机数流</strong><small>正文</small></summary>
<p class="chapter-points">温度与截断的次序 · Top-k、Top-p 和归一化 · 截断边界与数值稳定性 · 请求独立推进与分支随机源 · 有限样本的分布检验</p>

- 正文　[温度、Top-k 与 Top-p 如何共同决定采样分布](../../book/courses/inference-systems/decoding/filters.md)
- 正文　[Top-p 截断如何放大数值误差](../../book/courses/inference-systems/decoding/sensitivity.md)
- 正文　[自回归采样的分布检验与分支独立性](../../book/courses/inference-systems/decoding/testing.md)

</details>

<details id="chapter-inference-systems-33" class="outline-chapter" data-keys="">
<summary><span>33</span><strong>束搜索 Beam Search 与分支管理</strong><small>正文</small></summary>
<p class="chapter-points">累积对数概率与贪心反例 · 同一父节点的两个孩子与缓存重排 · 长度偏置、返回数量和停止条件 · 共享前缀的实际开销</p>

- 正文　[束搜索的路径分数与候选剪枝](../../book/courses/inference-systems/decoding/beam.md)
- 正文　[束搜索的长度归一化与提前停止条件](../../book/courses/inference-systems/decoding/stopping.md)
- 正文　[束搜索的父行重排与 KV 尾页复制](../../book/courses/inference-systems/decoding/branches.md)

</details>

<details id="chapter-inference-systems-34" class="outline-chapter" data-keys="结构化输出">
<summary><span>34</span><strong>从合法字符串到可行的词元</strong><small>正文</small></summary>
<p class="chapter-points">字节、字符与词元边界 · 正则语言与自动机 · 词表树和后继集合 · EOS 与无合法后继</p>

- 正文　[字节自动机与有长度限制的词元掩码](../../book/courses/inference-systems/decoding/automaton.md)
- 正文　[受长度限制的 JSON 生成与词元路径选择](../../book/courses/inference-systems/decoding/fields.md)

</details>

<details id="chapter-inference-systems-35" class="outline-chapter" data-keys="">
<summary><span>35</span><strong>上下文无关文法的增量解析</strong><small>正文</small></summary>
<p class="chapter-points">栈与可继续的前缀 · 产生式、返回位置与空转移 · 跨规则词元 · 公共前缀、回退和分支 · 掩码缓存和语法状态同步</p>

- 正文　[嵌套结构的增量解析与多条候选栈](../../book/courses/inference-systems/decoding/stack.md)
- 正文　[从产生式到增量解析器的调用栈](../../book/courses/inference-systems/decoding/parser.md)
- 正文　[语法掩码的缓存、回退与分支同步](../../book/courses/inference-systems/decoding/masks.md)

</details>

<details id="chapter-inference-systems-36" class="outline-chapter" data-keys="">
<summary><span>36</span><strong>局部掩码与整句条件分布</strong><small>正文</small></summary>
<p class="chapter-points">合法后缀概率 · 条件转移的推导 · 局部重归一化的偏差 · 有界长度下的路径计数与概率求和</p>

- 正文　[局部掩码与整句条件分布的差别](../../book/courses/inference-systems/decoding/condition.md)
- 正文　[Qwen3 生成同一文本的多条路径与终止概率](../../book/courses/inference-systems/decoding/paths.md)
- 正文　[同一段 JSON 的词元路径数与生成概率](../../book/courses/inference-systems/decoding/spellings.md)

</details>

<p id="topic-inference-systems-8" class="outline-topic"><span>投机解码的理论与算法</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-37" class="outline-chapter" data-keys="投机解码">
<summary><span>37</span><strong>投机采样的接受概率与正确性</strong><small>正文</small></summary>
<p class="chapter-points"><b>单步投机采样</b>　目标分布与提议分布 · 重合概率质量和接受概率 · 直接重抽的偏差与残差分布</p>
<p class="chapter-points"><b>从单个词到整条序列</b>　支持集不交与分布相同 · 固定已提交前缀的条件分布 · 序列概率的链式证明</p>

- 正文　[投机采样的接受概率与残差分布](../../book/courses/inference-systems/speculation/overlap.md)
- 正文　[投机采样为何能保持整条序列的分布](../../book/courses/inference-systems/speculation/sequence.md)

</details>

<details id="chapter-inference-systems-38" class="outline-chapter" data-keys="">
<summary><span>38</span><strong>多步投机解码与并行验证</strong><small>正文</small></summary>
<p class="chapter-points">候选序列与目标行的错位 · 首次拒绝和替代词 · 全接受后的额外采样 · EOS 与长度上限</p>

- 正文　[并行验证中，哪一行预测哪个草稿词元](../../book/courses/inference-systems/speculation/rows.md)
- 正文　[投机验证器怎样使用提议概率和目标分数](../../book/courses/inference-systems/speculation/sampling.md)

</details>

<details id="chapter-inference-systems-39" class="outline-chapter" data-keys="">
<summary><span>39</span><strong>投机解码的状态提交与回退</strong><small>正文</small></summary>
<p class="chapter-points">已计算、已验证和已交付的位置 · 无效 KV 的释放 · 混合模型的回退与重放 · 贪心比较与分布检验</p>

- 正文　[一次验证结束后，KV Cache 应该保留到哪里](../../book/courses/inference-systems/speculation/commit.md)
- 正文　[投机验证的分页提交、取消与异常恢复](../../book/courses/inference-systems/speculation/session.md)
- 正文　[混合注意力模型怎样撤销错误草稿](../../book/courses/inference-systems/speculation/hybrid.md)

</details>

<details id="chapter-inference-systems-40" class="outline-chapter" data-keys="">
<summary><span>40</span><strong>树形投机解码与验证掩码</strong><small>正文</small></summary>
<p class="chapter-points">共享祖先和候选分支 · 树形注意力与位置编号 · 候选选择和校正规则 · 路径提交与旁支释放</p>

- 正文　[树形注意力如何并行验证互斥的候选分支](../../book/courses/inference-systems/speculation/mask.md)
- 正文　[树上如何选路，不放回的候选怎样校正](../../book/courses/inference-systems/speculation/siblings.md)

</details>

<details id="chapter-inference-systems-41" class="outline-chapter" data-keys="">
<summary><span>41</span><strong>独立草稿、自投机与异构词表</strong><small>正文</small></summary>
<p class="chapter-points">小模型的提议分布 · 早退与层跳过 · 不同分词下的字符串对齐 · 支持集、验证单位与保证范围</p>

- 正文　[独立草稿模型、历史匹配与自投机早退](../../book/courses/inference-systems/speculation/draft.md)
- 正文　[异构词表下的文本对齐与提议概率](../../book/courses/inference-systems/speculation/tokens.md)

</details>

<details id="chapter-inference-systems-42" class="outline-chapter" data-keys="">
<summary><span>42</span><strong>Medusa、EAGLE 与多词元预测</strong><small>正文</small></summary>
<p class="chapter-points">多头候选与组合 · 特征预测和条件信息 · MTP 的训练目标与实际草稿 · DSpark 多层条件与并行草稿的 Markov 修正 · 候选分数和校正规则的区别</p>

- 正文　[Medusa 多头预测与 EAGLE 的特征自回归](../../book/courses/inference-systems/speculation/heads.md)
- 正文　[从串接 MTP 到 DSpark 的并行草稿与 Markov 修正](../../book/courses/inference-systems/speculation/mtp.md)

</details>

<details id="chapter-inference-systems-43" class="outline-chapter" data-keys="">
<summary><span>43</span><strong>动态候选树的构造与剪枝</strong><small>正文</small></summary>
<p class="chapter-points">目标路径的覆盖长度 · 候选覆盖与投机接受 · 闭合的祖先集合 · 固定行预算的扩展策略 · 校准误差与树形验证开销</p>

- 正文　[固定验证行数时，怎样剪出覆盖更长的候选树](../../book/courses/inference-systems/speculation/coverage.md)
- 正文　[候选覆盖率、投机接受率与整块验证](../../book/courses/inference-systems/speculation/coupling.md)

</details>

<details id="chapter-inference-systems-44" class="outline-chapter" data-keys="">
<summary><span>44</span><strong>投机解码的有效进度与加速边界</strong><small>正文</small></summary>
<p class="chapter-points">从接受长度到实际提交数 · 由条件接受率求尾概率和 · 补抽与提前结束 · 草稿、验证和回退耗时 · 并行资源与串行关键路径</p>

- 正文　[从条件接受率推导每轮进度和加速条件](../../book/courses/inference-systems/speculation/progress.md)
- 正文　[Qwen3 双模型投机解码的起草成本与加速条件](../../book/courses/inference-systems/speculation/device.md)
- 正文　[Qwen3 混批解码的首处分歧与分阶段重放](../../book/courses/inference-systems/speculation/prefix.md)

</details>

<details id="chapter-inference-systems-45" class="outline-chapter" data-keys="">
<summary><span>45</span><strong>多请求的动态验证预算</strong><small>正文</small></summary>
<p class="chapter-points">DSpark 置信度与动态验证长度 · 条件通过率与边际收益 · 等行成本下的交换论证 · 临时页与行数的联合约束 · 变成本和分桶下的反例 · 新请求、同分与预算校准</p>

- 正文　[多请求怎样分配验证行，什么时候应该换一个执行档位](../../book/courses/inference-systems/speculation/allocation.md)
- 正文　[投机解码如何同时分配验证行与 KV 缓存页](../../book/courses/inference-systems/speculation/joint.md)
- 正文　[动态验证长度与投机采样的选择偏差](../../book/courses/inference-systems/speculation/adaptive.md)
- 正文　[DeepInfer 如何确定整批预算并分给各条请求](../../book/courses/inference-systems/speculation/deepinfer.md)

</details>

<p id="topic-inference-systems-9" class="outline-topic"><span>推理时计算扩展与答案质量</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-46" class="outline-chapter" data-keys="best-of-n">
<summary><span>46</span><strong>多次采样与 Best-of-N 的收益</strong><small>正文</small></summary>
<p class="chapter-points">至少一个正确答案的概率 · 相关候选与重复样本 · 知道答案和实际选中答案 · 边际收益</p>

- 正文　[从单次正确率推导多次采样的覆盖率与 pass@k](../../book/courses/inference-systems/quality/hit.md)
- 正文　[Best-of-N、答案投票与验证器的高分错误](../../book/courses/inference-systems/quality/rank.md)
- 正文　[Qwen3 多次采样实测，温度和选择规则分别改变了什么](../../book/courses/inference-systems/quality/samples.md)

</details>

<details id="chapter-inference-systems-47" class="outline-chapter" data-keys="">
<summary><span>47</span><strong>过程验证、前缀估值与树搜索</strong><small>正文</small></summary>
<p class="chapter-points">结果和过程分数 · 分支扩展与剪枝 · 共享历史的存储成本 · 局面估值与多步搜索 · 验证器失准与最优采样次数 · 序列分布误差与答案覆盖率</p>

- 正文　[结果验证器、过程奖励与前缀的续写价值](../../book/courses/inference-systems/quality/verifiers.md)
- 正文　[树搜索在哪一步剪掉了正确答案](../../book/courses/inference-systems/quality/beam.md)
- 正文　[束搜索的 KV 共享、尾页复制与扩展成本](../../book/courses/inference-systems/quality/storage.md)
- 正文　[过程评分如何改变多步推理的搜索路径](../../book/courses/inference-systems/quality/process.md)
- 正文　[从完整概率树推导 Best-of-N 的最优采样次数](../../book/courses/inference-systems/quality/odds.md)
- 正文　[从单步概率误差到整条序列的总变差与答案覆盖率](../../book/courses/inference-systems/quality/drift.md)

</details>

<details id="chapter-inference-systems-48" class="outline-chapter" data-keys="">
<summary><span>48</span><strong>动态计算分配与停止决策</strong><small>正文</small></summary>
<p class="chapter-points">难度信息从哪里来 · 追加一次计算的条件价值 · 早停、超时与预算泄漏 · 留出集上的质量成本曲线</p>

- 正文　[给定总预算，多道题怎样分配尝试次数](../../book/courses/inference-systems/quality/budget.md)
- 正文　[从当前答案估计追加一次的价值与停止条件](../../book/courses/inference-systems/quality/stopping.md)
- 正文　[在留出题上比较固定次数、置信早停与动态追加](../../book/courses/inference-systems/quality/holdout.md)
- 正文　[截止前能交付几份正确答案，取决于何时允许停止](../../book/courses/inference-systems/quality/deadline.md)

</details>

<details id="chapter-inference-systems-49" class="outline-chapter" data-keys="">
<summary><span>49</span><strong>多轮工具调用与暂停恢复</strong><small>正文</small></summary>
<p class="chapter-points">任务图和请求树 · 工具等待与缓存保留 · 恢复时重新分词和权限变化 · 分支取消与任务完成</p>

- 正文　[多轮工具调用的任务图、请求树与完成条件](../../book/courses/inference-systems/quality/tasks.md)
- 正文　[工具结果插入对话后，KV Cache 能复用到哪个词元](../../book/courses/inference-systems/quality/boundary.md)
- 正文　[等待工具时保留还是释放 KV，如何计算实际代价](../../book/courses/inference-systems/quality/resume.md)
- 正文　[模型可以重算，怎样避免工具副作用重复执行](../../book/courses/inference-systems/quality/receipts.md)

</details>

<p id="topic-inference-systems-10" class="outline-topic"><span>跨模型的推理分析</span><a href="#course-inference-systems">回到课首 ↑</a></p>

<details id="chapter-inference-systems-50" class="outline-chapter" data-keys="">
<summary><span>50</span><strong>从模型配置预测推理瓶颈</strong><small>正文</small></summary>
<p class="chapter-points">相同解码行数与不同历史长度 · 稠密、混合与专家模型的工作量 · 容量约束与单步时间估计 · 预测失效的第一项假设</p>

- 正文　[只看模型配置，能预测一次解码的哪些成本](../../book/courses/inference-systems/transfer/case.md)
- 正文　[从 GQA 解码的矩阵形状估算显存、算量和单步时间](../../book/courses/inference-systems/transfer/capacity.md)
- 正文　[用 SmolLM2 实测检验解码时间预测](../../book/courses/inference-systems/transfer/measure.md)
- 正文　[拆分注意力批次后，为什么贪心解码换了一个词元](../../book/courses/inference-systems/transfer/split.md)
- 正文　[混合专家模型的状态、激活参数与权重换入量](../../book/courses/inference-systems/transfer/routing.md)

</details>

<details id="chapter-inference-systems-51" class="outline-chapter" data-keys="">
<summary><span>51</span><strong>生成、嵌入与多模态推理的边界</strong><small>正文</small></summary>
<p class="chapter-points">编码与批量嵌入的完成条件 · 图像编码与跨模态状态 · 固定迭代和逐词生成 · 跨任务的有效工作量与交付单位</p>

- 正文　[批量嵌入怎样计算、复用和交付文档向量](../../book/courses/inference-systems/transfer/embedding.md)
- 正文　[视觉特征缓存能省去哪些计算，怎样验证命中正确](../../book/courses/inference-systems/transfer/vision.md)
- 正文　[固定步数去噪与逐词生成，增加一步各改变了什么](../../book/courses/inference-systems/transfer/denoise.md)
- 正文　[文本、向量和去噪请求怎样比较按时交付量](../../book/courses/inference-systems/transfer/delivery.md)

</details>

</details>

<details id="course-vllm" class="outline-course" data-keys="推理引擎">
<summary>vLLM 推理引擎与编译实现 <small>· 58 章</small></summary>

从 V1 请求到编译与重放，异步执行、混合缓存、投机验证、专家并行和换权，源码修改与回归　[进入课程](../courses/vllm/index.md)

<nav class="topic-jumps" aria-label="vLLM 推理引擎与编译实现的专题"><a href="#topic-vllm-1">请求入口、进程通信与流式返回</a><a href="#topic-vllm-2">调度进度与 KV 页的生存期</a><a href="#topic-vllm-3">Model Runner V2 的批次构造、模型前向与采样</a><a href="#topic-vllm-4">异步调度、迟到结果与取消</a><a href="#topic-vllm-5">vLLM 编译后端、产物复用与 CUDA Graph 分派</a><a href="#topic-vllm-6">混合模型的缓存管理与状态恢复</a><a href="#topic-vllm-7">结构化生成与投机解码</a><a href="#topic-vllm-8">引擎修改、性能诊断与服务回归</a><a href="#topic-vllm-9">模型接入、池化、多模态与参数适配</a><a href="#topic-vllm-10">多进程执行器与分布式推理</a><a href="#topic-vllm-11">MoE 专家通信与负载均衡</a><a href="#topic-vllm-12">缓存卸载、预填充与解码分离、跨设备交接</a><a href="#topic-vllm-13">Rollout 采样、显存复用与权重更新</a><a href="#topic-vllm-14">后端扩展、异构平台与跨引擎评估</a></nav>

<p id="topic-vllm-1" class="outline-topic"><span>请求入口、进程通信与流式返回</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-1" class="outline-chapter" data-keys="vllm">
<summary><span>1</span><strong>一次生成请求从提交到结束</strong><small>正文</small></summary>
<p class="chapter-points">离线生成与服务请求的共同路径 · 一次提交为何需要多次模型前向 · 第二次输入从哪里来 · 从引擎核心到请求级返回</p>

- 正文　[一次生成请求经过哪些 vLLM 组件](../../book/courses/vllm/entry/engine.md)
- 正文　[生成的词元怎样成为下一次前向的输入](../../book/courses/vllm/entry/decode.md)
- 正文　[EngineCore.step 如何执行一批工作并返回结果](../../book/courses/vllm/entry/step.md)

</details>

<details id="chapter-vllm-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>引擎启动、模型装载与显存预算</strong><small>正文</small></summary>
<p class="chapter-points">EngineArgs 与生效配置 · 平台选择与进程启动 · 模型注册、权重装载与预热 · 自动测算和显式指定 KV 容量</p>

- 正文　[从 EngineArgs 到可接收请求的引擎](../../book/courses/vllm/entry/startup.md)
- 正文　[模型注册与权重装载，三份投影怎样进入一个参数](../../book/courses/vllm/entry/weights.md)
- 正文　[显式 KV 预算如何换算成可分配的缓存块](../../book/courses/vllm/entry/blocks.md)
- 正文　[自动显存测算与预热后的 KV 容量](../../book/courses/vllm/entry/sizing.md)

</details>

<details id="chapter-vllm-3" class="outline-chapter" data-keys="enginecore">
<summary><span>3</span><strong>请求编号、跨进程通信与结果队列</strong><small>正文</small></summary>
<p class="chapter-points">输入处理与父子请求 · 内外请求编号的转换 · 同进程调用与 SyncMPClient 的消息往返 · 谁决定何时推进下一批</p>

- 正文　[文本续写和聊天消息怎样变成引擎输入](../../book/courses/vllm/entry/render.md)
- 正文　[一次请求生成多份结果，父子编号怎样对应](../../book/courses/vllm/entry/identity.md)
- 正文　[从同进程调用到跨进程消息，谁在驱动引擎](../../book/courses/vllm/entry/ipc.md)
- 正文　[进程边界与异步调度怎样改变请求分批](../../book/courses/vllm/entry/advance.md)

</details>

<details id="chapter-vllm-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>异步生成、增量文本与客户端取消</strong><small>正文</small></summary>
<p class="chapter-points">AsyncLLM 与每条请求的输出队列 · 累计返回、增量返回与停止串缓冲 · 生成器关闭、HTTP 断连与撤销传播 · 同名新请求的隔离</p>

- 正文　[AsyncLLM 如何把一批输出交给各自的异步生成器](../../book/courses/vllm/entry/collector.md)
- 正文　[停止字符串跨越词元时，哪些文字可以立即发送](../../book/courses/vllm/entry/stop.md)
- 正文　[怎样从 HTTP 事件判断流式响应是否中断](../../book/courses/vllm/entry/http.md)
- 正文　[取消在途请求后，迟到的结果怎样与重试隔离](../../book/courses/vllm/entry/abort.md)
- 阶段实践一　[判断一条续写在哪一步停止交付](../../book/courses/vllm/entry/practice.md)

</details>

<p id="topic-vllm-2" class="outline-topic"><span>调度进度与 KV 页的生存期</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-5" class="outline-chapter" data-keys="分块预填充">
<summary><span>5</span><strong>调度器如何分配每轮计算预算</strong><small>正文</small></summary>
<p class="chapter-points">Request 中的目标长度与计算进度 · 等待队列与运行队列 · 连续批处理与分块预填充 · SchedulerOutput 中的新请求和增量更新</p>

- 正文　[Request 的长度与计算进度怎样决定下一次输入](../../book/courses/vllm/schedule/progress.md)
- 正文　[连续批处理怎样分配解码行与分块预填充](../../book/courses/vllm/schedule/chunk.md)
- 正文　[SchedulerOutput 怎样描述新请求、增量和结束](../../book/courses/vllm/schedule/decision.md)

</details>

<details id="chapter-vllm-6" class="outline-chapter" data-keys="kv cache manager、pagedattention">
<summary><span>6</span><strong>逻辑块、物理页与空闲队列</strong><small>正文</small></summary>
<p class="chapter-points">从层规格推算一页的字节数 · KV Cache Manager 与各组的块表 · 追加、引用计数与空闲队列 · PagedAttention 的地址来源</p>

- 正文　[从逻辑位置到 KV 写入槽，块表怎样参与寻址](../../book/courses/vllm/schedule/address.md)
- 正文　[引用计数、空闲队列与 KV 页的释放](../../book/courses/vllm/schedule/pool.md)
- 正文　[命中页也占容量，KVCacheManager 怎样判断能否入批](../../book/courses/vllm/schedule/admission.md)

</details>

<details id="chapter-vllm-7" class="outline-chapter" data-keys="前缀缓存">
<summary><span>7</span><strong>前缀缓存的身份、查找与驱逐</strong><small>正文</small></summary>
<p class="chapter-points">链式块哈希与语义身份 · 缓存隔离、附加键和整块对齐 · 释放后仍可命中的页 · 重新引用与覆盖驱逐</p>

- 正文　[前缀缓存的键为何要包含前一块的身份](../../book/courses/vllm/schedule/identity.md)
- 正文　[整页命中为何仍要重算最后一块](../../book/courses/vllm/schedule/lookup.md)
- 正文　[释放、驱逐与覆盖如何改变可复用的前缀](../../book/courses/vllm/schedule/eviction.md)

</details>

<details id="chapter-vllm-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>提示词分数怎样限制前缀复用</strong><small>正文</small></summary>
<p class="chapter-points">从目标 token 倒推所需行 · 提示计分区间与读取上限 · 排序探测和实际复用的差值 · 投影行与交付分数的核对</p>

- 正文　[提示词对数概率需要哪一行隐藏状态](../../book/courses/vllm/schedule/scoring.md)
- 正文　[分块计分时，投影的行数与返回的分数为何不同](../../book/courses/vllm/schedule/projection.md)
- 正文　[等待队列按缓存排序，为什么会先选工作量更大的请求](../../book/courses/vllm/schedule/window.md)

</details>

<details id="chapter-vllm-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>显存压力下的抢占、重算与重新准入</strong><small>正文</small></summary>
<p class="chapter-points">并发预算足够时为何仍会缺页 · 抢占、释放与重新查找 · 余量与恢复代价 · 从调度决定追到块池和前端统计</p>

- 正文　[运行中的请求为什么会被抢占](../../book/courses/vllm/schedule/preempt.md)
- 正文　[抢占后重新准入，进度为零为何只需执行一行](../../book/courses/vllm/schedule/resume.md)
- 正文　[优先级改变驱逐顺序，怎样预测抢占后的重算量](../../book/courses/vllm/schedule/priority.md)
- 正文　[多一页、留出余量和检查完整提示，分别能避免哪种抢占](../../book/courses/vllm/schedule/reserve.md)
- 阶段实践二　[预测一条被中断的续写怎样恢复](../../book/courses/vllm/schedule/practice.md)

</details>

<p id="topic-vllm-3" class="outline-topic"><span>Model Runner V2 的批次构造、模型前向与采样</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-10" class="outline-chapter" data-keys="gpu model runner">
<summary><span>10</span><strong>请求状态槽与 Model Runner V2 的批次重建</strong><small>正文</small></summary>
<p class="chapter-points">持久状态与当轮行号 · 增量消息怎样更新状态 · 结束请求、释放槽和重新分配 · 两代模型运行器如何处理同一批变动</p>

- 正文　[请求恢复时，Model Runner V2 要重建哪些状态](../../book/courses/vllm/runner/state.md)
- 正文　[新请求、增量与抢占怎样更新设备状态](../../book/courses/vllm/runner/update.md)
- 正文　[两代 GPU Model Runner 怎样更新批次与复用空位](../../book/courses/vllm/runner/versions.md)

</details>

<details id="chapter-vllm-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>变长输入、解码排序与注意力元数据</strong><small>正文</small></summary>
<p class="chapter-points">批内偏移和逻辑位置 · 块表与 KV 写入地址 · 单行提示和命中后的尾段 · 验证行排序与 logits 索引</p>

- 正文　[变长批次怎样把一维输入还原为多条序列](../../book/courses/vllm/runner/rows.md)
- 正文　[注意力的两种寻址方式，按表读历史与按槽写新值](../../book/courses/vllm/runner/pages.md)
- 正文　[解码与短提示混排时，排序怎样影响注意力分段](../../book/courses/vllm/runner/order.md)
- 正文　[logits_indices 怎样从模型输入行选出预测行](../../book/courses/vllm/runner/take.md)

</details>

<details id="chapter-vllm-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>Qwen3 的权重映射与一层真实前向</strong><small>正文</small></summary>
<p class="chapter-points">从注意力头反查融合权重和并行分片 · 输入嵌入、注意力与前馈残差 · 中间张量与末行投影验证</p>

- 正文　[Qwen3 的权重怎样映射到融合投影与并行分片](../../book/courses/vllm/runner/weights.md)
- 正文　[首层注意力怎样生成、写入和再次读取 Qwen3 的键值](../../book/courses/vllm/runner/head.md)
- 正文　[Qwen3 的残差为何在下一次归一化时才相加](../../book/courses/vllm/runner/residual.md)
- 正文　[末层隐藏状态如何变成 151936 个词表分数](../../book/courses/vllm/runner/vocab.md)

</details>

<details id="chapter-vllm-13" class="outline-chapter" data-keys="attention backend">
<summary><span>13</span><strong>注意力后端的选择、元数据与设备调用</strong><small>正文</small></summary>
<p class="chapter-points">平台和模型对后端的限制 · FlashAttention 的 KV 写入与历史读取 · FlashInfer 的计划和工作区 · 不支持的配置与设备调用验证</p>

- 正文　[vLLM 怎样为 Qwen3 选择注意力后端](../../book/courses/vllm/runner/select.md)
- 正文　[FlashAttention 如何在同一层先写 KV 再读取共享前缀](../../book/courses/vllm/runner/flash.md)
- 正文　[FlashInfer 怎样规划分页注意力并复用工作区](../../book/courses/vllm/runner/plan.md)

</details>

<details id="chapter-vllm-14" class="outline-chapter" data-keys="">
<summary><span>14</span><strong>从词表投影到采样结果的回传</strong><small>正文</small></summary>
<p class="chapter-points">分块预填充中哪些行需要预测 · logits 处理、随机数与停止判断 · 提示和生成分数的返回 · 从采样行找回请求</p>

- 正文　[分块预填充为何有采样候选却没有输出](../../book/courses/vllm/runner/valid.md)
- 正文　[温度、Top-k 和 Top-p 怎样改变返回的对数概率](../../book/courses/vllm/runner/prob.md)
- 正文　[Gumbel 采样的概率推导与请求级随机数](../../book/courses/vllm/runner/seed.md)
- 正文　[采样结果怎样按请求回传，停止条件在哪里生效](../../book/courses/vllm/runner/return.md)

</details>

<details id="chapter-vllm-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>批次变化、浮点误差与生成可复现性</strong><small>正文</small></summary>
<p class="chapter-points">更换同行请求时应保持什么 · 位置与历史的逐项核对 · 全词表对照与总变差的精度 · 近似并列的分数与舍入翻转 · 区分随机源、行错配和数值差异</p>

- 正文　[同一条请求换一批邻居，哪些结果应当保持不变](../../book/courses/vllm/runner/neighbors.md)
- 正文　[从批次形状追踪 Qwen3 首层降维投影的数值差异](../../book/courses/vllm/runner/isolate.md)
- 正文　[分数只差一点，贪心生成为何会走向不同的续写](../../book/courses/vllm/runner/flip.md)
- 阶段实践三　[核对一次槽位复用后的混批预测与回传](../../book/courses/vllm/runner/practice.md)

</details>

<p id="topic-vllm-4" class="outline-topic"><span>异步调度、迟到结果与取消</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-16" class="outline-chapter" data-keys="async scheduling">
<summary><span>16</span><strong>异步调度与批次队列</strong><small>正文</small></summary>
<p class="chapter-points">完整引擎中的状态归属图 · step 与 step_with_batch_queue · 提交、排队与旧批确认 · 进程布局和调度方式的交叉对照 · 空返回与零行维护</p>

- 正文　[多个批次在途时，一条请求的状态分别保存在何处](../../book/courses/vllm/overlap/owners.md)
- 正文　[异步调度怎样用批次队列分开提交和确认](../../book/courses/vllm/overlap/queue.md)
- 正文　[零行调度、空返回与增量交付的区别](../../book/courses/vllm/overlap/empty.md)

</details>

<details id="chapter-vllm-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>异步解码中的输出占位与进度校正</strong><small>正文</small></summary>
<p class="chapter-points">下一次解码需要的设备端输入 · 占位数量与在途步数 · 设备事件、主机确认和进度修正 · 最大生成长度与超发</p>

- 正文　[异步解码的进度如何从已知词元推到下一行](../../book/courses/vllm/overlap/progress.md)
- 正文　[设备上的下一行输入与主机上的采样结果如何分别就绪](../../book/courses/vllm/overlap/device.md)
- 正文　[长度上限能提前判断，停止词元为何仍会多算一步](../../book/courses/vllm/overlap/limit.md)
- 正文　[结构化生成为什么可以提前前向，却要推迟采样](../../book/courses/vllm/overlap/grammar.md)

</details>

<details id="chapter-vllm-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>取消、抢占与迟到结果的处理</strong><small>正文</small></summary>
<p class="chapter-points">何时仍须交付旧批输出 · 何时可以丢弃结果 · 请求结束、页释放与状态槽复用 · 传输尚未完成时的保护</p>

- 正文　[显存抢占后，旧批次为何还能交付有效输出](../../book/courses/vllm/overlap/pressure.md)
- 正文　[强制重置后，怎样区分两次相同的预测](../../book/courses/vllm/overlap/reset.md)
- 正文　[请求撤销后，旧批怎样与同名重试隔离](../../book/courses/vllm/overlap/cancel.md)
- 正文　[KV 页何时可以再分配，何时要等待在途写入](../../book/courses/vllm/overlap/fence.md)

</details>

<details id="chapter-vllm-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>进程退出、超时与请求失败的传播</strong><small>正文</small></summary>
<p class="chapter-points">请求协程与核心进程的存活关系 · 从 Worker 异常到前端通知 · 在途任务清理与关闭 · 一条请求的跨进程因果顺序 · 独立实践，局部源码修改与回归测试</p>

- 正文　[调用者超时，生成任务会被取消吗](../../book/courses/vllm/overlap/timeout.md)
- 正文　[执行器如何在多个响应队列之间共用一个截止时刻](../../book/courses/vllm/overlap/deadline.md)
- 正文　[一次 Worker 异常如何唤醒所有等待结果的请求](../../book/courses/vllm/overlap/failure.md)
- 正文　[错误已返回、进程已退出和引擎已恢复怎样分别验证](../../book/courses/vllm/overlap/shutdown.md)
- 阶段实践四　[修改一处 vLLM 行为并为它建立回归测试](../../book/courses/vllm/overlap/practice.md)

</details>

<p id="topic-vllm-5" class="outline-topic"><span>vLLM 编译后端、产物复用与 CUDA Graph 分派</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>模型入口与 TorchDynamo 捕获范围</strong><small>正文</small></summary>
<p class="chapter-points">可编译模块的选择 · 动态形状、守卫与前向上下文 · 页表和自定义算子的可见性 · 捕获中断与主动切分</p>

- 正文　[vLLM 编译的是哪一段模型前向](../../book/courses/vllm/compile/backbone.md)
- 正文　[动态行数、TorchDynamo 守卫与整图捕获](../../book/courses/vllm/compile/symbol.md)
- 正文　[自定义注意力算子怎样取得当前批次的页表](../../book/courses/vllm/compile/context.md)

</details>

<details id="chapter-vllm-21" class="outline-chapter" data-keys="vllm backend">
<summary><span>21</span><strong>VllmBackend 的分图与可重放区间</strong><small>正文</small></summary>
<p class="chapter-points">KV 写入与注意力读取的图依赖 · 两版 FX 图为何都有 57 段 · 分区规则和子模块包装 · 另一种切分配置的影响</p>

- 正文　[KV 写入怎样在 FX 图里先于注意力读取](../../book/courses/vllm/compile/dependency.md)
- 正文　[VllmBackend 怎样把 28 层主干分成 57 段](../../book/courses/vllm/compile/split.md)
- 正文　[改变旋转位置编码的切分点，重放次数怎样变化](../../book/courses/vllm/compile/cut.md)

</details>

<details id="chapter-vllm-22" class="outline-chapter" data-keys="qknormropefusionpass">
<summary><span>22</span><strong>图变换、Inductor 代码与外部算子</strong><small>正文</small></summary>
<p class="chapter-points">从 Qwen3 的归一化和旋转位置编码找融合机会 · QKNormRoPEFusionPass 的匹配与拒绝 · 原地更新、别名和副作用 · 从 Inductor 生成代码到 CUDA 实现 · 数值、后继状态与性能验证</p>

- 正文　[QK 归一化和旋转位置编码可以怎样融合](../../book/courses/vllm/compile/pattern.md)
- 正文　[Qwen3 的 reshape 参数 −1 为什么会阻止 QK Norm 与 RoPE 融合](../../book/courses/vllm/compile/heads.md)
- 正文　[融合算子原地写回 QKV 时，哪些值还能读](../../book/courses/vllm/compile/alias.md)
- 正文　[QK Norm 与 RoPE 融合内核如何分配 CUDA 线程](../../book/courses/vllm/compile/kernel.md)
- 正文　[把融合前后的 KV 交换使用，如何判断改写的影响](../../book/courses/vllm/compile/cross.md)

</details>

<details id="chapter-vllm-23" class="outline-chapter" data-keys="">
<summary><span>23</span><strong>编译缓存的键、复用与失效</strong><small>正文</small></summary>
<p class="chapter-points">图、编译配置与缓存身份 · 29 个可编译区间的产物去重 · 重启装载与 AOT 缓存 · 改动模型或配置后哪些对象失效</p>

- 正文　[编译缓存怎样识别模型、源码与配置](../../book/courses/vllm/compile/keys.md)
- 正文　[29 个编译区间怎样共用三份程序](../../book/courses/vllm/compile/sharing.md)
- 正文　[重启装载 AOT 产物后，为什么还要捕获 264 次](../../book/courses/vllm/compile/reload.md)

</details>

<details id="chapter-vllm-24" class="outline-chapter" data-keys="cuda graph">
<summary><span>24</span><strong>CUDA Graph 的批次描述与运行时分派</strong><small>正文</small></summary>
<p class="chapter-points">批次描述与候选规格 · FULL、PIECEWISE 与 NONE · 单行输入的两种分派 · 后缀重放受哪些图模式限制 · 换档后的数值与填充代价</p>

- 正文　[一行提示、一行解码和一行前缀扩展怎样选图](../../book/courses/vllm/compile/desc.md)
- 正文　[FULL、PIECEWISE 与 NONE 的候选查找和兼容条件](../../book/courses/vllm/compile/choice.md)
- 正文　[固定 33 行输入，重放 64 行和 128 行为何会选出不同词元](../../book/courses/vllm/compile/padding.md)
- 正文　[图规格改变后，怎样从词表分歧查到首层矩阵乘法](../../book/courses/vllm/compile/precision.md)
- 正文　[DeepSeek-V4.1 怎样为后段解码层保留必要的提示行](../../book/courses/vllm/compile/suffix.md)

</details>

<details id="chapter-vllm-25" class="outline-chapter" data-keys="">
<summary><span>25</span><strong>重放输入、工作区与失败后的执行路径</strong><small>正文</small></summary>
<p class="chapter-points">静态地址和动态页表的刷新 · 注意力计划与缓冲区寿命 · 重放、降级、重新捕获和直接报错 · 用后继请求检验缓存写入</p>

- 正文　[重放没有传入张量，新的页表怎样送到 GPU](../../book/courses/vllm/compile/buffers.md)
- 正文　[重放输出、注意力计划和工作区各能保留多久](../../book/courses/vllm/compile/lifetime.md)
- 正文　[没有可用的图时，何时直接执行、重新捕获或报错](../../book/courses/vllm/compile/failure.md)
- 正文　[读错历史也能选中同一个词元，怎样检验重放结果](../../book/courses/vllm/compile/successor.md)
- 阶段实践五　[为一项编译或分派改动建立可复查的证据](../../book/courses/vllm/compile/practice.md)

</details>

<p id="topic-vllm-6" class="outline-topic"><span>混合模型的缓存管理与状态恢复</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-26" class="outline-chapter" data-keys="">
<summary><span>26</span><strong>混合模型的缓存规格与统一分配</strong><small>正文</small></summary>
<p class="chapter-points">全注意力、滑窗与递推状态的更新粒度 · 分组、对齐与统一页池 · 空间浪费与可用容量 · 从混合模型配置核对实际分配</p>

- 正文　[Qwen3.5 的混合层各要保存什么历史](../../book/courses/vllm/hybrid/history.md)
- 正文　[Qwen3.5-2B 的混合缓存为什么把块长对齐到 576](../../book/courses/vllm/hybrid/alignment.md)
- 正文　[24 层为什么有四张块表，却只查两组前缀](../../book/courses/vllm/hybrid/groups.md)
- 正文　[从 240 MiB 预算算到实际块数与并发估计](../../book/courses/vllm/hybrid/budget.md)

</details>

<details id="chapter-vllm-27" class="outline-chapter" data-keys="">
<summary><span>27</span><strong>混合模型的前缀查找与递推状态恢复</strong><small>正文</small></summary>
<p class="chapter-points">完整前缀与稀疏快照 · 各组可恢复位置的交集 · 协调器的反复查找与终止条件 · 分支点、缺失快照与有限空间检验</p>

- 正文　[全注意力、滑窗与递推管理器怎样查找可恢复的前缀](../../book/courses/vllm/hybrid/policies.md)
- 正文　[协调器怎样求最长共同恢复点，哪一轮可以省掉](../../book/courses/vllm/hybrid/search.md)
- 正文　[一次 769 行的预填充怎样另存前 768 项的状态](../../book/courses/vllm/hybrid/checkpoint.md)
- 正文　[缺失的递推快照怎样改变下一条请求的重算范围](../../book/courses/vllm/hybrid/junction.md)
- 正文　[页内续写的两种写时复制，哪一页应该继续更新](../../book/courses/vllm/hybrid/copy.md)
- 正文　[前缀已经命中，为什么这一轮还不能分配](../../book/courses/vllm/hybrid/readiness.md)
- 正文　[同样命中 768 项，怎样追查后继分数的差异](../../book/courses/vllm/hybrid/compare.md)
- 阶段实践六　[为不同分叉位置选择快照保留策略](../../book/courses/vllm/hybrid/practice.md)

</details>

<p id="topic-vllm-7" class="outline-topic"><span>结构化生成与投机解码</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-28" class="outline-chapter" data-keys="">
<summary><span>28</span><strong>语法约束、掩码生成与延迟采样</strong><small>正文</small></summary>
<p class="chapter-points">语法编译与请求就绪 · 语法状态何时推进 · 掩码的批内行序 · 前一项尚在途时哪些请求需要等待</p>

- 正文　[XGrammar 如何把输出格式编译成逐步变化的词表约束](../../book/courses/vllm/generation/matcher.md)
- 正文　[混批时，语法掩码怎样找到对应的 logits 行](../../book/courses/vllm/generation/rows.md)
- 正文　[并行验证多项草稿时，匹配器怎样试读和回退](../../book/courses/vllm/generation/trial.md)
- 正文　[停止词元与语法约束冲突时，为什么没有合法输出](../../book/courses/vllm/generation/termination.md)

</details>

<details id="chapter-vllm-29" class="outline-chapter" data-keys="">
<summary><span>29</span><strong>投机解码的候选构造与目标模型验证</strong><small>正文</small></summary>
<p class="chapter-points">查表、独立草稿模型、EAGLE 与 MTP · 验证行与草稿分数的对应 · 按置信度分配验证预算 · 贪心验证和随机拒绝采样 · 残差分布、额外输出与停止</p>

- 正文　[ngram_gpu 如何从提示与生成历史中查找候选词元](../../book/courses/vllm/generation/lookup.md)
- 正文　[目标模型如何验证草稿，为什么首次分歧后的预测要重算](../../book/courses/vllm/generation/verify.md)
- 正文　[独立草稿模型、EAGLE 与 MTP 如何接续被修正的前缀](../../book/courses/vllm/generation/drafters.md)
- 正文　[随机验证如何用草稿概率和残差恢复目标分布](../../book/courses/vllm/generation/residual.md)
- 正文　[双模型投机解码中的请求换序与草稿分数](../../book/courses/vllm/generation/learned.md)
- 正文　[vLLM 如何估计草稿的接受率，哪些位置能用于校准](../../book/courses/vllm/generation/confidence.md)
- 正文　[自适应验证怎样决定草稿总量和每条请求的行数](../../book/courses/vllm/generation/budget.md)
- 正文　[分块验证怎样限制词表临时空间并保持请求边界](../../book/courses/vllm/generation/chunks.md)

</details>

<details id="chapter-vllm-30" class="outline-chapter" data-keys="">
<summary><span>30</span><strong>异步投机的进度回退与历史发布</strong><small>正文</small></summary>
<p class="chapter-points">预订长度与实际接受长度 · 拒绝后的状态校正 · 中途停止与跨页回收 · 后继输入及其他请求可见的历史</p>

- 正文　[异步投机解码如何校正设备进度和调度器的预订长度](../../book/courses/vllm/generation/advance.md)
- 正文　[一轮验证中途停止，剩下的输出和在途批次怎样处理](../../book/courses/vllm/generation/stop.md)
- 正文　[投机写满一页以后，下一条请求能复用多少历史](../../book/courses/vllm/generation/publish.md)
- 正文　[投机解码少了几次前向，又多算了多少行](../../book/courses/vllm/generation/work.md)
- 阶段实践七　[独立核查一次结构化生成中的提前验证](../../book/courses/vllm/generation/practice.md)

</details>

<p id="topic-vllm-8" class="outline-topic"><span>引擎修改、性能诊断与服务回归</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-31" class="outline-chapter" data-keys="">
<summary><span>31</span><strong>调度或编译改动的最小回归用例</strong><small>正文</small></summary>
<p class="chapter-points">从上游改动提取机制假设 · 最小失败输入与应保持原行为的对照 · 自主提出策略并限定生效范围 · 追踪实际走到的新分支</p>

- 正文　[CUDA Graph 分派时，两套捕获规格为何要分开查找](../../book/courses/vllm/regression/history.md)
- 正文　[在 vLLM Worker 中修改分段图的重放条件](../../book/courses/vllm/regression/policy.md)
- 正文　[异步调度与编译重放对批次执行的影响](../../book/courses/vllm/regression/matrix.md)
- 正文　[跨执行路径的正确性比较，从逻辑位置到整行 logits](../../book/courses/vllm/regression/oracle.md)
- 正文　[取消后的同名重试与 KV 页复用测试](../../book/courses/vllm/regression/reuse.md)

</details>

<details id="chapter-vllm-32" class="outline-chapter" data-keys="">
<summary><span>32</span><strong>引擎性能诊断与流式服务回归测试</strong><small>正文</small></summary>
<p class="chapter-points">从请求时间线定位等待与显存瓶颈 · 固定 KV 容量与固定总显存的两种比较 · 流式输出、撤销和服务目标 · 陌生请求与独立修改的取舍</p>

- 正文　[用配对实验判断图分派修改能否降低首项延迟](../../book/courses/vllm/regression/timing.md)
- 正文　[从 GPU 工作追到主机确认，定位首项为什么返回得晚](../../book/courses/vllm/regression/timeline.md)
- 正文　[CUDA Graph 占用的显存如何改变 KV 页数](../../book/courses/vllm/regression/capacity.md)
- 正文　[KV 容量不足时，等待准入和运行中抢占怎样区分](../../book/courses/vllm/regression/pressure.md)
- 正文　[贪心输出发生分歧，怎样复算第一个不同的 token](../../book/courses/vllm/regression/divergence.md)
- 正文　[流式响应中断后，怎样确认重试没有收到旧结果](../../book/courses/vllm/regression/stream.md)
- 正文　[流式推理的服务回归，联合判断首段与完成时延](../../book/courses/vllm/regression/service.md)
- 阶段实践八　[独立评估一项 vLLM 修改，决定保留还是撤回](../../book/courses/vllm/regression/practice.md)

</details>

<p id="topic-vllm-9" class="outline-topic"><span>模型接入、池化、多模态与参数适配</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-33" class="outline-chapter" data-keys="">
<summary><span>33</span><strong>接入新模型与验证权重装载</strong><small>正文</small></summary>
<p class="chapter-points">外部注册与模型接口 · 参数命名、融合与切片 · 大模型分片读取、冷启动时间与峰值内存 · 从首层到整模型的参照 · 改变 QK 归一化顺序与独立前向</p>

- 正文　[把一种新的权重格式接入 vLLM](../../book/courses/vllm/extensions/register.md)
- 正文　[分组权重怎样还原成融合 QKV 投影](../../book/courses/vllm/extensions/heads.md)
- 正文　[用逐层对照定位漏装和等形状错装](../../book/courses/vllm/extensions/compare.md)
- 正文　[权重分成两个文件，启动时会少占一半显存吗](../../book/courses/vllm/extensions/startup.md)
- 正文　[在 vLLM 中实现一种新的解码层](../../book/courses/vllm/extensions/decoder.md)
- 正文　[新模型的预填充与增量解码怎样分别验证](../../book/courses/vllm/extensions/variant.md)

</details>

<details id="chapter-vllm-34" class="outline-chapter" data-keys="">
<summary><span>34</span><strong>嵌入与打分请求怎样完成</strong><small>正文</small></summary>
<p class="chapter-points">任务路由与 Pooling 参数 · 需要保留的隐藏行 · 嵌入向量、打分与返回类型 · 哪些生成状态可以省去</p>

- 正文　[嵌入、重排和生成怎样共用模型执行器](../../book/courses/vllm/extensions/pooling.md)
- 正文　[池化的末行索引与请求完成条件](../../book/courses/vllm/extensions/cursor.md)
- 正文　[末行池化和均值池化怎样改变检索向量](../../book/courses/vllm/extensions/vectors.md)
- 正文　[把 yes 和 no 的词表投影化成一个打分头](../../book/courses/vllm/extensions/rerank.md)

</details>

<details id="chapter-vllm-35" class="outline-chapter" data-keys="">
<summary><span>35</span><strong>多模态占位、编码预算与特征缓存</strong><small>正文</small></summary>
<p class="chapter-points">图像或音频处理后的序列 · 预处理缓存和编码器调度 · 占位、特征拼接与位置 · 编码结果复用与前缀命中</p>

- 正文　[一张图片怎样进入调度器的两份预算](../../book/courses/vllm/extensions/media.md)
- 正文　[分块预填充怎样取出图片的后半段特征](../../book/courses/vllm/extensions/window.md)
- 正文　[同为 64 行的图片，为什么后续文本的位置不同](../../book/courses/vllm/extensions/axes.md)
- 正文　[图片预处理、编码结果和模型前缀各能复用什么](../../book/courses/vllm/extensions/caches.md)

</details>

<details id="chapter-vllm-36" class="outline-chapter" data-keys="">
<summary><span>36</span><strong>多 LoRA 混批与适配器切换</strong><small>正文</small></summary>
<p class="chapter-points">注册、装载和活动集合 · 批内槽表到层计算 · 适配器对图分派的影响 · 相同提示下的缓存隔离 · 同适配器多请求的行与返回值</p>

- 正文　[只给 Q 投影加 LoRA，哪些结果应该改变](../../book/courses/vllm/extensions/delta.md)
- 正文　[混批时每一行怎样选中自己的适配器](../../book/courses/vllm/extensions/mapping.md)
- 正文　[两条请求共用同一个 LoRA，输出行怎样归还](../../book/courses/vllm/extensions/shared.md)
- 正文　[适配器换出 GPU 以后，原来的前缀还能用吗](../../book/courses/vllm/extensions/resident.md)
- 正文　[不同 LoRA 请求何时可以重放同一张 CUDA Graph](../../book/courses/vllm/extensions/graphs.md)

</details>

<details id="chapter-vllm-37" class="outline-chapter" data-keys="">
<summary><span>37</span><strong>量化 checkpoint 与内核实现选择</strong><small>正文</small></summary>
<p class="chapter-points">权重格式与尺度 · 加载后的重排和额外空间 · 设备支持条件与内核调用 · 标准基逐行验证与 TP 组边界 · 不兼容配置的处理</p>

- 正文　[从一个 32 位整数还原八个四位权重](../../book/courses/vllm/extensions/bits.md)
- 正文　[从 AWQ 文件布局到 Marlin 内核布局](../../book/courses/vllm/extensions/repack.md)
- 正文　[配置写着 AWQ，实际执行的是哪个内核](../../book/courses/vllm/extensions/kernel.md)
- 正文　[量化让首选词元改变，怎样区分精度损失与实现错误](../../book/courses/vllm/extensions/fidelity.md)
- 正文　[用标准基逐行验证四位矩阵，再判断能否切给多张卡](../../book/courses/vllm/extensions/basis.md)
- 正文　[四位权重省下的显存与实际请求耗时](../../book/courses/vllm/extensions/cost.md)
- 阶段实践九　[给一份新模型做接入验收](../../book/courses/vllm/extensions/practice.md)

</details>

<p id="topic-vllm-10" class="outline-topic"><span>多进程执行器与分布式推理</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-38" class="outline-chapter" data-keys="multiprocexecutor">
<summary><span>38</span><strong>MultiprocExecutor、进程组与张量并行</strong><small>规划中</small></summary>
<p class="chapter-points">Worker 启动、就绪与失败监控 · SchedulerOutput 的广播和结果聚合 · 张量分片、集合通信与单卡容量 · 按批次分片的采样与草稿分数归属</p>

</details>

<details id="chapter-vllm-39" class="outline-chapter" data-keys="">
<summary><span>39</span><strong>流水线分级与采样反馈</strong><small>规划中</small></summary>
<p class="chapter-points">中间张量的跨级传递 · 末级计算、输出秩和反馈路径 · 流水级数与在途解码进度 · 迟到响应与空闲时段</p>

</details>

<details id="chapter-vllm-40" class="outline-chapter" data-keys="">
<summary><span>40</span><strong>数据并行的请求分配与副本同步</strong><small>规划中</small></summary>
<p class="chapter-points">请求路由与缓存归属 · 副本负载与全局执行条件 · 空批次参与的集合操作 · 慢副本、超时与进程退出</p>

</details>

<details id="chapter-vllm-41" class="outline-chapter" data-keys="dcp">
<summary><span>41</span><strong>上下文并行与分布式注意力</strong><small>规划中</small></summary>
<p class="chapter-points">DCP 如何改变 KV 复制 · 各秩的块映射和局部计算 · 注意力结果的合并 · 预填充切分与后端限制</p>

</details>

<p id="topic-vllm-11" class="outline-topic"><span>MoE 专家通信与负载均衡</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-42" class="outline-chapter" data-keys="">
<summary><span>42</span><strong>专家放置与路由矩阵</strong><small>规划中</small></summary>
<p class="chapter-points">逻辑专家与物理副本 · 从 token 路由导出各秩收发量 · 专家分布和最慢参与者 · 引擎怎样选择通信后端</p>

</details>

<details id="chapter-vllm-43" class="outline-chapter" data-keys="">
<summary><span>43</span><strong>DeepEP 分发、回送与缓冲所有权</strong><small>规划中</small></summary>
<p class="chapter-points">通信库与宿主版本 · 分发打包与专家输入 · 回送与逆置换 · 通信缓冲区的最后一次使用</p>

</details>

<details id="chapter-vllm-44" class="outline-chapter" data-keys="eplb">
<summary><span>44</span><strong>EPLB 负载统计和专家迁移</strong><small>规划中</small></summary>
<p class="chapter-points">统计窗口与重排时机 · 冗余专家的放置 · 参数迁移、完成事件与新映射启用 · 重排前后的输出核对</p>

</details>

<details id="chapter-vllm-45" class="outline-chapter" data-keys="dbo">
<summary><span>45</span><strong>MoE 双批次重叠（DBO）与通信调度</strong><small>规划中</small></summary>
<p class="chapter-points">启用门槛与微批切分 · 计算和通信的事件依赖 · 工作区复用条件 · 实际重叠与填充开销</p>

</details>

<p id="topic-vllm-12" class="outline-topic"><span>缓存卸载、预填充与解码分离、跨设备交接</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-46" class="outline-chapter" data-keys="">
<summary><span>46</span><strong>KV Events 与外部缓存目录</strong><small>规划中</small></summary>
<p class="chapter-points">页驻留与事件发布 · LMCache 的目录和路由反馈 · 过期命中的复查 · 目录可见性与实际容量</p>

</details>

<details id="chapter-vllm-47" class="outline-chapter" data-keys="">
<summary><span>47</span><strong>CPU 卸载与异步预取</strong><small>规划中</small></summary>
<p class="chapter-points">主机驻留与设备预留 · 调度端计划和工作端搬运 · 传输提前量与首次读取 · 未及时就绪的处理</p>

</details>

<details id="chapter-vllm-48" class="outline-chapter" data-keys="">
<summary><span>48</span><strong>预填充与解码分离的匹配协议</strong><small>规划中</small></summary>
<p class="chapter-points">KV Connector 的注册与双端配置 · 本地命中与外部匹配 · 目标页分配、等待和重新准入 · 发送方与接收方的缓存身份</p>

</details>

<details id="chapter-vllm-49" class="outline-chapter" data-keys="kv connector">
<summary><span>49</span><strong>KV Connector 的逐层等待与交接确认</strong><small>规划中</small></summary>
<p class="chapter-points">调度元数据怎样交到 Worker · 层级等待与保存 · 多秩完成通知和源页释放 · 接入并验证新的传输实现（选做）</p>

</details>

<details id="chapter-vllm-50" class="outline-chapter" data-keys="">
<summary><span>50</span><strong>部分传输失败与迟到完成</strong><small>规划中</small></summary>
<p class="chapter-points">损坏的共享块与影响范围 · 取消、超时和旧通知 · 从最早失效位置重算 · 无法恢复时的显式失败</p>

</details>

<details id="chapter-vllm-51" class="outline-chapter" data-keys="">
<summary><span>51</span><strong>多模态编码分离与特征交接</strong><small>规划中</small></summary>
<p class="chapter-points">同机和分离编码的输入对齐 · EC Connector 的特征键和占位 · 重复结果与缺失特征 · 编码特征和 KV 的释放条件</p>

</details>

<p id="topic-vllm-13" class="outline-topic"><span>Rollout 采样、显存复用与权重更新</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-52" class="outline-chapter" data-keys="">
<summary><span>52</span><strong>Rollout 的逐位置分数和策略身份</strong><small>规划中</small></summary>
<p class="chapter-points">训练请求的模板与提示边界 · 原始和处理后的对数概率 · 输出位置与采样配置 · 结果属于哪一版策略</p>

</details>

<details id="chapter-vllm-53" class="outline-chapter" data-keys="">
<summary><span>53</span><strong>暂停、睡眠与显存归还</strong><small>规划中</small></summary>
<p class="chapter-points">停止准入和排空请求 · 释放缓存与卸载参数 · 恢复地址、内容与图对象 · 唤醒后第一次计算</p>

</details>

<details id="chapter-vllm-54" class="outline-chapter" data-keys="">
<summary><span>54</span><strong>权重传输、版本切换与旧状态失效</strong><small>规划中</small></summary>
<p class="chapter-points">权重传输与装载边界 · 在途请求跨越权重更新 · 同权重恢复与新权重替换 · 前缀、图与编译产物各自的有效期</p>

</details>

<p id="topic-vllm-14" class="outline-topic"><span>后端扩展、异构平台与跨引擎评估</span><a href="#course-vllm">回到课首 ↑</a></p>

<details id="chapter-vllm-55" class="outline-chapter" data-keys="">
<summary><span>55</span><strong>实现并注册一种 Attention 或量化后端</strong><small>规划中</small></summary>
<p class="chapter-points">能力声明与平台注册 · 输入布局与元数据 · 编译路径、实际调用与降级 · 错误形状、后继查询与分布式边界</p>

</details>

<details id="chapter-vllm-56" class="outline-chapter" data-keys="">
<summary><span>56</span><strong>vLLM Ascend 的平台插件与执行替换</strong><small>规划中</small></summary>
<p class="chapter-points">宿主与插件兼容版本 · 设备探测、Worker 与模型运行器 · NPU 图执行和注意力实现 · 平台验证条件</p>

</details>

<details id="chapter-vllm-57" class="outline-chapter" data-keys="">
<summary><span>57</span><strong>TensorRT-LLM 与 vLLM 的同任务对读</strong><small>规划中</small></summary>
<p class="chapter-points">固定一种 TensorRT-LLM 执行路径 · 请求、批次与模型状态的对照 · 专用实现能利用哪些假设 · 相同服务目标下的测量</p>

</details>

<details id="chapter-vllm-58" class="outline-chapter" data-keys="">
<summary><span>58</span><strong>跨进程改动的正确性、故障和性能回归</strong><small>规划中</small></summary>
<p class="chapter-points">独立评估未读过的引擎改动 · 跨秩定位第一个变化 · 负载突变与故障注入 · 适用边界、回退条件与复查</p>

</details>

</details>

<details id="course-inference-optimization" class="outline-course" data-keys="推理编译">
<summary>推理图编译与运行时执行 <small>· 24 章</small></summary>

有状态捕获、图分段、形状特化、算子计划、CUDA Graph、异步执行、部署与两轮全模型追踪　[进入课程](../courses/inference-optimization/index.md)

<nav class="topic-jumps" aria-label="推理图编译与运行时执行的专题"><a href="#topic-inference-optimization-1">从请求批次到模型执行</a><a href="#topic-inference-optimization-2">捕获有状态的动态推理程序</a><a href="#topic-inference-optimization-3">图分区、代码生成与实现选择</a><a href="#topic-inference-optimization-4">计划复用与 CUDA Graph 重放</a><a href="#topic-inference-optimization-5">多批次在途时的正确性与性能</a><a href="#topic-inference-optimization-6">部署选择与跨层验证</a></nav>

<p id="topic-inference-optimization-1" class="outline-topic"><span>从请求批次到模型执行</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-1" class="outline-chapter" data-keys="行指针">
<summary><span>1</span><strong>从两轮请求到一份模型调用记录</strong><small>正文</small></summary>
<p class="chapter-points"><b>请求进度</b>　已知序列与可读历史 · 变长行边界和逻辑位置</p>
<p class="chapter-points"><b>模型调用</b>　投影、分段注意力、词表取行 · 采样与下一轮输入</p>

- 正文　[从请求进度构造一轮推理的输入行](../../book/courses/inference-optimization/entry/rows.md)
- 正文　[从词元嵌入到词表投影，哪些计算可以合批](../../book/courses/inference-optimization/entry/forward.md)
- 正文　[词表取行、采样与下一轮请求的提交](../../book/courses/inference-optimization/entry/sample.md)

</details>

<details id="chapter-inference-optimization-2" class="outline-chapter" data-keys="存储别名">
<summary><span>2</span><strong>持久状态、输入缓冲和可观察的写入</strong><small>正文</small></summary>
<p class="chapter-points"><b>物理存储</b>　权重、输入视图、步长与存储偏移 · 页表、写槽、发布与回收</p>
<p class="chapter-points"><b>可观察状态</b>　后继调用、有效范围与重排验证 · 整段和分块前向的数值对照</p>

- 正文　[张量视图、步长与存储别名](../../book/courses/inference-optimization/entry/views.md)
- 正文　[分页 KV 的写入、发布与回收](../../book/courses/inference-optimization/entry/pages.md)
- 正文　[用后继调用检验 KV 写入是否正确](../../book/courses/inference-optimization/entry/observable.md)
- 正文　[整段与分块前向的数值差异怎样定位](../../book/courses/inference-optimization/entry/reference.md)

</details>

<details id="chapter-inference-optimization-3" class="outline-chapter" data-keys="cuda stream、关键路径">
<summary><span>3</span><strong>从算子调用到流上的执行依赖</strong><small>正文</small></summary>
<p class="chapter-points"><b>设备活动</b>　从主机标记和关联号还原内核与复制 · 流间事件、主机等待和存储寿命</p>
<p class="chapter-points"><b>可行次序</b>　读写依赖、资源冲突与关键路径 · 多个节点共用一次提交</p>

- 正文　[用 Nsight Systems 从模型调用追到 GPU 内核](../../book/courses/inference-optimization/entry/launch.md)
- 正文　[CUDA 流和事件怎样保证采样结果可读](../../book/courses/inference-optimization/entry/events.md)
- 正文　[从读写依赖推导关键路径与缓冲复用条件](../../book/courses/inference-optimization/entry/path.md)
- 阶段实践一　[按请求还原一次换批，审查两处提前执行](../../book/courses/inference-optimization/entry/practice.md)

</details>

<p id="topic-inference-optimization-2" class="outline-topic"><span>捕获有状态的动态推理程序</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-4" class="outline-chapter" data-keys="torchdynamo">
<summary><span>4</span><strong>TorchDynamo 捕获的前向图与守卫</strong><small>正文</small></summary>
<p class="chapter-points"><b>前端捕获</b>　Python 栈帧、FX 节点与模块参数 · 从六次词表投影恢复守卫和版本选择</p>
<p class="chapter-points"><b>生成代码</b>　逻辑行数和矩阵填充 · 分离行数与 BF16 舍入对分数的影响</p>

- 正文　[TorchDynamo 从一次 Python 调用中捕获什么](../../book/courses/inference-optimization/capture/capture.md)
- 正文　[读懂 FX 图的输入、节点和返回值](../../book/courses/inference-optimization/capture/fx.md)
- 正文　[守卫怎样选择已有的编译版本](../../book/courses/inference-optimization/capture/guards.md)
- 正文　[同一张 FX 图交给 Inductor，词表分数为何改变](../../book/courses/inference-optimization/capture/backend.md)

</details>

<details id="chapter-inference-optimization-5" class="outline-chapter" data-keys="断图">
<summary><span>5</span><strong>断图、控制流与设备到主机的同步</strong><small>正文</small></summary>
<p class="chapter-points"><b>程序分段</b>　标量读取、继续执行的位置与跨段传值 · 停止条件放在图内或图外</p>
<p class="chapter-points"><b>设备观察</b>　张量选择与显式条件分支 · 对照四种写法的图调用和主机等待</p>

- 正文　[图中断后，Python 从哪条指令继续执行](../../book/courses/inference-optimization/capture/breaks.md)
- 正文　[数据相关分支怎样进入一张图](../../book/courses/inference-optimization/capture/branches.md)
- 正文　[断图和 GPU 同步可以分别发生](../../book/courses/inference-optimization/capture/sync.md)

</details>

<details id="chapter-inference-optimization-6" class="outline-chapter" data-keys="符号形状">
<summary><span>6</span><strong>符号维度、形状约束与重新特化</strong><small>正文</small></summary>
<p class="chapter-points"><b>输入变化</b>　新增行数、取行数与历史长度 · 相等、取整、整除与大小为一的中间维度</p>
<p class="chapter-points"><b>适用范围</b>　从失败守卫反推输入 · 导出图的派生维度 · 数据相关的输出长度</p>

- 正文　[动态形状怎样改变守卫与重新编译](../../book/courses/inference-optimization/capture/axes.md)
- 正文　[整除、视图和填充怎样限制一个动态版本](../../book/courses/inference-optimization/capture/tiles.md)
- 正文　[导出图能接受哪些输入，怎样声明尺寸之间的关系](../../book/courses/inference-optimization/capture/domain.md)
- 正文　[数据决定输出长度时，符号从哪里来](../../book/courses/inference-optimization/capture/compact.md)

</details>

<details id="chapter-inference-optimization-7" class="outline-chapter" data-keys="自定义算子">
<summary><span>7</span><strong>自定义注意力算子的缓存写入与副作用</strong><small>正文</small></summary>
<p class="chapter-points"><b>写入契约</b>　转置视图、抽象张量与修改声明 · 死代码消除和函数式图的状态输出</p>
<p class="chapter-points"><b>跨调用依赖</b>　两轮 Qwen3 首层读写 · vLLM 注意力节点的输出缓冲与前向上下文</p>

- 正文　[自定义注意力算子怎样向编译器描述输入、输出与写入](../../book/courses/inference-optimization/capture/operator.md)
- 正文　[为什么没有返回值的 KV 写入不能被消除](../../book/courses/inference-optimization/capture/effect.md)
- 正文　[函数式化怎样把缓存更新变成图输出](../../book/courses/inference-optimization/capture/mutation.md)
- 正文　[用下一轮查询检验分页注意力的状态更新](../../book/courses/inference-optimization/capture/paged.md)
- 正文　[vLLM 的注意力节点从哪里取得 KV Cache](../../book/courses/inference-optimization/capture/vllm.md)
- 阶段实践二　[审查带停止条件的批量评分与缓存更新](../../book/courses/inference-optimization/capture/practice.md)

</details>

<p id="topic-inference-optimization-3" class="outline-topic"><span>图分区、代码生成与实现选择</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-8" class="outline-chapter" data-keys="图分区">
<summary><span>8</span><strong>推理图的合法切分与边界代价</strong><small>正文</small></summary>
<p class="chapter-points">捕获中断、后端分区和重放分段 · 穿过切口的值、别名和依赖 · 中间张量物化与消失的融合机会 · 线性链最优切分与共享残差的反例 · 用八种切法检验分段计时 · KV 写入跨过切口后还能否重排或消除</p>

- 正文　[一次推理有几张图？从前端断图到后端分区和设备重放](../../book/courses/inference-optimization/partition/boundaries.md)
- 正文　[切分后的执行次序怎样保住 KV Cache 的读写依赖](../../book/courses/inference-optimization/partition/dependence.md)
- 正文　[线性计算链的最优切分与共享中间值的代价](../../book/courses/inference-optimization/partition/optimal.md)
- 正文　[用八种真实切法检验分段计时模型](../../book/courses/inference-optimization/partition/calibrate.md)

</details>

<details id="chapter-inference-optimization-9" class="outline-chapter" data-keys="inductor">
<summary><span>9</span><strong>Inductor 的算子融合与生成代码</strong><small>正文</small></summary>
<p class="chapter-points">捕获图、分解图和包装函数 · 从依赖判断残差与归一化能否融合 · 内联、重算和多输出内核的读写量 · 从函数式图追到原位写槽与转置视图 · 用下一轮读取检验变换</p>

- 正文　[从 FX 的张量表达式到 Inductor 的循环与依赖](../../book/courses/inference-optimization/partition/lowering.md)
- 正文　[归约与广播怎样融合进一个 GPU 内核](../../book/courses/inference-optimization/partition/loops.md)
- 正文　[残差该保留还是重算？对照三份生成程序的访存](../../book/courses/inference-optimization/partition/material.md)
- 正文　[函数式图中的 KV 写回，怎样变成对原页池的调用](../../book/courses/inference-optimization/partition/writeback.md)

</details>

<details id="chapter-inference-optimization-10" class="outline-chapter" data-keys="运行时分派">
<summary><span>10</span><strong>库调用、内核模板和定制算子的分派</strong><small>正文</small></summary>
<p class="chapter-points">一次投影为何走外部库 · 编译时模板选择与运行时再分派 · 工作区、布局转换和输出精度 · Flash 的分段公式与设备网格 · vLLM 在混批时怎样分派解码与预填充</p>

- 正文　[一次矩阵投影为什么交给外部库](../../book/courses/inference-optimization/partition/selection.md)
- 正文　[从矩阵模板参数还原访存地址、网格和累加](../../book/courses/inference-optimization/partition/template.md)
- 正文　[同一份动态程序为何随批量切换注意力内核](../../book/courses/inference-optimization/partition/dispatch.md)
- 正文　[从 FlashAttention 的分派公式推算 Split-KV 段数](../../book/courses/inference-optimization/partition/splitkv.md)
- 正文　[vLLM 的同一个注意力算子怎样分派解码和预填充](../../book/courses/inference-optimization/partition/groups.md)

</details>

<details id="chapter-inference-optimization-11" class="outline-chapter" data-keys="编译缓存">
<summary><span>11</span><strong>编译缓存、预热与冷启动的成本</strong><small>正文</small></summary>
<p class="chapter-points">前端守卫、图缓存、目标代码和调优记录 · 五个进程中的首次调用与配置变化 · 编译与加载的摊销条件 · 冷停顿的排队影响和预热预算</p>

- 正文　[编译缓存保存什么，谁来判断能否复用](../../book/courses/inference-optimization/partition/cache.md)
- 正文　[五个新进程里的首次调用、缓存装载与稳态复用](../../book/courses/inference-optimization/partition/cold.md)
- 正文　[预热哪些变体？从盈亏平衡到排队尾延迟](../../book/courses/inference-optimization/partition/warmup.md)

</details>

<details id="chapter-inference-optimization-12" class="outline-chapter" data-keys="形状分桶">
<summary><span>12</span><strong>动态批次的分桶与特化策略</strong><small>正文</small></summary>
<p class="chapter-points"><b>选择哪些形状值得常驻</b>　从轨迹提取需求分布 · 填充、变体数量和首次成本 · 一维最优分桶与区间费用</p>
<p class="chapter-points"><b>编译变体选择和运行时分派</b>　合法候选、常驻预算与分派信息 · 同样行数的不同最优实现 · Nimble 的余数特化与 DietCode 的代价分派 · 七条请求是否值得填充至八条</p>
<p class="chapter-points"><b>检验策略</b>　负载漂移、特征成本与淘汰条件 · 用未见请求复测</p>

- 正文　[批次容量怎样分桶？从最小可用桶推导最优边界](../../book/courses/inference-optimization/partition/buckets.md)
- 正文　[带显存预算的变体选择与按请求分派](../../book/courses/inference-optimization/partition/subsets.md)
- 正文　[按余数特化与按代价分派，分别在预测什么](../../book/courses/inference-optimization/partition/dietcode.md)
- 正文　[七条请求补到八条，少一次合并能省时间吗](../../book/courses/inference-optimization/partition/padding.md)
- 正文　[用未参与拟合的历史长度检验分派收益](../../book/courses/inference-optimization/partition/holdout.md)
- 阶段实践三　[为混合长度的解码批次选择常驻程序](../../book/courses/inference-optimization/partition/practice.md)

</details>

<p id="topic-inference-optimization-4" class="outline-topic"><span>计划复用与 CUDA Graph 重放</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-13" class="outline-chapter" data-keys="">
<summary><span>13</span><strong>变长注意力的计划更新与工作区寿命</strong><small>正文</small></summary>
<p class="chapter-points">因果可见范围与变长任务 · 从 FlashInfer 的网格上限推导 KV 分片 · 页表、任务和归并指针各自的更新条件 · 计划构造与运行分离 · 多层复用与在途工作区</p>

- 正文　[变长注意力为什么需要执行计划](../../book/courses/inference-optimization/graphs/workload.md)
- 正文　[从 GPU 任务上限推导 KV 分片大小](../../book/courses/inference-optimization/graphs/tiles.md)
- 正文　[相同的分片任务为什么需要不同的合并表](../../book/courses/inference-optimization/graphs/metadata.md)
- 正文　[分页地址、执行计划和工作区各自能复用多久](../../book/courses/inference-optimization/graphs/renewal.md)

</details>

<details id="chapter-inference-optimization-14" class="outline-chapter" data-keys="cuda graph">
<summary><span>14</span><strong>CUDA Graph 的流捕获、实例化与重放</strong><small>正文</small></summary>
<p class="chapter-points">两条 CUDA 流的事件与设备依赖 · 图模板、实例化、上传和启动 · 指针改绑、原地写入与节点参数更新 · 整图更新与重新捕获 · 主机同步和输入刷新</p>

- 正文　[CUDA Graph 怎样从两条流捕获一张依赖图](../../book/courses/inference-optimization/graphs/record.md)
- 正文　[图实例在重放时读取哪个地址和哪个参数](../../book/courses/inference-optimization/graphs/binding.md)
- 正文　[什么时候可以更新图参数，什么时候需要新实例](../../book/courses/inference-optimization/graphs/update.md)
- 正文　[PyTorch 捕获边界内哪些操作能在下一轮生效](../../book/courses/inference-optimization/graphs/host.md)

</details>

<details id="chapter-inference-optimization-15" class="outline-chapter" data-keys="执行重放">
<summary><span>15</span><strong>整图、分段重放与普通执行的选择</strong><small>正文</small></summary>
<p class="chapter-points">捕获范围与分段间传值 · 交叉开关 Inductor 与 CUDA Graph · Runtime、Driver 与设备轨迹 · vLLM 和 TensorRT-LLM 的图复用条件 · 配对测量、交互效应与准备成本</p>

- 正文　[整图还是分段，怎样选择 CUDA Graph 的捕获边界](../../book/courses/inference-optimization/graphs/regions.md)
- 正文　[编译和重放各自改变了哪些启动](../../book/courses/inference-optimization/graphs/variants.md)
- 正文　[vLLM 与 TensorRT-LLM 如何选择一张可重放的图](../../book/courses/inference-optimization/graphs/engines.md)
- 正文　[CUDA Graph 的重放收益与编译优化的交互](../../book/courses/inference-optimization/graphs/payoff.md)

</details>

<details id="chapter-inference-optimization-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>图内存池与输出缓冲的复用条件</strong><small>正文</small></summary>
<p class="chapter-points">词表输出视图与独立快照 · 图私有池的段、块与碎片 · 共享池的重放顺序约束 · 寿命区间、容量下界与常驻预算</p>

- 正文　[CUDA Graph 复用输出时，列表里的历史分数为什么会改变](../../book/courses/inference-optimization/graphs/ownership.md)
- 正文　[图内存池为什么要保留已经释放的临时空间](../../book/courses/inference-optimization/graphs/pools.md)
- 正文　[两张图怎样安全地共用同一块临时空间](../../book/courses/inference-optimization/graphs/sharing.md)
- 正文　[选择常驻程序时，峰值显存应该怎样算](../../book/courses/inference-optimization/graphs/budget.md)
- 阶段实践四　[给变长请求安排重放区域和结果缓冲](../../book/courses/inference-optimization/graphs/practice.md)

</details>

<p id="topic-inference-optimization-5" class="outline-topic"><span>多批次在途时的正确性与性能</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-17" class="outline-chapter" data-keys="">
<summary><span>17</span><strong>异步拷贝、流间事件与双缓冲</strong><small>正文</small></summary>
<p class="chapter-points">锁页与主机访问 · 三条流的读写依赖 · 区间重叠的最小份数证明 · 双缓冲、三缓冲和提前提交的实测</p>

- 正文　[锁页内存与异步拷贝的完成时刻](../../book/courses/inference-optimization/inflight/transfer.md)
- 正文　[双缓冲的跨流依赖与事件放置](../../book/courses/inference-optimization/inflight/fences.md)
- 正文　[从启动间隔与最后一次读取推导缓冲份数](../../book/courses/inference-optimization/inflight/buffers.md)
- 正文　[从设备时间线区分缓冲容量与提交顺序的影响](../../book/courses/inference-optimization/inflight/overlap.md)

</details>

<details id="chapter-inference-optimization-18" class="outline-chapter" data-keys="">
<summary><span>18</span><strong>混合批次的合法填充与结果回收</strong><small>正文</small></summary>
<p class="chapter-points">从分页元数据恢复取行与写槽 · 下一步才能读到的填充错误 · 随机流、归约与专家容量 · 取消期间的结果归属和回收</p>

- 正文　[混合批次的输入行、输出索引与分页地址](../../book/courses/inference-optimization/inflight/packing.md)
- 正文　[填充行写错 KV，为什么当前输出仍然正确](../../book/courses/inference-optimization/inflight/invisible.md)
- 正文　[填充行怎样改变随机数分配与归约结果](../../book/courses/inference-optimization/inflight/random.md)
- 正文　[请求取消与批次重排后的结果归属](../../book/courses/inference-optimization/inflight/cancel.md)

</details>

<details id="chapter-inference-optimization-19" class="outline-chapter" data-keys="">
<summary><span>19</span><strong>投机验证的动态接受长度与状态提交</strong><small>正文</small></summary>
<p class="chapter-points">验证树的位置与祖先掩码 · 目标抽样、命中概率和提前终止 · 非连续路径的收拢与发布 · 固定随机数时的 top-k 分歧</p>

- 正文　[验证树的行布局、位置编码与祖先掩码](../../book/courses/inference-optimization/inflight/tree.md)
- 正文　[从目标分布抽样，确定验证树的接受长度](../../book/courses/inference-optimization/inflight/walk.md)
- 正文　[验证结束后，怎样只提交被选路径的 KV](../../book/courses/inference-optimization/inflight/commit.md)
- 正文　[投机验证中，Top-k 成员与采样边界怎样改变输出](../../book/courses/inference-optimization/inflight/compare.md)

</details>

<details id="chapter-inference-optimization-20" class="outline-chapter" data-keys="">
<summary><span>20</span><strong>递推状态、专家路由与多模态输入的动态执行</strong><small>正文</small></summary>
<p class="chapter-points">卷积与矩阵的检查点恢复 · 固定网格与专家分块数 · 图像网格与语音有效长度 · 多批次在途时的更新、切换与回退</p>

- 正文　[递推模型回退一步，哪些状态必须恢复](../../book/courses/inference-optimization/inflight/recurrent.md)
- 正文　[MoE 路由改变时，固定的 CUDA 图执行多少工作](../../book/courses/inference-optimization/inflight/experts.md)
- 正文　[多模态前缀的特征行数与下一步位置](../../book/courses/inference-optimization/inflight/positions.md)
- 正文　[多批次在途时，何时更新数据、切换程序或回退](../../book/courses/inference-optimization/inflight/fallback.md)
- 阶段实践五　[为在途的验证批次设计一次可恢复的执行](../../book/courses/inference-optimization/inflight/practice.md)

</details>

<p id="topic-inference-optimization-6" class="outline-topic"><span>部署选择与跨层验证</span><a href="#course-inference-optimization">回到课首 ↑</a></p>

<details id="chapter-inference-optimization-21" class="outline-chapter" data-keys="">
<summary><span>21</span><strong>导出、提前编译与推理引擎的形状范围</strong><small>正文</small></summary>
<p class="chapter-points">导出模型的输入约束和状态接口 · AOTInductor 的交付物 · TensorRT 的优化配置、执行上下文和插件边界 · 首次成本转移到何处 · 超出范围时如何处理</p>

- 正文　[导出模型的输入约束与状态写回](../../book/courses/inference-optimization/deploy/contract.md)
- 正文　[AOTInductor 怎样把导出图编译成交付物](../../book/courses/inference-optimization/deploy/package.md)
- 正文　[TensorRT 动态形状、优化配置与执行上下文](../../book/courses/inference-optimization/deploy/profiles.md)
- 正文　[形状越界时的拆批、等待和备用路径](../../book/courses/inference-optimization/deploy/routing.md)

</details>

<details id="chapter-inference-optimization-22" class="outline-chapter" data-keys="">
<summary><span>22</span><strong>异构设备的布局转换、精度与回退代价</strong><small>正文</small></summary>
<p class="chapter-points">同一逻辑批次交给不同后端 · 算子能力与实际执行位置 · 跨设备搬运、格式重排与同步 · 首个偏离位置和整轮结果 · 能否迁移原有编译策略</p>

- 正文　[异构后端怎样接收有步幅的张量](../../book/courses/inference-optimization/deploy/layout.md)
- 正文　[跨设备回退的复制量、同步与返回接口](../../book/courses/inference-optimization/deploy/boundary.md)
- 正文　[分数误差怎样改变贪心选词和下一轮输入](../../book/courses/inference-optimization/deploy/rounding.md)
- 正文　[异构子图的放置、迁移成本与状态一致性](../../book/courses/inference-optimization/deploy/port.md)

</details>

<details id="chapter-inference-optimization-23" class="outline-chapter" data-keys="">
<summary><span>23</span><strong>从请求表到设备轨迹的两轮全模型追踪</strong><small>正文</small></summary>
<p class="chapter-points"><b>逐层恢复调用</b>　形状、守卫、计划、分段和设备活动 · 词表取行、采样、输出与下一轮</p>
<p class="chapter-points"><b>建立归因</b>　版本与调用者 · 对齐未捕获和重放的结果 · 每次只替换一项决策 · 哪一处变化影响关键路径</p>

- 正文　[两轮 vLLM 执行中的请求表、位置与 KV 页号](../../book/courses/inference-optimization/deploy/requests.md)
- 正文　[vLLM 的模型分图与多规格 CUDA Graph 捕获](../../book/courses/inference-optimization/deploy/backbone.md)
- 正文　[从图启动追到注意力写页、词表投影与选词](../../book/courses/inference-optimization/deploy/activities.md)
- 正文　[分段 CUDA Graph 重放的收益与对照实验](../../book/courses/inference-optimization/deploy/attribution.md)

</details>

<details id="chapter-inference-optimization-24" class="outline-chapter" data-keys="">
<summary><span>24</span><strong>前缀缓存与形状分桶的联合实验</strong><small>正文</small></summary>
<p class="chapter-points">前缀命中后仍需计算的位置 · 单独开启和同时开启 · 差中之差与相同桶反例 · 分开核算首次、稳态、驻留与排队 · 换一组到达和长度分布检验结论</p>

- 正文　[前缀缓存命中后，哪些位置还要重新计算](../../book/courses/inference-optimization/deploy/prefix.md)
- 正文　[前缀复用和形状分桶怎样共同改变设备工作](../../book/courses/inference-optimization/deploy/buckets.md)
- 正文　[前缀缓存的数值差异与后继生成](../../book/courses/inference-optimization/deploy/history.md)
- 正文　[两套分桶的启动成本与前缀复用后的时间、显存变化](../../book/courses/inference-optimization/deploy/measurement.md)
- 正文　[到达时间如何改变混批、首词延迟与部署选择](../../book/courses/inference-optimization/deploy/service.md)
- 阶段实践六　[为一条未见的部署记录设计复核与回退方案](../../book/courses/inference-optimization/deploy/practice.md)

</details>

</details>

## 8　自动优化与软硬件协同

<details id="course-discrete-optimization" class="outline-course" data-keys="搜索空间、离散优化、动态规划、整数规划、线性规划、对偶、ILP、最小割、复杂度、近似算法">
<summary>离散优化与编译决策 <small>· 8 章</small></summary>

动态规划、图算法、网络流与割、线性对偶、整数与约束优化、求解代价、近似与误差界

<p id="topic-discrete-optimization-1" class="outline-topic"><span>动态规划、共享图与网络流</span></p>

<details id="chapter-discrete-optimization-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从程序选择到优化问题</strong><small>规划中</small></summary>
<p class="chapter-points">决策变量和可行域 · 硬约束与软目标 · 多目标和 Pareto 前沿 · 反例检查模型遗漏</p>

</details>

<details id="chapter-discrete-optimization-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>动态规划与图算法</strong><small>规划中</small></summary>
<p class="chapter-points">矩阵链和区间递推 · 最短路与有向无环图 · 树上的实现选择 · 共享子图破坏了什么</p>

</details>

<details id="chapter-discrete-optimization-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>共享子图如何改变动态规划的状态</strong><small>规划中</small></summary>
<p class="chapter-points">写出树上递推所需的边界状态 · 由两个消费者构造重复计价 · 比较复制、记忆化和共享决策 · 换一条分割线后状态数怎样增长</p>

</details>

<details id="chapter-discrete-optimization-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>流、割与划分</strong><small>规划中</small></summary>
<p class="chapter-points">容量与守恒 · 最大流最小割 · 计算放置和保存边界 · 超出二分模型的情形</p>

</details>

<p id="topic-discrete-optimization-2" class="outline-topic"><span>松弛、求解与近似保证</span></p>

<details id="chapter-discrete-optimization-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>线性松弛与对偶证书</strong><small>规划中</small></summary>
<p class="chapter-points">可行域、目标与松弛 · 原问题和对偶的可行解如何给出界 · 互补松弛和不可行证书 · 与 循环变换与多面体编译 的仿射约束对读</p>

</details>

<details id="chapter-discrete-optimization-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>整数与约束优化</strong><small>规划中</small></summary>
<p class="chapter-points">二元变量和互斥 · 时间、内存与资源限制 · 整数规划和约束求解 · 下界与最优性间隙 · 用一份分块传输分别比较时间展开、先选路后排序和约束搜索</p>

</details>

<details id="chapter-discrete-optimization-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>分支定界、割与最优性间隙</strong><small>规划中</small></summary>
<p class="chapter-points">变量传播与分支 · 分支定界和割 · 对称性与等价编码 · 超时仍有可行解时怎样报告 · 将解映回原始程序核验</p>

</details>

<details id="chapter-discrete-optimization-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>复杂度与近似</strong><small>规划中</small></summary>
<p class="chapter-points">归约和问题难度 · 贪心算法及其反例 · 松弛与舍入 · 分解、限时求解和解的质量</p>

</details>

</details>

<details id="course-performance-modeling" class="outline-course" data-keys="性能建模、性能模型、性能预测、Cost Model、代价模型、统计推断、性能计数器">
<summary>性能测量与建模 <small>· 9 章</small></summary>

测量边界、统计推断、算力与带宽、时延吞吐、组合性能、模型校准、样本外预测与反事实

<p id="topic-performance-modeling-1" class="outline-topic"><span>计时、抽样与版本比较</span></p>

<details id="chapter-performance-modeling-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>测量的对象和边界</strong><small>规划中</small></summary>
<p class="chapter-points">端到端、设备与单个内核 · 异步计时和同步位置 · 预热、缓存和首次编译 · 如何选基线</p>

</details>

<details id="chapter-performance-modeling-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>计时分布与测量偏差</strong><small>规划中</small></summary>
<p class="chapter-points">区分均值、中位数和尾分位数 · 单个版本反复运行的分布 · 预热、频率漂移、并发与异常值 · 识别相邻样本的相关性 · 选定抽样单位，估计不确定性</p>

</details>

<details id="chapter-performance-modeling-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>配对实验与性能差异的估计</strong><small>规划中</small></summary>
<p class="chapter-points">构造先测甲再测乙会得出错误排序的实验 · 按输入配对并随机化次序 · 对差值或比值估计效应量和区间 · 处理多重比较 · 为筛出的优胜者单独复测</p>

</details>

<p id="topic-performance-modeling-2" class="outline-topic"><span>性能上界与资源瓶颈</span></p>

<details id="chapter-performance-modeling-4" class="outline-chapter" data-keys="roofline">
<summary><span>4</span><strong>工作量、流量与 Roofline 上界</strong><small>规划中</small></summary>
<p class="chapter-points">有效计算与实际指令 · 不同层次的字节数 · 算术强度与 Roofline · 达不到上界的原因</p>

</details>

<details id="chapter-performance-modeling-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>从下界到机器瓶颈</strong><small>规划中</small></summary>
<p class="chapter-points">算法最少搬运量、程序请求流量和实际链路字节 · 同一算术强度在不同存储层的意义 · Roofline 能排除什么 · 用相反预测设计微基准</p>

</details>

<details id="chapter-performance-modeling-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>从延迟、吞吐和并发推算时间</strong><small>规划中</small></summary>
<p class="chapter-points">延迟、吞吐和排队 · 指令混合与并发 · 容量、驻留与瓶颈转移 · 分块和流水模型</p>

</details>

<p id="topic-performance-modeling-3" class="outline-topic"><span>组合性能与模型校准</span></p>

<details id="chapter-performance-modeling-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>组合程序的性能</strong><small>规划中</small></summary>
<p class="chapter-points">串行、并行和部分重叠 · 启动、同步与尾部 · 多设备通信 · 关键路径</p>

</details>

<details id="chapter-performance-modeling-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>不稳定输入与服务时间</strong><small>规划中</small></summary>
<p class="chapter-points">从单次时延到分布 · 并发、队列与尾部 · 同步和回压 · 混合工作负载下何时失去可加性</p>

</details>

<details id="chapter-performance-modeling-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>模型校准与预测</strong><small>规划中</small></summary>
<p class="chapter-points">参数辨识 · 与硬件计数器对照 · 保留未参与拟合的负载 · 绝对时间、排序错误和失效条件 · 将解析、仿真与学习模型放到同一留出集，分别检验绝对时间、排序和解释 · 用未参与校准的输入检查预测偏差与排序错误</p>

</details>

</details>

<details id="course-autotuning" class="outline-course" data-keys="自动优化、AutoTune、Auto-tuning、Autotuning、搜索空间、程序表示学习、自动调优、代价模型、学习型编译">
<summary>自动调优与学习型编译 <small>· 16 章</small></summary>

候选空间、搜索与测量、性能模型和策略学习。用 MetaSchedule 追到整网重编译，用 MLGO 追到最终代码

<nav class="topic-jumps" aria-label="自动调优与学习型编译的专题"><a href="#topic-autotuning-1">候选空间、搜索与预算</a><a href="#topic-autotuning-2">测量、代价模型与样本偏差</a><a href="#topic-autotuning-3">在线策略与调优器评估</a><a href="#topic-autotuning-4">学习策略进入编译器以后</a><a href="#topic-autotuning-5">调度记录怎样回到模型</a><a href="#topic-autotuning-6">在 LLVM 中替换一次策略</a></nav>

<p id="topic-autotuning-1" class="outline-topic"><span>候选空间、搜索与预算</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>表示调度与算法候选</strong><small>规划中</small></summary>
<p class="chapter-points">配置向量、变换轨迹和程序草图 · 算法族与库选择 · 同一程序的多种编码和一种编码的合法取值 · 从表示还原可编译程序</p>

</details>

<details id="chapter-autotuning-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>候选空间的覆盖与表达能力</strong><small>规划中</small></summary>
<p class="chapter-points">从调度轨迹生成候选 · 等价去重、非法剪枝与硬件可行性 · 与人工强基线比较空间的上限 · 找到无法表达的方案</p>

</details>

<details id="chapter-autotuning-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>调度候选的生成与搜索</strong><small>规划中</small></summary>
<p class="chapter-points">从网格和随机基线出发 · 设计邻域、变异、交叉和束搜索 · 比较哪些候选可以互相到达 · 在已知全部测量的空间重放搜索，定位局部最优和过早收敛</p>

</details>

<details id="chapter-autotuning-4" class="outline-chapter" data-keys="贝叶斯优化、bayesian optimization">
<summary><span>4</span><strong>怎样在探索与利用之间分配测量预算</strong><small>规划中</small></summary>
<p class="chapter-points"><b>多臂老虎机</b>　只揭示已测候选的结果 · 探索与利用 · 把下一次测量给哪个候选</p>
<p class="chapter-points"><b>贝叶斯优化</b>　用代理模型从已测配置推测未测配置 · 由预测与不确定性构造采集函数</p>
<p class="chapter-points"><b>两种测量预算</b>　批量选择、延迟反馈和提前停止 · 比较按试验次数与按总时间分配预算</p>

</details>

<p id="topic-autotuning-2" class="outline-topic"><span>测量、代价模型与样本偏差</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>测量系统</strong><small>规划中</small></summary>
<p class="chapter-points">编译与运行队列 · 失败和超时 · 噪声与重复测量 · 数据库和记录复用</p>

</details>

<details id="chapter-autotuning-6" class="outline-chapter" data-keys="cost model">
<summary><span>6</span><strong>从程序表示预测性能</strong><small>规划中</small></summary>
<p class="chapter-points">用一对算术量相同、访存不同的程序比较手工特征、循环树和依赖图 · 研究程序表示学习怎样保留循环次序、复用和目标特征 · 时间回归与成对排序 · 从预测分布估计不确定性</p>

</details>

<details id="chapter-autotuning-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>搜索怎样改变训练数据</strong><small>规划中</small></summary>
<p class="chapter-points">训练样本由先前的选择决定 · 按程序族、形状和目标留出 · 检查预测区间的覆盖率和排序误差 · 主动采样与跨设备校准 · 比较模型选中程序和实测最优程序的差距</p>

</details>

<p id="topic-autotuning-3" class="outline-topic"><span>在线策略与调优器评估</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>学习优化策略与在线适配</strong><small>规划中</small></summary>
<p class="chapter-points">从给完整程序打分到逐步选择变换 · 用依赖和资源分析排除不可行的动作 · 把最终时间反馈给一串决定 · 冷启动、输入分桶与长尾 · 重调和切换的开销</p>

</details>

<details id="chapter-autotuning-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>实现和评价调优器</strong><small>规划中</small></summary>
<p class="chapter-points">小空间的真实最优解 · 相同预算下比较 · 分别替换候选、模型和搜索器 · 错失最优的原因</p>

</details>

<p id="topic-autotuning-4" class="outline-topic"><span>学习策略进入编译器以后</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-10" class="outline-chapter" data-keys="ansor、autotvm">
<summary><span>10</span><strong>从 AutoTVM 模板到 Ansor 与 MetaSchedule</strong><small>规划中</small></summary>
<p class="chapter-points">模板调优、Ansor 的分层候选和 MetaSchedule 的采样轨迹 · 固定内核对照表达范围、采样分布与回放</p>

</details>

<details id="chapter-autotuning-11" class="outline-chapter" data-keys="mlgo">
<summary><span>11</span><strong>MLGO 内联决策的收益与开销</strong><small>规划中</small></summary>
<p class="chapter-points">以 MLGO 的内联决策为例 · 从调用点提取特征 · 分离必须满足的条件与可预测的策略 · 代码大小、后续机会和推理耗时</p>

</details>

<details id="chapter-autotuning-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>寄存器驱逐与延迟反馈</strong><small>规划中</small></summary>
<p class="chapter-points">面对同一组活跃区间构造合法候选 · 比较启发式和学习策略 · 驱逐怎样改变后续状态 · 分开统计溢出、最终代码质量与编译时间</p>

</details>

<p id="topic-autotuning-5" class="outline-topic"><span>调度记录怎样回到模型</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-13" class="outline-chapter" data-keys="metaschedule">
<summary><span>13</span><strong>从模型中提取调优任务</strong><small>规划中</small></summary>
<p class="chapter-points">在 TVM 中追一个 Relax 调用与相应 PrimFunc · 任务抽取、重复次数与目标信息 · 哪些算子没有进入调优 · 由原语轨迹还原实际候选</p>

</details>

<details id="chapter-autotuning-14" class="outline-chapter" data-keys="调优记录">
<summary><span>14</span><strong>调优记录的匹配、复用与模型重编译</strong><small>规划中</small></summary>
<p class="chapter-points">从生成、构建、测量到数据库键与查询 · 比较匹配、失配和缺失记录 · 重新构建模型，核实实际进入目标代码的版本 · 对照单核排名和整网变化</p>

</details>

<p id="topic-autotuning-6" class="outline-topic"><span>在 LLVM 中替换一次策略</span><a href="#course-autotuning">回到课首 ↑</a></p>

<details id="chapter-autotuning-15" class="outline-chapter" data-keys="策略学习">
<summary><span>15</span><strong>MLGO 的训练样本与延迟奖励</strong><small>规划中</small></summary>
<p class="chapter-points">从 MLGO 内联或寄存器驱逐的一项决定追特征、合法动作、记录和延迟奖励 · 划分程序族，复核样本缺失与策略偏差 · 分清编译器内采集与外部训练</p>

</details>

<details id="chapter-autotuning-16" class="outline-chapter" data-keys="">
<summary><span>16</span><strong>模型输出怎样改变代码</strong><small>规划中</small></summary>
<p class="chapter-points">核实模型加载、调用和异常处理 · 在可比预算下切换启发式与学习策略 · 回查一处实际改变的调用点或溢出 · 统计代码质量、编译开销及未见程序上的退化</p>

</details>

</details>

<details id="course-program-synthesis" class="outline-course" data-keys="程序合成、生成式编译、超优化、程序综合、张量程序超优化、生成式优化">
<summary>程序综合与生成式优化 <small>· 8 章</small></summary>

规格、枚举与剪枝、SMT 和反例引导合成、超优化、张量程序搜索、生成式优化和独立验证

<p id="topic-program-synthesis-1" class="outline-topic"><span>规格、枚举与反例引导</span></p>

<details id="chapter-program-synthesis-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>规格与程序空间</strong><small>规划中</small></summary>
<p class="chapter-points">等式、例子和类型 · 文法与程序草图 · 语义等价与代价 · 搜索范围的选择</p>

</details>

<details id="chapter-program-synthesis-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>枚举与约束合成</strong><small>规划中</small></summary>
<p class="chapter-points">自底向上生成 · 去除等价候选 · 约束编码 · 局部超优化</p>

</details>

<details id="chapter-program-synthesis-3" class="outline-chapter" data-keys="superoptimization">
<summary><span>3</span><strong>受限指令集的超优化</strong><small>规划中</small></summary>
<p class="chapter-points">取固定宽度的短整数程序 · 枚举到代价界 · 以语义剪枝 · 对溢出和未定义条件生成验证式 · 报告最优性在哪个空间成立</p>

</details>

<details id="chapter-program-synthesis-4" class="outline-chapter" data-keys="cegis">
<summary><span>4</span><strong>反例引导的归纳合成 CEGIS</strong><small>规划中</small></summary>
<p class="chapter-points">生成、检查与细化 · 从反例排除一类候选 · 证明失败与求解未知 · 有限测试的边界</p>

</details>

<p id="topic-program-synthesis-2" class="outline-topic"><span>张量程序搜索与验证</span></p>

<details id="chapter-program-synthesis-5" class="outline-chapter" data-keys="mirage">
<summary><span>5</span><strong>张量程序超优化与多层搜索</strong><small>规划中</small></summary>
<p class="chapter-points">候选如何同时改变图、分块和局部计算 · 与等价饱和、模板选择、调度搜索分别比较 · 形状、共享和存储怎样限制候选 · 以 Mirage 追踪多层程序表示、搜索剪枝和概率验证各自的限制</p>

</details>

<details id="chapter-program-synthesis-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>验证与剪枝的代价</strong><small>规划中</small></summary>
<p class="chapter-points">廉价指纹、数值筛选与证明条件 · 误拒绝和误接受 · 求解超时、生成失败与真实错误 · 将剩余候选独立编译计时</p>

</details>

<p id="topic-program-synthesis-3" class="outline-topic"><span>生成模型与优化评估</span></p>

<details id="chapter-program-synthesis-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>生成模型参与优化</strong><small>规划中</small></summary>
<p class="chapter-points">生成调度、IR 或设备代码 · 提供机器约束 · 编译诊断和性能反馈 · 候选修复与复查</p>

</details>

<details id="chapter-program-synthesis-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>如何评价一次生成式优化</strong><small>规划中</small></summary>
<p class="chapter-points">固定模型和搜索预算 · 隔离工具与反馈贡献 · 隐藏输入和独立验证 · 失败样本、成本与泛化</p>

</details>

</details>

<details id="course-architecture-simulation" class="outline-course" data-keys="性能仿真、架构仿真、软硬件协同、设计空间探索、体系结构仿真、软硬件协同设计">
<summary>体系结构仿真与软硬件协同设计 <small>· 15 章</small></summary>

功能与时序模型、GPU 和阵列建模、能耗面积、仿真校准、Gemmini、Timeloop 与 Accelergy、编译与硬件联合搜索

<p id="topic-architecture-simulation-1" class="outline-topic"><span>机器模型与证据</span></p>

<details id="chapter-architecture-simulation-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>仿真要回答什么</strong><small>规划中</small></summary>
<p class="chapter-points">功能模拟与计数模型 · 离散事件、轨迹驱动和逐周期模拟 · 所需粒度与可用数据</p>

</details>

<details id="chapter-architecture-simulation-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>构造时序模型</strong><small>规划中</small></summary>
<p class="chapter-points">队列、流水级和事件 · 容量与仲裁 · 背压与并发请求 · 用极小程序手工核对</p>

</details>

<details id="chapter-architecture-simulation-3" class="outline-chapter" data-keys="accel-sim">
<summary><span>3</span><strong>GPU 仿真</strong><small>规划中</small></summary>
<p class="chapter-points">沿 Accel-Sim 分析轨迹 · 指令调度与执行资源 · 缓存和显存 · 旧轨迹不能回答的架构变化 · 独立核对一次指令计数和一次访存预测 · 在未参与校准的内核检验瓶颈归因</p>

</details>

<details id="chapter-architecture-simulation-4" class="outline-chapter" data-keys="timeloop">
<summary><span>4</span><strong>阵列与数据流建模</strong><small>规划中</small></summary>
<p class="chapter-points">用 Timeloop 表达层次存储和映射 · 空间展开、复用与传输 · 用 Accelergy 估计能耗 · 面积和工艺假设</p>

</details>

<details id="chapter-architecture-simulation-5" class="outline-chapter" data-keys="accelergy">
<summary><span>5</span><strong>从部件活动到能耗面积</strong><small>规划中</small></summary>
<p class="chapter-points">访问计数与事件能量 · 静态和动态部分 · 工艺、频率与内存模型假设 · 误差怎样影响设计排序</p>

</details>

<details id="chapter-architecture-simulation-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>校准与可信范围</strong><small>规划中</small></summary>
<p class="chapter-points">组件微基准 · 端到端误差与误差抵消 · 设计排序是否可靠 · 未参与校准的工作负载</p>

</details>

<p id="topic-architecture-simulation-2" class="outline-topic"><span>架构与映射的联合选择</span></p>

<details id="chapter-architecture-simulation-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>硬件设计空间探索</strong><small>规划中</small></summary>
<p class="chapter-points">算力、容量、端口和互连 · 面积、功耗和带宽预算 · 支配关系和 Pareto 前沿</p>

</details>

<details id="chapter-architecture-simulation-8" class="outline-chapter" data-keys="">
<summary><span>8</span><strong>编译映射与硬件联合搜索</strong><small>规划中</small></summary>
<p class="chapter-points">固定映射的对照 · 为每台机器分配搜索预算 · 搜索误差与模拟误差 · 多负载稳健性</p>

</details>

<details id="chapter-architecture-simulation-9" class="outline-chapter" data-keys="">
<summary><span>9</span><strong>改变机器后哪些证据还可用</strong><small>规划中</small></summary>
<p class="chapter-points">固定轨迹回放和重新编译分别回答什么 · 改动指令、同步与存储后检验旧映射 · 每种硬件独立优化和等预算比较 · 不确定参数的敏感性</p>

</details>

<details id="chapter-architecture-simulation-10" class="outline-chapter" data-keys="">
<summary><span>10</span><strong>提出一种新硬件能力</strong><small>规划中</small></summary>
<p class="chapter-points">提出指令粒度、同步或存储扩展 · 给 IR 增加表达能力 · 重新选择映射 · 与只改软件的基线比较 · 未见负载和敏感性分析</p>

</details>

<p id="topic-architecture-simulation-3" class="outline-topic"><span>从参数化阵列到硬件表示</span></p>

<details id="chapter-architecture-simulation-11" class="outline-chapter" data-keys="">
<summary><span>11</span><strong>Gemmini 的阵列与存储参数</strong><small>规划中</small></summary>
<p class="chapter-points">从 Gemmini 选定阵列参数、片上容量与数据流 · 手推分块和供数限制 · 修改参数后重新检查软件接口</p>

</details>

<details id="chapter-architecture-simulation-12" class="outline-chapter" data-keys="">
<summary><span>12</span><strong>用 Timeloop 与 Accelergy 对照映射和能耗</strong><small>规划中</small></summary>
<p class="chapter-points">用 Timeloop 与 Accelergy 对照映射、部件活动和能耗估计 · 与独立事件轨迹对齐 · 指出参数无法对应的部分</p>

</details>

<details id="chapter-architecture-simulation-13" class="outline-chapter" data-keys="circt、高层次综合">
<summary><span>13</span><strong>用 CIRCT 对照硬件生成和程序生成</strong><small>规划中</small></summary>
<p class="chapter-points">用 CIRCT 的硬件表示读一个寄存器与组合逻辑片段 · 追踪状态、端口和时钟 · 同一数据依赖在时间复用、空间展开和流水电路中的不同含义</p>

</details>

<p id="topic-architecture-simulation-4" class="outline-topic"><span>修改阵列后重新选择程序</span></p>

<details id="chapter-architecture-simulation-14" class="outline-chapter" data-keys="gemmini">
<summary><span>14</span><strong>从生成器参数到软件接口</strong><small>规划中</small></summary>
<p class="chapter-points">以第六部的 Gemmini 基线固定计算、输入与精度 · 只改一项阵列或存储参数 · 重新生成硬件与软件配置，核对头文件和映射限制 · 找出旧程序先失效的地方</p>

</details>

<details id="chapter-architecture-simulation-15" class="outline-chapter" data-keys="">
<summary><span>15</span><strong>验证机器和映射各自的贡献</strong><small>规划中</small></summary>
<p class="chapter-points">对可行组合分别保留旧映射和重新调优的映射 · 对齐功能结果与动作计数 · 对照周期模型和独立轨迹 · 在留出形状上辨别预测误差与错误排序</p>

</details>

</details>

<details id="course-research-methods" class="outline-course" data-keys="研究方法、论文阅读、复现、消融、负结果、研究设计">
<summary>研究方法与独立课题 <small>· 7 章</small></summary>

文献与原始证据、理论命题、算法和系统研究、复现与反驳、公开可检验的独立课题

<p id="topic-research-methods-1" class="outline-topic"><span>阅读、提问与复现</span></p>

<details id="chapter-research-methods-1" class="outline-chapter" data-keys="">
<summary><span>1</span><strong>从文献到可检验的问题</strong><small>规划中</small></summary>
<p class="chapter-points">追回原始定义、前置工作与代码 · 复原论文的关键实验 · 找到未覆盖的输入 · 写出能推翻主张的观察</p>

</details>

<details id="chapter-research-methods-2" class="outline-chapter" data-keys="">
<summary><span>2</span><strong>复现一条结论</strong><small>规划中</small></summary>
<p class="chapter-points">区分方法、实现与实验环境 · 固定基线和评价口径 · 复原一张关键表或证明中的关键界 · 对无法重现的环节给出可继续检验的解释</p>

</details>

<p id="topic-research-methods-2" class="outline-topic"><span>理论、算法与系统研究</span></p>

<details id="chapter-research-methods-3" class="outline-chapter" data-keys="">
<summary><span>3</span><strong>理论研究中的反例与构造性证明</strong><small>规划中</small></summary>
<p class="chapter-points">必要条件和充分条件 · 最小反例 · 构造性证明和复杂度界 · 含共享使用者的融合规则 · 只有论文与模型时用手算、穷举和证明分别检验什么</p>

</details>

<details id="chapter-research-methods-4" class="outline-chapter" data-keys="">
<summary><span>4</span><strong>算法研究中的精确解与近似质量</strong><small>规划中</small></summary>
<p class="chapter-points">小规模精确解 · 有竞争力的基线 · 搜索误差与表示损失 · 近似质量和计算预算</p>

</details>

<details id="chapter-research-methods-5" class="outline-chapter" data-keys="">
<summary><span>5</span><strong>系统研究中的实现、对照与消融</strong><small>规划中</small></summary>
<p class="chapter-points">在真实编译器中实现可开关的修改 · 记录首次分歧 · 对照、消融与负结果 · 跨负载和目标复验</p>

</details>

<p id="topic-research-methods-3" class="outline-topic"><span>负结果与独立课题</span></p>

<details id="chapter-research-methods-6" class="outline-chapter" data-keys="">
<summary><span>6</span><strong>迁移、反例与负结果</strong><small>规划中</small></summary>
<p class="chapter-points">换模型、机器、输入分布和预算 · 哪个主张应当仍成立 · 何时应缩小结论范围 · 补充验证和替代解释 · 保留反例和失败材料</p>

</details>

<details id="chapter-research-methods-7" class="outline-chapter" data-keys="">
<summary><span>7</span><strong>独立课题与研究交流</strong><small>规划中</small></summary>
<p class="chapter-points">把问题、方法和证据组织成论证 · 可复现材料 · 局限和替代解释 · 换人复核与后续工作 · 将独立复现所需的输入、运行条件和未解决的反例随文交付</p>

</details>

</details>
