# 实验目录

[实验环境矩阵](./environments/README.md) · [项目版本和升级记录](./environments/RELEASES.md) · [版本清单](./environments/releases.json)

只想先试一项，可以从仓库根或解压目录运行 `python3 examples/environments/check.py --list`。例如 `--lab gemm` 只检查对读流水产物需要的 Python。换成 `--profile triton`，才检查重新编译用的 Triton。每个 ZIP 都附带同一版说明和检查程序。

完整项目可以从 [Toy Compiler 的源码路线](./traditional/README.md)和 [MLIR 的构造实验](./mlir/ir-construction/README.md)开始。准备自己写编译器，可选[传统编译独立工程](./traditional/workshop/README.md)或[基于 MLIR 的编译器构造与演进](./mlir/workshop/README.md)。按领域查阅时，可先看 [Triton](./triton/README.md)、[硬件](./hardware/README.md)、[Inductor](./pytorch-compiler/inductor/README.md)或 [TVM](./tvm/README.md) 的实验索引。跨课程使用的[模型](./shared/models/mini_decoder.py)随相应下载包提供。


[按课下载实验包](./labs/index.md) · [教学编译器项目](./traditional/workshop/labs/01-project.md) · [编译产物对读](./labs/artifacts.md) · [返回教材](../README.md)

想做一项实验，先选下表中的问题。**进入第二列第一个链接指向的目录，再运行命令。** 第一项实验的依赖尽量少，其余步骤有各自的工具版本。网站提供按课解压的 ZIP，已经带上所需的同仓库文件。每次解压到新目录，保留 `examples/` 下的相对位置。

## 从普通电脑开始

| 先观察什么 | 工作目录和手册 | 第一次运行 |
|---|---|---|
| 乘法器和处理器何时交付结果 | [教学处理器](./computer-architecture/processor/) · [乘法器采样](./computer-architecture/processor/results/multiply.json) · [整机实验](./computer-architecture/processor/MACHINE.md) · [五级流水](./computer-architecture/processor/PIPELINE.md) · [缓存与主存请求](./computer-architecture/processor/STORAGE.md) | `python3 run.py` |
| 作用域里的同名变量 | [传统编译器](./traditional/) | `python3 -m toycc programs/shadow.toy --run true 10` |
| 从数值、日志和调用记录还原系统边界 | [架构实验](./compiler-architecture/boundaries/) · [VM 实调](./compiler-architecture/boundaries/results/tvm-deploy.txt) | `python3 observe.py` |
| 查明参数、状态和广播轴留在哪份表示里 | [表示对照](./compiler-architecture/representations/) · [导出记录](./compiler-architecture/representations/results/exports.txt) | `python3 axes.py` |
| 为什么没有选到预期的实现 | [图分析与布局](./compiler-architecture/planning/) · [CPU 调用记录](./compiler-architecture/planning/results/native.txt) | `python3 choices.py` |
| 一次失败后能否重试 | [执行计划与交付](./compiler-architecture/execution/) · [失败与通知](./compiler-architecture/execution/results/native.txt) | `python3 plan.py` |
| 动态批量下何时选择哪个版本 | [时间线实验](./compiler-architecture/versions/) · [发布记录](./compiler-architecture/versions/results/registry.txt) | `python3 study.py` |
| 哪段计算值得交给另一台设备 | [分区与调度](./compiler-architecture/targets/) · [库与内核的实调](./compiler-architecture/targets/results/device.txt) | `python3 placement.py` |
| 已经写出一项结果后从哪里恢复 | [动态编译](./compiler-architecture/feedback/) · [两种侧出口](./compiler-architecture/feedback/results/native.txt) · [剖面与复跑](./compiler-architecture/feedback/results/pgo.txt) | `python3 study.py` |
| 改变一项需求以后，原系统还能用吗 | [系统演进与兼容](./compiler-architecture/evolution/) · [有限空间的复查表](./compiler-architecture/evolution/results/table.txt) | `python3 rows.py` |
| 自己的张量语言如何生成 CPU 和设备程序 | [MiniTensor](./compiler-architecture/minitensor/) · [多前端](./compiler-architecture/minitensor/FRONTENDS.md) · [张量语言](./compiler-architecture/minitensor/TENSORS.md) · [优化与调度](./compiler-architecture/minitensor/OPTIMIZATION.md) · [动态部署](./compiler-architecture/minitensor/VERSIONS.md) · [多目标](./compiler-architecture/minitensor/TARGETS.md) · [演进](./compiler-architecture/minitensor/EVOLUTION.md) · [驻留](./compiler-architecture/minitensor/RESIDENCY.md) · [独立实践](./compiler-architecture/minitensor/practice/README.md) | `python3 check.py` |
| 自己的前端要接收哪些输入 | [独立工程](./traditional/workshop/) | `python3 check.py --list` |
| 每次进入循环头从哪里读值 | [独立工程](./traditional/workshop/) · [第 4–6 项手册](./traditional/workshop/BRIDGE.md) | `python3 bridge.py --case count --trace` |
| 走回边时哪一个值会被覆盖 | [独立工程](./traditional/workshop/) · [后端手册](./traditional/workshop/MACHINE.md) | `python3 finish.py --case critical --trace` |
| 两条路都算出 3，合流后能确定吗 | [程序分析与优化](./program-analysis/dataflow/) · [逐路径与方程记录](./program-analysis/dataflow/results/run.txt) | `python3 lab.py` |
| 真实上界为何被拒绝，怎样检查一个不变式 | [抽象解释与数值域](./program-analysis/abstract/) · [区间和同余](./program-analysis/abstract/results/loop.txt) | `python3 loop.py` |
| 两路都算过加法，合流处能否复用 | [稀疏传播与全局优化](./program-analysis/sparse/) · [值编号记录](./program-analysis/sparse/results/gvn.txt) | `python3 lab.py propagate` |
| 哪次加法可以挪，最后一轮还要更新吗 | [表达式放置与循环优化](./program-analysis/placement/) · [递推与退出](./program-analysis/placement/results/stride.txt) | `python3 lab.py edges` |
| 两个指针能否指向同一处 | [指针、别名与内存依赖](./program-analysis/memory/) · [指向与合一](./program-analysis/memory/results/pointers.txt) | `python3 lab.py pointers` |
| 哪条摘要能把结果送回本次调用 | [跨过程推理与静态信息的边界](./program-analysis/calls/) · [制表记录](./program-analysis/calls/results/ifds.txt) | `python3 ifds.py` |
| 按需查询一个写者集合要解几行方程 | [按需求解、增量维护与分析精度](./program-analysis/precision/) · [查询记录](./program-analysis/precision/results/demand.txt) | `python3 demand.py` |
| 写入换一格，哪些重读和检查要恢复 | [实现一项分析并研究它](./program-analysis/project/) · [执行记录](./program-analysis/project/results/replay.txt) | `python3 replay.py` |
| 函数返回后还能读到哪个 x | [程序语义](./programming-languages/semantics/) | `python3 examples.py --check` |
| 一句话的前缀概率和结束概率 | [文本建模](./language-models/text/) | `python3 reports.py` |
| 第四次选择后有多少格历史 | [大模型推理原理](./inference-systems/) | `python3 run.py request` |
| 怎样从推理图追到生成程序、缓存更新和设备分派 | [推理图编译与运行时执行](./inference-optimization/) | `python3 read.py` · `python3 capture/report.py 7 --fx` · `python3 partition/report.py 12` · `python3 graphs/report.py 15` · `python3 inflight/report.py 19` · `python3 deploy/report.py 23` |
| 从单次生成到多请求调度，核对页复用、模型前向、采样、异步调度、编译重放、混合缓存、投机解码与服务回归 | [vLLM 推理引擎与编译实现](./vllm/) | `python3 read.py`（第 1–4 章） · `python3 schedule/read.py 5`（第 5–9 章） · `python3 runner/read.py 10`（第 10–15 章） · `python3 overlap/read.py 16`（第 16–19 章） · `python3 compile/read.py 20`（第 20–25 章） · `python3 hybrid/read.py 26`（第 26–27 章） · `python3 generation/read.py 28`（第 28–30 章） · `python3 regression/read.py 31`（第 31–32 章） |
| 两个进程如何共同生成，首选相同时怎样检查写错的历史 | [分布式推理系统](./distributed-inference/) | `python3 read.py` · `python3 read.py heads --layer 0` |
| 合批与拆组各启动了哪些内核 | [大模型推理算子与 GPU 优化](./inference-kernels/) | `python3 trace.py` |
| 两个请求分别从哪一行取分 | [独立取行练习](./inference-systems/workshop/) | `python3 check.py --list` |
| 在哪一层引入了异步搬运 | [Triton GEMM](./triton/gemm_pipeline/) | `python3 compare.py` |
| 三次矩阵库调用怎样变成一次 | [Inductor](./pytorch-compiler/inductor/) | `python3 calls.py` |
| 下一块数据过早到达会怎样 | [硬件模型](./hardware/) | `python3 gpu/async_pipeline/slot_model.py` |

用 Python 3.12 标准库可以运行整张表。前端的空入口需要自己实现。GEMM 和 Inductor 两条命令只读取已有编译产物。硬件模型给出可检查的事件顺序，实际芯片上的计时和硬件计数另见对应专题。

## CPU 上的模型与编译

下表按所需环境分开。PyTorch 初始实验使用 2.7.1+cpu，参考解释器为 Python 3.12。可在独立的虚拟环境里用 `python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu` 安装 CPU 版。需要接入 Hugging Face、不同版本 PyTorch 或 GPU 时，请按各手册另建环境。

| 实验 | 目录与参考记录 | 起点 |
|---|---|---|
| AI 编译通用原理第 1–3 章 | [全连接层和计算图](./compilation-principles/graphs/) · [四种捕获结果](./compilation-principles/graphs/results/capture.txt) | `python3 layer.py` |
| AI 编译通用原理第 4–7 章 | [张量计算与程序分析](./compilation-principles/tensors/) · [两行输出与一行输出](./compilation-principles/tensors/results/tensor_shift.txt) | `python3 coordinates.py` |
| AI 编译通用原理第 8–9 章 | [图改写与融合边界](./compilation-principles/transform/) · [双输出 CPU 代码](./compilation-principles/transform/results/pair.cpu.txt) | `python3 orders.py` |
| AI 编译通用原理第 10–12 章 | [循环调度与重算](./compilation-principles/schedules/) · [三份 TensorIR](./compilation-principles/schedules/results/blocks.txt) | `python3 matrix.py` |
| AI 编译通用原理第 13–15 章 | [地址、覆盖与异步交付](./compilation-principles/storage/) · [设备记录](./compilation-principles/storage/results/events.txt) | `python3 views.py` |
| AI 编译通用原理第 16–17 章 | [多版本编译与实现选择](./compilation-principles/versions/) · [计时与留出验证](./compilation-principles/versions/results/measure.txt) | `python3 dispatch.py` |
| AI 编译通用原理第 18 章 | [参数、状态与重算](./compilation-principles/state/) · [随机重算记录](./compilation-principles/state/results/replay.txt) | `python3 weights.py` |
| AI 编译通用原理第 19 章 | [动态结果与独立交付](./compilation-principles/selection/) · [设备端结果](./compilation-principles/selection/results/device.txt) | `python3 compact.py` |
| 张量代数第 1–5 章 | [坐标与归约](./tensor-algebra/coordinates/) · [窗口的八次读取](./tensor-algebra/coordinates/results/bounds.txt) · [单精度对照](./tensor-algebra/coordinates/results/library.txt) | `python3 trace_read.py` |
| 张量代数第 6–10 章 | [线性映射与重建](./tensor-algebra/reconstruction/) · [覆盖与转置](./tensor-algebra/reconstruction/results/windows.txt) · [二维滤波](./tensor-algebra/reconstruction/results/filters.txt) | `python3 readings.py` |
| 张量代数第 11–13 章 | [张量积与分解](./tensor-algebra/products/) · [展平次序](./tensor-algebra/products/results/maps.txt) · [三乘法](./tensor-algebra/products/results/factors.txt) | `python3 maps.py` |
| 张量代数第 14–16 章 | [指标与收缩](./tensor-algebra/contractions/) · [三次累加](./tensor-algebra/contractions/results/terms.txt) · [生成循环](./tensor-algebra/contractions/results/loops.mlir) | `python3 labels.py` |
| 张量代数第 17–19 章 | [路径、稀疏值与图信号](./tensor-algebra/algebras/) · [稀疏与浮点](./tensor-algebra/algebras/results/zeros.txt) · [结课验收](./tensor-algebra/algebras/check_project.py) | `python3 walks.py` |
| 解码与完整前缀重算 | [工作负载](./workloads/decoder/) · [逐步结果](./workloads/decoder/results/trace.json) | `python3 generate.py` |
| 训练与生成 | [小模型生成](./language-models/generation/) · [Transformer](./language-models/transformer/) | `python3 copying.py` |
| 分组查询注意力（GQA） | [模型核对](./language-models/checkpoint/) · [分组与梯度](./language-models/checkpoint/results/groups.txt) | `python3 groups.py` 无需下载模型权重 |
| 自行构造并演进 MLIR 编译器，从绑定树、检查消除到张量调度与语言扩展 | [基于 MLIR 的编译器构造与演进](./mlir/workshop/) | `python3 check.py --source` |
| 两种控制流表示 | [MLIR 20.1.8](./mlir/ir-construction/) · [转换结果](./mlir/ir-construction/results/choose-cf.mlir) | `mlir-opt results/choose.mlir --convert-scf-to-cf` |
| 加零改写与分析失效 | [MLIR 第 9–14 章](./mlir/scalar-compiler/) · [匹配记录](./mlir/scalar-compiler/results/pipeline.txt) | `mlir-opt inputs/twice.mlir --canonicalize` |
| 方言与范围保证 | [MLIR 第 15–21 章](./mlir/scalar-compiler/dialect/) · [三种模型](./mlir/scalar-compiler/dialect/results/comparisons.txt) | `python3 check.py` |
| 跨区域传播与比较替换 | [MLIR 第 22–26 章](./mlir/scalar-compiler/analysis/) · [两次求解](./mlir/scalar-compiler/analysis/results/feedback.txt) | `python3 check.py` |
| 跨方言转换与标量交付 | [MLIR 第 27–34 章](./mlir/scalar-compiler/conversion/) · [外部事件](./mlir/scalar-compiler/conversion/results/execution.txt) | `python3 check.py` |
| 张量值与结构化算子 | [MLIR 第 35–37 章](./mlir/tensor-compiler/structured/) · [偏置位置](./mlir/tensor-compiler/structured/results/calls.txt) | `python3 check.py` |
| 张量、缓冲与一条可调用的基线 | [MLIR 第 38–44 章](./mlir/tensor-compiler/buffers/) · [宿主调用](./mlir/tensor-compiler/buffers/results/calls.txt) | `python3 check.py` |
| 结构化调度与依赖 | [MLIR 第 45–50 章](./mlir/tensor-compiler/scheduling/) · [依赖与错序](./mlir/tensor-compiler/scheduling/results/wave.txt) · [调度对照](./mlir/tensor-compiler/scheduling/results/calls.txt) | `python3 check.py` |
| 向量语义与目标选择 | [MLIR 第 51–53 章](./mlir/tensor-compiler/vectors/) · [边界与掩码](./mlir/tensor-compiler/vectors/results/windows.txt) · [四版实测](./mlir/tensor-compiler/vectors/timings.txt) | `python3 check.py` |
| 设备程序与异构交付 | [MLIR 第 54–58 章](./mlir/tensor-compiler/device/) · [启动和回传](./mlir/tensor-compiler/device/device.txt) · [依赖与容量](./mlir/tensor-compiler/device/models.py) | `python3 check.py` |
| 开发调试与交付工具 | [MLIR 第 59–62 章](./mlir/tools/) · [错算缩减](./mlir/tools/shrink.py) · [跨版本记录](./mlir/tools/results/versions.txt) | `python3 check.py` |
| 领域方言与互操作 | [MLIR 第 63–65 章](./mlir/domains/) · [图交换](./mlir/domains/exchange.py) · [整数实现](./mlir/domains/integer.mlir) · [双路合并](./mlir/domains/merge.mlir) | `python3 check.py` |
| 领域表示与研究方法 | [MLIR 第 66–69 章](./mlir/research/) · [验证条件](./mlir/research/solve.py) · [分析决策](./mlir/research/paths.py) · [设备对照](./mlir/research/tiles.py) | `python3 check.py` |
| 独立贯通的算子实践 | [MLIR 第 70–72 章](./mlir/kernels/) · [Softmax](./mlir/kernels/softmax.mlir) · [矩阵乘法](./mlir/kernels/panel.mlir) · [Attention](./mlir/kernels/attention.mlir) | `python3 check.py` |
| 更新一个元素与填满张量 | [MLIR 缓冲化](./mlir/bufferization/) · [输出](./mlir/bufferization/results/storage.mlir) | `mlir-opt storage.mlir --one-shot-bufferize=bufferize-function-boundaries` |
| 向量循环的运行时检查 | [Clang 14](./traditional/comparisons/loop_optimization/) · [生成的循环](./traditional/comparisons/loop_optimization/results/add1.ll) | 按手册编译两个版本并运行 `check.c` |
| 张量程序与虚拟机 | [TVM 0.20.0](./tvm/) · [首次构建](./tvm/results/first_build.txt) | 用支持 LLVM 的 TVM 运行 `python3 first_build.py` |

### 语言模型的独立实验

在[两字任务](./language-models/generation/README.md)中另存自己的权重，用 `practice.py` 比较分块分数、缓存和参数梯度。[两行替换的例外](./language-models/transformer/README.md)可以沿着[感受野与条件熵](./language-models/history/README.md)继续研究。[历史表示与 Qwen3.5](./language-models/recurrence/README.md)包含四种表示的读出训练与真实模型的成对预测。只复算最后一项的胜出次数，在该目录运行 `python3 pairs.py` 即可。

### 单独取文件时的依赖

- [工作负载](./workloads/decoder/generate.py)和[两字任务](./language-models/generation/copying.py)读取同一份 [MiniDecoder](./shared/models/mini_decoder.py)。这里需要 PyTorch，不需要安装 Triton。位置编码和分组实验还会用到 [Transformer 实现](./language-models/transformer/decoder.py)和[配套权重](./language-models/transformer/results/state.json)。
- [MLIR 第八章](./mlir/ir-construction/unit.py)、[五函数对照](./mlir/ir-construction/check_mlir.py)、[第 9–14 章的标量改写](./mlir/scalar-compiler/README.md)、[第 15–21 章的方言](./mlir/scalar-compiler/dialect/README.md)、[第 22–26 章的分析](./mlir/scalar-compiler/analysis/README.md)、[第 27–34 章的转换](./mlir/scalar-compiler/conversion/README.md)、[第 35–37 章的张量工程](./mlir/tensor-compiler/structured/README.md)、[第 38–44 章的可调用基线](./mlir/tensor-compiler/buffers/README.md)、[第 45–50 章的调度工程](./mlir/tensor-compiler/scheduling/README.md)、[第 51–53 章的向量工程](./mlir/tensor-compiler/vectors/README.md)、[第 54–58 章的设备工程](./mlir/tensor-compiler/device/README.md)、[第 59–62 章的工具工程](./mlir/tools/README.md)、[第 63–65 章的领域实验](./mlir/domains/README.md)、[第 66–69 章的研究实验](./mlir/research/README.md)和[第 70–72 章的三项算子实践](./mlir/kernels/README.md)都在 MLIR 包内。构造与改写复用[前端](./traditional/toycc/frontend/)和普通图模块。只做传统编译实验时，无需另取 MLIR。
- [GEMM 实验](./triton/gemm_pipeline/)的[内核](./triton/gemm_pipeline/kernel.py)与[流水和寄存器工具](./triton/labtools/)随包提供。其他实验按 [Triton 手册](./triton/README.md)取用。

## 从复现到自己的实验

[教学编译器项目](./traditional/workshop/labs/01-project.md)列出 11 个实现目标。独立包覆盖 11 项。可直接用[优化输入](./traditional/workshop/REWRITE.md)或[机器指令与宿主](./traditional/workshop/MACHINE.md)起步。保留前端四组输入，再[把自己导出的图交给分析和 SSA](./traditional/workshop/BRIDGE.md)，也可以只拿教学图做其中一项。另有三次阶段实践，分别[扩展前端](../docs/book/courses/traditional-compiler/project/first-compiler.md)、[写一项优化](../docs/book/courses/traditional-compiler/project/optimizer.md)和[交付目标文件](../docs/book/courses/traditional-compiler/project/delivery.md)。

做比较时，先固定输入和必须保留的行为。比如给两个数组参数传入同一块存储，先写出预期的调用次序、返回值和最终数组，再开关一次优化。用 `runs/` 保存新发现，`results/` 保留原始对照。若要讨论性能，再固定设备、形状与测量窗口，保留多次采样和可能改变结论的输入。

## 检查发布包

以下命令从**仓库根目录**运行。打包使用 Node.js 和 Python 标准库，不会安装额外的实验环境。

```sh
node scripts/publish-examples.mjs
python3 -B scripts/check_labs.py
```

检查器把每个包解压到各自的临时目录，核对内容，运行标准库实验。可按环境给第二条命令加 `--torch`、`--mlir` 或 `--tvm`。在 Linux x86-64 上用 `--native` 时会用 GCC 编译和加载本地生成的汇编，只在可信的检出中运行。日志中的 `archive only` 表示只检查了文件。

[打包清单](../scripts/labs.json)同时给出首条命令和共享依赖。单元 README 维护完整复现步骤。修改实验文件后请重新打包。发布包由构建生成，无需提交 ZIP。
