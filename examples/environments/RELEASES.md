# 教材实验的参考版本与变更

[按实验选环境](./README.md) · [清单、模型修订和完整提交号](./releases.json)

## 2026-12-31 教学处理器的缓存与主存请求

[存储实验](../computer-architecture/processor/STORAGE.md)使用 Python 3.10+ 标准库，在原有五级机上加入阻塞数据缓存，另用带前驱的只读请求研究并发。两份新映像由 LLVM 14 与 LLD 14 链接。随书数据是模型执行记录。

## 2026-12-31 教学处理器的五级流水

[五级流水与按序提交](../computer-architecture/processor/PIPELINE.md)沿用机器映像和顺序参考，Python 3.10+ 标准库可以逐拍对照，另附五份汇编和相应映像。复现这些记录无需安装仿真器。

## 2026-12-31 教学处理器的指令执行

[从机器字到多周期电路](../computer-architecture/processor/MACHINE.md)附有手写和已链接的 RV32 子集映像。用 Python 3.10+ 可核对指令参考、单周期与多周期模型。Icarus Verilog 11.0 用于多周期 RTL 仿真，LLVM 14.0.0 与 LLD 14.0.0 用于重建映像。两个扩展可分别安装。

## 2026-12-31 教学处理器的运算部件

[数字电路与运算部件](../computer-architecture/processor/README.md)随附 15 拍采样和精确算术对照，Python 3.10+ 可直接复算。作者另用 Icarus Verilog 11.0 在 1、4、5、32 位下仿真。拍数只说明控制与交接，记录不包含布局布线后的时延。

## 2026-12-30 系统演进与 MiniTensor 第七阶段

[正课](../compiler-architecture/evolution/README.md)用 Python 3.10+ 复算。模型升级用 Python 3.12、NumPy 1.26.4、ONNX 1.18.0、ONNX Runtime 1.22.0 CPU，原生对照与布局计时用 Linux x86-64、GCC 11.4.0。[第七阶段](../compiler-architecture/minitensor/EVOLUTION.md)需用当前工程重建 MLIR 20.1.8 工具。[设备驻留](../compiler-architecture/minitensor/RESIDENCY.md)沿用 CUDA 12.4 与 sm_89，实调只覆盖固定线性图。

## 2026-12-30 循环切换与剖面反馈

[动态编译实验](../compiler-architecture/feedback/README.md)以 Python 3.10+ 解释执行，原生轨迹和调用提升使用 Ubuntu Clang 14.0.0、同版 compiler-rt、llvm-profdata-14。V8 11.3.244.8-node.34（Node 20.20.1）用于复核字节码与栈帧，PyTorch 2.7.1 CPU 用于分段复用。四条路径独立，执行策略的模型费用不来自计时。

## 2026-12-30 异构执行与 MiniTensor 多目标编译

放置与等待关系从 Python 3.10+ 标准库开始。设备路径用 LLVM/MLIR 20.1.8、NVPTX、CUDA 12.4，参考设备为 RTX 4060 Laptop GPU。正课接入 cuBLAS，MiniTensor 直接启动两个生成内核，另用 PyTorch 2.7.1 CPU 导出。首次装载和实际重叠未计时。

## 2026-12-30 动态形状与 MiniTensor 独立部署

时间线和版本模型用 Python 3.10+，导出与批量对照复用 PyTorch 2.7.1+cpu。第五阶段新增 `mt.rows.1` 部署格式，静态内核仍用 `mt_run_v1`。重建同版 `mt-opt` 和 CPU 宿主，再用动态装载器、线程库与 C++ 运行库独立调用。部署包不含按需编译器。

## 2026-12-30 执行计划与 MiniTensor 优化

计划验证、工作区记录的复算均使用 Python 3.10+ 标准库。独立装载实验使用 Linux x86-64、GCC 11.4.0、binutils 和系统动态装载器。MiniTensor 仍用 LLVM/MLIR 20.1.8。获取新版源码后须重新构建 `mt-opt` 才能启用调度，默认 `--opt off` 保留逐项实现，公开调用仍用 `mt_run_v1`。

## 2026-12-30 图优化实验与 MiniTensor 张量语言

图需求与布局选择使用 Python 3.10+ 标准库，分析缓存对照复用 LLVM/MLIR 20.1.8 开发构建。列向量与诊断记录来自 Linux x86-64 GCC 11.4.0。MiniTensor 保留 `mt_run_v1`，旧工具未定义新增操作，需从同版源码重建 `mt-opt`。第三阶段无需安装 PyTorch，复验导出模型时沿用原环境。

## 2026-12-29 编译器架构与 MiniTensor

分阶段求值用独立的 JAX 0.7.2 CPU 环境。模型导入沿用 PyTorch 2.7.1+cpu。广播轴对照与 MiniTensor 均使用 LLVM/MLIR 20.1.8，后者需开发库和构建工具。两个实验包都可以先用标准库运行。

## 2026-12-29 vLLM 推理引擎与编译实现第 1–4 章

`vllm/read.py` 使用标准库复查单卡实测记录。重新采集使用独立的 `vllm-engine` 环境，V1 引擎、Model Runner V2、Qwen3-1.7B、eager。HTTP 对照使用 Uvicorn 的 h11 实现。本课的 vLLM 0.36.0 与前课 0.11.2 的执行记录分别保留。

## 2026-12-28 推理图编译与运行时执行第 21–24 章

`deploy/report.py` 复算导出边界、设备复制、vLLM 0.11.2 两轮追踪与前缀缓存联合实验。GPU 采集用 PyTorch 2.9.0+cu126 和 Qwen3-1.7B，独立 plan 对照另用 TensorRT 10.13.3.9。

## 2026-12-28 推理图编译与运行时执行第 17–20 章

`inflight/report.py` 复算六份数据，`ordering.py` 枚举依赖次序。设备实验使用 PyTorch 2.9.0+cu126、Qwen3-1.7B、vLLM 0.11.2 的专家对齐操作与部分 LFM2 路由权重。另用 Transformers 5.8.1 复查 Qwen3.5-0.8B 图文位置与状态恢复。

## 2026-12-28 推理图编译与运行时执行第 13–16 章

`graphs/report.py` 用标准库复查七份随包数据。设备采集沿用 PyTorch 2.9.0+cu126、Qwen3-1.7B 和 FlashInfer 0.5.2，另有 CUDA 12.4 流捕获与更新实验。vLLM 0.11.2 只运行分派器。

## 2026-12-28 推理图编译与运行时执行第 8–12 章

`partition/report.py` 和 `partition/plan.py` 用标准库。编译、矩阵模板、Flash 分派和跨进程对照沿用 PyTorch 2.9.0+cu126、Triton 3.5.0。状态验证用第 7 章 Qwen3 输入。容量补齐实验用 SmolLM2-360M、Transformers 5.5.3，单独采集两个进程。

## 2026-12-28 推理图编译与运行时执行第 4–7 章

`capture/report.py` 用标准库查看记录。捕获、导出和形状实验使用 `pages-gpu` 中的 PyTorch 2.9.0+cu126，CPU 对照无需模型和设备。CUDA 分支另采 Nsight Systems 时间线，词表投影与分页读写沿用第 1–3 章的本地权重和依赖。未更换环境版本。

## 2026-12-28 推理图编译与运行时执行第 1–3 章

`inference-optimization` 的离线入口只用 `py310`。两轮前向与切分对照沿用 `pages-gpu` 的 PyTorch 2.9.0+cu126、Transformers 4.57.3、FlashInfer 0.5.2 和 Qwen3-1.7B 70d244c，复用 `inference` 的模型前向和页池。采集机为 RTX 4060 Laptop GPU、WSL2、驱动 617.71，Nsight Systems 2026.1.3。重跑时按新报告中的关联号定位。

## 2026-12-28 推理算子第 1–42 章

推理算子包的第一条命令仍只需 `py310`。设备复采按任务区分 `kernels-gpu`、`vllm-sync`、`pages-gpu` 及 `kernels-fla`。后者固定 FLA 的来源、配套依赖和 Qwen3.5-2B 修订。`check.py` 只核对已列的本机工具或 Python 包，源码、权重、设备和跨课程目录另见[环境选择](./README.md#kernel-options)。

## 2026-12-28 MLIR 第 22–37 章复核

[结构化算子](../mlir/tensor-compiler/structured/README.md)沿用 LLVM/MLIR 20.1.8，增加零宽重塑、迭代器声明、跨步卷积和返回缓冲的对照。记录了本版两条形状处理路径产生的差异。并行声明错误的反例只生成 IR。[标量转换](../mlir/scalar-compiler/conversion/README.md)与张量工程都要求 Python 启用断言。

## 2026-12-29 基于 MLIR 的编译器构造与演进

[实验 9–10](../mlir/workshop/DELIVERY.md)增加 Vector 方言注册、GNU `objdump` 反汇编和可选的 CPU 热调用计时。LLVM/MLIR 仍为 20.1.8。分组调度沿用 v3，短路条件与双函数组合另用 v4。旧版调用入口保留。

[实验 6–8](../mlir/workshop/ARRAYS.md)沿用 LLVM/MLIR 20.1.8、Linux x86-64 和相同的 C 工具链。v3 接口增加循环与共享视图。已有个人工程可按手册合入张量、Linalg 与缓冲化支持，重建 `ws-opt`。`python3 peak.py` 可独立对照两份缓冲化结果与 CPU 调用。

[实验 3–5](../mlir/workshop/SCALAR.md)沿用相同环境，在 v2 入口接收自定义方言和可重定位目标文件。独立链接使用 `cc` 和 GNU `nm`。实验手册随工程分发，解压后可从包内 README 进入各项任务。

[实验 1–2](../mlir/workshop/README.md)单独提供 v1 绑定树和编译请求，起步使用 Python 3.10+。原生实调用 LLVM/MLIR 20.1.8、Linux x86-64 和 C 调用者，构建空 Pass 另需 MLIR 开发库。保留原 MLIR 随书包。

## 2026-12-29 MLIR 第 70–72 章

[独立贯通的算子实践](../mlir/kernels/README.md)使用 Python 3.10+ 标准库复算。重建记录使用 CPython 3.12.4、LLVM/MLIR 20.1.8 Release（X86）、GCC 11.4 与 GNU 链接器。Linux x86-64 实调基础目标，另离线生成加 AVX 与 FMA 的汇编。

## 2026-12-29 MLIR 第 66–69 章

[领域表示与研究方法](../mlir/research/README.md)用 Python 3.10+ 复算记录。重建用 LLVM/MLIR 20.1.8 Release 与第 26 章课程分析器。Linux 进程计时另用 GNU time。语义验证在 CPython 3.12.4 下使用 [xDSL 0.81.0 与 Z3 5.5.0.0](../mlir/research/requirements.txt)。布局对照为 Triton 3.8.0、PyTorch 2.14.1+cu126、RTX 4060 Laptop GPU（sm_89）。

## 2026-12-29 MLIR 第 63–65 章

[领域方言与互操作](../mlir/domains/README.md)的记录检查只需 Python 3.10+。实调使用 Linux x86-64、LLVM/MLIR 20.1.8、X86、mlir-runner 和带稀疏支持的 libmlir_c_runner_utils.so。独立的 StableHLO 实验用 CPython 3.12.4、[JAX 与 jaxlib 0.7.2](../mlir/domains/requirements.txt) CPU，在同一份 1.13.0 库中写出目标为 1.10.0 的制品，再读回求值。

## 2026-12-28 MLIR 第 59–62 章

[开发调试与交付工具](../mlir/tools/README.md)用 Python 3.10+ 读记录。实测 Linux x86-64、LLVM/MLIR 20.1.8 开发构建、C API、Python 3.12.4 官方绑定（[依赖](../mlir/tools/python-requirements.txt)）、X86 JIT 与插件。两份读写工具使用同一个 MLIR 版本，分别实现教学方言第一、二版。比较字节码格式 0、1、5、6 和两版方言。

## 2026-12-28 MLIR 第 54–58 章

[设备程序与异构交付](../mlir/tensor-compiler/device/README.md)用 Python 3.10+ 复算模型和核对 22 份记录。离线重建用 Linux x86-64、LLVM/MLIR 20.1.8（X86 与 NVPTX）及 GNU `nm`。链接需同版 MLIR 源码的 CUDA 包装库、g++、支持 `--wrap` 的链接器、CUDA Toolkit 12.4 与 `libcuda`。实测设备 RTX 4060 Laptop GPU，驱动 617.71，运行时装入目标 `sm_80` 的 PTX。双缓冲只到离线组装。NPU 仅按 AscendNPU-IR `37c6ebc` 的模板推导。

## 2026-12-28 MLIR 第 51–53 章

[向量语义与目标选择](../mlir/tensor-compiler/vectors/README.md)使用 LLVM/MLIR 20.1.8 的 `mlir-opt`、`mlir-translate`、`opt`、`llc` 和 C 运行库，Linux x86-64、C11、GNU 兼容链接器与 Python 3.10 以上版本。随书时间来自 WSL2 下的 Ryzen 9 7945HX，代码目标为通用 x86-64。AVX-512VL 程序只生成汇编。复算样本无需工具链。

## 2026-12-28 MLIR 第 45–50 章

[结构化调度与依赖](../mlir/tensor-compiler/scheduling/README.md)沿用 Linux x86-64、LLVM/MLIR 20.1.8、C++17、CMake、Ninja、GNU 兼容链接器与 Python 3.10 以上版本。增加 `TilingInterface` 与 Transform 扩展，复用第 44 章的 CPU 调用者。第 40 章的工具为分块后的循环补充值域模型注册。

## 2026-12-28 MLIR 第 38–44 章

[张量、缓冲与一条可调用的基线](../mlir/tensor-compiler/buffers/README.md)继续用 LLVM/MLIR 20.1.8 与 Python 3.10 以上版本。新增外部模型、动态视图、所有权与本机调用。构建路径使用 Linux x86-64、C++17、CMake、Ninja、GNU 兼容链接器、同一构建的运行库及 `mlir-runner`。查看存档只用标准库。

## 2026-12-28 MLIR 第 35–37 章

[张量值与结构化算子](../mlir/tensor-compiler/structured/README.md)的首条命令只用 Python 3.10 以上的标准库。构建与调用沿用 LLVM/MLIR 20.1.8，使用同一构建的 TableGen 和 MLIR C 运行库。单独复采 `torch.export` 图时用 PyTorch 2.7.1+cpu。

## 2026-12-27 MLIR 第 15–21 章

[方言实验](../mlir/scalar-compiler/dialect/README.md)使用同一套 LLVM/MLIR 20.1.8，增加 TableGen、PDLL 和 PDL 支持。`python3 check.py` 用标准库复算记录。启用 `COURSE_WITH_MY` 的构建在 `runs/dialect` 下单独生成驱动和 C++ 探针。限幅、分组、区域、比较、广播谓词与错位约束均有 CPU 对照。

## 2026-12-27 MLIR 第 9–14 章

[修改标量编译器](../mlir/scalar-compiler/README.md)复用第 8 章的前端和 CPU 调用者。使用 LLVM/MLIR 20.1.8、同一构建中的 FileCheck、CPython 3.12.4 和 C++17。单线程模式用来比较匹配和缓存记录，详细改写跟踪需启用调试输出的构建。

## 2026-12-26 程序分析与优化第 34–36 章

[实现一项分析并研究它](../program-analysis/project/README.md)以 CPython 3.12.4 执行同包的教学编译器和乘法实验。另用 MLIR 20.1.8 编译稀疏分析、改写并在 CPU 执行，用独立构建的 Triton 3.8.0 打印分组属性。两套工具按手册分开调用，均可只读记录。

## 2026-12-26 程序分析与优化第 31–33 章

[按需求解、增量维护与分析精度](../program-analysis/precision/README.md)使用 CPython 3.12.4 和同包的已知位实现、教学编译器、效果分析。可选对照使用 Clang++ 和 LLVM 14.0.0 逐对检查四位乘法掩码。耗时记录只测 Python 规则的生成、验证和求值。

## 2026-12-26 程序分析与优化第 27–30 章

[跨过程推理与静态信息的边界](../program-analysis/calls/README.md)使用 CPython 3.12.4、同包的教学编译器和指针分析工程。可选的间接调用提升实验使用 Ubuntu LLVM 14.0.0，采集一次目标分布，在训练和变化后的两组输入上运行提升前后的代码。未测耗时。

## 2026-12-26 程序分析与优化第 21–26 章

[指针、别名与内存依赖](../program-analysis/memory/README.md)在 CPython 3.12.4 上对照两种指针分析、版本查询、逐字节覆盖与教学编译器的 SSA 改写。选做对照使用 [LLVM 14](../program-analysis/memory/results/llvm.txt) 和 [MLIR 20.1.8](../program-analysis/memory/results/buffers.mlir)。计时实验仅保留作者机器的观察，不以耗时作为通过条件。

## 2026-12-26 程序分析与优化第 18–20 章

[表达式放置与循环优化](../program-analysis/placement/README.md)用 CPython 3.12.4、同包的教学编译器和稀疏传播工程对照两种 PRE、外提与受保护的递推。选做的 [LLVM 记录](../program-analysis/placement/results/backend.txt)来自 LLVM 14.0.0 和 x86-64 generic，含后端循环强度削弱前后的 IR。

## 2026-12-26 大模型推理算子与 GPU 优化第 1–7 章

`inference-kernels` 首条命令只用 Python 3.10+ 标准库。为复核推理原理第 50 章的内核分派，GPU 记录固定 PyTorch 2.9.0+cu126 与 Triton 3.5.0，CUDA 例程用 Toolkit 12.4.131 编译。参见[读者手册](https://github.com/jnfkdsn/blog/tree/main/examples/inference-kernels)。

## 2026-12-26 程序分析与优化第 13–17 章

[稀疏传播与全局优化](../program-analysis/sparse/README.md)使用同包的教学编译器和区间域，在 CPython 3.12.4 上对照求解与 SSA 改写。选做的[区域常量传播](../program-analysis/sparse/results/regions.mlir)使用 MLIR 20.1.8 的 `--sccp`，[分支消除](../program-analysis/sparse/results/branches.ll)单独使用 LLVM 14.0.0 的 `-passes=adce`。

## 2026-12-26 程序分析与优化第 6–12 章

[抽象解释与数值域](../program-analysis/abstract/README.md)在 CPython 3.12.4 上重放候选检查、分区与四位枚举。选做的 [KnownBits 对照](../program-analysis/abstract/known_llvm.cpp)另用 Clang++ 和 LLVM 14.0.0 开发库，直接检查库函数的[返回掩码](../program-analysis/abstract/results/llvm.txt)。

## 2026-12-25 程序分析与优化第 1–5 章

[路径与方程实验](../program-analysis/dataflow/README.md)复用 `py39`。在 CPython 3.12.4 上对照带标签的状态、同步迭代、工作队列和路径枚举。[记录](../program-analysis/dataflow/results/run.txt)包括一处有意漏发通知的反例。

## 2026-12-22 语言模型第 19–45 章

补齐[混合模型、局部权重、多模态与参考模型](./README.md#lm-options)的环境。Qwen3.5 的 5.5.3 和 5.8.1 两份结果使用相同的检查点，各有独立入口。局部复算与全模型前向的下载量不同，清单中的模型链接用来确定版本。仅分析随包记录时，无需把模型都下载一遍。

## 2026-12-17 推理引擎与混批取行

`inference` 和 `inference-rows` 的入口均使用 Python 3.10+ 标准库。两层模型和 Qwen2.5-0.5B 沿用 `torch-cpu` 与 `hf-qwen`，另用 `torch-gpu` 核对随机 BF16 矩阵的投影峰值。为兼容本机已装的 PyTorch 2.9.0+cu126，单独用 [vLLM 0.11.2](https://github.com/vllm-project/vllm/tree/v0.11.2) 验证 V1 同步执行和取消。可用 `--profile vllm-sync` 核对主要依赖。复采只在配套引擎中进行，不能直接和词表投影或 CPU 校验共用一套 PyTorch。具体命令见[参考手册](https://github.com/jnfkdsn/blog/tree/main/examples/inference-systems)。

第 5–7 章的 GPU 测量用 `qwen3-gpu`，在 `hf-text` 的库版本上增加检查点依赖。先用 `python3 examples/environments/check.py --profile qwen3-gpu` 检查版本。需要支持 BF16 和 PyTorch Flash SDPA 的 NVIDIA GPU，详见[测量说明](https://github.com/jnfkdsn/blog/tree/main/examples/inference-systems)。只读取采样记录时使用标准库。

第 8–12 章的 `pages-gpu` 在 `vllm-sync` 环境中增加 FlashInfer 与编译工具，仍使用第 6 章的 Qwen3 权重。`python3 examples/environments/check.py --profile pages-gpu` 核对 Python 包。请另查 CUDA 工具链、GPU 能力和可用显存。`page_query.py` 离线重算与 `pages.py` 轨迹实验只需 Python 标准库。

## 2026-12-17 从源码到目标文件

独立工程 `workshop` 增加一维存储与第 7–11 项。首项仍用 Python 3.9+。原生核对采用 Linux x86-64 下的 GCC 11.4.0、binutils 2.38 和独立编译的宿主。可运行 `python3 check.py --profile native` 检查工具。无需安装参考编译器。

## 2026-12-16 首次合并记录

日期标识这份环境清单。下载包随教材发布，每个包的 `README.md` 列出自己采用的清单日期。要重现过去的实验，保留整份 ZIP 或记下 blog 的 Git 提交，再查看当时同目录的清单。上游版本号只确定编译器或依赖库，无法确定教材里的输入、代码与选项。

### 已有结果用哪一版重做

| 实验 | 参考版本与来源 | 验证到哪里 |
|---|---|---|
| 传统编译与程序语义 | CPython 3.12.4。原生部分用 Linux x86-64、GCC 11.4.0、binutils 2.38。工业对照用 [Clang 与 opt 14.0.0](https://github.com/llvm/llvm-project/tree/llvmorg-14.0.0) | 解释器和原生执行分别核对。重新生成两次加载的 LLVM 对照，另用 MLIR 工具验证块参数 |
| MLIR | [llvmorg-20.1.8](https://github.com/llvm/llvm-project/tree/87f0227cb60147a26a1eeb4fb06e3b505e9c7261) · C++17、CMake 3.22.1、Ninja 1.10.1 | 构建教学工具，重做 1–8 章 CPU 对照，生成记录与 `results/` 一致。另查缓冲化 |
| TVM | [v0.20.0](https://github.com/apache/tvm/tree/1c60502cfba5ca4ed948e07bf6c064426418187d) · LLVM 14.0.0、NumPy 1.26.4、Cython 3.0.12 | 用现有源码构建复跑 13 个脚本，包含导入、调度、导出、加载与调优。搜索顺序和计时允许变化 |
| FX、解码、训练 | [PyTorch 2.7.1+cpu](https://github.com/pytorch/pytorch/tree/e2d141dbde55c2a4370fac5165b0561b6af4798b) · NumPy 1.26.4 | 对照重复使用位置、增量解码、训练更新、分组梯度和 CPU 编译。旧结果保留原版本 |
| 文本与 Llama 框架对照 | [Transformers 5.5.3](https://github.com/huggingface/transformers/tree/v5.5.3) · [PyTorch 2.9.0+cu126](https://github.com/pytorch/pytorch/tree/0fabc3ba44823f257e70ce397d989c8de5e362c1) · Tokenizers 0.22.2 | CPU 上重放两项 eager 对照。环境提示部分可选 C++ 扩展跳过加载，这两项不检验这些扩展 |
| Qwen 真实参数 | [Transformers 4.49.0](https://github.com/huggingface/transformers/tree/v4.49.0) · PyTorch 2.7.1+cpu · [Qwen2.5-0.5B 基座 060db64](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | 七份文件的 SHA-256，结构、逐层输出、完整 KV 和续写。检查点不在 ZIP 中 |
| Qwen3 单轮推理 | [Qwen3-1.7B 70d244c](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · Transformers 5.5.3、PyTorch 2.9.0+cu126、Safetensors 0.7.0 | BF16 连续 KV，核对分组前向、SDPA 分派、整轮事件计时和固定图重放。样本随实验包提供，权重单独下载 |
| Qwen3 分页与共享 | 同一份 Qwen3-1.7B · FlashInfer 0.5.2、PyTorch 2.9.0+cu126、Transformers 4.57.3、nvcc 12.4.131 | 单独沿用 `vllm-sync` 依赖，比较连续存储、显式收集、直接分页，检查迁页、前缀复用与写时复制。CPU 复算不需要软件包 |
| Triton | [v3.8.0](https://github.com/triton-lang/triton/tree/c01b6774b1865984607d89d89d3a10833de92037) · [专用 LLVM 提交](https://github.com/llvm/llvm-project/tree/5f07f818b51b786b0a87b4e514882600ecba112f) | 重做两组 GEMM 离线编译与原生 Pass 快照。`triton-opt` 报告 LLVM 23.0.0git，构建时仍须按哈希配对 |
| GPU 和 Inductor | [PyTorch 2.14.1+cu126](https://github.com/pytorch/pytorch/tree/5c4886908584029761b579af026dcfb627c84070) · Triton 3.8.0 · RTX 4060 Laptop GPU，sm_89，WSL2，驱动 566.26 | GEMM 五种配置，各六组形状、两个种子，60 次数值和保护区检查通过。Inductor 复读两份生成代码，历史计时保留 |
| 硬件实验 | 系统 nvcc 12.4.131。Triton 包内 `ptxas` 12.9.86、`ptxas-blackwell` 13.3.33 | 五份 `sm_100a` 输入用后者离线汇编通过。未在 Blackwell 设备上运行。NPU 部分复算事件顺序 |

**工具版本分别对什么生效？** TVM 的 LLVM 由构建配置确定。MLIR 的头文件、库和命令应来自同一棵构建树。重建 Triton 原生工具要看该版本的 [llvm-info.json](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/cmake/llvm-info.json)。同样，`torch.version.cuda` 说明 PyTorch 面向的 CUDA 版本，`nvcc --version` 说明本机编译器，实际生成 cubin 所用的汇编器仍要单独核对。

### 新版本试跑

[PyTorch 2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) 在本次查询的 [Linux CPU 构建](https://download.pytorch.org/whl/cpu/torch/)中提供 Python 3.12 的 x86-64 包。[cu126 构建](https://download.pytorch.org/whl/cu126/torch/)同一条件下的最高稳定版是 2.14.1。想试新 CPU 包，可在空的 Python 3.12 环境安装 `torch==2.15.0+cpu`，沿用 NumPy 1.26.4。`--profile torch-cpu` 此时会报告版本差异。

用这份 CPU 包跑通 FX 的 `uses.py`、`observe.py --inductor`、工作负载 `generate.py` 及语言模型的 `windows.py`、`attention.py`、`copying.py`、`rotary.py`、`groups.py`、`merge.py`。修复了完整仓库里一次导入冲突。旧的训练脚本把整个 `examples/` 放到 Python 搜索路径中，PyTorch 初始化优化器时会误认相邻的 `triton/` 是可导入的库。现在三个调用方只引入共享模型所在的目录。

[Triton 3.9.0](https://github.com/triton-lang/triton/releases/tag/v3.9.0) 做了范围更小的对照。分别在 3.8.0 和 3.9.0 环境中，从 `examples/triton` 运行下列片段。它直接调用已有的编译函数，独立于固定在 3.8.0 的 `observe.py`，不写参考目录。

```sh
python - <<'PY'
import re
import triton
from gemm_pipeline.kernel import CONFIGS, compile_kernel

for name in ("tile32x64_s1", "tile32x64_s3"):
    k = compile_kernel((64, 128, 128), CONFIGS[name])
    ir, ptx = k.asm["ttgir"], k.asm["ptx"]
    print(triton.__version__, name, k.metadata.shared,
          ir.count("ttg.async_copy_global_to_local "),
          len(re.findall(r"cp\.async\.c[ag]\.shared\.global", ptx)))
    print(next(line for line in ir.splitlines() if "module attributes" in line))
PY
```

两版的一级与三级流水分别使用 6144 和 12288 字节共享内存，TTGIR 异步拷贝分别有 0 和 6 处，PTX 中分别有 0 和 9 处。三级流水的 TTIR 在同一路径下逐字一致，3.9.0 的 TTGIR 模块属性多了 `ttng.two-ctas = false`，LLVM IR 与 PTX 文本也有变化。几个数字一致，仍需重新验证原生 Pass、其他内核、数值与设备表现，才能切换整门课。

### 其他项目的发行版和源码读本

下表记录 2026-12-16 查阅上游正式发行页时可取得的版本。右列便于另开环境做迁移试验。这些发行版没有作为一套环境安装，也不参与实验包的起步检查。

| 项目 | 已使用的材料 | 可另行评估的发行版 |
|---|---|---|
| LLVM / MLIR | 独立工具链 20.1.8，另保留 LLVM 14 和 Triton 指定提交 | [23.1.8](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.8) |
| Apache TVM | 0.20.0 的 Python 绑定和原生库 | [0.27.0.post1](https://github.com/apache/tvm/releases/tag/v0.27.0.post1) |
| Transformers | Qwen 4.49.0 与文本、Llama 5.5.3 各有实测 | [5.27.1](https://github.com/huggingface/transformers/releases/tag/v5.27.1) |
| TileLang | 论文与模型对照，尚无本教材运行基线 | [0.1.16](https://github.com/tile-ai/tilelang/releases/tag/v0.1.16) |
| vLLM | [v0.11.0](https://github.com/vllm-project/vllm/tree/v0.11.0) 与 [v0.19.0](https://github.com/vllm-project/vllm/tree/v0.19.0) 的源码片段 | [0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) |
| SGLang | [v0.5.5](https://github.com/sgl-project/sglang/tree/v0.5.5) 的源码片段 | [1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) |

需要精确定位一段代码时，也可以直接用提交号。例如 [DeepInfer 的这份实现](https://github.com/deepseek-ai/DeepInfer/tree/5393484725695547dbe5e84f28688ea5b11ea762)固定于 `5393484`。三套推理引擎的源码对照只支持相应分支下的实现判断，不能据此比较设备性能。

### 如何选择

想对照既有产物，选表中的参考组合。开发新实验时，先在独立环境试近期稳定版。若结果改变，找到第一处差异，分别核对输入、语义、编译路径和测量条件。将公开示例、需要对读的结果及版本清单一起更新。只改一门课的环境，不必联动其余不相关的工具链。
