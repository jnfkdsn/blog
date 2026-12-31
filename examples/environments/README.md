# 教材实验环境矩阵

[项目版本与本轮验证](./RELEASES.md) · [机器可读清单](./releases.json) · [实验中心](https://jnfkdsn.github.io/blog/book/labs/)

要读一份编译器生成的代码，和要从源码再生成一次，准备工作相差很大。以 GEMM 为例，`compare.py` 只打开两组文件。修改矩阵分块后，`observe.py` 需要 Triton。想知道新分块在自己的机器上算得对不对，才要准备 CUDA 设备。

从仓库根目录或解压后含 `examples/` 的目录执行。每个下载包带有整张表，实验源码只含所选项目及其依赖。

```sh
python3 examples/environments/check.py --list
python3 examples/environments/check.py --lab gemm
python3 examples/environments/check.py --profile triton
```

第二条只查第一步。第三条检查另一套条件，电脑上没装 Triton 会报告差异，仍可运行 `compare.py`。检查器只读取本机信息，调用相应工具的 `--version`，选 TVM 时还会加载运行库。它不会联网、安装软件、编译内核或启动 GPU。请用准备运行实验的解释器检查。返回 0 表示所查条件符合，1 表示有差异，2 表示命令用法有误。明确写出最低版本的项目按下限检查，其他版本按参考记录比对。

## 每包第一步和后续实验

第一列是 `--lab` 的参数。表中短名可交给 `--profile` 单独核对。第一步列的是读者手册中的起点。参考机器为 Linux x86-64，Python 3.12。只跑标准库实验时，使用已有的兼容 Python 即可。

| 实验包 | 第一步 | 何时需要增加环境 |
|---|---|---|
| `architecture` 编译器架构 | `py310` · 系统边界、表示对照、图与布局、执行计划、请求时间线 | 分别选 `torch-cpu`、`tvm`、`jax-cpu`。广播到汇编使用 `mlir`、`native`，分析缓存用 `mlir-build`，列向量与装载实验用 x86-64 GCC 11.4.0 和 binutils。设备对照另用支持 NVPTX 的 MLIR 和 CUDA 12.4、cuBLAS。动态编译的原生与剖面对照用 Linux x86-64、`clang14`、compiler-rt 和 llvm-profdata-14，V8 记录用 Node 20.20.1。模型迁移可选 ONNX 1.18.0 与 ONNX Runtime 1.22.0 CPU，布局复测用 GCC 11.4.0 |
| `minitensor` 综合工程 | `py310` · 文件解释、符号构图与调度记录 | `mlir-build` 与 `native` 生成 CPU 库和复测工作区。部署宿主用 Linux x86-64、C++17、pthread 与动态装载。导入框架模型另需 `torch-cpu`。多目标静态试算用标准库，实调另需带 NVPTX 的 MLIR 和 CUDA Driver API（参考 CUDA 12.4） |
| `processor` 教学处理器 | `py310` · Python 3.10+ | 部件复算、单周期、多周期、[五级流水](../computer-architecture/processor/PIPELINE.md)和[缓存与主存](../computer-architecture/processor/STORAGE.md)模型只需标准库。仿真及波形用 `iverilog`（含 `vvp`）。自写汇编另用 `rv32-tools`，含 LLVM 14 与 LLD 14 |
| `traditional` 传统编译原理 | `py39` · Python 3.9+ | 打印汇编仍用标准库。链接与执行用 `native`，比较加载和向量化用 `clang14`，块参数对照用 LLVM 20 的三个工具和 Clang |
| `workshop` 独立工程 | `py39` · Python 3.9+ | 图、优化、分配检查用标准库。第 11 项执行生成代码，另查 `native` |
| `semantics` 程序语义 | `py310` · Python 3.10+ | 运行求值、代换与测试都用标准库 |
| `program-analysis` 程序分析 | `py39` · Python 3.9+，选做 `clang14`、`mlir`、`mlir-build` | 路径、抽象解释和 SSA 优化使用标准库。KnownBits 用 Clang++ 14 和 LLVM 14 开发包，对照控制依赖与区域传播分别用 `opt-14` 和 `mlir-opt` 20.1.8。循环优化的目标机对照使用 `opt-14` 和 `llc-14` 的 x86 后端。指针和内存实验用标准库，选做 MemorySSA、GVN 与缓冲化对照分别用 `opt-14` 和 `mlir-opt` 20.1.8。跨过程分析用标准库，选做值剖面需 `clang-14`、`opt-14`、`llvm-profdata-14` 与配套 profile 运行库。按需求解、增量维护和传递函数合成使用标准库，乘法库对照沿用 LLVM 14 开发包。结课工程主实验使用标准库，另有独立的 [MLIR 20.1.8 与 Triton 3.8.0 对照](../program-analysis/project/README.md)。前者在 `mlir-build` 之外核实 `mlir-runner`，后者单独使用含测试 pass 的 `triton-opt` |
| `mlir-workshop` 独立构造 | `py310` · Python 3.10+ | 导出绑定树、源程序对照用标准库。原生调用需 `mlir`、`mlir-translate`、`llc` 和 `native`，构建空 Pass 另用 `mlir-build`。 |
| `mlir` 多层 IR | `mlir` · mlir-opt 20.1.8 | 读名字绑定只需 Python。构建 C++ 工具、对照 CPU 行为用 `mlir-build`。第 9–21 章的改写回归另需同一构建的 `bin/FileCheck`。第 15–34 章用 `mlir-tblgen`、`mlir-pdll` 和 PDL 支持。第 35–37 章用 `mlir-tblgen` 和 `libmlir_c_runner_utils`，另做第 36 章的框架导出才需 `torch-cpu`。第 38–44 章的本机调用另用 `mlir-runner`、`llc` 和支持 `--wrap` 的 Linux x86-64 链接环境。第 45–50 章沿用本机环境与开发库，还使用 Transform 方言和 Linalg 扩展。第 51–53 章还需同版 `opt` 和 `llc`、C11 与 Linux 页保护，另测时间用 `taskset`。第 54–58 章离线编译需要 NVPTX、X86 和 GNU `nm`。链接和实调另见[设备手册](../mlir/tensor-compiler/device/README.md)。第 59–62 章的[工具工程](../mlir/tools/README.md)另需 X86、mlir-runner、C API、匹配的官方 Python 绑定和支持插件的 mlir-opt。[领域实验](../mlir/domains/README.md)用 X86 与稀疏运行库，另开 JAX CPU 环境读写 StableHLO。[研究实验](../mlir/research/README.md)的验证方言和 Triton 设备对照各用独立环境，复算记录不需要安装二者。[三项算子实践](../mlir/kernels/README.md)的 CPU 重建还用同版 `opt` 和 `llc`。只读随书轨迹用 Python 即可 |
| `tensor-algebra` 张量代数 | `py310` · 坐标、归约、线性映射、窗口重建、滤波、张量分解、指标消元、半环与图信号 | `library.py` 用 `torch-cpu` 观察索引、窗口、转置卷积与收缩的伴随。结课验收 `algebras/check_project.py` 同用 `torch-cpu`。`contractions/lower.py` 使用 `mlir` 的工具与运行库 |
| `principles` 编译通用原理 | `py310` · 循环生成、跟踪、张量、分析、调度、地址、事件次序、分派、测量复算、状态、扫描与结课实践 | 捕获、符号形状、FX、矩阵库、检查点和状态导出用 `torch-cpu`，Inductor 另需 C++ 编译器，C 入口和本机计时用 `native`，从 FX 生成 C 还用 `torch-cpu`，计算块用 `tvm`，别名分析用 `clang14` 的 `opt-14`，缓冲化用 `mlir`，实机事件对照与筛选交付用 `cuda` 和 NVIDIA GPU |
| `workloads` 工作负载 | `torch-cpu` · 增量解码 | 全前缀重算与 KV 对照使用同一组随机权重 |
| `language-models` 语言模型 | `py312` · Python 3.12 标准库 | 训练与分组用 `torch-cpu`，前 18 章的框架对照用 `hf-text` 或 `hf-qwen`。后续按[语言模型选做实验](#lm-options)分别准备局部权重、混合模型、多模态或 Gemma |
| `inference` 推理原理 | `py310` · 回读请求 | 两层模型用 `torch-cpu`，Qwen2.5 用 `hf-qwen`。投影显存用 `torch-gpu`，外部引擎用 `vllm-sync`，Qwen3 连续前向用 `qwen3-gpu`，分页前向用 `pages-gpu` |
| `inference-optimization` 推理执行 | `py310` · 行表、FX 图、设备时间线、生成程序、重放、内存池、在途执行与部署 | CPU 实验用 PyTorch 2.9.0。第 8–12 章编译与设备实验用 PyTorch 2.9.0+cu126，第 12 章首层测量另用 Transformers 5.5.3 和 SmolLM2-360M。第 17–20 章的 GPU 程序沿用 Qwen3、vLLM 环境，图文与递推另用 Transformers 5.8.1 和 Qwen3.5-0.8B。第 21–24 章沿用 Qwen3-1.7B、vLLM 0.11.2 和 PyTorch 2.9.0，第 21 章可另用 TensorRT 10.13.3.9。第 13–16 章另用 FlashInfer 0.5.2、vLLM 0.11.2 分派器与 CUDA Toolkit 12.4。[两轮模型复采](https://github.com/jnfkdsn/blog/blob/main/examples/inference-optimization/README.md)用 `pages-gpu`、推理原理包和 Qwen3-1.7B。采集时间线另需 Nsight Systems |
| `vllm` 引擎源码 | `py310` · 复查输入行、显存预算、请求编号和交付 | 重新采集见[工程说明](../vllm/README.md)，`vllm-engine` 独立使用 vLLM 0.36.0、PyTorch 2.14.0+cu130 和 Qwen3-1.7B |
| `distributed-inference` 分布式推理 | `py310` · 双进程轨迹、故障对照和容量推算 | [两进程实验](../distributed-inference/README.md)用 `replica-cpu`。完整模型另加 `replica-qwen`，本机回环通信，无需 GPU。 |
| `inference-kernels` 推理算子 | `py310` · 回读时间线 | 按[算子实验](#kernel-options)选 `kernels-gpu`、`cuda`、`lm-hf581`、`vllm-sync`、`pages-gpu` 或 `kernels-fla` |
| `inference-rows` 混批取行 | `py310` · 标准库 | 接回参考工程时再选择模型 |
| `tvm` 张量编译 | `tvm` · TVM 0.20.0 和 LLVM 14 | 第 2 章加入 `torch-cpu`，第 6、7 章还需要本机 C++ 工具链 |
| `gemm` Triton 流水 | `py39` · 读取已保存的 IR | `triton` 离线编译，原生 Pass 另需同版 triton-opt，`torch-gpu` 用于设备计算 |
| `inductor` 分支批量化 | `py39` · 解析已生成代码 | 重新观察相应版本的内部规则用 `torch-gpu`，重新生成 GPU 结果还需设备 |
| `hardware` GPU 与 NPU | `py39` · 枚举顺序 | `cuda` 只检查本机 nvcc。手写 PTX、CUDA 测量和 NPU 实机各有不同条件 |

## 按任务准备

以下命令在 Bash 下执行。每段从含 `examples/` 的目录开始。把虚拟环境放在源码以外的空目录，换任务时换解释器。这里只列实验直接用到的依赖。需要对齐源码、模型或汇编器时，再查[版本记录](./RELEASES.md)。

### CPU 张量与两套框架对照

```sh
python3.12 -m venv "$HOME/venvs/book-cpu"
source "$HOME/venvs/book-cpu/bin/activate"
python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
python -m pip check
python examples/environments/check.py --profile torch-cpu
```

用 `python examples/workloads/decoder/generate.py` 验证时，先看第一步的 `kv_bytes` 是否为 1536，再查追加后是否每次增加 512。`python examples/language-models/checkpoint/groups.py` 会核对不同头分组下的输出和梯度。两个例子分别随工作负载和语言模型包提供。

语言模型前 18 章有两条框架对照路线。请分开准备，两个环境分别配合本课 `text/`、`transformer/` 和 `checkpoint/` 中的手册使用。

- `hf-qwen` 使用上面的 CPU 环境副本。在新的虚拟环境重做上面的安装，再安装 `transformers==4.49.0 tokenizers==0.21.4 huggingface-hub==0.30.2 safetensors==0.5.3`。只核对结构可先拿配置。使用真实参数时，按 `checkpoint/README.md` 获取基座版本，运行 `common.py` 核验七份文件。权重约 1 GB，加载和前向计算还需要数 GB 内存。
- `hf-text` 用于 `compare_hf.py` 和 `llama_check.py`。参考机在另一环境运行 `python -m pip install torch==2.9.0+cu126 --index-url https://download.pytorch.org/whl/cu126`，另装 `transformers==5.5.3 tokenizers==0.22.2 numpy==2.2.6`。该包带 CUDA 运行组件，两项对照都在 CPU 上执行，无需下载预训练模型。

<a name="lm-options"></a>

### 语言模型第 19–45 章的选做实验

先运行 `python examples/environments/check.py --profile lm-weights`，或把最后一个名字换成下表对应的环境。当前解释器的版本与依赖由脚本核对。准备模型文件时再按各专题手册核对修订、分片和字节范围。下面各目录都在 `examples/language-models/` 下。

| 选择 | 用在哪里 | 要准备的材料 |
|---|---|---|
| `lm-weights` | `history`、`experts`、`depth`、`deepseek` 的局部复算 | 沿用 `torch-cpu`。DeepSeek-V2-Lite、V3、V4-Flash、V4.1-Flash、Qwen3.6 和 Nemotron 各取指定部分。部分下载命令需要 curl。 |
| `lm-qwen553` | `recurrence` 第 29 章的旧版参考 | 从 `hf-text` 加装 `safetensors==0.7.0 huggingface-hub==1.14.0`。读取 Qwen3.5-0.8B 的同一份分词器、配置及完整权重。 |
| `lm-hf581` | `recurrence` 的新版参考与地名预测，`research` 第 45 章的 Gemma 4 | 在另一环境沿用上一行的依赖版本，将 Transformers 换为 5.8.1。Gemma 原尺寸读配置和权重文件头，窄模型用随机权重。 |
| `lm-omni` | `multimodal` 的视觉、语音和音画对齐 | 在 `lm-hf581` 上加装 `pillow==12.1.1 jinja2==3.1.6`。图像和正弦波在本地生成，音频层对照另取 Qwen3-Omni 的指定字节。 |

这几组模型计算都可以在 CPU 上进行。记录中的 PyTorch 2.9.0 来自 cu126 发行包，专题手册也给了 CPU 轮子的安装方法，换轮子后版本检查会报告差异。只分析地名预测的逐题记录或重算公开的训练预算表时，Python 标准库已经够用。

<a id="kernel-options"></a>

### 推理算子的采集环境

[按章查找实验](https://github.com/jnfkdsn/blog/blob/main/examples/inference-kernels/README.md)。读已有测量结果只需 Python 标准库。准备重新采集时，以 `python examples/environments/check.py --profile pages-gpu` 为例，换成下表相应的环境名。检查通过后，仍需确认模型文件、额外源码、CUDA 扩展和设备可用。

| 要运行的部分 | 参考环境与额外条件 |
|---|---|
| 自写内核、矩阵、注意力与扫描 | `kernels-gpu` 用 PyTorch 2.9.0+cu126 和 Triton 3.5.0。编译 CUDA C++ 另查 `cuda`。拟合与部分扫描另用 NumPy 2.2.6。 |
| 首章 SmolLM2 权重对照 | `lm-hf581` 与推理原理包的 `transfer`，模型路径见该包第 50 章。 |
| Qwen3 投影、Mamba-2、专家与低精度内核 | `vllm-sync` 提供 Transformers 4.57.3、vLLM 0.11.2。复做真实投影还要本地权重。 |
| 分页计划、替换与两轮读写 | `pages-gpu` 在 `vllm-sync` 上增加 FlashInfer 0.5.2 等依赖。模型对照复用推理原理包的 `transfer` 和同级 `engine`。 |
| FLA 分块递推 | `kernels-fla` 使用 `lm-hf581` 的 Python 依赖，另需固定的 FLA 源码。只有首层对照要用此配置中列出的 Qwen3.5-2B。 |

`vllm-sync` 与 `kernels-fla` 对应两套不同的 Transformers 版本，分开建环境。已按 vLLM 小节准备好前者时，可另取同配置环境安装 `flashinfer-python==0.5.2 apache-tvm-ffi==0.1.16 ninja==1.13.0 safetensors==0.7.0 huggingface-hub==0.36.2` 后核对 `pages-gpu`。Triton 与 Inductor 示例的 `torch-gpu` 使用另一套版本，不能直接沿用本课的分派结论。

### 本机编译、Clang 与 MLIR

`native` 检查 Linux x86-64、GCC、G++ 和 binutils。只执行自己信任的本机程序。`clang14` 使用带版本号的 `clang-14`、`opt-14`，便于和较新的 MLIR 并存。对照编译器文本时保留手册指定的优化选项。

MLIR 首条命令直接使用 `mlir-opt`，无需先构建教学工程。做完整构造实验时，再准备[对应源码](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir)的开发构建，包含 CMake 配置、头文件、库、`mlir-translate`、`llc` 和矩阵实验的 `libmlir_c_runner_utils.so`。使用 C++17、CMake、Ninja 以及 Python 3.10+。以下路径替换为自己的构建目录。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 examples/environments/check.py --profile mlir-build
cd examples/mlir/ir-construction
python3 -B unit.py "$LLVM"
diff -ru results runs/results
```

若只做传统编译包的块参数实验，在 `examples/traditional` 运行 `python3 -m comparisons.mlir.verify "$LLVM/bin"`。它使用上述三个 LLVM 工具，用 PATH 中的 `clang` 链接，无需构建 MLIR 教学工程。

### TVM 的 Python 绑定和 LLVM

已有相同构建时，先用 `--profile tvm` 查看 Python 实际加载的 TVM 版本、内嵌的 Git 提交和 LLVM 版本。只给 PATH 增加一个新的 `llvm-config` 不会改变已经编译进库的 LLVM。

从源码准备时，另开终端，使用空工作目录和独立的 Python 3.12 环境。以下保留 CPU 构建选项。系统另需 Git、CMake、Ninja、C++ 编译器和 LLVM 14 开发包。若要运行全部脚本，先按上面的 CPU 说明创建新环境并安装 PyTorch。把 `BOOK` 和 `BUILD` 放在不同的目录，避免在教材源码中生成二进制。

```sh
BOOK="$PWD"
BUILD="$HOME/builds/book-tvm-020"
python -m pip install -r "$BOOK/examples/environments/tvm.txt"
mkdir -p "$BUILD"
cd "$BUILD"
git clone --depth 1 --branch v0.20.0 https://github.com/apache/tvm.git tvm
git -C tvm submodule update --init --depth 1 3rdparty/dlpack 3rdparty/dmlc-core 3rdparty/rang 3rdparty/libbacktrace
cmake -S tvm -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -DUSE_LLVM="$(command -v llvm-config-14)" \
  -DUSE_CUDA=OFF -DUSE_OPENCL=OFF -DUSE_VULKAN=OFF -DUSE_LIBBACKTRACE=OFF -DHIDE_PRIVATE_SYMBOLS=ON
cmake --build build -j 3
export TVM_LIBRARY_PATH="$BUILD/build" PYTHONPATH="$BUILD/tvm/python"
export TVM_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$BOOK"
python examples/environments/check.py --profile tvm
python examples/tvm/first_build.py
```

检查两次执行时第一行第二项是否从 7.5 变为 12。第 6 章重新调优会得到本次测量下的候选，先核对调度是否作用在实际构建的函数上。

### Triton、Inductor 与硬件

仅离线生成 GEMM 的 TTIR 到 PTX，在空的 Linux Python 3.12 环境中执行以下命令。原生 Pass 快照另需配套的 [triton-opt 构建](https://jnfkdsn.github.io/blog/notes/compile/triton/guides/source_build.html)。

```sh
python -m pip install triton==3.8.0
python examples/environments/check.py --profile triton
cd examples/triton/gemm_pipeline
python observe.py --configs tile32x64_s1 tile32x64_s3
python compare.py ../runs/gemm-pipeline
```

设备实验另建一个环境。先确认 CUDA 驱动可见、GPU 与目标匹配。参考 GEMM 针对 `sm_89` 编译。下列最后一条命令适用于 GEMM 包，Inductor 包按自己的手册运行。

```sh
python -m pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install triton==3.8.0
python -m pip check
python examples/environments/check.py --profile torch-gpu
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python examples/triton/gemm_pipeline/observe.py --check
```

`torch-gpu` 只查包版本。真正的正确性证据来自执行后的数值与输出保护区检查。`--bench`、Nsight Compute 和 CUDA C++ 探针各自有额外前提。`sm_100a` 的 PTX 需要能识别目标与 PTX 版本的汇编器。NPU 顺序枚举只使用 Python，当前下载包没有 CANN 设备执行步骤。
