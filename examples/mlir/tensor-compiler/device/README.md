# 设备程序与异构交付

用一个四项轮转程序核对每一份证据。先判断哪些槽需要填零，再把启动体提成函数，最后在真实调用处跟踪同一项值。另有三个短对照，分别研究并行映射、双缓冲指令和 NPU 的分层预算。

整包解压后在 `mlir/examples/mlir/tensor-compiler/device` 操作。仓库内从 `examples/mlir/tensor-compiler/device` 进入。请保留本目录内的文件和 [results](./results/)，无需先构建前面的编译器。所有命令都在该目录运行，使用 Python 3.10 或更高版本，不要加 `-O`。

## 有哪些路径

| 输入 | 改变的条件 | 可检查的结果 |
|---|---|---|
| [parallel.mlir](./parallel.mlir) 与 [forall.mlir](./forall.mlir) | 前者让 Pass 选择层次，后者用 [Transform](./map-forall.mlir) 指定资源 | [映射属性](./results/mapped.mlir)、[启动](./results/parallel-launch.mlir)、[4 线程](./results/threads-4.mlir)、[6 线程](./results/threads-6.mlir)、[2 线程诊断](./results/too-few.txt)。只检查映射 |
| [exchange.mlir](./exchange.mlir) | 是否在核函数抽离前下沉常量 | [原版](./results/exchange-outlined.mlir)与[下沉版](./results/sink-outlined.mlir)接各自的预设管线、PTX、宿主与驱动 |
| [stages.mlir](./stages.mlir) | 同一工作组通过两个交替的四项区域处理三行 | [NVVM](./results/stages-nvvm.mlir)、[PTX](./results/stages.ptx)，可离线组装，未提供启动器 |
| [models.py](./models.py) | 输入长度、等待与复用条件、矩阵形状 | [模型结果](./results/models.txt)，不依赖 GPU 或 Ascend 工具链 |

## 只读随书记录

```sh
python3 check.py
python3 models.py
```

[检查程序](./check.py)会在内存中重算模型，对照 22 份文本中的关键关系，包含从 `gpu.binary` 再次提取 PTX，并与另存的两份汇编逐字比较。它不会提交设备工作。[device.txt](./device.txt) 是另存的实机记录，默认命令没有复现该记录。

建议先在原版 `exchange-outlined.mlir` 的 `args` 中圈出所有标量，再在 [exchange.ll](./results/exchange.ll) 里找 `%43` 的用途。画出 6 号字段指向的内存。换到 [sink.ll](./results/sink.ll)，观察同一编号为何不能用于相同的干预。

## 不用 GPU 重新编译

准备 Linux x86-64、GNU `nm`，以及带 X86 与 NVPTX 后端、注册了 GPU、NVGPU、NVVM、Transform 及相应转换的 LLVM/MLIR 20.1.8。`PATH` 中的 `mlir-opt`、`mlir-translate` 和 `llc` 都要来自这一版。这里输出汇编文本，不需要运行 NVIDIA 驱动。

```sh
export LLVM=/path/to/llvm-20.1.8
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
```

`--build` 在 `runs/` 重建并检查记录，也生成两个 x86-64 的 .o 文件。`--compare` 额外逐份比较 22 个文本。MLIR 打印结果去掉行末空白，PTX 保留原文。不同构建的 SSA 编号、打印格式等可能影响逐字比较，先看首次差异。若只想读中间结果，去掉 `--compare`。

- `--gpu-eliminate-barriers` 作用于原版、把读取改成本线程的槽、连续写两道屏障这三份输入。`runs/*-after.mlir` 留有实际结果，[记录](./results/barriers.txt)只摘录道数。它们不进入实调。
- `stages.mlir` 的[两份等待对照](./results/waits.txt)分别只换第一个令牌、只改最后一个等待数。检查脚本按这份直线程序的提交顺序计算完成前缀，记录所指组是否在前缀中，并从头生成 NVVM 与 PTX 作逐字对照。只用于分析，绝不将缺少就绪保证的对照交给设备。
- [只附着目标](./results/target.mlir)和[单独转换到 NVVM](./results/nvvm.mlir)从原版抽离结果分别开始。实际交付也从抽离结果开始，使用 `--gpu-lower-to-nvvm-pipeline`，固定 `sm_80`、`+ptx70`、`isa`、优化级别 2。
- [原版对象](./results/exchange-binary.mlir)和[下沉版对象](./results/sink-binary.mlir)各有一份 PTX。`mlir-translate` 把它嵌入宿主 LLVM IR。另存的 [exchange.ptx](./results/exchange.ptx) 和 [sink.ptx](./results/sink.ptx) 去掉了字符串的终止零。

## 编译 CUDA 运行库并链接宿主

另外准备同版 [llvm-project 源码](https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/mlir)、CUDA Toolkit 12.4、g++ 与支持 `--wrap` 的 GNU 兼容链接器。`MLIR_SRC` 指向源码中的 `mlir` 子目录，含 `include` 与 `lib/ExecutionEngine/CudaRuntimeWrappers.cpp`。`CUDA_DRIVER_DIR` 要含链接时使用的 `libcuda.so`。按本机路径调整。

```sh
export MLIR_SRC=/path/to/llvm-project/mlir
export CUDA_HOME=/usr/local/cuda
export CUDA_DRIVER_DIR=/usr/lib/wsl/lib
python3 check.py --build --link
```

这一步给两份交换程序、三行双缓冲与它的两个静态对照共五份 PTX 各运行一次 `ptxas -arch=sm_80`，并为两份交换程序生成 `runs/call-exchange` 和 `runs/call-sink`。两份可执行文件使用内嵌的 PTX。若只做链接，可以让 `CUDA_DRIVER_DIR` 指向工具包提供的链接桩目录。不要把桩当作实际执行用的驱动。

## 核对真实交付

使用支持此 PTX 的 NVIDIA 设备、可用驱动和主机注册环境。作者使用 WSL2、RTX 4060 Laptop GPU、驱动 617.71 和 CUDA 12.4 的工具包。设备记录中的 `driver_api` 来自 `cuDriverGetVersion`，和工具包版本分别记录。使用设备 0，可见设备的顺序先由本地环境确定。只运行可信输入，保持本例的 64 位描述符、入口和参数表。改变调用约定时先修改观察器，避免按错误类型解引用。

```sh
python3 check.py --build --compare --device
```

该命令已包含链接。动态加载器须能找到真实的 `libcuda.so.1`。若在 WSL 下使用上面的驱动目录且默认找不到，可在这条命令前加 `LD_LIBRARY_PATH=/usr/lib/wsl/lib`。输出写到 `runs/device.txt`，不会覆盖随书实测。

[host.cpp](./host.cpp) 对 0 至 17 及 31、32、33、257、1023、1024、1025 各调用两次，数据分别为从 1 开始的正整数与从 −1 开始递减的奇数。x、y 等长、连续、偏移 0、互不重叠，宿主输出后面留哨兵。非空时核对两次复制、装入的 PTX、函数名、实参、流与同步。驱动错误可能只写到标准错误，脚本把任何该类输出视作需要检查的失败。未做速度比较或通用内存安全检查。

原版与下沉版每个有效输出都要符合补零定义。`tag` 再次调用原版，在真实启动前临时把 `params[6]` 换成指向 −7 的指针，按新定义逐项核对，并统计与旧定义相差多少项。不要拿下沉版做相同替换。入口只适用于以上两份生成物。

## 用上游模板检查第 58 章的形状模型

`models.guarantees` 只投影同一共享位置的一个写者与一个异线程读者，沿依赖图检查可达性。`models.budget` 按 [V220 参数](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/common.h)与[局部模板](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/lib/Template/include/Macro/tile/mma_tile.h)计算指定两份 L1 区域、一份 L0C 与两对 L0 半区。没有调用 NPU 后端。可试着仅改变一个维度，先手算首次超额的位置。

可以选择直接运行上游形状构造器。另取 AscendNPU-IR 的 `37c6ebc33d1789500014e6a7b2b62164b3cb566b` 版源码，指定其根目录。下列命令只使用主机 C++17 编译器和上游头文件的测试模式，无需 CANN。参数依次为正整数 M、N、K，只取图中的小尺寸。

```sh
export ASCEND_IR=/path/to/AscendNPU-IR
mkdir -p runs
g++ -O2 -std=c++17 -D__CCE_KT_TEST__ -I"$ASCEND_IR/bishengir/lib/Template/include" params.cpp -o runs/params
echo 128 256 145 | runs/params
```

[params.cpp](./params.cpp) 把 M、N、K 重排为内部的 M、K、N，调用 `DefaultTileParams`。输出 `128 160 160 256`，分别为 A 与 B 的两维取整结果。此构造器只用到元素宽度，因此以 `uint16_t` 代替两字节输入。不测试浮点计算、局部指令或实际存储分配。

## 从库名对照到 V220 模板中的实际块

先在 `mlir-opt` 上单独检查一个外部函数的包装方向。[external.mlir](./external.mlir) 借用库函数的名字和三项动态二维 memref，省去 HIVM 的 GM 空间，用默认地址空间做对照。文件只有声明，没有计算。

```sh
mlir-opt --convert-func-to-llvm external.mlir > runs/external-llvm.mlir
grep -F 'llvm.call @_mlir_ciface_' runs/external-llvm.mlir
```

检查函数体里重组的三个描述符，再看调用的实参是不是三个指针。这个独立实验不要求 Ascend 工具链。

下面沿用 `ASCEND_IR`。先看[上游测试](https://github.com/Ascend/AscendNPU-IR/blob/37c6ebc33d1789500014e6a7b2b62164b3cb566b/bishengir/test/Conversion/HIVMToStandard/HIVMToStandard/matmul.mlir#L1-L18)第一条 `CHECK` 的被调函数名，再在本地展开另一端定义包装函数的宏。

```sh
src="$ASCEND_IR/bishengir/lib/Template"
g++ -std=c++17 -D__CCE_KT_TEST__ -I"$src/include" -E -P "$src/lib/Cube/GlobalMmad.cpp" > runs/library.ii
grep -F '_mlir_ciface_matmul_Xbias_Xdescale_XtransposeA_XtransposeB_TAhalf_TBhalf_TChalf(' runs/library.ii
g++ -O2 -std=c++17 -D__CCE_KT_TEST__ -I"$src/include" grid.cpp -o runs/grid
runs/grid
runs/grid | runs/params
```

除了声明，应能找到一个接收三个描述符指针的函数体。沿其调用读到 `calcTiling`，核对 `mTile=256, kTile=256, nTile=128`。[grid.cpp](./grid.cpp) 把其中的 M、N 步长交给上游 `GemmSwizzle`，设一个核、K 不跨核分割。分别输入上游测试的 16 阶方阵和本章的矩形问题。两者 K 都能放进一个外层 K 块。程序按 M、N、K 输出每个任务的有效尺寸。

```text
16 16 16
128 128 145
128 128 145
```

最后两行对应不同的列区间。将它们交给 `runs/params`，分别得到 `128 160 160 128`。此处只用 `params` 输出的取整尺寸，模板预留的 L1 槽距仍取决于名义块。上游转换测试指定 Ascend950PR_9589，宏展开与 CPU 形状核对只说明源码中的对应关系，未运行该转换、链接 NPU 程序或测量设备时序。

## 独立实践

独立实践改为多个变长记录，各段自行分帧。完整契约见第 58 章末。保留原目录作为基线，另建实验目录。起点表、调度、正确性参照、失败例和实参检查由读者自己设计。
