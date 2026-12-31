# 向量语义与目标选择

第 51–53 章在两份输入上研究向量化。先沿第 50 章的矩阵程序追踪块内坐标、掩码和归约，再用一维逐项计算，区分显式向量化、LLVM 自动向量化和目标指令选择。

## 从随书记录开始

整包解压后在 `mlir/examples/mlir/tensor-compiler/vectors` 下执行。仓库内从 `examples/mlir/tensor-compiler/vectors` 进入。保留同级的 `buffers` 和 `scheduling`，单独拷走 `check.py` 缺少调用者。

```sh
python3 check.py
python3 medians.py
```

这两条只需 Python 3.10 或更高版本和 Linux 标准库。第一条读取 [results](./results/) 中的记录，没有运行编译器。第二条从 [samples.txt](./samples.txt) 重新计算 [timings.txt](./timings.txt)。少一轮、重复一行、轮换位置或重复次数不符会拒绝复算。

## 用自己的工具链生成、链接和执行

使用 Linux x86-64、LLVM/MLIR 20.1.8。`PATH` 要能找到同版 `mlir-opt`、`mlir-translate`、`opt` 和 `llc`，启用 X86 目标。`LLVM/lib` 中还要有 `libmlir_c_runner_utils.so`。使用 C11 编译器 `cc`、GNU 兼容汇编器和支持 `--wrap` 的链接器，运行环境允许映射内存、改变页权限和加载本地动态库。无需 GPU。仅重测时间时还要有 `taskset`。

```sh
export LLVM=/path/to/llvm-20.1.8
export PATH="$LLVM/bin:$PATH"
python3 check.py --build
python3 check.py --build --compare
```

任取一条构建命令即可。两者都在 `runs/` 生成新文件并调用实际程序。第二条另对照随书的 35 份文本，略去行末空白。构建配置、符号编号和汇编注释都可能带来文本差异，请先定位首处变化。不要关闭 Python 或 C 的断言。每次从当前输入重建，不要求先编译此前各章的工具。

<a id="三次对照"></a>

## 对照向量传送、归约与尾块处理

**传送与边界。** 在 [window.mlir](./inputs/window.mlir) 中找到 `%gate`。从转置前的窗推到转置后的有效元素，先写出 `turn` 的六项和 `patch` 中允许修改的位置。核对 [展开后的传送](./results/transfer.mlir) 和 [调用结果](./results/windows.txt)。驱动还把使用处的掩码类型换成另一种形状，要求验证器报错。另用 [shape.mlir](./inputs/shape.mlir) 看数组与一维向量在 [LLVM IR](./results/shape.ll) 中怎样组合。

**累加。** [第 50 章的两个入口](../scheduling/results/tile.mlir) 共用 [分块与向量化](./schedules/blocks.mlir)。比较 [直接折叠](./results/early.mlir) 和 [先降低传送掩码再折叠](./results/contract.mlir) 的因子，尝试仅凭映射和掩码预测哪种模式能接手。前一路只比改写形态。[不带掩码的独立完整块](./inputs/full.mlir)也只做静态对照，检查同一条点积调度何时加上旧的部分和。后一路分别走 [外积](./results/outerproduct.mlir) 和 [逐维拆分](./results/dot.mlir)，再接 [原调用者](../buffers/native.py) 的 `one_case`。每路检查 40 个 (M,K,N) 组合，每组四个输入独立选择两种布局。调用者检查 C、Z 和只交付 Z 的结果、对输入的保护及返回对象独立性。矩阵输入是小整数。浮点归约与融合乘加另用 [round.mlir](./inputs/round.mlir) 的四个函数和 [两对数值](./results/round.txt) 检查。

**拆行后的边界。** `lower_rows` 先保存外积路径[按原标注拆行的结果](./results/fixed-rows.mlir)。然后对两份固定输入做同一项对照。在传送仍为二维时，只撤去第一维的界内承诺。驱动核对打印的 12 处二维传送再改属性，这只适用于这里的固定版和固定输入。`runs/outerproduct-checked.mlir` 和 `runs/dot-checked.mlir` 留下送进转换的程序。比较[带行检查的结果](./results/strides.mlir)中 `%reinterpret_cast_21` 读写之前增加的条件。实际链接执行的是带行检查的程序。

**一维向量。** [map.mlir](./inputs/map.mlir) 要求等长、偏移 0、步长 1 的两块独立区域。输入只读，长度非负，各索引、地址和步进都能表示。四版均计算先加 1 再乘 2。scalar 和 auto 共用 [标量 LLVM 输入](./results/scalar-in.ll)，只切换循环向量化。masked 由 [Transform 调度](./schedules/line.mlir) 生成，split 用 [四项主循环与标量余块](./inputs/split.mlir)。后两版也打开循环向量化。四版统一关闭 SLP。核心命令见 [check.py](./check.py) 的 `lines` 和 `codegen`。

在 `results/` 依次对照同名前缀的 `-in.ll`、`.ll` 和 `.s`，后两份从 `_mlir_ciface_elementwise` 看起。先预测 N 为 7、11、16 时经过的路径，再对照 [报告](./results/remarks.txt)。[line.c](./line.c) 从各自的动态库调用这个入口，核对有效区、错位调用、哨兵和保护页。[vl.s](./results/vl.s) 是用 masked 的优化结果另开 AVX-512F 与 VL 生成的静态对照，没有装载或计时。

## 另测本机时间

```sh
python3 check.py --build --bench
python3 medians.py runs/samples.txt
```

驱动取当前允许集合中编号最小的逻辑 CPU，先完成正确性检查再测四版。每个长度轮转 12 轮，每轮每版一批。每行记录 N、从 0 开始的轮号与轮内位置、版本、连续调用次数、这一批的总纳秒数。两次读钟之间只执行经函数指针反复调用的循环。核对和八次预热都在外面。用每批总时间除以调用次数，再取 12 个均值中居中的两项求平均。生成记录与随书样本分开放置，计时不做逐字验收。

随书测量使用 AMD Ryzen 9 7945HX、WSL2 Linux x86-64、逻辑 CPU 0，未锁定频率。四版都按通用 x86-64、位置无关代码生成。每种长度重用同一对 64 字节对齐的输入和输出。结果反映这个调用方式下的批量均值，无法推断另一台机器上的次序。独立实践要重新定义输出区间和检查条件，请另建目录保留自己的版本。
