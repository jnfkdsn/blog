# 张量、缓冲与一条可调用的基线

从第 37 章的[结构化程序](../structured/results/structured.mlir)开始。`both` 交付矩阵乘加的 C 和再加列偏置的 Z，`last` 只交付 Z。两个入口都接收只读的 A、B、D、偏置。D 是乘加初值。调用者还可以把这四份数据放进有间隙的数组里。这里一直使用小整数和有真实存储的有效视图。

下载整个 MLIR 包，保留 `examples/mlir` 的相对目录。进入 `examples/mlir/tensor-compiler/buffers`。本目录使用上一级的 `structured` 结果和 `../../scalar-compiler` 的方言定义，不必先生成其他章节的二进制文件。

## 从一次交付往回查

```sh
python3 check.py
```

这一步只用 Python 3.10 或更新版本的标准库。它从[随书 IR](./results/buffers.mlir)中数两份函数的分配与复制，显示已保存的布局、分析次序和调用记录。用普通模式运行，不加 `-O`。若先看到了 `probe=46`，可以顺着三处记录追到这个数的来源。

- [无参调用者](./inputs/probe.mlir)用两次提取和一次加法观察返回值。它在[处理所有权以后](./results/owned.mlir)还负责归还结果。
- [C 调用者](./client.c)有自己的数组。矩阵 D 的有效元素中间夹着 −77。先算第 1 行第 2 列该读哪一格，再对照[实调记录](./results/entry.txt)。两个下标从 0 开始。
- [Python 调用者](./native.py)直接调用生成的共享对象，分别检查[数值、返回布局、可写性和失败条件](./results/calls.txt)。这些检查通过的是随书实现。只读文件不会再次执行它。

## 重新编译并运行

随书记录来自 Linux x86-64。使用同一份 LLVM/MLIR 20.1.8 构建，CMake 3.20 以上、Ninja、C++17 编译器、`cc` 和支持 `--wrap`、`-Bsymbolic-functions` 的 GNU 兼容链接器。需要 `lib/cmake/mlir`、开发头与库、`bin` 下的 `mlir-tblgen`、`mlir-opt`、`mlir-translate`、`mlir-runner` 和 `llc`，以及 `lib/libmlir_c_runner_utils.so`。使用[第 15 章起的方言工程](../../scalar-compiler/dialect/README.md)时保留该工程需要的 TableGen 组件。无需 GPU 或 Python 的张量库。

```sh
export LLVM=/path/to/llvm-20.1.8-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
```

本机编译、链接和子进程调用都在这条命令中。生成文件放在 `runs/`，其中 `observed/` 存放本次输出。`results/` 只读。若换了构建想先看差异，去掉 `--compare` 仍会做程序内断言。保留不同工具链各自的构建目录，以免 CMake 沿用另一套库。不能把一次文本差异直接判成算错。

[驱动](./check.py)收集 41 份记录。按首次出现顺序重编号冲突标签，去掉行末空白，提取预期失败的诊断要点。出现故意去掉模型、残留操作、未链接运行库、形状不合等情况，必须收到相应失败才算通过。尺寸负例在单独的子进程里运行并关闭 core dump。

## 只换一个决定

### 布局和旧版本

用 [views.mlir](./inputs/views.mlir) 计算四个 p 对应的地址。再看 [positions.txt](./results/positions.txt) 与 [views.ll](./results/views.ll) 中的 `at`。两条合法描述符可以观察同一份数据的不同位置。

[局部写入](./inputs/witness.mlir)产生[八组选择](./results/decisions.txt)。驱动独立改变目的操作、能否写入和是否在更新后读取旧元素。每份缓冲化结果在 `runs/` 下。[窗口实验](./inputs/windows.mlir)对照 [相交](./results/window-0.mlir) 与 [分离](./results/window-4.mlir) 两种情形。先根据地址判断哪些旧值必须留下，再看这一版分析实际保护了什么。

### 自定义操作

构建后，可分别用 `top-down`、`bottom-up` 运行以下命令。

```sh
runs/buffer-opt inputs/add.mlir \
  '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map analysis-heuristic=top-down test-analysis-only print-conflicts'
```

去掉 `test-analysis-only print-conflicts` 可查看重写结果。若在程序名后第一个位置加 `--no-model`，仍能读入方言，但不会挂接[外部模型](./model.cpp)。再给缓冲化选项追加 `allow-unknown-ops`，对照[未知操作两端留下的边界](./results/unknown.mlir)。

`step`、`witness` 和 `fork` 的工作空间允许写入。输入的后续内容不属于 `fork` 交付的结果。[两次实调](./results/choices.txt)记录了哪些内容发生变化。两种次序都要在完成所有权处理后才按本实验的宿主约定交付。

### 所有权与循环

从 [owner.mlir](./inputs/owner.mlir) 任选一个函数。分开运行两条命令，都从原始文件开始。

```sh
mlir-opt inputs/owner.mlir --ownership-based-buffer-deallocation
mlir-opt inputs/owner.mlir --buffer-deallocation-pipeline --convert-bufferization-to-memref
```

沿[显式的责任值](./results/responsibility.mlir)与[简化后的释放点](./results/release.mlir)追踪同一分配。[计数记录](./results/lifetime.txt)只覆盖该共享对象中由链接器包住的分配和释放调用。[计数器](./counter.c)限单线程、至多同时持有 32 个分配。带计数的共享对象要用配套 `release`，独立 C 程序用普通 `free`。这里不统计整个进程的内存。

### 算术、翻译与正式基线

[尾块与整除](./inputs/scalar.mlir)、[数学函数与复数](./inputs/math.mlir)是独立短程序。[窄索引版](./results/narrow.ll)只比较签名。[未实现的桥接](./inputs/bridge.mlir)用来定位翻译失败。

正式基线的 `baseline` 在原模块内追加 `probe`，保留[分析副本](./results/analysis.mlir)、[缓冲](./results/buffers.mlir)、[所有权](./results/owned.mlir)、[循环](./results/loops.mlir)、[控制流](./results/cfg.mlir)、[LLVM 方言](./results/llvm.mlir)和 [LLVM IR](./results/base.ll)。工具链就绪后也可单独执行最后两种调用。

```sh
mlir-runner results/llvm.mlir -e probe -entry-point-result=i32 \
  -shared-libs="$LLVM/lib/libmlir_c_runner_utils.so"
mkdir -p runs
llc -O0 -relocation-model=pic -filetype=obj results/base.ll -o runs/base.o
cc -std=c11 client.c runs/base.o -L"$LLVM/lib" -Wl,-rpath,"$LLVM/lib" \
  -lmlir_c_runner_utils -o runs/client
runs/client
```

另外两条对照从未追加探针的第 37 章模块重新开始。`separate` 只替换 `both` 中的偏置操作，[separate.mlir](./inputs/separate.mlir) 是待嵌入的片段，完整输入见 `runs/separate-input.mlir`。`scratch` 只改 D 的可写约定。对照[变体结果](./results/variants.txt)时，区分函数体的静态操作数目和一次运行的存活峰值。

## 换一位调用者

第 44 章末的独立实践由读者另开工程，向指定窗口交付结果。保留原实现用于复算逻辑值。新接口的表示、检查边界、存储责任与反例都由读者设计。本目录没有实现或验收新接口。
