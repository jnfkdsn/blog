# MLIR 第 9–14 章　修改标量编译器

从 MLIR 整包解压出的 `examples/mlir/scalar-compiler` 开始。只看输出可直接读 `results/`。构建时要保留相邻的 `../ir-construction` 和 `../../traditional`，这里复用第八章的树、生成器和 CPU 调用者，不需要先编译上一章或完成任何独立题。

第 15–21 章的[方言实验](./dialect/README.md)使用相同的驱动，另在 `runs/dialect` 构建。下方的 `runs/build` 保持原有的注册表。第 22–26 章的[分析与变换](./analysis/README.md)沿用这些方言，在 `runs/analysis` 构建含数据流求解器的新驱动。第 27–34 章在 `runs/conversion` 里构建[带转换的编译器](./conversion/README.md)，接收第八章的源树，输出两份可调用的共享库。

## 先得到一份可比较的结果

实测环境为 Linux x86-64、Python 3.12、C++17、CMake、Ninja、GCC 和 LLVM/MLIR 20.1.8（llvmorg-20.1.8）。需要同一构建的头文件、库、`lib/cmake/mlir/MLIRConfig.cmake` 及 `bin` 中的 `mlir-opt`、`mlir-translate`、`llc`、`FileCheck`。若从源码构建，记得另建 FileCheck 目标。只做文本检查不用 GPU。请把第一行换成本地构建或安装前缀。

```sh
export LLVM=/path/to/llvm-build
python3 check.py --compare
```

程序把构建、临时目标和重做的记录写在本目录 `runs/`。`--compare` 还会逐字对照随书 `results/`，调试输出中的地址不在记录内。若自定义构建改变了打印或遍历顺序，可去掉此选项只查实验断言，并对读差异。更换 LLVM 构建请另用干净的构建目录。`reference/` 是下个专题的接口预览，含另外两个工具的记录，不参与复跑。

只想动一个 C++ 文件时，可以从这里开始。

```sh
cmake -S . -B runs/build -G Ninja \
  -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build runs/build --target course-opt -j2
runs/build/course-opt results/cf-0-input.mlir \
  '--pass-pipeline=builtin.module(func.func(course-direct))'
```

## 动手修改一次，再恢复基线

在自己的副本里，把 `src/replace.cpp` 里右常量的比较从 `== 0` 改为 `== 1`。重新构建 `course-opt`，用 Bash 执行下面的命令。观察第一个不满足的检查，再单独看 `@boundary`。这是故意制造的错误，哪怕生成的 IR 仍通过验证也应拒绝。

```sh
set -o pipefail
cmake --build runs/build --target course-opt -j2
runs/build/course-opt tests/zeros.mlir \
  '--pass-pipeline=builtin.module(func.func(course-direct))' |
  "$LLVM/bin/FileCheck" tests/zeros.mlir
```

恢复比较后执行 `python3 check.py --compare`。`src/driver.cpp` 注册工具，`replace.cpp` 和 `pattern.cpp` 共用这个比较，恢复一处就同时修正两条路径。后面所有命令假定已完整构建。

- `results/updates.txt` 中每行的四列差异依次属于输入、直接改写、模式改写和故意删除调用的版本。增量 0 和 1 各经 CF 与 SCF，分别对照 50 个输入。两种增量的两份输入（如 `results/cf-1-input.mlir`）都可单独放进驱动。另存两份加零改写后的 IR。
- `inputs/twice.mlir` 只看一个使用者的两处引用。`tests/zeros.mlir` 又增加一个使用者和四种应当保留的写法。
- `objects` 针对指定的固定样例观察对象。`late` 和 `missing` 应失败，`forgot` 则会通过验证。`results/objects.txt` 用小整数检查移动是否仍求第一个绝对值、两种克隆是否正确求差。`split` 另与两组 CF 的执行核对。

```sh
obj=runs/build/objects
"$obj" uses inputs/twice.mlir
"$obj" move inputs/distance.mlir
"$obj" clone inputs/distance.mlir
"$obj" forgot inputs/distance.mlir
"$obj" split results/cf-0-input.mlir
"$obj" rename inputs/symbol.mlir
"$obj" effects inputs/effects.mlir
"$LLVM/bin/mlir-opt" inputs/division.mlir --loop-invariant-code-motion
```

`check.py` 的 `speculation` 只对除法检查 IR。先保留商的使用运行 LICM，再改掉那一次使用单独执行规范化。没有在 CPU 上执行零除或溢出。

## 分开查规则命中和分析命中

```sh
opt=runs/build/course-opt
"$opt" inputs/twice.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(func.func(course-pattern))'
runs/build/rules
"$opt" inputs/twice.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(func.func(course-audit,course-direct,course-audit))'
```

第一条管线里把 `course-pattern` 换成 `course-fold`，只改变折叠开关。再分别在 `course-pattern` 前后加 `canonicalize`，对照 `results/pipeline.txt`。有调试跟踪的构建可加 `--debug-only=greedy-rewriter`。`rules` 有意让最后一组规则在有限预算下返回未收敛，并检查这个信号。保留两种上限。

最后一条管线里把 `course-direct` 换成 `course-lie`，加上 `--mlir-print-ir-after-failure`。预期得到 `stale AddCount` 并失败。`--mlir-print-ir-after-all` 可查看上一个 Pass 的输出。把中间的 Pass 换成 `course-track`，先读 `inputs/twice.mlir` 的两次改槽通知，再改用 `inputs/unused.mlir`，把零次命中与驱动报告的变化对照起来。另把 `twice` 里的零换成 1，对比 `course-pattern` 与 `course-track` 的第二次审计。`results/notifications.txt` 保留这几次记录，`results/scale.txt` 比较三种 Pass 的构造和额外核查次数。

## 独立实践的起点

`inputs/route.mlir` 是另一份输入。给同伴留下一条可单独调用的新变换命令、适用条件、你自己写的反例和判断方式。可以参考 `check.py` 中编译及调用普通整数函数的部分。现有驱动没有提供这道题的变换或通过标准。
