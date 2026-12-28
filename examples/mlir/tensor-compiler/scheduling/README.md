# 结构化调度与依赖

在 MLIR 实验包解压后的 `mlir/examples/mlir/tensor-compiler/scheduling` 目录执行下列命令。在仓库里从 `examples/mlir/tensor-compiler/scheduling` 开始。阅读存档只需要 Python 3.10 或更高版本的标准库。

```sh
python3 check.py
```

先看两行。`tile-2x3` 与按行参考有四处不同，这是故意保留的错译观测。`each` 的两份结果都与各自的参考相同，两个入口却有不同的运行时计数。两个实验虽然都出现两行三列的块，走的是不同的变换。

## 用相同的编译器重建

本机实测为 Linux x86-64，LLVM/MLIR 20.1.8，C++17，CMake、Ninja、C 与 C++ 编译器、支持 GNU `--wrap` 的链接器。令 `LLVM` 指向同一套带开发库的构建根目录。需要 `lib/cmake/mlir`、`lib/cmake/llvm`、`lib/libmlir_c_runner_utils.so` 和 `bin` 的 `mlir-opt`、`mlir-tblgen`、`mlir-translate`、`llc`，包含 x86 后端、Transform 方言和 Linalg 扩展。参考[环境说明](../../../environments/README.md)。

```sh
export LLVM=/path/to/llvm-20.1.8-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
```

构建在 `runs/build`。驱动使用相邻的 [My 方言](../../scalar-compiler/dialect/MyOps.td)、[结构化程序](../structured/results/structured.mlir)和[缓冲化工程](../buffers/README.md)，请保留包的相对路径。无需先执行旧章节。不要用 `python3 -O`。仅 `--build` 也执行断言，保留本次结果在 `runs/observed`。`--compare` 会逐份对照 `results/` 中的 24 份记录。实验在当前进程内调用从这些输入生成的共享库，请只用可信、自行核过接口的模块。

## 第 45、48 章　查询原依赖，再换循环次序

```sh
runs/build/deps inputs/wave.mlir
runs/build/deps inputs/step.mlir
runs/build/deps inputs/scale.mlir
mlir-opt inputs/wave.mlir --affine-loop-tile='tile-sizes=2,3' --verify-each
```

[查询器](./deps.cpp)只处理这里的单对 Affine 写读。对照[深度、范围与失败](./results/dependence.txt)。`step` 限定起点为 1 至 8，`scale` 的例子只讨论乘数 0、1、2。它们供静态查询。另有[带状迭代域](./inputs/band.mlir)，把唯一的 `= #start(%i)` 改成 `= %i` 观察诊断。

[CPU 对照](./results/wave.txt)中各程序都从一份新的 5×7 数组开始。[左块优先](./results/wave-23.mlir)和[右块优先](./inputs/right-first.mlir)的差别可由 (2,2) 的前驱定位。验证器没有对新旧执行做等价比较。对照限于此版本和输入，不要在实际工程中依据这个通过验证的输出认定调度合法。

[并行归约](./inputs/sum.mlir)和[分块组装](./results/forall.mlir)在本实验中都降到串行 CPU 程序。后者保留[消除张量后的并行循环](./results/workers-buf.mlir)供对读。这里没有测试物理并发。

## 第 46、47 章　需要哪些迭代，接口能提供哪些值

```sh
runs/build/slice inputs/slice.mlir
runs/build/schedule-opt inputs/add.mlir \
  --transform-preload-library=transform-library-paths=schedules/add.mlir \
  --transform-interpreter --canonicalize --cse
```

[单次辅助函数](./slice.cpp)将接受与拒绝写到标准错误，生成的 [IR](./results/slices.mlir)写到标准输出。[自定义分块模型](./model.cpp)直接为加一分块。再把输入和调度同时从 `add` 换成 `chain`，检查加一如何成为平方的局部生产者。后续用本次构建的 `runs/build/buffers/buffer-opt` 完成缓冲化。`check.py` 把调用结果与独立生成的 f32 小整数参考逐项对照。[局部验证](./results/local.txt)与[逐元素内联](./results/inline.mlir)分别保留。

## 第 49 章　跟踪匹配范围与旧句柄

```sh
mlir-opt inputs/twins.mlir \
  --transform-preload-library=transform-library-paths=schedules/track.mlir \
  --transform-interpreter
mlir-opt inputs/product.mlir \
  --transform-preload-library=transform-library-paths=schedules/product.mlir \
  --transform-interpreter --canonicalize --cse
```

先在[公共子表达式消除](./results/track.txt)里追踪替换，再在 [handles.mlir](./schedules/handles.mlir) 中改变最后一条打印的操作数。[诊断摘要](./results/diagnostics.txt)取自驱动实际检查的消息片段，运行产生的负例脚本保存在 `runs`。启用默认的句柄有效性检查。将第二条命令的输入换成 `../structured/results/structured.mlir`，预期报告两个容器。再把调度换成 `each.mlir`，观察内层没有直接使用者的失败。

```sh
python3 split.py > runs/two-inputs.mlir
mlir-opt runs/two-inputs.mlir \
  --transform-preload-library=transform-library-paths=schedules/each.mlir \
  --transform-interpreter --canonicalize --cse
```

[split.py](./split.py)只识别这份确定的输入，生成[分开的目的和输入](./results/separate.mlir)。从[融合结果](./results/each.mlir)的返回语句追踪仍需计算的乘法。

再把第 47 章的两份切片交给另一条融合路径。

```sh
mlir-opt inputs/slice.mlir --verify-each \
  --transform-preload-library=transform-library-paths=schedules/stride.mlir \
  --transform-interpreter
```

检查两次局部乘法的初值切片。再加 `--canonicalize --cse`，对照[两个返回值](./results/stride.mlir)。驱动在调度以后才加入[观察函数](./inputs/read-slice.mlir)，依次读相邻和隔列两份结果的第二项。[实测](./results/local.txt)原程序与辅助函数保留了 2、3 的区别。驱动在这里要求重现 20.1.8 这条路径的错误结果 2、2。若换版本得到 2、3，应重新对照变换过程。

## 第 50 章　同一段实现的三个入口

```sh
runs/build/schedule-opt ../structured/results/structured.mlir \
  --course-direct --canonicalize --cse
runs/build/schedule-opt ../structured/results/structured.mlir \
  --transform-preload-library=transform-library-paths=schedules/maps.mlir \
  --transform-interpreter --canonicalize --cse
```

[直接 Pass 与扩展](./tile.cpp)共用分块函数。第三次可把工具换成 `mlir-opt`，调度换成内置的 [tile.mlir](./schedules/tile.mlir)。三个输出都对照[分块版](./results/tile.mlir)。把第二条命令的输入换成 `inputs/product.mlir`，分别运行 `schedules/strict.mlir`、`schedules/suppress.mlir`、`schedules/retry.mlir`。前两份输出相同。最后一份与在原程序上只做 1×5 的输出相同。驱动另将抑制改为传播，并在两类组合中引入失效句柄，要求得到诊断。

[双入口调用](./results/calls.txt)中 `base` 来自第 37 章，`separate` 只改目的，`each` 再分块融合，`forall` 从原版分块并行组装。各版本独立编译，使用[同一调用者](../buffers/native.py)检查 40 组形状 × 16 种布局。表中的两项资源计数是另取 3×4 乘 4×5 的一组连续输入，分别记录单次调用在目标文件中对 `malloc` 和 `memrefCopy` 的引用执行次数。计数不含所有库内分配与硬件流量。

[固定尺寸的乘二程序](./results/copies.txt)另用三组输入，第一组 A 全零。比较[融合后的累加器](./results/product-buf.mlir)与[复制包装函数](./trace.c)观察到的偏移和长度。两套程序的数据与返回约定不同。

## 独立实践　为多出口程序设计一项有条件的调度

在自己的目录中保留候选脚本、扩展代码和未支持的输入。给出实际选中的操作、两条可调用的路径及一个被拒绝的变体。不要改写 `results`。双入口签名不变的候选可以在此目录用单独名称复用宿主。下面的 `candidate.mlir` 是你自己生成并检查过的张量程序，已经完成调度，尚未缓冲化。

```sh
python3 -c 'from pathlib import Path; import runtime; print(runtime.check_pair("mine", Path("candidate.mlir").read_text()))'
```

先设置 `LLVM` 并运行一次 `--build`。每个候选另起一个 Python 进程，或为每个版本使用不同的库路径。同一进程重复装入同一路径可能仍会调用旧库。不要使用 `forall` 等随书版本名。

调用者按 `both`、`last` 查找导出符号，假设四项输入、无设备代码和连续返回对象。重命名测试在调度完成后要适配调用者或恢复导出名。改变签名的变体另写调用者。这里提交的形状都相容，形状断言是否保留须另查。数值核对也不能确定是否进入预期路径或是否重复乘法，须另给出结构或执行证据。
