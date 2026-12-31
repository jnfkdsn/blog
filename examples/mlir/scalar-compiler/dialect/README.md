# MLIR 第 15–21 章　把一项新语义做成方言

从完整实验包里的 `examples/mlir/scalar-compiler/dialect` 开始。这里沿用第九章的驱动和第八章的 CPU 调用者。保留相邻工程，不必先做前面的独立题。

<a id="用同一组输入检查两种说法"></a>

## 用临界输入检查限幅上界与比较结果

先看 [bounds.mlir](./inputs/bounds.mlir)。输入先被限制在一个闭区间里，然后与 100 做有符号小于比较。`known` 的上端为 99，`border` 的上端为 100。把 100 调进两个函数，分别预测它们应该返回的整数。只用 Python 3 标准库就可以复算[随书的调用记录](./results/comparisons.txt)。

```sh
python3 check.py
```

每行左边是 `known`，右边是 `border`。`off` 没有外部范围模型，`exact` 给出闭区间，`wrong` 故意缩小非单点区间。末行右边的 1 是实调的错误答案，0 是原程序要求的答案。这个命令检查 24 项已有记录，**不会重新构建或执行编译器**。

## 从定义重新生成

实测 Linux x86-64、C++17、GCC、Python 3.12、CMake 和 Ninja。用同一套 LLVM/MLIR 20.1.8 的开发头文件、库、CMake 配置和工具。需要启用 PDL，构建 `mlir-tblgen`、`mlir-pdll`、`mlir-opt`、`mlir-translate`、`llc`、`FileCheck`，另需系统 `cc`。用源码构建时，`LLVM` 指向包含 `bin` 和 `lib/cmake/mlir` 的构建根目录。修改第一行。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --build --compare
opt=../runs/dialect/course-opt
gen=../runs/dialect/dialect
```

`--build` 开启 `COURSE_WITH_MY`，只构建这一组需要的目标。上一级的默认构建仍然不加载 `my`。生成代码在 `$gen`，新记录和本地中间文件在 `../runs/dialect/observed`。`--compare` 还逐份对照 `results`，包括打印和诊断文本。有意改动实验时可以先去掉 `--compare`，对照差异作判断。上层 CMake 固定 20.1.8，去掉记录对照不会解除版本检查。不要关掉 Python 的断言。这里不需要 GPU。

### 从输入追到定义

```sh
"$opt" inputs/contracts.mlir --mlir-print-op-generic
"$gen/my-probe"
"$opt" inputs/groups.mlir --mlir-print-op-generic
"$opt" inputs/partition.mlir --my-expand
```

- 从 [MyOps.td](./MyOps.td) 的 `ClampOp` 到 `$gen/MyOps.h.inc` 和 `$gen/MyOps.cpp.inc`。另看 [MyOps.cpp](./MyOps.cpp) 手写的验证与解析。[探针](./Probe.cpp)会故意构造 `[9,7]` 并打印一次错误，最后正常退出。再对照[原始位串、数组寿命和递归类型](./results/builder.txt)。
- `groups` 中有缺省系数和空行。手写打印的 `course.tag` 应当保留。[往返及反例](./check.py)的 `syntax` 从同一个输入分别打印简写和通用形式，再让注册与未注册的工具分别处理逆序界。各类[失败诊断](./results/rejected.txt)只摘录主错误，改动位置见函数中的输入替换。另看 [fields](./inputs/fields.mlir) 和[重新打印的结果](./results/fields.mlir)。这几行是特意给生成解析器的冲突输入和不完整写法。日常输入不要重复指定边界、段长，也不要单独留下 `seed`。
- `partition` 只取第一组的和。把 `1, 0, 2` 改成 `0, 1, 2`，比较 [left](./results/left.mlir) 和 [middle](./results/middle.mlir)。两者都合法。只有真正运行或追到返回的值才知道它们的差别。`weighted_sum` 用于分组与解析，没有给它实现执行后端。

### 从控制流和接口追到执行

```sh
"$opt" inputs/scope.mlir --my-report --my-expand
"$opt" ../reference/interfaces.mlir --my-model=exact --my-report --canonicalize
"$opt" inputs/bounds.mlir --my-model=exact --my-use-bound
"$opt" inputs/bounds.mlir --my-model=wrong --my-use-bound --my-expand
```

[Passes.cpp](./Passes.cpp) 里 `Report` 查接口，`Prove` 只用直接定义的闭上界，`Expand` 只展开指定的标量操作。选择 `off`、`exact` 或 `wrong` 要分别启动驱动。比较时固定原操作、输入和展开，只改变报告。实验中 `opaque_clamp` 的真实计算无外部作用，通用工具却没有从它获得这项声明。展开知道具体语义，按属性执行，不依赖外部模型。

[执行记录](./results/execution.txt)的方括号记录 `outside` 的调用实参。`guarded` 两个输入依次为条件、整数。`same` 把加数换成了零。[调用者](../../ir-construction/run.py)把条件放进 i32 包装入口，在 IR 内恢复 i1。`--my-expand` 不保证所有 `my` 操作都已消失，送到后续工具前还要检查实际 IR。换用 [join](./inputs/join.mlir) 比较两种入口的[执行结果](./results/join.txt)，确认直接定义上的查询会留下两次比较。本组没有实现整个方言到 LLVM 的转换。

<a id="第-19-5-节随文实验"></a>

### 第 19.5 节　为范围接口增加保守上界

在工程副本中按正文修改 `Passes.cpp`，保留原来的三个选项，增加 `coarse`。只改 `Bounds::getMaximum` 给出的上界和选项定义，别改执行限幅的代码。先用上面的 `--build --compare` 完成初次构建，再修改、重编译。

```sh
cmake --build ../runs/dialect --target course-opt -j2
"$opt" inputs/bounds.mlir --my-model=coarse --my-report --my-use-bound
python3 guided.py
```

[guided.py](./guided.py) 需要新选项，未动过的工程会提示先完成修改。脚本从 `known` 派生一个直接返回限幅值的 `raw`，让两个模型分别处理五种上端，核对报告、比较条数和八个输入上两个函数的实际返回。生成的文件在 `../runs/dialect/guided`。这一步独立于 `check.py` 的基线回归。

### 形状与约束

```sh
"$opt" inputs/shapes.mlir --my-shapes --canonicalize
"$opt" inputs/refine.mlir
mlir-opt inputs/broadcast.mlir --convert-shape-constraints
mlir-opt inputs/pair.mlir --convert-shape-to-std --canonicalize
```

对照 `@rows` 的[形状查询](./results/dimensions.mlir)与[规范化](./results/forwarded.mlir)。其余三个函数必须交出张量。[六组类型对照](./results/type-pairs.txt)用 `type_pairs` 中的通用语法单独指定输入和结果类型。对于 [chain](./inputs/chain.mlir)，只用 `--my-shapes` [一次](./results/chain-raw-1.mlir)和[两次](./results/chain-raw-2.mlir)，再从原输入起每遍补上 `--canonicalize`，[一次](./results/chain-1.mlir)和[两次](./results/chain-2.mlir)。每次分别看返回的尺寸来自哪一层、还剩几个查询和加一。这里没有执行张量加法。`broadcast` 展示约束怎样改写成断言，`pair` 才是拿去执行的单轴布尔函数。看[返回表](./results/pairs.txt)的第一行和第一列，留意零和一。

### 改写规则的三种实现

```sh
"$opt" inputs/patterns.mlir --my-patterns=kind=cpp
"$opt" inputs/patterns.mlir --my-patterns=kind=drr
"$opt" inputs/patterns.mlir --my-patterns=kind=pdl --my-pdl-file=results/rule.mlir
mlir-opt results/rule.mlir --convert-pdl-to-pdl-interp
"$opt" inputs/patterns.mlir --my-patterns=kind=cpp | FileCheck inputs/patterns.mlir
"$opt" inputs/revisit.mlir --my-patterns=kind=cpp | FileCheck inputs/revisit.mlir
```

[Patterns.cpp](./Patterns.cpp) 固定驱动，`patterns` 实验另从 [patterns.pdll](./patterns.pdll) 重建 PDL。上面的快速命令使用已生成的规则。改了源文件时把最后两处 `results/rule.mlir` 换成 `../runs/dialect/observed/rule.mlir`，先重做 `--build`。只查 DRR 生成代码可从 [Patterns.td](./Patterns.td) 走到 `$gen/MyPatterns.inc`。

`check.py` 对每种实现分别执行两组 FileCheck，核对输入位置、定义与返回值的联系。再展开到 CPU 上，让每个标量入口取回元组的一项，对照[四对输入的结果](./results/pattern-values.txt)。最后还比较同一版本工具的打印文本。可以在终态副本里把两条加法等号右侧的内容互换，保留 `return`，执行 `FileCheck inputs/patterns.mlir < 副本文件名`，看哪一处断言失败。

核对[同一份终态](./results/matched.mlir)的五个返回位置。另用 [revisit](./inputs/revisit.mlir) 检验右侧生产者被替换后才会出现的匹配，三组规则都留下[同一个加法](./results/revisit.mlir)。再区分[未绑定名字](./results/pattern-error.txt)和[错误绑定](./results/side.txt)。后一个实验把 `IsZero(z)` 换成 `IsZero(x)`，在一条左加零上执行两种规则，专门检查错误的返回值是否暴露。这里的反例只在练习工具中运行。

独立实践另选一种区间外行为。请保留原工程的回归输入，另存自己的定义、判断依据与可复查的结果。本脚本只验随书示例。
