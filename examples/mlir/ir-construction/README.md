# MLIR 第 1–8 章随文实验

第 1 章只用 `mlir-opt` 看三份矩阵程序。第 2 章查询已有模块，区分两处使用与两个使用者。第 3 章自己生成函数，比较对象、结构和执行结果。读到分支、循环与前端时再继续后面的实验。

以 LLVM/MLIR 20.1.8（[llvmorg-20.1.8](https://github.com/llvm/llvm-project/tree/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/mlir)）为准。在仓库或完整实验包的 `examples/mlir/ir-construction` 目录运行，命令都从这里开始。`inputs/` 保存手写模块与源程序，`src/` 有七个 C++ 工具与 C 运行时，`results/` 是可直接查阅的记录，本地生成物写到 `runs/`。实验比较计算结果，不做计时。

## 第 1 章　分块与融合分别改变了什么

把 `mlir-opt` 加入 PATH。先打开 [product.mlir](./inputs/product.mlir)，找到提供 `%p` 的操作。接着对同一个输入分别使用 [tile-only.mlir](./inputs/tile-only.mlir) 和 [tile.mlir](./inputs/tile.mlir)。

```sh
mkdir -p runs
for plan in tile-only tile; do
  mlir-opt inputs/product.mlir \
    --transform-preload-library="transform-library-paths=inputs/$plan.mlir" \
    --transform-interpreter --canonicalize --cse \
    > "runs/$plan.out.mlir"
done
```

在两份输出中找 `linalg.matmul`。第一份在循环外，第二份在内层循环中。再从 `return` 查它读的定义。第一份是 `%3`，第二份是 `%2`，两者都由最外层 `scf.for` 提供。工具换了编号时仍可以这样查。[只分块](./results/tile-only.mlir)和[再融合](./results/tiled.mlir)都能继续编译到 CPU。下面的 `unit.py` 会比较三个版本在三组输入上的每个输出位置。

## 从文本开始

把第二章的两个函数打印成通用形式再读回来。然后展开第一章的结构化选择。最后的 `bad.mlir` 留给第 4 章，预期出现 `operand #0 does not dominate this use`。

```sh
mkdir -p runs
mlir-opt inputs/objects.mlir --mlir-print-op-generic > runs/generic.mlir
mlir-opt runs/generic.mlir
mlir-opt results/tiled.mlir --mlir-print-op-generic
mlir-opt results/choose.mlir --convert-scf-to-cf
mlir-opt inputs/bad.mlir
```

## 第 2–3 章　从内存对象开始

完整构造需要带有 CMake 配置、头文件和库的 MLIR 构建或安装目录。`LLVM` 下面应有 `bin/mlir-opt` 和 `lib/cmake/mlir/MLIRConfig.cmake`。下面假定使用 Bash、CMake、Ninja 和 C++17 编译器。替换第一行的示例路径。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
cmake -S . -B runs/build -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build runs/build -j2 --target inspect identity build placement
runs/build/inspect inputs/objects.mlir
runs/build/inspect results/choose.mlir
```

[inspect](./src/inspect.cpp) 每访问一条加法，先列各槽的来源，再统计所在函数每个入口参数的全部使用。对比 `@double` 的参数 0 与 `@choose_scf` 的参数 1。两者均有两处使用，前者在同一条操作里，后者分别在真侧加法和假侧 `yield` 上。两份记录见 [slots.txt](./results/slots.txt) 与 [choose-slots.txt](./results/choose-slots.txt)。`run.py` 还会交换左右输入、把常量 1 改成 2，检查 `[i32 one]` 标记。

### 手写函数与构造器输出的比较

```sh
runs/build/build > runs/add.mlir
runs/build/build --locations
runs/build/build --return-x > runs/return-x.mlir
runs/build/identity inputs/objects.mlir runs/add.mlir
runs/build/identity inputs/objects.mlir runs/return-x.mlir
```

[build.cpp](./src/build.cpp) 直接构造 `@add_one`，源码位置与 `inputs/add.toy` 对齐，不读取小语言文件。[identity](./src/identity.cpp) 只比两份模块中名为 `@add_one` 的函数。前三行都拿第一份文件和自己的句柄副本、原上下文重读、新上下文重读作比较。`type` 比较参数类型句柄，`func` 和 `arg` 比较函数操作与入口参数身份。`structure` 只在同一上下文中比较，忽略源码位置。提供第二个文件才有 `file` 一行。留意两次命令的最后一列怎样变化，见 [identity.txt](./results/identity.txt)。

完整运行 `python3 -B run.py "$LLVM"` 后，另有一份左右输入交换过的 `runs/commuted.mlir`。用 `runs/build/identity inputs/objects.mlir runs/commuted.mlir` 比较两个函数，最后一行也有 `structure=0`。该版本的工具在函数体内按槽核对这条加法。交换操作数与返回 x，两处差别的后果可以在 [calls.txt](./results/calls.txt) 中核对。

### 只改变插入时机

```sh
runs/build/placement runs/add.mlir > runs/placement.mlir
mlir-opt runs/placement.mlir
```

[placement](./src/placement.cpp) 的输入是默认构造器输出的单函数模块。它把返回改成两倍的加法结果，随后移出并插回第一条加法。看 [placement.mlir](./results/placement.mlir) 开头的注释。`uses(y)` 从 1 变成 3 再变成 2。定义移出块时 `in-block` 为 0，使用次数仍为 2。

以下三条命令逐条运行，均应以非零状态结束。

```sh
runs/build/build --unfinished
runs/build/build --mixed-width
runs/build/placement runs/add.mlir --late
```

第一条缺少终结操作。第二条先打印推断出的结果类型 `i32`，验证才拒绝两个不同宽度的输入，见[诊断记录](./results/diagnostics.txt)。第三条的 `before-return=1` 表示构造器的插入点已恢复到返回前，`def-before-user=0` 表示定义落在使用者后面，出现[支配错误](./results/late.txt)。代码只在重新插回后验证，不执行这三个失败的程序。[calls.txt](./results/calls.txt) 列出验证通过的四个程序的 CPU 结果。`return-x` 是故意保留的错译。`double_next` 计算 `2*(x+1)`，横线表示结果超出这里约定的有符号范围，没有调用。

## 对照执行

整套复现还需 Python 3.10+、`mlir-translate`、`llc` 和 `cc`。环境为 Linux x86-64，默认 64 位 index。使用默认 Python 模式保留断言。

```sh
python3 -B unit.py "$LLVM"
diff -ru results runs/results
```

完整解压 MLIR 包，保留随包提供的 `examples/traditional` 子集。矩阵实验还需要在 `$LLVM/lib` 下提供 `libmlir_c_runner_utils.so`。`unit.py` 调用 `run.py` 复现前五章，再继续做后面三章的对照。单独运行 `python3 -B run.py "$LLVM"` 仍可只复现前五章。

`run.py` 先构建七个 C++ 工具，再经 `mlir-opt`、`mlir-translate` 和 `llc -O0` 生成本机目标文件，由 `cc` 链接 `src/runtime.c`，最后通过 Python 的 `ctypes` 调用。跨语言调用带布尔参数的函数时，先由 MLIR 包装函数把整数标记与零比较，再在模块里传递 `i1`。保存的 CF 结果在添加包装函数之前取得。

| 章节 | 原始输入与观察 | 对照文件 |
|---|---|---|
| 1 | 矩阵乘加、只分块和分块再融合 | `results/tile-only.mlir`、`tiled.mlir` |
| 2 | 入口参数与加法输入、重解析及结构比较 | `results/objects-generic.mlir`、`objects-printed.mlir`、`slots.txt`、`choose-slots.txt`、`identity.txt` |
| 3 | 加一与返回、错译、操作归属与插入点 | `results/add.mlir`、`locations.mlir`、`diagnostics.txt`、`return-x.mlir`、`placement.mlir`、`late.txt`、`calls.txt` |
| 4–5 | `src/choose.cpp` 生成的两个函数、`inputs/choices.mlir` 的变体及 `inputs/regions.mlir` 的局部控制流 | `results/choose.mlir`、`choose-cf.mlir`、`choices-cf.mlir`、`regions-cf.mlir`、`paths.json`、`same-target.txt` |
| 6 | `inputs/loops.mlir` 中两种循环、把 `%next` 换成旧参数的变体、三个矩阵程序 | `results/loops.txt`、`loops-cf.mlir`、`old-cf.mlir`、`matrices.txt` |
| 7 | `src/model.cpp` 查四个模块中的对象，沿嵌套路径比较目标，重命名 `inputs/names.mlir` 中的外层函数 | `results/model.txt`、`renamed.mlir` |
| 8 | `src/from_tree.cpp` 读同一批绑定树，直接生成 CF 或 SCF。另改两条同类型边上的实参 | `results/trees-cf.mlir`、`trees-scf.mlir`、`trees-scf-cf.mlir`、`trees.txt`、`wrong-count.txt`、`wrong-nested.txt` |
| 5 选读 | `inputs/regions.mlir` 的 `index_switch`，固定版本对宽标签的截断 | `results/switch.txt` |

`same-target.txt` 截取 `inputs/choices.mlir` 的 `@same_target` 经 `mlir-opt` 转成 LLVM 方言和经 `mlir-translate` 导出为 LLVM IR 的两份结果。`run.py` 再用 `llc` 检查两条边都来自 `%entry` 的手写 LLVM IR。两项都传 `%a` 时接受，分别传 `%a`、`%b` 时预期拒绝。两次检查都不执行手写函数。

`paths.json` 记录输入 10、0、−3、2147483646、−2147483647 与两种条件的组合。`calls` 按调用次序列实参，每次函数调用最多记录一个。`too_early` 故意多调用一次，`by_tag` 在标签为 4294967296 时有已知差异。脚本要求把这些反例也复现出来。另检查原输入传给外部函数的 `both` 和 25 组有符号比较。本文不覆盖小语言溢出时应当报告错误的完整翻译。

单独观察选择的构造可以在完整构建后运行 `runs/build/choose > runs/choose.mlir`，再运行 `mlir-opt runs/choose.mlir --convert-scf-to-cf`。两个函数分别来自 `src/choose.cpp` 中的 `buildCF` 与 `buildSCF`。

前五章的六个预期诊断分别来自不完整的构造、混合位宽的加法、延后插回定义、`inputs/bad.mlir`、把分支 `yield` 换成 `func.return` 和当前缓冲化接口对多个出口的限制。最后一种输入本身是合法的。打印名、位置格式、命令行选项和转换方式可能随版本改变。

## 循环与矩阵

```sh
mlir-opt inputs/loops.mlir --convert-scf-to-cf
runs/build/model inputs/loops.mlir
```

`loops.txt` 记录两份求和的返回值和 `first_square` 的平方。图中的中间状态按语义推演。`matrices.txt` 每一行按行优先次序列 15 项结果。`unit.py` 的 `matrices` 生成三组小整数输入，按输出描述符的偏移和步幅读取每个位置，与原公式的对应项比较，同时检查形状和输入内容。`seed=0` 让 A 全为零，便于单独检查初值。使用的转换选项在 `run.py` 的 `compile_cpu` 中。

## 两张符号表

```sh
runs/build/model results/choose.mlir
runs/build/model inputs/choices.mlir
runs/build/model inputs/names.mlir
runs/build/model inputs/names.mlir --rename
```

`model` 按这几份输入内的函数名选取要检查的具体操作。`getUsers` 的遍历次序不作保证。使用其他版本时不要依赖示例的打印顺序和临时编号。`unit.py` 对完整模块做查找、改名、重新解析和验证。另取不含嵌套模块的前三个函数，比较改名前后的两种调用结果。只改定义的负例预期报告 `reference to undefined function`。

实验库中有与本机 libc 同名的 `step` 和 `advance`。这里使用 GNU ld 的 [`-Bsymbolic-functions`](https://sourceware.org/binutils/docs/ld/Options.html) 将库内对本库已有定义的函数引用绑定到本地，避免符号抢占。只用于这些自包含的测试库。

## 从文件到 CPU

只看名字绑定时，从本目录执行 `python3 read_source.py shadow bound`，再执行 `python3 read_source.py update bound`。两份源码都加一，前者写入内层声明，后者修改形参。这里无需安装 LLVM。

本目录的 `check_mlir.py` 另读传统编译课的五个函数。它们使用独立的输入目录，两个同名函数写入常量 7。完整构建后执行 `python3 check_mlir.py "$LLVM/bin"`，逐一对照树、普通图、CF 和 SCF 生成的 CPU 程序。

运行 `python3 -B unit.py "$LLVM"` 后，`runs/source.json` 是从本目录 `inputs/shadow.toy`、`inputs/update.toy` 和 `inputs/nested.toy` 解析、绑定并核对后的树。前两个使用 `x + 1`，传统课同名文件使用 7。`results/source-{cf,scf}.mlir` 由两个生成器各自构造，`source-{cf,scf}.ll` 可对照入口包装和合流。`source.txt` 摘录 150 组对照中的部分输入。只覆盖这三个签名相同、不溢出的程序。前端虽然能执行用户函数间的调用，这个 MLIR 生成器只翻译对 `outside` 的调用。

`growth.txt` 统计 0–6 组嵌套选择中末尾调用在两个模块内的静态份数，不运行放大后的函数。`python3 -B pair.py "$LLVM"` 可单独复算第六章 `inputs/pair.mlir` 及两个改动版本，取两个标量投影，按本机 64 位 index 比较，见 `results/pair.txt`。

<a id="一棵树-两种生成方式"></a>

## 从同一棵语法树分别生成 CF 和 SCF

```sh
runs/build/from_tree cf < runs/trees.json
runs/build/from_tree scf --locations < runs/trees.json
python3 -B try_ir.py "$LLVM" results/trees-cf.mlir nested 1 -1
```

`unit.py` 的 `cases` 提供 12 棵未绑定的语法树。传统课的 `tree.bind` 完成名字和类型检查。`encode` 将节点编号、类型、源行号和子树写到 `runs/trees.json`，供两个模式读取。C++ 只接受这种已经检查的内部输入。`cf` 和 `scf` 各自从树生成，`trees-scf-cf.mlir` 才是把后者交给标准变换的结果。位置版保留在 `runs/trees-*-locations.mlir`。示例名和语句行号来自树，列号统一取 1。

每个函数在两种条件、−12 到 12 的整数上比较树解释器、普通图执行器、两个本机函数的返回值与按顺序记录的全部实参。`trees.txt` 只摘出其中四种 x。`src/runtime.c` 的测试记录上限为 64 次，超出即报告失败。缺少返回和循环中提前返回会在生成阶段被拒绝。实验没有实现溢出检查、取地址和通用 SSA 构造。`bad_edges` 只改给定版本中预先核对的两条边，若块名变化就停下来重新定位。

`try_ir.py` 可单独观察自写的 `(i1, i32) -> i32` 函数。传入模块路径、函数名（不带 `@`）、布尔标志和一个整数。假定该函数在模块顶层，包含完整函数体，只使用示例支持的方言与运行库。它会直接在本机执行输入，仅用于自己信任的代码。它不会给出练习的标准答案。
