# 从源文件到 SSA 的随文实验

下面的命令都从 `blog/examples/traditional/first/` 运行。从源文件到树与普通控制流图只需 Python 3.9+ 标准库，本次使用 Python 3.12.4。对照 C 和运行 MLIR 的部分另列工具。如果只想读代码，`results/` 中已经留了对应的文本输出。

## 一次调用保留了什么

在 x86-64 Linux 上使用 Clang 14 和 GNU binutils。两个文件分开编译，先看未链接的对象，再运行。

```sh
mkdir -p runs
clang-14 -std=c11 -Wall -Wextra -pedantic-errors -O0 -c functions.c -o runs/functions.o
clang-14 -std=c11 -Wall -Wextra -pedantic-errors -O0 -c caller.c -o runs/caller.o
nm runs/functions.o
objdump -dr -Mintel runs/functions.o | sed -n '1,50p'
clang-14 runs/functions.o runs/caller.o -o runs/example
runs/example
```

对照 `results/symbols.txt`、`instructions.txt` 与 `calls.txt`。先找 `outside` 的两处重定位，再看调用前传入的数和返回前读的数。版本、编译选项和体系结构都可能改变实际指令和栈上的偏移。这里只对主文列举的不溢出输入比较结果。

## 亲手读进源文件

先在同一份文件上依次停在记号、未绑定树和绑定树。再给它参数，分别执行绑定树和普通控制流图，程序核对返回值或溢出，以及已经发生的外部调用。

```sh
python3 frontend.py shadow.toy --tokens
python3 frontend.py shadow.toy --ast
python3 frontend.py shadow.toy
python3 frontend.py shadow.toy --run true 10
python3 frontend.py update.toy --run true 10
python3 frontend.py expressions.toy --run true 10
python3 frontend.py loops.toy --run false 9
python3 frontend.py branches.toy --run false 9
python3 -m unittest -v test_frontend test_lower test_semantics test_theory
```

从 `automata.py` 到 `syntax.py` 先处理 UTF-8 源文件，按解码后的码点保存半开范围，空白可以跨行。首版没有注释和分号，数字只接受十进制。`results/tokens.txt`、`shadow.txt` 和 `expressions.txt` 给出两个停点，`results/frontend.txt` 另列各个函数的绑定结果及两种条件下 x 为 10 的执行记录。换过文件换行格式，偏移也会改变。

`frontend.py` 先收集整个文件的签名，再检查每个函数体和正常出口。局部变量与文件级函数分开查找。调用支持任意个 `i32`、`bool` 形参和一个标量返回值，允许前向引用、递归与相互递归。唯一的外部实现是预置的 `outside(i32) -> i32`。`--run` 按文件顺序把同一组实参交给每个定义，签名各异时用 `--entry` 指定入口。无参函数写 `--entry 名字 --run`。每次调用有自己的变量表，外部记录按执行顺序汇总。

```sh
python3 frontend.py parity.toy --entry score --run 3
python3 assignment.py
clang++-14 -std=c++17 -fsyntax-only overload.cpp
clang++-14 -std=c++17 -fsyntax-only -DAMBIGUOUS overload.cpp
```

分别对照 `results/parity.txt`、`results/assignment.txt` 和 `results/ambiguous.txt`。最后一条应报歧义。确定赋值使用直接给出的读写事件，重载使用 C++，两者都没有修改小语言。它仍要求局部声明带初值、形参与实参类型相同、条件为布尔值。加、减、乘超出有符号 32 位范围报溢出，保留已有的调用。前缀负号直接接数字时按带符号字面量检查，其他取负按 0 减去操作数执行。没有数组、自动 SSA 构造或非终止保护。仅运行能终止的小输入，深递归受 Python 调用栈限制。CFG 的路径输出只列当前函数的块，调用日志包含各层的 `outside`。

下面两条均应以状态 1 退出。第一条仍打印部分树和两处错误，第二条能成功解析，在类型检查时才失败。核对 `results/errors.txt` 和 `results/type-error.txt`。

```sh
python3 frontend.py errors.toy --ast
python3 frontend.py type-error.toy
```

## 三个算法实验

```sh
python3 automata.py
python3 grammar.py
python3 lr.py
python3 trace_data.py
```

`automata.py` 从正则表达式树生成词法器，另跑一个可回退的反例。`grammar.py` 求可空、FIRST、FOLLOW 与 LL 表。`lr.py` 共享集合算法，保留所有冲突格，在无冲突的小文法上运行分析栈。它只用于对照，不会再解析一遍整份源文件。输出分别见 `results/automata.txt`、`grammar.txt`、`lr.txt`。`trace_data.py` 将词法器和 LR 分析器的运行步骤输出成 `results/traces.json` 所用的格式。对照树形时，`test_frontend.py` 直接读取归约编号建树，不依赖两种方法算出相同的数。

### 自己扩展一次语法

在副本里试着加入 `>=`，输入与观察位置见第 3 章《报错之后，从哪里继续读》。改动前先记录三组输入的记号、树和诊断。改动后确认只有连续拼写可以形成新记号，旧的 `>` 和 `=` 仍能单独识别，优先级与原比较相同。可以先只跑 `--tokens` 和 `--ast`。保持原始测试和这次实验的结果分开。

## 在声明和路径上解释执行

```sh
python3 tree.py
python3 paths.py
```

两个程序只用 Python 标准库，保留断言。`tree.py` 从手写的树开始，绑定名字、检查类型并解释一小部分语句。它还演示了带溢出检查的加法，不能据此推断 C 会报告相同的错误。`paths.py` 直接执行基本块，最后两列是返回值和调用记录。比较 `guarded False` 与 `eager False`，答案都是 0，调用次数相差一次。参看 `results/tree.txt` 和 `results/paths.txt`。

## 从检查完的树生成普通 CFG

```sh
python3 lower.py
python3 -m unittest -v test_lower
python3 lower.py --frames
```

把 `tree.py`、`lower.py`、`paths.py` 和 `test_lower.py` 放在同一目录。这一组可以单独从手写树起步，入口形参总是 `(c: bool, x: i32)`。`bind` 保留了声明编号、表达式类型和语句行号。支持字面量、名字、加减乘、比较、短路、`outside`、局部声明、赋值、分支、循环、最近一层的跳转和返回。只传入符合示例元组形状的语法树和类型正确的实参。若改从文本进入，同样的实验输入见 `branches.toy` 与 `loops.toy`。

在 `results/lower.txt` 里先找每个块的最后一行，再看路径、返回值或错误、调用日志。第三个程序用 i 作循环计数，遇到 2 跳过调用，超过 3 立即退出。`--frames` 只输出第一个程序在编译时的构造过程，对应正文的十帧。测试还将一条调用移到错误的路径上，检验只检查图的结构会漏掉什么。两个执行器都按程序语义直接执行，试改循环时应选择能终止的输入。

## 读 Clang 生成的 LLVM IR

```sh
mkdir -p runs
clang-14 -std=c11 -O0 -Xclang -disable-O0-optnone -fno-discard-value-names \
  -S -emit-llvm functions.c -o runs/original.ll
opt-14 -S -passes=mem2reg -verify-each runs/original.ll -o runs/promoted.ll
```

让 Clang 省略通常在 `-O0` 下附加的 `optnone`，这样才能观察下一步提升局部存储的效果。在 `results/original.ll` 和 `results/promoted.ll` 中搜索 `@choose` 和 `@repeat`。第一行的输入文件路径可能不同。

## 执行带块参数的程序

`merge.mlir` 单独手写了 `choose` 和 `repeat`。这里使用 LLVM/MLIR 20.1.8，和上面 Clang 14 输出的 IR 互不依赖。把第一行换成本机目录。需要这个目录下有 `mlir-opt`、`mlir-translate`、`llc`，命令行能找到 `clang`，以及本机能编译并加载 Linux 动态库。

```sh
bin=/path/to/llvm-20.1.8/bin
python3 verify.py "$bin"
```

先让验证器拒绝两段错误程序，其中第二段是 `twice.mlir`。再把正确版本编译到本机执行，与按基本块解释的结果以及算术结果逐项比较。最后只换掉回边上的一个实参，重复执行。`results/merge.txt` 开头的两条错误是预期诊断，最后三行中只有零轮循环看不出差异。

想知道错误版本为什么只剩一次自增，可以直接查看汇编，与 `results/stale.txt` 对照。

```sh
sed 's/\^H(%step, %next/^H(%step, %x/' merge.mlir |
  "$bin/mlir-opt" --convert-to-llvm --reconcile-unrealized-casts --verify-each |
  "$bin/mlir-translate" --mlir-to-llvmir |
  "$bin/llc" -O0 -relocation-model=pic |
  sed -n '/^repeat:/,/^\.Lfunc_end1/p'
```

## 可选的 MLIR 第 8 章对照

保留 `blog/examples/mlir/first/` 的相对位置。按该目录的 README 用同一套 LLVM/MLIR 20.1.8 构建 `runs/build/from_tree`，在 Linux x86-64 上从当前传统编译实验目录运行

```sh
python3 check_mlir.py "$bin"
```

`check_mlir.py` 从 `shadow.toy`、`update.toy` 和 `branches.toy` 读取五个固定函数。分别将绑定结果交给普通控制流图和第 8 章的 CF、SCF 两个构造器。每个函数取两种条件与从 −12 到 12 的整数，比较显式预期、树、普通图、两份 CPU 程序的结果与调用序列。未使用超出这两份构造器能力的操作，也不以 MLIR 的加法代替小语言的溢出检查。输出的两个模块位于本目录 `runs/frontend-cf.mlir` 和 `runs/frontend-scf.mlir`，编译出的二进制留在 MLIR 实验的 `runs/`。本次文本见本目录 `results/frontend-cf.mlir`、`results/frontend-scf.mlir` 和 `results/mlir-check.txt`。

这几组程序刻意从不同表示开始。这里检查的是给定输入下的结果、调用或诊断。有限次比较不能证明任意输入上的等价性。
