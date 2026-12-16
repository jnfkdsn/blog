# 从源文件到控制流、SSA、优化和机器代码

[项目路线与三次实践](https://jnfkdsn.github.io/blog/book/labs/traditional.html) · [独立工程，从源码到目标文件](https://jnfkdsn.github.io/blog/book/labs/graph.html)

[项目首页与源码路线](./README.md)

除跨课实验另有说明，下面的命令从 `blog/examples/traditional/` 运行。从源文件到树与普通控制流图只需 Python 3.9+ 标准库，本次使用 Python 3.12.4。对照 C 和运行 MLIR 的部分另列工具。如果只想读代码，`results/` 中已经留了对应的文本输出。

## 一次调用保留了什么

在 x86-64 Linux 上使用 Clang 14 和 GNU binutils。两个文件分开编译，先看未链接的对象，再运行。

```sh
mkdir -p runs
clang-14 -std=c11 -Wall -Wextra -pedantic-errors -O0 -c comparisons/clang/functions.c -o runs/functions.o
clang-14 -std=c11 -Wall -Wextra -pedantic-errors -O0 -c comparisons/clang/caller.c -o runs/caller.o
nm runs/functions.o
objdump -dr -Mintel runs/functions.o | sed -n '1,50p'
clang-14 runs/functions.o runs/caller.o -o runs/example
runs/example
```

对照 `results/symbols.txt`、`instructions.txt` 与 `calls.txt`。先找 `outside` 的两处重定位，再看调用前传入的数和返回前读的数。版本、编译选项和体系结构都可能改变实际指令和栈上的偏移。这里只对主文列举的不溢出输入比较结果。

## 亲手读进源文件

先在同一份文件上依次停在记号、未绑定树和绑定树。用 `--cfg` 查看普通控制流图。再给它参数，分别执行绑定树和图，程序核对返回值或错误、已经发生的外部调用与最终数组。保留实验包中 `toycc` 的目录结构。

```sh
python3 -m toycc programs/shadow.toy --tokens
python3 -m toycc programs/shadow.toy --ast
python3 -m toycc programs/shadow.toy
python3 -m toycc programs/shadow.toy --run true 10
python3 -m toycc programs/update.toy --run true 10
python3 -m toycc programs/expressions.toy --run true 10
python3 -m toycc programs/loops.toy --run false 9
python3 -m toycc programs/branches.toy --run false 9
python3 -m unittest discover -v
```

从 `toycc/frontend/automata.py` 到 `toycc/frontend/syntax.py` 先处理 UTF-8 源文件，按解码后的码点保存半开范围，空白可以跨行。首版没有注释和分号，数字只接受十进制。`results/tokens.txt`、`shadow.txt` 和 `expressions.txt` 给出两个停点，`results/frontend.txt` 另列各个函数的绑定结果及两种条件下 x 为 10 的执行记录。换过文件换行格式，偏移也会改变。

`toycc/frontend/source.py` 先收集整个文件的签名，再检查每个函数体和正常出口。局部变量与文件级函数分开查找。调用支持任意个 `i32`、`bool`、`[i32]` 形参和一个标量返回值，允许前向引用、递归与相互递归。唯一的外部实现是预置的 `outside(i32) -> i32`。`--run` 按文件顺序把同一组初始实参交给每个定义，签名各异时用 `--entry` 指定入口。无参函数写 `--entry 名字 --run`。每次调用有自己的变量表，外部记录按执行顺序汇总。

```sh
python3 -m toycc programs/parity.toy --entry score --run 3
python3 -m experiments.parsing.assignment
clang++-14 -std=c++17 -fsyntax-only comparisons/clang/overload.cpp
clang++-14 -std=c++17 -fsyntax-only -DAMBIGUOUS comparisons/clang/overload.cpp
```

分别对照 `results/parity.txt`、`results/assignment.txt` 和 `results/ambiguous.txt`。最后一条应报歧义。确定赋值使用直接给出的读写事件，重载使用 C++，两者都没有修改小语言。它仍要求局部声明带初值、形参与实参类型相同、条件为布尔值。加、减、乘超出有符号 32 位范围报溢出，保留此前的调用和写入。前缀负号直接接数字时按带符号字面量检查，其他取负按 0 减去操作数执行。`--emit cfg` 在普通图处停止。下一阶段用 `python3 -m toycc --emit ssa` 构造 SSA。前端没有非终止保护。仅运行能终止的小输入，深递归受 Python 调用栈限制。CFG 的路径输出只列当前函数的块，调用日志包含各层的 `outside`。

下面两条均应以状态 1 退出。第一条仍打印部分树和两处错误，第二条能成功解析，在类型检查时才失败。核对 `results/errors.txt` 和 `results/type-error.txt`。

```sh
python3 -m toycc programs/errors.toy --ast
python3 -m toycc programs/type-error.toy
```

## 三个算法实验

```sh
python3 -m experiments.parsing.automata
python3 -m experiments.parsing.grammar
python3 -m experiments.parsing.lr
python3 -m experiments.parsing.trace_data
```

`experiments/parsing/automata.py` 用参考词法器观察正则表达式树到自动机的转换，另跑一个可回退的反例。`grammar.py` 求可空、FIRST、FOLLOW 与 LL 表。`lr.py` 共享集合算法，保留所有冲突格，在无冲突的小文法上运行分析栈。它只用于对照，不会再解析一遍整份源文件。输出分别见 `results/automata.txt`、`grammar.txt`、`lr.txt`。`trace_data.py` 将词法器和 LR 分析器的运行步骤输出成 `results/traces.json` 所用的格式。对照树形时，`test_frontend.py` 直接读取归约编号建树，不依赖两种方法算出相同的数。

### 自己扩展一次语法

在副本里试着加入 `>=`，输入与观察位置见第 3 章《递归下降分析中的错误诊断与恢复》。改动前先记录三组输入的记号、树和诊断。改动后确认只有连续拼写可以形成新记号，旧的 `>` 和 `=` 仍能单独识别，优先级与原比较相同。可以先只跑 `--tokens` 和 `--ast`。保持原始测试和这次实验的结果分开。

## 同一个条件在 C 和 LLVM IR 中的类型

[condition.c](./comparisons/clang/condition.c) 复核[隐式转换](../../docs/book/courses/traditional-compiler/frontend/conversions.md)中的 C11 对照。编译时检查表达式类型，运行时检查两种输入。最后看 `compare` 怎样把 `icmp` 的 `i1` 结果扩展成返回值 `i32`。

```sh
mkdir -p runs
gcc -std=c11 -pedantic-errors comparisons/clang/condition.c -o runs/condition
./runs/condition
clang-14 -std=c11 -O0 -S -emit-llvm comparisons/clang/condition.c -o runs/condition.ll
```

## 在声明和路径上解释执行

```sh
python3 -m experiments.control_flow.binding
python3 -m experiments.control_flow.paths
```

两个程序只用 Python 标准库，保留断言。`binding.py` 从手写的树开始，绑定名字、检查类型并解释一小部分语句。它还演示了带溢出检查的加法，不能据此推断 C 会报告相同的错误。`experiments/control_flow/paths.py` 直接执行基本块，最后两列是返回值和调用记录。比较 `guarded False` 与 `eager False`，答案都是 0，调用次数相差一次。参看 `results/tree.txt` 和 `results/paths.txt`。

## 从检查完的树生成普通 CFG

```sh
python3 -m experiments.control_flow.lowering
python3 -m unittest -v tests.test_lower
python3 -m experiments.control_flow.lowering --frames
```

在同一工作目录运行 `experiments.control_flow` 下的实验。这一组可以单独从手写树起步，入口形参总是 `(c: bool, x: i32)`。`bind` 保留了声明编号、表达式类型和语句行号。支持字面量、名字、加减乘、比较、短路、`outside`、局部声明、赋值、分支、循环、最近一层的跳转和返回。只传入符合示例元组形状的语法树和类型正确的实参。若改从文本进入，同样的实验输入见 `branches.toy` 与 `loops.toy`。

在 `results/lower.txt` 里先找每个块的最后一行，再看路径、返回值或错误、调用日志。第三个程序用 i 作循环计数，遇到 2 跳过调用，超过 3 立即退出。`--frames` 只输出第一个程序在编译时的构造过程，对应正文的十帧。测试还将一条调用移到错误的路径上，检验只检查图的结构会漏掉什么。两个执行器都按程序语义直接执行，试改循环时应选择能终止的输入。

## 调用、短路与实参顺序

```sh
python3 -m toycc programs/calls.toy --cfg
python3 -m toycc programs/calls.toy --entry pick --run false
python3 -m toycc programs/calls.toy --entry pick --run true
```

对照 `results/call-order.txt`。`invoke` 是小语言普通图的用户调用，`call` 专指记录并原样返回整数的宿主函数。`test_semantics.py` 还会让第二个实参中的调用以溢出结束，核对第三个实参有没有被错误地提前求值。

## 数组视图与写入

```sh
python3 -m toycc programs/views.toy
python3 -m toycc programs/views.toy --cfg
python3 -m toycc programs/views.toy --entry fell --memory 3,11,9,5 --run 0:2 1:2
python3 -m toycc programs/views.toy --entry put --memory 3,11,9,5 --run 0:2 3
python3 -m toycc programs/views.toy --entry guarded --memory "" --run 0:0 false
python3 -m toycc programs/views.toy --entry replace --memory 3,11,9,5 --run 0:2 1 1:0
python3 -m unittest -v tests.test_storage
```

`--memory` 提供一份用逗号分隔的整数数组。若第一个数为负，写作 `--memory=-1,2`。视图形参 `a: [i32]` 的实参按 `起点:长度` 给出，均从宿主数组的第 0 号格起按元素计。`1:2` 对应格号 1 和 2。窗口可以重叠，也允许从尾后开始的空窗口。宿主拒绝伸出数组的窗口。合法窗口内的下标越界则是运行时的 `bounds`，保留出错前的调用与写入。图中的 `addr` 包含这次检查。两条执行路径各复制一整份输入，路径内部共用同一份底层数据。

`results/views.txt` 保留绑定树、块表和四个函数的多组输出。`watch.toy` 另供第 8 章最后一次独立推演，运行时自己选择实参。模型只允许连续的一维整数视图作为参数，不能整体改绑、返回视图或创建局部数组。二维步长由正文推导和下方单独的 C 例子解释。

在 `arguments.toy` 上对照局部标量和数组实参。`results/arguments.txt` 列出两处 `take` 需要的操作数和宿主取回的数组。

```sh
python3 -m toycc programs/arguments.toy --cfg
python3 -m toycc programs/arguments.toy --entry scalar --run 11
python3 -m toycc programs/arguments.toy --entry shared --memory 11 --run 0:1
```

## 阶段实践一

只需要 Python 3.9+ 和本目录中的源文件。先看 `mark.toy`，尝试独立推断一次含 `break` 的调用，再沿源程序的表示检查。前四个命令的完整输出见 `results/mark.txt`。字节序标记或换行格式变化会影响源码范围。

```sh
python3 -m toycc programs/mark.toy --tokens
python3 -m toycc programs/mark.toy --ast
python3 -m toycc programs/mark.toy
python3 -m toycc programs/mark.toy --cfg
python3 -m toycc programs/mark.toy --memory 1,99 --run 0:1 0:1 3
python3 -m toycc programs/mark.toy --memory 1,99 --run 0:1 1:1 3
python3 -m experiments.checkpoint
python3 -m unittest -v tests.test_checkpoint
```

`checkpoint.py` 只为这份程序做演示。它按既有的声明号、块名和指令位置改动副本。若先修改了 `mark.toy` 或翻译器，先用 `--cfg` 核对这些假设。`results/checkpoint.txt` 依次给出返回表达式的类型与源码范围、树和四份图的执行，再展示一份故意改错的绑定树。`same` 与 `DIFF` 只比较当前输入的返回或错误、调用序列和宿主数组。正文最后的语言扩展留给读者在独立副本中完成。

## 对照 LLVM 的两次读取

在 Linux x86-64 上使用 Clang 与 LLVM 14.0.0，Python 标准库的 `ctypes` 加载动态库。

```sh
python3 -m comparisons.llvm.check_loads
```

脚本对 `loads.c` 关闭 `-O0` 默认附加的 `optnone`，先执行 `mem2reg`，再单独执行 `gvn`。对照 `runs/loads-before.ll`、`runs/loads-after.ll` 与 `results/` 下两份同名快照。`results/loads.txt` 记录各函数在两份 IR 里的读写条数和 CPU 核对。`fell` 的两个窗口起点独立取 0、1、2，旧值取六个整数。`neighbor` 与 `same` 分别使用同起点和错开一格的输入。`cell` 只访问三行五列中每行前四个合法元素。C 函数不提供小语言的边界诊断。仅在 `int` 占四字节、`long` 占八字节的上述目标测试。

## 读 Clang 生成的 LLVM IR

```sh
mkdir -p runs
clang-14 -std=c11 -O0 -Xclang -disable-O0-optnone -fno-discard-value-names \
  -S -emit-llvm comparisons/clang/functions.c -o runs/original.ll
opt-14 -S -passes=mem2reg -verify-each runs/original.ll -o runs/promoted.ll
```

让 Clang 省略通常在 `-O0` 下附加的 `optnone`，这样才能观察下一步提升局部存储的效果。在 `results/original.ll` 和 `results/promoted.ll` 中搜索 `@choose` 和 `@repeat`。第一行的输入文件路径可能不同。

## 执行带块参数的程序

`comparisons/mlir/merge.mlir` 单独手写了 `choose` 和 `repeat`。这里使用 LLVM/MLIR 20.1.8，和上面 Clang 14 输出的 IR 互不依赖。把第一行换成本机目录。需要这个目录下有 `mlir-opt`、`mlir-translate`、`llc`，命令行能找到 `clang`，以及本机能编译并加载 Linux 动态库。

```sh
bin=/path/to/llvm-20.1.8/bin
python3 -m comparisons.mlir.verify "$bin"
```

先让验证器拒绝两段错误程序，其中第二段是 `comparisons/mlir/twice.mlir`。再把正确版本编译到本机执行，与按基本块解释的结果以及算术结果逐项比较。最后只换掉回边上的一个实参，重复执行。`results/merge.txt` 开头的两条错误是预期诊断，最后三行中只有零轮循环看不出差异。

想知道错误版本为什么只剩一次自增，可以直接查看汇编，与 `results/stale.txt` 对照。

```sh
sed 's/\^H(%step, %next/^H(%step, %x/' comparisons/mlir/merge.mlir |
  "$bin/mlir-opt" --convert-to-llvm --reconcile-unrealized-casts --verify-each |
  "$bin/mlir-translate" --mlir-to-llvmir |
  "$bin/llc" -O0 -relocation-model=pic |
  sed -n '/^repeat:/,/^\.Lfunc_end1/p'
```

## 可选的 MLIR 第 8 章对照

下载 [MLIR 实验包](https://jnfkdsn.github.io/blog/book/labs/#mlir)，在 `examples/mlir/ir-construction` 按手册运行 `unit.py` 构建工具。仍在该目录运行

```sh
python3 check_mlir.py "$LLVM/bin"
```

`check_mlir.py` 从 `shadow.toy`、`update.toy` 和 `branches.toy` 读取五个固定函数。分别将绑定结果交给普通控制流图和第 8 章的 CF、SCF 两个构造器。每个函数取两种条件与从 −12 到 12 的整数，比较显式预期、树、普通图、两份 CPU 程序的结果与调用序列。未使用超出这两份构造器能力的操作，也不以 MLIR 的加法代替小语言的溢出检查。新生成的两个模块位于 MLIR 工程的 `runs/frontend-cf.mlir` 和 `runs/frontend-scf.mlir`，编译出的二进制留在 MLIR 实验的 `runs/`。原记录见传统编译工程的 `results/frontend-cf.mlir`、`results/frontend-scf.mlir` 和 `results/mlir-check.txt`。

这几组程序刻意从不同表示开始。这里检查的是给定输入下的结果、调用或诊断。有限次比较不能证明任意输入上的等价性。

## 第 9–13 章　同一份源码的两种 SSA

回到 `examples/traditional` 执行，所需的 Python 版本与原前端相同。可以换成自己写的 `.toy` 文件。`--run` 的实参约定见 `toycc/interpreter.py`，不填 `--run` 就查看 IR。多函数程序执行时用 `--entry` 选择入口。示例中的 `0:2` 从第 0 格开始取两格，共享内存的两个视图可以重叠。

```sh
python3 -m toycc programs/carry.toy --cfg
python3 -m toycc --emit ssa programs/carry.toy --method idf
python3 -m toycc --emit ssa programs/carry.toy --method sealed
python3 -m toycc --emit ssa programs/carry.toy --memory 3,-1 --run 0:2 2
python3 -m toycc --emit ssa programs/mark.toy --memory 0,99 --run 0:1 1:1 1
python3 -m toycc --emit ssa programs/mark.toy --memory 0,99 --run 0:1 0:1 1
python3 -m toycc --emit ssa programs/parity.toy --entry score --run 3
```

打印的 `idf` 由 `construct.py` 按裁剪过的迭代支配边界放置 φ，再用栈改名。`sealed` 由 `sealed.py` 按需查找。二者共用 `ssa_ir.py` 的类型、表示与检查器。输入为前端生成的普通 CFG，入口独立，前驱名能唯一标识一条入边。早期 `paths.py` 中手写的 `inc` 等缩写不在这套输入指令中。只处理入口可达块，越界和溢出直接终止当前执行，分析沿正常后继传播。解释器仍逐条执行这些检查。`--run` 先比较树和普通图，再用相同初始输入核对两份 SSA 的返回值或错误、外部调用序列和最终存储。路径列只显示所选函数，不展开被调函数。供小程序使用，没有通用的循环或递归终止判断。

```sh
python3 -m experiments.ssa.ssa_demo flow
python3 -m experiments.ssa.ssa_demo dominators
python3 -m experiments.ssa.ssa_demo construction
python3 -m experiments.ssa.ssa_demo edge-live
python3 -m experiments.ssa.ssa_demo sealed
python3 -m experiments.ssa.ssa_demo --check
python3 -m unittest discover -v
```

前五条输出分别见 `results/` 下同名的 `.txt`，`--check` 重新生成并逐一比较，不改文件。`flow` 中的 forward、reverse 表示初始队列次序，到达定义只显示 i，活跃性显示所有名字。`construction` 统计源变量 x、y、i 的候选，另列改名记录、指令和四次改动。`test_flow.py` 枚举四块图，用删块后的可达性和末次写入位置独立检查算法，另用赋值点作标记，直接检查生成的 φ 是否保留相应定义。`test_ssa.py` 从前端重新构造两种形式，另外反转块的交付顺序再做一次按需构造。保留一份故意抄错入边实参的程序，以便区分结构检查与执行对照。

### 块参数对照

复用上文手写的 `comparisons/mlir/merge.mlir`。需要 LLVM/MLIR 20.1.8 含测试 pass 的构建。`test-print-liveness` 放在函数上，关闭并发避免交错打印。下式清理输出中的退格和行末空格，可与 `results/mlir-live.txt` 比较。

```sh
"$bin/mlir-opt" comparisons/mlir/merge.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(func.func(test-print-liveness))' -o /dev/null 2>&1 |
  sed -e 's/ \x08//g;s/ *$//'
```

### 三个栈槽实验

这一步独立使用 Clang 和 LLVM 14.0.0。在 x86-64 Linux 上生成 `results/slots-before.ll` 与 `results/slots-after.ll`。复跑写到 `runs/` 时，头两行的模块名与源路径会随文件位置改变。下方的 Bash 命令从第三行比较。

```bash
mkdir -p runs
clang-14 -S -emit-llvm -O0 -Xclang -disable-O0-optnone \
  -fno-discard-value-names comparisons/llvm/slots.c -o runs/slots-before.ll
opt-14 -S -passes=mem2reg -verify-each runs/slots-before.ll -o runs/slots-after.ll
diff -u <(tail -n +3 results/slots-before.ll) <(tail -n +3 runs/slots-before.ll)
diff -u <(tail -n +3 results/slots-after.ll) <(tail -n +3 runs/slots-after.ll)
```

## 第 14–17 章　优化一份已经合法的 SSA

仍在 `examples/traditional` 下使用 Python 3.9+。不带 `--opt` 保留原有的未优化路径。打印时加 `--trace` 可以逐轮读一份新文件在每项优化后的 SSA。`--run` 比较树、普通 CFG、两种原始 SSA 及各自优化后的结果，允许块路径发生变化。与 `--opt --trace` 合用时还逐份执行中间快照。

```sh
python3 -m toycc --emit ssa programs/scalar.toy --entry route --method idf --opt --trace
python3 -m toycc --emit ssa programs/memory.toy --entry decide --opt --trace --memory 9 --run 0:1
python3 -m toycc --emit ssa programs/memory.toy --entry mayStop --memory 9 --opt --run 0:1 2147483647
python3 -m toycc --emit ssa programs/failures.toy --entry write --memory 9 --opt --run 0:1 1
python3 -m toycc --emit ssa programs/failures.toy --entry sum --opt --run 2147483647
```

`optimizer.py` 以整份模块为单位运行。`optimize(functions, original, order=..., budget=..., trace=...)` 接受 `read_module` 的函数表与按函数名索引的 SSA，返回独立副本和轮数、是否收敛、各轮改动过的函数。`trace` 传空列表可取回每道工序后的模块副本。默认顺序是 `constants prune cse forward dse licm dce`，每一步都跑 `ssa_ir.verify`。`summaries=False` 可观察没有过程间写入摘要时的保守处理。输入应当是经过前端检查、签名匹配的程序。

在 `examples/traditional` 下运行。想追踪一次优化怎样改变 SSA，可以从 [opt_demo.py](./experiments/optimization/opt_demo.py) 进入。想看四路分组在哪一次迭代退回逐项执行，打开 [groups.py](./experiments/optimization/groups.py)。

| 命令 | 可复核的现象 |
|---|---|
| `python3 -m experiments.optimization.opt_demo propagation` | [常量传播](./toycc/transforms/scalar.py)如何同时求值和标边。`?` 是等待，`*` 是无法限定在单一常量。另有剪枝、公共子表达式和死代码清理快照 |
| `python3 -m experiments.optimization.opt_demo memory` | [块内转发与覆盖](./toycc/transforms/memory_opt.py)。`readOnly` 比较有无摘要，`expanded` 是手工展开的对照 |
| `python3 -m experiments.optimization.opt_demo cost` | 比较[循环外提](./toycc/transforms/loop_opt.py)前后的块和指令计数。只统计正常返回的这个函数，不计 φ |
| `python3 -m experiments.optimization.groups` | 模拟 [motion.toy](./programs/motion.toy) 中 `fill` 的四路分组、后备、收尾和溢出重放。真实 Clang 向量循环另见[第 16 章 C 实验](./comparisons/loop_optimization/README.md) |
| `python3 -m experiments.optimization.opt_demo ordering` | 改变 pass 次序，比较 `decide` 两次简化的先后 |
| `python3 -m experiments.optimization.opt_demo faults` | 只在诊断实验的副本上故意使用过期支配树、调换可能失败的求值与调用 |

```sh
python3 -m experiments.optimization.opt_demo --check
python3 -m tests.test_optimizer
python3 -m unittest discover
```

`--check` 逐字核对 `opt_demo.py` 生成的六份记录，显式加 `--write` 才会重写这些记录。`test_optimizer.py` 另用树和普通图对照每个 pass 的输出，比较类型、正常结果或错误类别、外部记录和宿主内存，并把分组模型与逐项执行对照。只选可终止的有限输入。未限定的自写循环、递归和错误的实验变换可能一直运行，不能从超时推断语义相同。

### 反例、跨块分析和循环调度

```sh
python3 -m experiments.optimization.opt_demo phi
opt-14 -passes='print<memoryssa>' -disable-output comparisons/llvm/memory-join.ll
opt-14 -passes=gvn -S comparisons/llvm/memory-join.ll -o -
python3 -m experiments.optimization.distance
python3 -m experiments.optimization.tile_reuse
python3 -m experiments.optimization.reduce_bug
python3 -m unittest tests.test_revision
python3 -m experiments.optimization.try_pass
```

`phi` 把错误接线分别放进已经折叠和仍需取值的程序里。两条 LLVM 14 命令分别从同一个输入起步，参照 `results/opt-memoryssa.txt` 和 `results/opt-gvn.ll`。`distance.py` 与标量解释器比较整块内存，`tile_reuse.py` 在给定的两层存储模型中计数，两者都不测机器时延。

`reduce_bug.py` 在进程内暂时替换一条安全判断，缩减 `stamp.toy` 并用恢复后的规则复验。参考输出见 `results/opt-reduce.txt`。阶段实践二的 `try_pass.py` 留了空变换。首次运行两种构造都应报告 `False`，表示检查器能工作且 SSA 没有改变。

## 第 18–23 章　从同一份 SSA 到 x86-64 与 ELF

目标为 Linux x86-64 System V，实验使用 Python 3.12.4、GCC 11.4、GNU Binutils 2.38。`x86.py` 从课程自己的 SSA 生成 GNU 汇编。GCC 编译 C 文件、调用汇编器和链接器。原生实验只运行自己信任且会终止的短程序，要求本机允许执行生成的代码。

### 手写版与编译器版

```sh
mkdir -p runs
gcc -DHAND_ONLY runtime/native_host.c runtime/runtime.c runtime/hand.s runtime/outside.s -o runs/hand
./runs/hand
python3 -m toycc --emit asm programs/backend.toy --report runs/scan.txt -o runs/module.s
gcc -c runs/module.s -o runs/module.o
gcc -c runtime/native_host.c -o runs/host.o
gcc -c runtime/runtime.c -o runs/runtime.o
gcc -no-pie runs/host.o runs/module.o runs/runtime.o runtime/hand.s runtime/probe.s runtime/outside.s -o runs/demo
./runs/demo
readelf -Ws runs/module.o
readelf -Wr runs/module.o
objdump -dr runs/module.o
readelf -Wl runs/demo
objdump -d runs/demo
```

用 `--method sealed` 换 SSA 构造，默认 idf。`--opt` 打开第 14–17 章优化。`--no-schedule` 保持块内次序。`--alloc stack` 给每个虚拟值独立栈槽，`--alloc scan` 为默认线性扫描，`--alloc color` 用干涉图着色。`--regs 0` 到 `--regs 6` 调节可分配池，默认 2。`machine.py` 先选择与调度，插入边上复制。`allocate.py` 重新求活跃集合，再决定和核对位置。`x86.py` 安排栈帧，发射移动和检查。`cover.py` 是独立的树覆盖代价实验，运行 `python3 -m experiments.backend.cover` 即可。

### 比较交换循环

[寄存器分配实验](https://jnfkdsn.github.io/blog/book/labs/traditional.html#swap)使用如下三种设置。先看 `swap` 的栈槽与回边复制，再检查生成的汇编能否保留一次或两次交换后的结果。前三个编译命令只需 Python。最后一条会编译并加载汇编，请在可信的 Linux x86-64 副本上安装 GCC 之后执行。

```sh
mkdir -p runs
python3 -m toycc --emit asm programs/backend.toy --alloc scan --regs 2 --report runs/scan2.txt -o runs/scan2.s
python3 -m toycc --emit asm programs/backend.toy --alloc scan --regs 3 --report runs/scan3.txt -o runs/scan3.s
python3 -m toycc --emit asm programs/backend.toy --alloc color --regs 3 --report runs/color3.txt -o runs/color3.s
python3 -m experiments.backend.check_swap
```

每份汇编的三组结果依次是 19、−19、19。保留第一次生成的汇编后若又修改了编译器，先选好要比较的版本。`check_swap.py` 遇到与当前生成结果不符的文本会停止。

### 调用边界

导出名为 `toy_fn_` 加源函数名，后端接受 ASCII 标识符。整数和布尔跨边界用 32 位整数，布尔限制 0 或 1。借用视图展开为有效的 `int *` 和以元素计的非负 32 位有符号长度。展开后至多六个整数类实参。调用者为所有视图保持足够的有效存储，重叠允许。源语言整数运算带溢出检查。宿主进入前调用 `reset_host()`，返回后先读 `error_code()`，0 成功、1 越界、2 溢出。失败时忽略函数返回值。调用和写入不会回滚。运行时限单线程、不可重入，每次顶层调用最多记录 4096 个事件，超出时测试宿主终止。递归深度受本机栈限制。

```sh
python3 -m toycc.native programs/backend.toy --entry swap --run 31 12 1
python3 -m toycc.native programs/backend.toy --entry edge --memory 41 --run 0:1 0 2147483646
python3 -m toycc.native programs/mark.toy --entry mark --memory 0,0 --run 0:1 1:1 1
python3 -m toycc.native programs/mark.toy --entry mark --memory 0,0 --run 0:1 0:1 1
python3 -m experiments.backend.backend_demo
python3 -m unittest tests.test_backend
python3 -m tests.test_backend
```

`native.py` 在临时目录构建共享对象，与树和普通图比较返回或错误、外部记录和宿主内存。`backend_demo.py` 校验现有报告，重新链接并打印本机的 ELF 信息，验证一次缺失符号和一次寄存器误用。地址可能随工具链变化。显式加 `--write` 才替换相关 `results/backend-*.txt` 记录。`test_backend.py` 单独运行时执行整组原生差分实验，输出对应 `results/backend-comparisons.txt`。在其他架构上可先读保存的结果，或只跑 `python3 -m unittest tests.test_backend.Mechanics`。

在 `results/backend-choices.txt` 中比较 `plan`、`unused`、`edge` 和 `mark`。每组先列最大占用数、跨调用的名字数、槽数、对齐填充和序言另扣的字节，再列位置表与汇编。运行 `python3 -m experiments.backend.backend_demo` 可重新计算并核对。第 22 章的入口实验运行 `python3 -m unittest tests.test_backend.Execution.test_entry_fallthrough`，用 `plan` 的六种块序、三种分配和四组输入检查 SSA 与本机结果。
