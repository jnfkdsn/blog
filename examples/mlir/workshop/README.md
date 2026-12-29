# 基于 MLIR 的编译器构造与演进 · 实验 1–10

[实验 1　绑定与合流](./labs/01-generation.md) · [实验 2　条件赋值的识别与改写](./labs/02-rewriting.md) · [实验 3　方言](./labs/03-dialect.md) · [实验 4　跨函数交付](./labs/04-calls.md) · [实验 5　范围分析](./labs/05-analysis.md)

维护同一份编译器。实验 1 接收带类型的绑定树，生成能链接、能重复调用的 MLIR 程序。实验 2 独立实现一项 Pass，把一类有符号条件赋值改写为能直接看出上界的等价形式。要保留原值的其他使用者、返回整数和外部调用的次序。内部表示、编译语言和算法由你决定。可以从这两项中的任一项开始。

**已完成前两项？** 接着读[标量编译器接口 v2](./SCALAR.md)。实验 3–5 在同一份编译器里加入受检加法和辅助函数。先关掉优化交付目标文件，再对照删去检查前后的 IR 和实际调用。进入工程目录后运行 `python3 scalar.py --source` 就能看到同一程序的成功、溢出与边界结果。

**从标量到张量**　[实验 6　顺序循环与共享视图](./labs/06-views.md) · [实验 7　识别张量计算](./labs/07-recognition.md) · [实验 8　缓冲化与运行时分派](./labs/08-dispatch.md)

先用 `python3 arrays.py --walk` 看一次写入改变哪一轮的读取。再读[循环与数组接口 v3](./ARRAYS.md)，把顺序实现、候选和真实分派接到已有工程上。也可用 `python3 peak.py` 独立观察一次缓冲化。

**调度与演进**　[实验 9　循环调度、余块与性能对照](./labs/09-schedule.md) · [实验 10　语言扩展与编译器回归](./labs/10-evolution.md)

用 `python3 unroll.py` 先观察独立归约，再对照自己调度前后的目标。也可以从实验 5 直接进入实验 10 的标量路线。见[分组、计时和新需求接口](./DELIVERY.md)。

**复查自己的编译器**　[工程评审示范](./REVIEW.md)用 `python3 review.py` 对照一次公共子表达式消除前后的 IR 和机器码，另列出实验 4、5、7、8、9 的自动检查能回答什么。可以随时单独运行。

下文的命令与协议专用于实验 1–2。

## 第一条命令

完整解压，保留 `examples` 下的相对位置。从含 `examples` 的目录进入一次，后续命令都在这里运行。读树和运行源程序只用 Python 3.10+ 标准库。

```sh
cd examples/mlir/workshop
python3 check.py --source
python3 check.py --tree --case shadow
python3 check.py --tree --case update
python3 check.py --list
```

第一条 Python 命令应输出

```text
shadow(true, 10) -> 10  calls=[7]
shadow(false, 10) -> 10  calls=[]
update(true, 10) -> 7  calls=[7]
update(false, 10) -> 10  calls=[]
```

这两份源程序在 [shadow.toy](../../traditional/programs/shadow.toy) 和 [update.toy](../../traditional/programs/update.toy)。其余在 [cases](./cases/)。`--source` 默认只运行这一对。`--case` 选择一项内置程序。`--input file.toy` 换成自己的程序。`--at 1 32 --at 0 -3` 指定两次调用，第一项是布尔值编码 0 或 1，第二项是有符号 32 位整数。

## 执行前的准备

只在信任编译命令和目标代码的本机运行。这里会执行本地程序。Linux x86-64 需要 `cc`、LLVM/MLIR 20.1.8 的 `mlir-opt`、`mlir-translate` 和支持 X86 的 `llc`。构建给定 C++ 工具才需要 C++17、CMake、Ninja、开发头文件和库。可查[环境矩阵](../../environments/README.md)。下例将路径换成你的构建前缀。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
python3 check.py --baseline --case logged --at 0 32 --at 0 2
python3 check.py --baseline
python3 check.py --baseline --form cf
```

第一条对照会打印记录目录。打开其中的 `logged/before/actual.txt`，两行应为 `31 32`、`2`。首项是返回整数，其后是该次调用发生的所有事件。`--baseline` 使用给定的六份分支 IR。`--form cf` 把它们先交给 `mlir-opt --convert-scf-to-cf`，也可用于单练改写。

## 选择一个入口

只在新建个人项目时复制骨架。也可以直接接入自己的命令。请勿把自己的源码放在 `runs/` 中。

```sh
project="$HOME/my-mlir"
mkdir "$project" && cp starter/*.* "$project/"
```

### 实验 1 · emit

```sh
python3 check.py --stage emit --case shadow -- python3 "$project/main.py"
python3 check.py --stage emit -- python3 "$project/main.py"
```

首轮提示 `emit 尚未实现`。查看记录中的 `shadow/tree.json` 和 `shadow/emit/request.json`。在自己的 [main.py](./starter/main.py) 副本中实现 `emit`，或替换整条编译命令。首条先交付一个函数，第二条对照十个输入模块。你需要处理两层条件中的同名变量、声明和更新、调用的先后与未走的分支。再自行写一个能区分两种合流方式的程序。

### 实验 2 · rewrite

```sh
cmake -S "$project" -B "$project/runs/build" -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build "$project/runs/build"
"$project/runs/build/ws-opt" cases/cap.mlir \
  '--pass-pipeline=builtin.module(func.func(ws-cap))' --verify-each
python3 check.py --stage rewrite --case cap -- python3 "$project/main.py"
python3 check.py --stage rewrite -- python3 "$project/main.py"
```

给定的 [driver.cpp](./starter/driver.cpp) 只做注册，原样交出函数。空 Pass 在内置 `cap` 上应以 `IR=same` 被拒。修改后重建。自己说明为什么 `cap` 能改，比较和写回的常量不同、被限值为负、分支带有事件、外层还有一次选择、旧值另有使用者时各做什么。保留可独立执行的 Pass 命令，举出一处前后 IR 的差别，说明自己的规则怎样使下游更容易得到上界。将通用清理或控制流转换保留在两组共同的步骤里。

### 连起来 · chain

```sh
python3 check.py --stage chain -- python3 "$project/main.py"
python3 check.py --stage chain --case order --at 0 -3 -- python3 "$project/main.py"
```

同一个命令按次接收 `emit` 和 `rewrite` 请求。前一次的产物通过验证、降低和调用后，下一次接收其原始 MLIR。若生成器已经产出所选形式，串联时允许 IR 不变，仍请拿独立分支输入展示 Pass。单练特定变体时也可直接交一对输入，检查器会先验证两者在本轮调用上是否相符。

```sh
python3 check.py --baseline --input cases/cold.toy --ir cases/cold.mlir
python3 check.py --stage rewrite --input cases/cold.toy --ir cases/cold.mlir -- python3 "$project/main.py"
```

## 绑定树 v1

每个输入模块包含一个 `(bool, i32) -> i32` 函数定义。允许 `bool/i32` 常量、读取、局部声明、赋值、有符号 `<` 和 `>`、嵌套 `if` 和可省略的 `else`、`outside(i32) -> i32` 调用、末尾唯一一次返回。表达式从左到右求值。`outside` 记录实参并原样返回，结果被丢弃时也会记录。前端已提供该外部符号。`i32` 范围为 −2147483648 至 2147483647，负整数字面量可用。

[frontend.py](./frontend.py) 先用 [toycc](../../traditional/toycc/frontend/source.py) 完成整份源码的解析、名字和类型检查，再检查本阶段的范围。循环、提前返回、短路、二元算术、用户函数调用和数组都在范围之外。下面两条应分别以 `[invalid]` 和 `[unsupported]` 退出，均不调用你的命令。

```sh
python3 check.py --source --case illtyped
python3 check.py --source --case later
```

[完整样本](./cases/update.json)可以用 `python3 check.py --tree --case update` 重新产生。外层 `version` 为 1，`source` 是文件名，`entry` 是源入口名，`functions` 是定义数组。函数有 `name`、有序形参 `params`、结果类型 `result`、声明表 `declarations` 和有序语句 `body`。形参和声明表项均为 `{"id": 0, "type": "bool"}` 这样的对象。前两个编号 0、1 为两个形参。后续编号在函数内唯一。声明表不表示所有变量在入口都有值。

每个节点带 `op` 和 `span`。后者为从 0 开始的半开范围 `[start, end)`，按 Python 以 UTF-8 文本模式读入源文件后的 Unicode 码点计数。表达式另带 `type`。以下各行只列额外字段。

| op | 字段及含义 |
| --- | --- |
| `const` | `value` 为 JSON 布尔值或整数 |
| `read` | `id` 为声明编号 |
| `write` | `id` 和 `rhs`。局部变量的首次写入是初始化。先求右侧再更新 |
| `<`、`>` | `args` 含左、右两个表达式 |
| `outside` | `args` 含一个整数表达式 |
| `discard`、`return` | `args` 含一个表达式 |
| `if` | `condition` 为布尔表达式。`yes` 和 `no` 均为语句数组，省略的分支为空 |

## 自备编译器的进程约定

`--` 之后的命令在当前工作目录启动，每次只处理一份请求。stdin 是一行 UTF-8 JSON。下列路径是示意，实际均为绝对路径。`entry` 来自源文件，交给宿主的符号固定为 `ws_value`。

```json
{"version":1,"stage":"emit","entry":"update","input":"/work/update/emit/input.json","output_dir":"/work/update/emit/out"}
```

- `emit` 的输入是绑定树。`rewrite` 的输入换成 `input.mlir`。输入按只读使用。请求不含调用参数和预期结果。
- 成功时在本次新建的 `output_dir` 内写一个非空的文本模块，stdout 只写 `{"artifact":"program.mlir"}`。文件名可换成目录内的其他相对路径，以 `.mlir` 结尾。诊断写 stderr。失败时交出 `{"error":"原因"}` 或以非零状态退出。
- 导出 `func.func @ws_value(%flag: i32, %x: i32) -> i32`，`flag` 为 0/1。需要事件时声明 `func.func private @outside(i32) -> i32`。两者使用默认 C 调用约定，不附额外 ABI 属性。可在模块里另写内部函数。`main`、`ws_scalar`、`reset`、`calls`、`argument` 和 `outside` 由宿主一侧定义。
- 使用公共流程能处理的标准 MLIR。骨架已注册 `func`、`arith`、`scf`、`cf` 和 `memref`。自定义方言需先在自己的工具中验证并降低。所有源语言的计算和效果都应来自编译出的程序。

## 查一份运行记录

每轮写入独立的 `runs/` 子目录。先打开用例的 `tree.json` 和 `expected.json`，对照 `emit/`、`rewrite/` 里的请求、响应与诊断。`before/` 是第一次交付，`after/` 是改写后的交付。它们各自保留以下文件。

| 文件 | 可复查的事实 |
| --- | --- |
| `program.mlir`、`generic.mlir` | 原始产物和去掉调试位置后用通用格式重印的模块 |
| `llvm.mlir`、`program.ll` | `--arith-expand --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts` 后的结果与 `mlir-translate --mlir-to-llvmir` 的产物 |
| `program.o`、`call` | `llc -O0` 产生的目标文件，链接[调用者](./host/caller.c)与[事件库](../ir-construction/src/runtime.c)后的程序 |
| `inputs.txt`、`actual.txt` | 给同一份代码的多次调用及其输出。在这个目录里用 `./call < inputs.txt` 重放 |

`request.json` 保存发送到 stdin 的同一行 JSON。若要单步重放，保留原运行目录并在请求副本里将 `output_dir` 指向一个新的空目录，然后在原工作目录运行 `python3 "$project/main.py" < 请求副本.json`。原有产物可以继续对读。

公共适配器将 `ws_value` 的结果写到 `ws_scalar` 的结果槽并返回状态 0。两项实验中每个整数都是合法结果。每次调用前重置日志，超过 64 个事件就停止本轮对照。单个子进程超时 60 秒时也没有验收结论。

默认原生测试同时检查两个布尔值、整数端点和各个源码整数常量附近的值。`--at` 会替换这组输入。行为一致只能说明本次观测相符。只有单练 `rewrite` 时的内置 `cap` 另要求 `generic.mlir` 有变化。无关的 IR 变化也能通过这一项。独立交付还要展示规则开关的差别、合法性推导和一个自行设计的新程序。
