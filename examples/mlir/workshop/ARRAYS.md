# 循环与数组接口 v3

[实验 6 · 循环与视图](./labs/06-views.md) · [实验 7 · 自动识别](./labs/07-recognition.md) · [实验 8 · 实际分派](./labs/08-dispatch.md) · [v2 标量接口](./SCALAR.md)

以下命令从 `examples/mlir/workshop` 运行。源解释、调用组和基本测试只需 Python 3.10+ 标准库，源循环限时使用 POSIX 信号。完整实验采用 Linux x86-64、LLVM/MLIR 20.1.8、GNU `nm` 和 `cc`。只在可信的本地环境执行个人工具与目标代码。

```sh
python3 arrays.py --list
python3 arrays.py --source --case count --at 1 2147483646
python3 arrays.py --source --case sweep --trial forward --trial reverse
python3 arrays.py --tree --case sweep
python3 arrays.py --walk
python3 -m unittest test_workshop test_checked test_views
```

## 让旧工程继续工作

保留早期的 `check.py`、`scalar.py` 入口和自己的实现。第一次建个人工程按 [README](./README.md) 复制 `starter`。已有个人工程时，合入新版 [main.py](./starter/main.py) 的 v3 分派、[driver.cpp](./starter/driver.cpp) 的方言注册和 `Inspect1D`，同步 [CMake 链接库](./starter/CMakeLists.txt)。观察 Pass 只报告已存在的动态一维张量使用，不会生成候选。设置好 `LLVM` 后重建个人工具。

```sh
project="$HOME/my-mlir"
cmake -S "$project" -B "$project/runs/build" -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build "$project/runs/build"
opt="$project/runs/build/ws-opt"
"$opt" arrays/peak.mlir --ws-inspect-1d -o /dev/null
python3 peak.py
```

[peak.py](./peak.py) 使用标准 MLIR 工具，独立于个人编译器。它保留原始程序、缓冲化结果、带释放的循环、LLVM 方言、LLVM IR 和实际宿主输出。只想练习缓冲化时可以从这里开始。

## 前端交付的树

`arrays.py` 每次选择一个源模块。`--case` 指定 [arrays](./arrays/sweep.toy) 里的源文件，默认 `sweep`。`--input 文件.toy` 指向自己的程序。v3 继承 v2 的类型、签名检查、受检加法、直接调用、条件语句及从左到右的求值顺序。新版入口为 `(bool, i32) -> i32` 或 `([i32], [i32], i32) -> i32`。两者都允许单层 `while`，可以在循环体内使用条件语句。仍可另有一个 `(i32) -> i32` 辅助函数。循环不能在语法上嵌套，暂不接收 `break`、`continue`、递归和提前返回。

| 节点 | 导出的字段与执行约定 |
|---|---|
| `while` | `condition` 是布尔表达式，`body` 是有序语句。每次测试重新求条件的值，包括正常退出前的那一次 |
| `addr` | `args` 依次是视图形参的读取和有符号下标，结果类型为 `place(i32)`。先求下标，再检查 `0 ≤ index < length` |
| `load` | `args[0]` 为地址表达式，取该位置的当前内容 |
| `store` | 先求 `args[0]` 的地址，再求 `args[1]` 的值，最后写入。任何一步失败就停止 |

视图只能来自形参，不能整体赋值、建立局部视图别名或逃逸。允许两个形参共享底层存储。编号在函数内有效。参数名、入口名和循环变量名由输入决定。静态错误和当前子集以外的输入在编译前分别报告 `[invalid]`、`[unsupported]`。

## 选择一次或一组调用

`--trial` 可重复。自己设计输入时使用 `--calls 文件.json`，内容为非空数组。例如下面先在一块存储上执行两次，再换一组合法但目的窗口过短的视图。

```json
[
  {"name":"again","blocks":[[2,9,7,0]],"a":[0,0,3],"b":[0,0,3],"n":3,"repeat":2},
  {"name":"short","blocks":[[2,7],[0]],"a":[0,0,2],"b":[1,0,1],"n":2,"repeat":1}
]
```

- `blocks` 中的每项都是独立分配。`[块编号, 起点, 长度]` 按元素计。元数据要落在完整分配内。长度为零时起点可以等于分配长度。`n` 是另一个有符号实参，不参与元数据合法性判断。
- 每个对象独立初始化，`repeat` 次调用沿用同一份可变存储。每次调用都重置结果槽、源事件和诊断标记。原生对照先以 −177 作槽初值，再用 503 从头重放整组。`--source` 只打印第一组。
- 观察工具接受一至两块存储，每块至多 1,048,576 个整数，`repeat` 为 1–16。一次调用最多记录 64 个事件。解释单个数组调用或一组标量回边限时 5 秒，子进程限时 60 秒。预算耗尽不作语义结论。
- `--source` 未指定调用组时演示 `forward`。编译后执行默认遍历全部短调用组。`sweep` 和 `renamed` 的完整分派验收还会加入四次长调用。自备正例使用 `--require-paths` 加入这四次调用。`--length N` 用 `N` 与 `N+1` 替换 257 与 258，`N` 可取 2 至 65536。

## 交给个人编译器的请求

`--opt` 指向注册了所需方言与观察 Pass 的工具。`--` 后替换为自己的编译命令。调用数据只进入解释器和宿主。每次请求只交给编译器一份绑定树，格式沿用 [v2 的进程约定](./SCALAR.md)，`version` 改为 3。骨架会明确报告尚未实现。

```sh
python3 arrays.py --stage baseline  --case count   --opt "$opt" -- python3 "$project/main.py"
python3 arrays.py --stage baseline  --case prefix  --opt "$opt" -- python3 "$project/main.py"
python3 arrays.py --stage recognize --case sweep   --opt "$opt" -- python3 "$project/main.py"
python3 arrays.py --stage compare   --case renamed --opt "$opt" -- python3 "$project/main.py"
```

| 命令 | 请求中的 `stage` 与 `mode` | 交付 |
|---|---|---|
| 标量 `baseline` | `scalar`、`baseline` | 目标文件导出 `ws_scalar`，沿用旧宿主 |
| 数组 `baseline` | `arrays`、`baseline` | 目标文件导出 `ws_array`，使用顺序实现 |
| `recognize` | `recognize`，不传 `mode` | 一份可重读的模块、识别决定及理由 |
| `compare` | `arrays`，分别请求 `baseline`、`dispatch`、`trace` | 三个独立目标，各自附一个检查点。后两者都在同一目标内按本次实参选择实现 |

**识别。** stdout 只返回一行 JSON，例如 `{"decision":"candidate","artifact":"region.mlir","reason":"在这里给出适用条件"}`。`candidate` 交一份能独立进行 One-Shot 缓冲化的标准 MLIR。检查器让 `--opt` 重读，运行 `--ws-inspect-1d` 查找动态一维张量使用，然后用 `mlir-opt --one-shot-bufferize=bufferize-function-boundaries` 保存 `buffers.mlir`。若内部有自定义操作，可以在交接前展开，保留自己的重放命令。`ordered` 则交出可重读的顺序检查点和未能构造候选的原因。内置 `sweep` 和 `renamed` 必须给出候选。观察工具无法替你确认映射、常量、效果或失败语义。

**目标文件。** 各模式分别返回 `{"artifact":"program.o","checkpoint":"snapshot.mlir"}`。路径相对于当次输出目录。检查器用注册工具重读中间程序，再独立链接目标。`[check]` 表示验收未通过，需从诊断区分协议、重读、链接、执行和观察失败。目标必须使用默认 C 调用约定。请在 LLVM IR 中核对签名，符号名不能保证调用兼容。

```c
int32_t ws_array(int32_t *a, int64_t a_start, int64_t a_len,
                 int32_t *b, int64_t b_start, int64_t b_len,
                 int32_t n, int32_t *out);
int32_t outside(int32_t x);
void ws_path(int32_t id);
```

[宿主](./host/arrays.c)提供 `outside` 和 `ws_path`。基址指向完整分配，同一块始终传同一个基址。空块用非空占位地址，合法长度仍为 0，不能访问占位元素。槽与两块存储分离。状态 0 成功并写结果，1 溢出，2 越界。失败时槽保留原值。已发生的事件和写入均可见。`trace` 目标每次调用在实际实现内恰好标记一次，1 代表顺序，2 代表张量。其余目标不得标记。

## 对照记录和单独重放

每次请求编译都写进新的 `runs/views-…` 目录。`tree.json` 保存编译输入。识别阶段的观察结果在 `recognize/` 下。标量程序沿用 [v2 记录格式](./SCALAR.md)。

编译并调用数组程序时，`calls.json` 保存调用组。每个模式各有一份 `checkpoint.mlir`、目标、`inputs.txt`、`expected.json`、`actual.txt` 和解析后的 `actual.json`。成功后可以在该模式目录执行 `./call < inputs.txt` 重放。原始每行依次为状态、槽值、标记次数、路径编号、事件数、事件和按块拼接的全部终值。标记次数超过一次统一记 2。

已有可信目标时，从工程目录用 `python3 arrays.py --case sweep --object 文件.o` 单独验证。带标记的目标再加 `--trace`。指定 `--calls` 或 `--trial` 只核对所选调用的行为与标记格式，不替代完整的路径切换验收。对两份内置正例或带 `--require-paths` 的自备正例，完整诊断要求 `wide → overlap → longer → changed` 依次记录 `2 → 1 → 2 → 2`。结果一致仍须核对标记所在的实现、缓冲区的使用权限和真实执行的代码。终态检查也不能发现所有越界读取。
