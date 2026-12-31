# 标量编译器接口 v2

[实验 3 · 方言](./labs/03-dialect.md) · [实验 4 · 跨函数调用](./labs/04-calls.md) · [实验 5 · 范围分析](./labs/05-analysis.md) · [原工程与构建命令](./README.md)

`scalar.py` 与 `check.py` 在同一个目录。两个入口可以接到同一份 [main.py](./starter/main.py) 的不同分支。新工具使用 v2，旧工具继续发送 v1。先在 `examples/mlir/workshop` 中看源程序和输入格式。

```sh
python3 scalar.py --list
python3 scalar.py --source
python3 scalar.py --tree --case step
python3 scalar.py --source --input checked/double.toy --at 1 -1073741824
python3 -m unittest test_workshop test_checked
```

<a id="树上多了什么"></a>

## 绑定树 v2 新增的加法和函数调用节点

保留 [v1 的语句与表达式](./README.md#绑定树-v1)。模块有唯一的 `(bool, i32) -> i32` 入口，可以有一个 `(i32) -> i32` 辅助函数。函数按定义顺序给出，入口名看 `entry`。只允许入口调用辅助函数，次数不限，两个函数都能调用 `outside`。每个函数的声明编号从 0 开始。`span` 使用源文件中的半开字符区间。下列两个节点只省略了 `span`。

```text
{"op":"+","type":"i32","args":[{"op":"read","type":"i32","id":0},{"op":"const","type":"i32","value":1}]}
{"op":"invoke","type":"i32","callee":"lift","args":[{"op":"read","type":"i32","id":1}]}
```

第一行来自 `lift`，第二行来自 `step`。`invoke` 的 `args` 只放实参。`+` 按从左到右的次序求值，数学结果越出有符号 32 位范围就报告溢出，停止整个入口调用，保留此前的事件。`discard` 丢弃正常返回值，仍须执行其中的调用。`cases/later.toy` 在 v1 超出子集，v2 可以交付。静态错误在执行前报告。暂不接受循环、视图、递归、提前返回和其余二元算术。

## 一次编译请求

读树和运行源语义只用 Python 3.10+。原生路径使用 Linux x86-64、C 编译器 `cc`、GNU `nm` 和 LLVM/MLIR 20.1.8。执行前确认信任本地工具、编译器与目标代码。将个人工程中已经注册所需方言的工具交给 `--opt`。`--` 之后是你的编译命令。

```sh
project="$HOME/my-mlir"
opt="$project/runs/build/ws-opt"
python3 scalar.py --stage dialect  --case before --opt "$opt" -- python3 "$project/main.py"
python3 scalar.py --stage baseline --case step   --opt "$opt" -- python3 "$project/main.py"
python3 scalar.py --stage compare  --case step   --opt "$opt" -- python3 "$project/main.py"
```

每个请求启动一次编译命令，经 stdin 交付一行 JSON。路径是绝对路径，`input` 是树的只读副本，`output_dir` 起初为空。请求不包含测试参数、结果或事件。以下用短路径代替本机目录。

```json
{"version":2,"stage":"scalar","mode":"baseline","entry":"step","input":"/tmp/example/input.json","output_dir":"/tmp/example/out"}
```

| 检查命令 | 发给编译器的请求 | 成功时 stdout 的一行 JSON |
|---|---|---|
| `--stage dialect` | `stage=dialect`，无 `mode` | `{"artifact":"program.mlir"}` |
| `--stage baseline` | `stage=scalar`，`mode=baseline` | `{"artifact":"program.o","checkpoint":"snapshot.mlir"}` |
| `--stage compare` | 同一份树分别请求 `baseline` 和 `optimized` | 两次各自交一份目标和一份可重读的 IR |

文件名自定，扩展名如表。产物应是本次输出目录内的非空文件。失败可答 `{"error":"原因"}`，也可非零退出。诊断写 stderr。骨架的 v2 分支会明确报告尚未实现。每个子进程限时 60 秒。工具未启动、超时、崩溃和链接失败都不算一次正确的语义判断。

`--opt` 接受与 `mlir-opt` 相同的 `输入文件 --verify-each -o 输出文件` 调用及 `--mlir-print-op-generic` 选项。不要让工具默认附带清理或改写。它要能读写两份产物用到的方言。可先用 `--roundtrip 文件.mlir --opt "$opt"` 单独检查。重读成功并不能证明操作已注册、语义被保留或这份 IR 确实参与了目标生成。交付时保留从该处继续编译的命令和自己的结构检查。

## 链接和观察

目标是单个 Linux x86-64 可重定位 ELF 文件。使用默认 C 调用约定，定义 `int32_t ws_scalar(int32_t flag, int32_t x, int32_t *out)`，需要记录时声明 `int32_t outside(int32_t)`。宿主提供 `main`、`outside`、`reset`、`calls` 和 `argument`。请先在翻译后的 LLVM IR 中检查签名。符号表只能辨认入口，错误签名仍可能链接成功，调用将不可靠。

- `flag` 取 0 或 1。正常时返回 0 并写入结果槽。溢出时返回 1，槽终值须与初值相同。单次事件上限为 64，超出会中止核对。
- 无 `--case` 或 `--input` 的编译命令遍历 `--list` 中的全部文件。默认调用覆盖两种条件、整数端点、若干常用值及程序中字面量附近的整数。重复传 `--at FLAG X` 可换成指定序列。每对参数依次使用 −177 和 503 作为槽初值，在同一进程内调用同一目标，每次都重新清空日志。
- 各次编译保留 `request.json`、`response.json`、`stderr.txt` 和原始 `out/`。`checkpoint.mlir`、`generic.mlir`、`printed.mlir`、`reread.mlir` 记录读写经过。`--expect-change` 只在单个正例上比较两版 `reread.mlir` 的字节。不同的打印结果不保证优化发生。
- `program.o` 是交给宿主链接的目标。`inputs.txt` 每行依次为 `flag x 初值`。`actual.txt` 每行依次为 `状态 槽终值 事件…`。`expected.json` 保存对应输入与独立解释结果。可以在记录目录内执行 `./call < inputs.txt`。回到工程目录也能用 `python3 scalar.py --object 目标文件 --case step` 换一批输入再试，无需重编译。
