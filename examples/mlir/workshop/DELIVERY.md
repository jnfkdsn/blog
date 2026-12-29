# 实验 9–10 的交付接口

[循环调度](./labs/09-schedule.md) · [语言扩展与回归](./labs/10-evolution.md) · [视图与调用约定](./ARRAYS.md) · [标量接口](./SCALAR.md)

从 `examples/mlir/workshop` 运行。沿用 [LLVM/MLIR 20.1.8 与 Linux x86-64 工具链](./README.md)，实验 9 另用 GNU `objdump`。只执行自己信任的编译命令和目标。个人工程已有实现时，按需合入 [main.py](./starter/main.py) 的新请求、[driver.cpp](./starter/driver.cpp) 的 Vector 方言和 [CMake](./starter/CMakeLists.txt) 链接项，保留原来的生成器和 Pass。

```sh
export LLVM=/path/to/llvm-build
export PATH="$LLVM/bin:$PATH"
project="$HOME/my-mlir"
cmake -S "$project" -B "$project/runs/build" -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir"
cmake --build "$project/runs/build"
opt="$project/runs/build/ws-opt"
python3 -m unittest test_workshop test_checked test_views test_delivery
```

## 调度对照的四次编译

```sh
python3 unroll.py
python3 schedule.py --list --width 4
python3 schedule.py --compare --width 4 --case sweep --opt "$opt" -- python3 "$project/main.py"
```

`unroll.py` 使用独立的标准归约，单独运行只需要 MLIR 工具与 C 工具链。`runs/unroll-…` 保留共同输入、两份循环与诊断副本、LLVM IR、汇编、调用结果和 `groups.json`。从每个版本目录都可以用 `./call < inputs.txt` 重放。诊断插入只针对这份归约和当前版本打印的 SCF。

[schedule.py](./schedule.py) 面向自己的编译器。使用 v3 的 `stage=arrays`，按 `dispatch`、`scheduled`、`trace`、`scheduled-trace` 的次序独立请求。每次都向标准输入发送 JSON。只有 `scheduled` 和 `scheduled-trace` 增加 `width` 字段。一次请求例如

```json
{"version":3,"stage":"arrays","mode":"scheduled","width":4,"entry":"sweep","input":"/tmp/job/input.json","output_dir":"/tmp/job/out"}
```

仍以相对路径回复 `{"artifact":"program.o","checkpoint":"region.mlir"}`。生成物必须在本次输出目录之内。四个目标分别导出 `ws_array`，使用[相同的底层分配、起点和长度](./ARRAYS.md)。正常版各留一份能反映调度差异的检查点。工具读回两份普通格式与通用格式的 IR，若两份正常版重读后完全相同，会提示换一个能观察差异的位置。文本不同仍需核对实际变换。`disassembly.txt` 来自对各自的无标记目标执行 `objdump -dr`。

### 标记与证据

- `trace` 和 `scheduled-trace` 每次调用分别标记一次 `ws_path(1)` 或 `ws_path(2)`。无标记版本不得调用。两份诊断目标分别通过实验 8 的长调用对照，短输入允许回退。
- 只有 `scheduled-trace` 额外链接 [groups.c](./host/groups.c)，可调用 `void ws_chunk(int64_t start, int64_t valid)`。本观察器只支持单线程。顺序路径不报组。张量路径要求正常完成，每次实际执行的一组输出报一段半开区间。空区间不发事件。所有区间按起点排序后，必须无重叠地覆盖 `[0, max(n,0))`，每组含 1 至 `width` 项。三个必须进入张量路径的长调用还要各见到至少一组完整宽度。
- 宿主在同一次调用的结果前输出若干行 `chunk 起点 有效数`。`actual.json` 中的 `chunks` 保留执行时顺序。覆盖正确不能证明顺序合法，也不能证明代码没有多读。若实现依靠填充、掩码或按地址对齐的前导处理，请指出哪些地址实际可访问。
- `--width B` 取 2–256。`--blocks K` 取 2–128，默认 32。保留实验 8 的四次分派对照，`wide` 的长度为 `K × B + 1`。还会测试 0、1、`B−1`、`B`、`B+1`、`2B−1` 等短边界与旧的完整短调用组。`--case renamed` 换内置正例，`--input 文件.toy` 换自己的同类程序。测试实参不进入编译请求。

### 三个长边界的路径记录

`boundaries.tsv` 单列 `K × B − 1`、`K × B`、`K × B + 1`。每种长度用三对逻辑起点 `(a, b) = (1, 2), (0, 0), (1, 1)`，分别试两种槽初值，共 18 次。`(1, 2)` 这一组最后一个长度直接使用 `wide`。这里的输入和输出位于不同的分配中。别名对照 `overlap` 和换数据的 `changed` 仍在 `actual.json` 中单独核对。

表中 `trace` 与 `scheduled-trace` 的 1 表示顺序实现，2 表示张量实现。`full_groups` 统计后者这次调用中 `valid == B` 的记录条数。三种状态要区分开。回退没有组。进入张量路径也可能只报出较小的组。有整组才说明该次诊断执行报告过完整宽度。

保留原先对 `wide`、`longer`、`changed` 和 `overlap` 的硬性要求。其余调用允许合法回退。默认在某一长度的六次调用全都没有整组时打印覆盖提示。可选的 `--require-boundaries` 将同一提示变为失败，保留记录并跳过计时。它要求每个长度至少有一次调度诊断调用报告完整组，不要求所有起点都走张量路径，也不保证余块用哪种指令处理。

## 可选的 CPU 计时

```sh
python3 unroll.py --time
python3 schedule.py --compare --width 8 --blocks 64 --case renamed --time --opt "$opt" -- python3 "$project/main.py"
```

[计时器](./timing.py)只接收完成对照后的无标记目标。归约测 `n=4097`，初值每次恢复为 2。调度只测内置正例的 `wide` 调用，`n=K × B + 1`，两块独立存储，输入起点为 1，输出起点为 2。一次调用会完全写入指定前缀，不依赖该前缀的旧值。这个前提不能直接推广到带别名、归约更新或有事件的程序。

[每个进程](./host/timing.c)先实调并检查一次，预热 32 次，然后对一批重复调用读取单调时钟。包含循环、每次设置初值或结果槽、调用、返回检查和入口内部的工作。进程启动、读写文件、输入准备及各批结束后的整块核对都在计时区间外。每批复用同一份存储，输入内容不变。该测量不用于检验两次调用间的错误复用。

`timing-input.txt` 保存输入与期望值。`timing.tsv` 中 `pair` 是配对编号，`order` 是这对中运行的先后顺序，`ns` 是 `calls` 次调用的总纳秒数。10 对按两个顺序交替执行。若要据此讨论优化，保留机器、编译器版本、编译选项和原始样本。两份目标可以分别放在独立进程中，这也会引入布局、调频和后台负载的影响。单个长度的结果不能代表其它调用。

## 第 4 版绑定树和回归

[evolve.py](./evolve.py) 只在新入口使用 `version=4`。`--case` 从 [changes](./changes/gate.toy) 选择输入，默认 `gate`。与 `--input 文件.toy` 二选一。`--source`、`--tree` 可单独运行。`--stage baseline`、`--stage compare` 接受与前面相同的 `--opt 工具 -- 编译命令`。成功仍返回目标文件和检查点。`--object 文件.o` 可单独验证已有目标。

| 选择的扩展 | 新树增加的表达能力 | 如何执行 |
|---|---|---|
| 标量 | 允许 `&&`、`\|\|` 节点。`args` 按源码顺序含两个布尔表达式。至多一个用户辅助函数 | `stage=scalar`，分别请求 `baseline` 与 `optimized`，调用 `ws_scalar`。默认取常量附近、整数端点等两组布尔实参，也可重复指定 `--at 0 7` |
| 数组 | 允许至多两个 `(i32) -> i32` 辅助函数。两个 `invoke` 可在入口的一个表达式里嵌套。辅助函数之间不互相调用 | `stage=arrays`，比较时分别请求 `baseline`、`dispatch`、`trace`。沿用 `ws_array` 和 `ws_path`，不需要 `ws_chunk` |

`--case pair` 的完整比较要求实际的两路切换。它还会在 `changed` 的输入窗口头两项放入 `INT32_MAX` 与 `INT32_MAX−1`，长度大于 2 时尾项也放入 `INT32_MAX`。自备同类正例请用 `--input 文件.toy --require-paths`，自选极值用 `--calls` 单独观察。`--trial`、`--calls` 和 `--length` 沿用[实验 8 的规则](./ARRAYS.md)。有失败风险的 `edgepair` 和有事件的 `marked` 只要求保持源行为与如实报告实现入口。选择一条路线时，另一条路线的新程序无需实现。

```sh
python3 evolve.py --list
python3 evolve.py --source --case guard --at 0 2147483647
python3 evolve.py --source --case marked --trial full
python3 evolve.py --regress scalar --opt "$opt" -- python3 "$project/main.py"
python3 evolve.py --regress arrays --opt "$opt" -- python3 "$project/main.py"
```

`--regress` 放在首位。标量路线用 v2 重新编译 `step`、`edge`、`higher`、`twice`、`unused`。数组路线再用 v3 运行 `count`、`indices`、`prefix`、`sweep` 和 `renamed`，后两份的分派对照沿用实验 8。失败即停。`runs/regress-…/commands.json` 与按程序保存的日志记录每次实际调用，详细结果在日志指向的目录中。

回归命令只查旧接口的这一组行为。另行重跑所选新程序和自己保留的生成、改写、验证器拒绝、分析与调度用例。开放需求可以自行增加协议和新的观察，不必强行塞进这两种签名。
