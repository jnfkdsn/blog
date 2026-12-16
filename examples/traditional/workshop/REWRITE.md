# 第 7–8 项　SSA 优化与合法性验证

[完整工程](./README.md) · [取得第一份 SSA](./BRIDGE.md) · [机器操作、分配与交付](./MACHINE.md)

在解压出的 `examples/traditional/workshop` 运行。只看观察记录用 Python 3.9+，不需要安装教学编译器。

```sh
python3 finish.py --case prune --trace
python3 finish.py --case ordered --trace
```

两条命令只解释固定输入。实现自己的算法时，仍然每次读一份 JSON，标准输出只交一份 JSON。调试信息写到标准错误。把下文的 `python3 starter/main.py` 换成你的入口。直接使用空入口将明确报未实现。

## 第 7 项　标量优化与支配关系重算

打开 [prune](./units/prune.json)。入口比较 0 和 1，直接去 join 的那条边从来不会走。先把输入改成 7 和 2147483647，分别预测 `call` 和 `add` 能否被删除。最后一项观测中，调用已经发生，加法没有给结果起作用的机会。

```sh
python3 finish.py --stage opt --case prune --save runs/p1 -- python3 starter/main.py
python3 finish.py --input runs/p1/prune.opt.json --trace
```

收到 `{"stage":"opt","ir":…}`。`ir` 的四项是 `entry`、`params`、`blocks`、`phis`。沿用[第 6 项](./BRIDGE.md)的指令与 φ 格式。这时 φ 第一列只作说明，第三列允许与结果同类型的常量。返回 `blocks`、`phis` 和**改完以后**各块的 `idom`。例如单块输入只有参数 x，先做一次无用的复制再返回 x，可以回复

```json
{"blocks":{"start":[["ret","x"]]},"phis":{},"idom":{"start":null}}
```

保留形参、入口名字和结果类型。可以改边、加块、换值名。去掉不可达块。支配按两臂的结构可达性算，入口没有立即支配者。合流必须同时取值，每个输入在相应来边上可用。这里不做未定义值补全。

**自己检查一次分析失效。** 在原图中拿掉 take，仍能从 start 沿图走到 join。改完后重复这件事。若保留三个块，join 的直接支配者会怎样变化？留下第一次删边的记录、失效的缓存条目和重算的结果。检查器会独立绕开每个块找路径，无法知道你的程序有没有真的复用缓存。

本项要求去掉已知分支、多余的 φ 和无用复制。再以 [effects](./units/effects.json) 回归。先把可能溢出的计算提前到分支外，再删掉没人读取的调用。用两组输入分别定位这两个错误，改回去。

**接自己的编译器。** 保留 `bridge.py` 写出的同名普通图和 SSA，两份文件放在一起。检查器先按第 6 项核对原来的重命名，再把你的定义名和块名原样送进优化器。

```sh
python3 finish.py --input runs/v2/nested.ssa.json --trace
python3 finish.py --input runs/v2/nested.ssa.json --stage opt --save runs/p2 -- python3 starter/main.py
```

普通图提供形参、入口和测试。只有 `.ssa.json` 无法恢复这些信息。自备的独立输入也可直接写成 `{"ir":…,"tests":[…]}`。另加一组自己的输入，明确要改变的语句。通用回放即使通过，也不能证明优化命中了。

## 第 8 项　内存优化与循环外提的合法性

### 数组视图、读写与越界检查

一个视图是同一数组的 `[起点,长度]`，单位是 i32 元素。运行前 `memory` 给出完整底层数组，运行后 `after` 给出完整预期。长度可为零，访问才会做下标检查。只有形参可以是 `view`。`call` 依然记录并原样返回整数，不改数组。左侧位置求值与检查先于赋值右侧。

| 指令 | 读写约定 |
|---|---|
| `["addr",p,a,i]` | 在形参 a 的长度内检查有符号下标 i。失败返回 `"bounds"`，成功得到位置 p |
| `["load",d,p]` | 从已检查的位置读取一个 i32 |
| `["store",p,v]` | 写入一个 i32，没有结果名 |

位置可以复制，不能伪造或当整数使用。程序内部没有由名字观察物理地址的运算。共享底层数组的两个窗口会通过写入和读取相互影响。

```sh
python3 finish.py --case alias --trace
python3 finish.py --stage storage --case update --save runs/m1 -- python3 starter/main.py
python3 finish.py --stage storage -- python3 starter/main.py
```

第二、三条命令给自写的前端。收到 `{"stage":"storage","source":"…"}`，只交一份完整的 `ir`，参数名字、次序与类型按源码，`[i32]` 写成 `view`。可以保留普通图再按前几项的方法构造 SSA。三份样本均为直线程序，值名只定义一次就已满足 SSA 的形式要求。它们的 `source` 字段给出完整语法实例。检查器会用多组实参执行你的输出。

- [update](./units/update.json) 用一个有外部调用的下标做**普通赋值**。让两次读取落在同一格，或让左侧先越界。检查报错前调用到哪一步。
- [ordered](./units/ordered.json) 在可能失败的第二条赋值前已写入 9。把调用移过边界检查，错误码与最终数组会不会一起揭示这次错译？
- [alias](./units/alias.json) 的前两次读取之间没有写，第三次读取之前有。保持数组和所有指令不变，只移动 b 的起点。

自己扩展[复合赋值](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/project/first-compiler.html)时，可以直接给 `--stage storage --input 文件名` 提供 `source`、`params`、`tests` 三项，无需预写一份正确 IR。先独立写观察，再看是否把下标求了两次。有修改数组的自定义函数时，须在自己的树与图执行器中另验，包中 `outside` 没有这种能力。

### 消除重复读取与外提循环不变量

内存和循环可以先选其一。优化器仍只收到 `ir`，不会看到测试实参。

```sh
python3 finish.py --stage opt --case alias --trace -- python3 starter/main.py
python3 finish.py --stage opt --case loop --trace -- python3 starter/main.py
```

**复用读取。** 先在固定图中至少消去一次 `load`。另用 `--input runs/m1/update.storage.json` 接入自己的地址生成。写下哪些访问能证明同址，哪些只能说可能重叠。用原图和经过复制传播的图分别测试。

**循环外提。** 在 [loop](./units/loop.json) 中，`x < 8` 和 `x + 1` 在同一轮内都不依赖 i。指定练习要求只保留一次 `x < 8`，放在入口。检查 n 为零、一次与多次，分别记录比较指令的执行次数、调用和溢出。这份练习专门练习外提。研究等价的其他变换时，复制样本去掉顶层 `goal`，自行检查新目标。

单例达标再试 `--stage opt` 的全组。固定样本中的 `goal` 只检查上述三种可见变化。其余输入允许保持原状。`--trace` 统计实际执行到的操作，包含触发失败的那一步。它与静态指令条数、机器运行时间是三种不同的量。

每次 `--save` 使用新目录，既有文件不会被覆盖。失败可从最近保存的文件重跑。检查发现不符返回 1，命令、文件或超时错误返回 2。每次进程最多 10 秒。单次回放达到一万个块还没有结果，只能记为未判定。下一步把 `.opt.json` 直接交给[指令选择](./MACHINE.md)。
