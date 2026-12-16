# 第 4–6 项　控制流图、数据流分析与 SSA 构造

[第 1–4 项与起步环境](./README.md) · [项目全程](https://jnfkdsn.github.io/blog/book/labs/traditional.html) · [课程目录](https://jnfkdsn.github.io/blog/book/courses/traditional-compiler/)

编译 `while 0 < x { outside(x) x = x - 1 }` 时，还没有人告诉你 x 等于几。先用 Python 3.9 以上的标准库在本目录运行

```sh
python3 bridge.py
python3 bridge.py --case count --trace
```

打开 [count.json](graphs/count.json)，找到 `head`。当 x 从 3 开始，第一次到这里读的是形参，第二次到这里读的是循环体算出的 2。两次执行同一条比较，x 的来源却变了。第 4 项把反复执行的路径画进图里，第 5 项要在没有实参时找到可能的来源，第 6 项把每次读取该用哪个定义写进程序。

**已经有前端**，从下面的 `cfg` 开始。**只学分析或 SSA**，任选第 5 或第 6 项，直接使用包内图。第一条命令只会检查教学输入并解释执行。实现写进自己的程序，包内 `starter/main.py` 刻意留空。每个请求启动一次进程，读一个 UTF-8 JSON 对象，标准输出只写一个 JSON 值，调试信息走标准错误。可用任意语言，替换 `--` 后面的命令即可。只运行可信程序。

## 第 4 项　从语法树生成可执行的控制流图

先做 `branch` 和 `shadow`。它们沿用 [README](./README.md) 的小语言。再做 `count` 和 `nested`。函数签名仍是 `fn f(c: bool, x: i32) -> i32`，这次函数体允许在末尾的 `return` 前写一串语句。块内也可以继续嵌套。

```text
stmt = "var" id ":" "i32" "=" expr | id "=" expr | "outside" "(" expr ")"
     | "if" expr "{" { stmt } "}" | "while" expr "{" { stmt } "}"
expr = sum [ "<" sum ]
```

`sum` 是原来的加减表达式，括号内用新 `expr`。小于比较两个 i32，得到 bool。每次进入块，按声明顺序建立局部绑定，离开时遮蔽结束。循环每轮先算布尔条件，假就退出。所有算术都检查 i32 溢出，求值从左到右，失败立刻停止。`outside` 记录一个 i32，返回它本身。

```sh
python3 bridge.py --stage cfg --case branch --trace -- python3 starter/main.py
python3 bridge.py --stage cfg --save runs/v1 -- python3 starter/main.py
python3 bridge.py --input runs/v1/count.json --trace
```

请求只有 `{"stage":"cfg","source":"…"}`。**返回图本身**，格式见下表和 [branch.json](graphs/branch.json) 的 `graph` 字段。请求没有 `args`，检查器会自己执行交出的图。第二条命令保存四份可重新读取的文件。最后一条只回放自己的图。每次保存用新目录，避免覆盖上次的证据。

| 字段 | 约定 |
|---|---|
| `entry` | 入口块名。独立入口没有前驱，有回边的循环头放到另一个块 |
| `params` | 按函数形参顺序排的 `[名字, 类型]` 列表。此处依次为 bool、i32，名字自选。单独供分析的图可有不同签名 |
| `blocks` | 块名到非空指令列表。所有块末尾恰有一个终结操作。目标必须存在，同一分支的两个目标不同，需要时拆边 |

块名与值名分别用非空字符串。值名指向同一声明或临时位置，可以在多处写入，类型保持不变。两个不同的同名声明要分开。操作数可以是值名、JSON 布尔值或有符号 32 位整数，两种字面量不能混用。读取右侧全部操作数后再写结果。每条结构上可达的路径都要在读之前定义该值。

| 指令 | 执行 |
|---|---|
| `["set",d,a]` | 复制整数或布尔值 |
| `["add",d,a,b]`、`["sub",d,a,b]`、`["mul",d,a,b]` | 检查加、减、乘 |
| `["lt",d,a,b]` | 比较两个有符号整数，结果为布尔值 |
| `["call",d,a]` | 执行 `outside(a)`。即使丢弃结果也给它一个目标 |
| `["jump",B]`、`["br",c,T,F]` | 无条件跳转，或按布尔条件选择真、假目标 |
| `["ret",a]` | 返回 i32 |

可以拆块、增加临时量、改块名。对要求发生循环的样本，至少一组输入应当再次访问同一块。另存声明与图中名字的对应。把一份输出和手算路径放在一起，说明什么时候第一次走回循环头，哪次调用发生在溢出之前。自动检查无法证明图确由源码生成。

## 第 5 项　数据流分析与支配关系

```sh
python3 bridge.py --stage flow --case count --part reach -- python3 starter/main.py
python3 bridge.py --stage flow --case self --part live -- python3 starter/main.py
python3 bridge.py --stage flow --case cascade --part dom -- python3 starter/main.py
python3 bridge.py --stage flow -- python3 starter/main.py
python3 bridge.py --stage flow --input runs/v1/count.json -- python3 starter/main.py
```

前四条用教材图，最后一条用自己保存的图。请求是 `{"stage":"flow","graph":…}`。按图中原名返回一个对象，每个**可达块**一项。沿普通跳转和分支两臂算结构可达，忽略不可达块发出的边。调用会正常返回，潜在溢出不增加图上的边。按正常继续执行的路径分析，暂不做常量折叠。

| 每块的字段 | 应交内容 |
|---|---|
| `reach` | 到达块入口的定义集合。每项为 `[值名,定义块名,位置]`。指令按各块原列表从 1 开始。形参在入口块位置 0 定义，计入入口的 `reach` |
| `live` | 块入口的活跃值名集合。形参已经就位。沿某条路径可在下一次覆盖前读到才算活跃。取最小解 |
| `idom` | 直接支配者的块名。入口填 `null` |
| `frontier` | 本块的支配边界集合。被本块支配的某个前驱能走到那里，本块却不严格支配那里。可能包含自身 |

集合一律用无重复的列表，顺序自由。`--part reach` 或 `--part live` 只需相应一列，`--part dom` 需要最后两列。它们只改变检查范围，请求里没有 `part`。开发时可先返回已完成的列。最终不加 `--part` 复查。

例如只有一个块 `in`，唯一形参是 i32 的 `x`，块中先 `["add","x","x",1]`，再 `["ret","x"]`。这个极小输入的完整回复为

```json
{"in":{"reach":[["x","in",0]],"live":["x"],"idom":null,"frontier":[]}}
```

试着写一套能换传播方向和边界条件的工作队列。保存一次回边触发的重算，比较另一个初始处理顺序。再看 [self](graphs/self.json) 的 `idle`。只读方程的一边等于另一边，足以排除它一直活跃吗？用一条能走到读取的路径支持你的判断，或解释为什么找不到。

## 第 6 项　SSA 构造与沿边取值

可以沿支配树重命名，也可以在读取时沿前驱寻找定义。两种做法都接收 `{"stage":"ssa","graph":…}`。直接从普通图出发，进程间没有可依赖的全局表。需要分析时，在自己的程序里调用第 5 项实现。

```sh
python3 bridge.py --stage ssa --case branch --trace -- python3 starter/main.py
python3 bridge.py --stage ssa -- python3 starter/main.py
python3 bridge.py --stage ssa --input runs/v1/count.json -- python3 starter/main.py
```

回复形如 `{"blocks":{…},"phis":{…}}`。上面单块加法的一个合法回复是

```json
{"blocks":{"in":[["add","next","x",1],["ret","next"]]},"phis":{}}
```

- `blocks` 只留可达块，沿用输入块名。保留每条普通指令、原顺序、常量和跳转目标，只变定义与读取的名字。参数沿用原名，所有定义含参数和 φ 全局唯一。即使内部已经优化，也请在传播复制、改边、删指令之前导出这一版。
- `phis` 把块名映到列表。假设 `join` 的前驱为 `L`、`R`，某行可写成 `["x","merged",{"L":"left_x","R":"right_x"}]`。三个位置依次是**普通图的原值名**、新结果名、各可达前驱末尾的 SSA 名。输入按来边取，必须齐全。每块每个原值最多一行，入口没有 φ。没有行的块可省略或填空列表。允许有定义依据的冗余 φ，不引入未定义值。
- 各条 φ 同时读取上一条边送来的旧值。检查器沿每一条结构路径追查最近的写入。旧版本即使支配这次读取，若中途已经赋过值也会失败。再执行整张图，比较返回值或错误以及调用顺序。没有要求和某份参考图生成同样多的 φ。

在 [cascade](graphs/cascade.json) 中先预测两次合流各要保留什么。复制一份，把出口改为返回常量 1，相应修改各项预期，其他行保持原样。比较同一算法创建和最终保留的 φ，并说明哪些改变来自活跃性。

**如果某条来边填不上值，先看普通图。** 例如 `start` 可以直达 `end`，沿途连 `event` 的定义都没有。支配边界只给出候选。不要给一条没有定义的边补 0。看看原变量是否在合流点活入，是否真的需要为它造 φ。另一种情形是所有路径都有定义，结果却再也没人读取。此时多保留一个合法 φ 也能通过。保留时，它是这次入块时该变量的新版本，后续要按这个版本接线。

再看 [swap](graphs/swap.json)，手推前两轮变量的来源。先保留临时复制，等退出 SSA 时再研究消除复制后可能出现的环。

## 用自己的控制流图联查分析与 SSA

```sh
python3 check.py -- python3 starter/main.py
python3 bridge.py --stage chain --save runs/v2 -- python3 starter/main.py
python3 bridge.py --input runs/v2/nested.json --trace
```

`chain` 对四份有源码的样本逐份请求 `cfg`，用每组实参再问 [`run`](./README.md)，然后把刚才交出的图分别交给 `flow` 和 `ssa`。`run` 仍要分别解释树和图。文件 `名字.json` 是可重放的普通图和预期，`名字.flow.json`、`名字.ssa.json` 分别是核过的两份回复。单项路线用全套七张教材图，不需要 `chain`。

每核过一项就会保存相应文件。如果在 SSA 处失败，已经生成的图和分析仍可使用。先用 `--stage ssa --input runs/v2/出错的名字.json` 单独调试，再换新目录从头运行。以整条命令的退出状态判断是否完成。自己写的文件如果只有 `source` 和 `tests`，请先用 `--stage cfg --input 文件名 --save 新目录` 导出图，再把新目录下的文件交给 `flow` 或 `ssa`。

换一个自己想出的输入。`--input` 接收一个 JSON 文件。`cfg` 与 `chain` 需要 `source`，其余模式需要 `graph`。都要给非空 `tests`，每项写 `args`、`result`（整数或 `"overflow"`）与 `calls`（整数列表）。可选的 `"repeat":true` 要求至少一次执行重复访问某块。先按源语义独立写预期，再看机器算出的结果。请留下一个会抓住错误版本的测试、重现命令和你第一次找到错误的位置。只有结果不变，不能证明算法正确。

每次请求限 10 秒，每次图回放最多访问 10000 个块。超限只能记作未判定。检查器成功返回 0，首个不符返回 1，文件、进程或命令用法等问题返回 2。检查范围限小型标量图。词法绑定、一般语义等价、带别名的内存、真实调用约定和后端交付各有另外的验证。

下一步从[第 7 项](./REWRITE.md)接手这份 SSA。保留同名的图与分析结果。也可以直接拿[机器指令](./MACHINE.md)开始第 10 项。
