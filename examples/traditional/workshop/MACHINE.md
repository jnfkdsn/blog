# 第 9–11 项　指令选择、寄存器分配与独立链接

[前端起步](./README.md) · [优化与存储](./REWRITE.md) · [教学编译器项目](https://jnfkdsn.github.io/blog/book/labs/traditional.html)

以下命令都在 `examples/traditional/workshop` 中运行。只读输入时无需实现编译器。带 `-- python3 starter/main.py` 的命令需要先接入自己的程序。可以从 [SSA](./units/branch_only.json) 开始选指，也可以直接用[机器程序](./machines/pressure_plain.json)分配位置。只做发射器可从第 11 项的栈槽基线起步。

## 第 9 项　指令选择与退出 SSA

一份 `{"stage":"select","ir":…}` 请求对应一份 `{"blocks":…}` 回复。入口名与参数不变。机器输入 `machine` 有 `entry`、`params` 和 `blocks`，没有 φ。值名现在是可反复写入的虚拟位置，类型保持不变。沿用[原指令](./REWRITE.md)，另允许

- `["jl",x,y,T,F]` 按 i32 有符号小于跳转。原来比较结果还被其他指令读取时，不能只交一条跳转就把那个值丢掉。
- `["parallel",[d1,s1],[d2,s2]]` 等同时赋值。至少一对，目的各异，所有源都来自写入前的状态。也可拆成顺序复制，自己处理环。

### 比较与跳转能否合并

```sh
python3 finish.py --case branch_only --trace
python3 finish.py --case branch_shared --trace
python3 finish.py --stage select --case branch_only --save runs/only -- python3 starter/main.py
python3 finish.py --stage select --case branch_shared --save runs/shared -- python3 starter/main.py
python3 finish.py --input runs/shared/branch_shared.machine.json --trace
```

先画出两张图中 c 的全部使用。前两条命令显示的是原图。再把后面三条的结果与它们对照。

- [branch_only](./units/branch_only.json) 只有入口分支使用 c。指定练习要求在机器块里只保留一条 `jl`，不再有 `lt` 或 `br`。只有这一组数据带 `selection: "fuse"`。每个测试都要走到比较，等于时应走非小于分支。两条路径返回值相同，调用记录可以暴露目标接反的问题。
- [branch_shared](./units/branch_shared.json) 在 join 又读了一次 c。若只改第一处分支，原来给第二处提供布尔值的定义还在吗？先故意漏掉它，观察检查器能否在解释执行前定位到缺失的定义。再保留布尔值或给后续判断提供另一种正确实现，说明跨过 `call` 之后仍依赖哪些值。

`ok select, static` 统计整份机器程序中的 `lt`、`br`、`jl`。`--trace` 则按测试记录实际执行次数。保留一组比较相等和一组跨过零的输入，分别交出行为、指令数和选择依据。这里的 `jl` 是虚拟机器的一条比较跳转，未规定生成汇编的条数。通用输入可保留原有的比较和分支。

### 临界边与并行复制

```sh
python3 finish.py --stage select --case critical --save runs/v9 -- python3 starter/main.py
python3 finish.py --input runs/v9/critical.machine.json --trace
python3 finish.py --stage select --input runs/p1/prune.opt.json -- python3 starter/main.py
```

在 [critical](./units/critical.json) 中，head 最后一条边可以回到自己，也可以退出。入环前 v 取 x。沿回边 v 才取 next。当 x 为 3、limit 为 4，如果把两条边要做的事都写在跳转前，exit 究竟会读到谁？再换成 [swap](./units/swap.json)，手推一次、两次回边。分别交出一处选择理由和一处复制位置的理由。这两张图只按给定输入核对行为，保留 `lt` 加 `br` 或使用 `jl` 都允许。

## 第 10 项　寄存器分配中的压力、跨调用存活与活跃空洞

请求含 `stage="alloc"`、`machine` 和按顺序给出的 `registers` 列表。回复直接是名字到位置的对象。例如只有参数 x、主体为 `ret x` 时，`{"x":0}` 表示栈槽 0。可将不冲突的值分配到同一槽。每个名字始终只有一个位置。槽号 0–4095，按 8 字节计。寄存器池依次为 `%r10 %rbx %r12 %r13 %r14 %r15` 的前 k 个，默认 k=2，允许 0–6。

- 每个形参、写入目标都要有位置。视图 a 的基址占 a，长度另占 `a.len`，后者是保留名。`addr` 同时读基址、长度和下标。
- 形参全部到位后各占一处。之后每条指令分先读后写两点。读点的活跃值不能冲突。写点的所有目的和仍活跃的值不能冲突，包括写完就死的目的。最后一次读完的旧值可以让位给新结果。`parallel` 一起读，一起写。
- 池中只有 `%r10` 会被调用破坏。一个值在调用前已有定义，调用后还要读取旧值，就不能住在那里。返回值可以住在那里。实参寄存器、返回寄存器、标志位和移动临时量另由发射器维护。

### 先改变数量，再检查调用约定

```sh
python3 finish.py --case pressure_plain
python3 finish.py --case pressure
python3 finish.py --stage alloc --case pressure_plain --registers 2 --save runs/two -- python3 starter/main.py
python3 finish.py --stage alloc --case pressure_plain --registers 3 --save runs/three -- python3 starter/main.py
python3 finish.py --stage alloc --case pressure --registers 3 --save runs/call -- python3 starter/main.py
```

先看 [pressure_plain](./machines/pressure_plain.json) 的 `start:3 read` 和 `start:3 write`。找出在同一时刻不能共用位置的名字。在两次分配中仅将预算从二改成三，分别给出必需的槽数下界和你的实现用掉的槽数。某个启发式多用一个槽，不能据此证明所有实现都需要它。

第二次比较要固定位置。把 `runs/three/pressure_plain.alloc.json` 和 `runs/call/pressure.alloc.json` 各复制一份，分别保存成 `runs/plain-test.json` 与 `runs/call-test.json`。保留各自的 `machine` 和 `tests`，给两份文件填入**完全相同**的 `home`。先在无调用版本中选一份无冲突、没有栈槽且 a 占用 `%r10` 的分配。检查这份表在[有调用版本](./machines/pressure.json)中是否仍合法。

```sh
python3 finish.py --input runs/plain-test.json
python3 finish.py --input runs/call-test.json
```

第二条应当被拒绝。只重排位置，让需要跨调用保留的值都避开 `%r10`，再次用同一份分配检查两张图。比较两次的 `across call` 和报错位置。两个文件的调用记录不同，验收分别使用各自的预期。再换回两寄存器预算，保存一份合法结果供第 11 项继续。

```sh
python3 finish.py --stage alloc --case pressure --registers 2 --save runs/v10 -- python3 starter/main.py
python3 finish.py --stage alloc --input runs/v9/critical.machine.json -- python3 starter/main.py
```

第二条只在已有第 9 项输出时运行。

### 活跃空洞造成的额外冲突

运行 `python3 finish.py --case holes`。用 [holes](./machines/holes.json)，保留文件中的块排列。只给一个寄存器，固定按 x、c、y、z、k 处理。能放就放，否则用新槽。一次按最早到最晚出现的完整区间判断冲突，一次按实际占用点。检查新增的两对冲突来自哪条路径。再交换 other 和 use 的排列。代码没有变，线性区间会怎样变化？

`--trace` 可以查看每例经过的块。位置检查汇总的读写数按执行到的虚拟指令计算，每条指令读同一槽里的同一个名字只计一次，每个目标算一次写，包含失败指令的名义写点，不含入口保存。真正生成代码时还可能出现拷贝消除、保存与恢复。需要讨论耗时时，另量机器程序，并保留输入、重复次数和计时边界。

## 第 11 项　x86-64 代码生成、链接与调用约定验证

仅在 Linux x86-64、GCC 和 binutils 下运行以下命令。`emit` 与 `chain` 会汇编、链接并执行回复中的程序，**只使用可信的本地代码**。用其他平台可以停在第 10 项。第一条命令由检查器准备互不相同的栈槽，第二条使用你刚才分配的位置。

```sh
python3 finish.py --stage emit --case rotation --registers 0 --save runs/stack -- python3 starter/main.py
python3 finish.py --stage emit --input runs/v10/pressure.alloc.json --save runs/native -- python3 starter/main.py
```

收到 `{"stage":"emit","machine":…,"home":…}`，交回 **JSON 字符串**，内容是 GNU 汇编。用 `json.dumps(text)` 等处理换行。`home` 已按第 10 项检查。重新载入分配文件时使用其中的预算。实现如下接口。

| 边界 | 调用约定 |
|---|---|
| 入口 | 导出全局函数 `toy_fn_f`。按形参顺序使用 `%rdi %rsi %rdx %rcx %r8 %r9`。一个视图展开为首元素指针与元素个数，展开后最多六项 |
| 表示 | 指针用完整 64 位，i32 和布尔读低 32 位，布尔为 0 或 1。数组元素 4 字节。检验负下标和长度上界后再形成位置 |
| 外部调用 | `outside` 从 `%edi` 收一个整数，记录并经 `%eax` 返回。调用前 `%rsp` 是 16 的倍数，回调可改写调用者保存的寄存器 |
| 返回 | 成功时 `%eax` 交 i32。宿主提供初值为 0 的 32 位 `toy_error`，越界写 1，溢出写 2，失败时忽略返回寄存器。所有出口恢复栈和被调用者保存的寄存器 |

[调用桥](./host/caller.s)放入寄存器哨兵，检查回调对齐，特意改写 `%r10`。[宿主](./host/host.c)每次从干净进程开始，核对数组两端的保护值。检查器比对返回或错误、调用次序、完整存储。它不会反汇编验证每条指令都按 `home` 写出。保留一条值跨调用的汇编证据，给位置表与栈偏移逐项对照。

```sh
cd runs/native/pressure.alloc.native
readelf -Wsr f.o
./run < 1.in
cat 1.out
```

`f.s`、`f.o`、`host.o`、`caller.o` 分开保存。把回调名称改错，记下哪一步失败。改回去，再漏恢复一个用过的寄存器，看这次由谁首先指出问题。换自己的 C 调用者验证一轮，留意报错时不能从返回寄存器随意解释一个结果。

## 从自己的 SSA 或视图源码完成独立链接

回到 `examples/traditional/workshop`。以下三条分别从第 6 项的输出、含数组的源码、全套固定输入出发。每个阶段交给下一个阶段的就是刚才通过检查的那份程序。

```sh
python3 finish.py --stage chain --input runs/v2/nested.ssa.json --save runs/end -- python3 starter/main.py
python3 finish.py --stage chain --from-source --save runs/views -- python3 starter/main.py
python3 finish.py --stage chain --save runs/all -- python3 starter/main.py
```

`chain` 从 SSA 开始依次请求 `opt select alloc emit`，从机器输入开始只请求后两项。`--from-source` 先请求 `storage`。若暂时只做循环或内存其中一项，用 `--case` 选对应输入。全套固定输入还包括另一项。输入文件和经过的阶段共同决定保存名，文件名去掉最后的 `.json` 和可能的 `.ssa`，再接 `.opt.json`、`.machine.json`、`.alloc.json` 或 `.native/`。只重做某一步时明确选用相应的 `--stage`，保存到新目录。

最后给同伴一份源程序、你的目标文件、接口与预期，让对方独立链接。用一组从没交给编译器的参数查一次正常返回、一次跳过调用、一次失败前效果。自己要能从源码重建那份目标文件，并指出第一次出现差异的阶段。
