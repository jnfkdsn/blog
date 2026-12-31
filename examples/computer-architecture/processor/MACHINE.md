---
description: 从手写机器字和 LLVM 链接的程序开始，追踪一条指令在顺序参考、单周期机、多周期机和 SystemVerilog 仿真中的执行。
---

# 教学处理器 · 从机器字到多周期电路

本实验给你一台能读机器字、运行函数和报告故障的小型处理器。最短的程序只有八个字节。最长的一次观察可以从汇编里的一行，经过目标文件的重定位，一直追到寄存器写入的时钟沿。

[下载教学处理器实验包](https://jnfkdsn.github.io/blog/examples/labs/processor.zip) · [运算部件手册](./README.md) · [五级流水与按序提交](./PIPELINE.md) · [从循环认识机器状态](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/machine/machine-state.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/machine/practice.html)

## 先找出哪一条指令写了 8

整包解压后从含 `examples` 的目录开始。只用 Python 3.10+ 标准库即可运行下面的程序。各链接便于单独读源码，运行需要完整工程。

```sh
cd examples/computer-architecture/processor
python3 machine.py sum --wait 2 1 --seq 12
```

[求和程序](./images/sum.s)从地址 `2000`、`2004` 读到 3 和 5。在第一张表里找数据访问栏的 `W 2300=00000008`。左侧的 `12` 是这条指令之前已成功提交的指令数。把这一行与最后一张表连起来。

```text
cycle  seq  pc    phase  transaction / effect
   60   12  101c  M      #2 W 2300 req=1 grant=0 reply=0
   61   12  101c  M      #2 W 2300 req=1 grant=0 reply=0
   62   12  101c  M      #2 W 2300 req=1 grant=1 reply=0
   63   12  101c  M      #2 W 2300 req=0 grant=0 reply=1
   64   12  101c  W      commit
```

序号从 0 开始，执行拍号从 1 开始。PC、指令字和数据用十六进制。M 行中的 `#2` 是第三笔数据访问，后面的 W 表示写请求，阶段栏里的 W 则表示提交阶段。四个 M 拍里只有一次接受，得到成功回应后下一拍才写入。这个端口对写操作给予许可，本地 RAM 受独立的提交使能控制。已有[成功记录](./results/delayed.txt)和[导出的全部周期](./results/loop.json)。

```sh
python3 machine.py sum --seq 12
python3 machine.py sum --wait 2 1 --seq 7
python3 machine.py sum --wait 0 3 --wait 2 0 --seq 12
```

`--wait G R` 指接受前额外等 G 拍，接受后再隔 R 拍回应。允许 0 到 10000，省略时两者均为 0。给出多对时按**访问序号**循环，最多 256 对。第一条命令可以核实无等待时仍有一拍 M。第二条改看第二次加载，第三条令第一、三笔使用相同安排。`--seq` 只选择要展开的部分。若在抵达该序号之前中止，程序提示最后观察到的序号，仍保留已取得的记录。没有故障且完整运行时，提交表应当相同。默认和每次都等 2、1 的两组分别用 63 拍与 72 拍完成 15 条指令，随后各另有一拍 F 识别结束地址。

## 让最后一次写失败

```sh
python3 machine.py sum --wait 2 1 --fail 2 0x2300 --seq 12
```

按**两项同时匹配**注入失败，访问编号与地址用十进制或带 `0x` 的十六进制。只有通过对齐与范围检查的访问才送到端口。观察[失败记录](./results/failed.txt)，第 63 拍得到 `response`，PC 留在 `101c`，统计只含 12 次提交与两次成功数据访问。失败路径没有写入目的字。若把失败地址改成 `0x2000`，这笔访问就不再命中。

[执行入口](./machine.py)正常结束返回 0，已对齐的处理器故障记录返回 1，达到多周期观察上限返回 2。`--limit` 默认 10000，接受 1 到 100000。截到 63 和 64 拍可以比较写前与写后的记录，两者都尚未执行完整个程序。若出现 Python 异常或仿真断言失败，先看报错，不能仅据退出码判断为一次预期故障。

## 让同一条加载收到两种回应

[两条指令的循环](./images/revisit.json)从 `0x2000` 加载一个字到 x0，再跳回入口。比较下面两次运行。

```sh
python3 machine.py revisit --fail 1 0x2000 --seq 2
python3 machine.py revisit --fail 1 0x2000 --seq 2 --wait 2 1
```

第一次加载已成功，虽然没有寄存器写入，表中仍有 `R 2000`。跳转也提交了，所以第二次加载的**指令序号是 2，事务号是 1**。两次运行都在这次访问上收到 `response` 故障，退出码为 1。等候时间改变的是故障出现的拍号。去掉 `--fail` 后循环不会主动结束，可以用 `--limit 20` 观察一段前缀。

## 装入字节与改变输入

[手算的两个机器字](./images/hand.json)给出了最短的例子。`python3 machine.py hand` 应返回 a0 为 6。[装入器](./platform32.py)也可直接读你指定的 JSON 文件。复制 [sum.json](./images/sum.json) 到工作目录的 `sum-local.json`，改动参数后用 `python3 machine.py sum-local.json` 执行。

| 字段 | 格式与约定 |
|---|---|
| `entry` | 十进制 4096。入口必须已经放入完整的指令 |
| `text` | 若干组 `[起始字节地址, "十六进制字节串"]`。只读指令区 `[0x1000,0x1800)`，各段均四字节对齐、长度为四的正倍数、互不重叠，空洞取指失败 |
| `args` | 最多八个 32 位整数，依次放入 x10 到 x17。可用有符号数或无符号位模式。x1 初值 `0x1800`，x2 初值 `0x9000`，其余未指定寄存器为零 |
| `data` | 与 text 相同的字节段格式，位于 `[0x2000,0x3000)`，不重叠。空白处为零，另有全零栈区 `[0x8000,0x9000)` |

JSON 中地址用十进制，字节按地址递增给出。指令和数据都按小端解释，字读写必须四字节对齐。寄存器和地址算术保留低 32 位。PC 到 `0x1800` 时正常结束。求和的四个参数依次为输入地址、长度、输出地址与字节步长。改变步长时注意移动初始数据，否则访问到的可能是零。

支持 ADD、SUB、SLT、ADDI、LW、SW、BEQ、BNE、JAL、JALR。真实机器可以有更多指令及不同的未对齐访问策略。这里 `fetch` 表示没有取到指令，`target_align` 表示选中了未对齐的目标，`data_align` 和 `data_range` 分别表示数据未对齐和地址越界。默认预检所有指令字。加 `--probe` 可以让超出子集的字通过预检，执行到它时观察 `outside_subset`。

## 追踪一次调用，或自己写汇编

```sh
python3 machine.py nested --seq 3
python3 machine.py plus
```

[嵌套调用的记录](./results/call.txt)里，序号 3 将 `1010` 写进 x1，却跳到 `1024`。看 x1 从栈恢复时又读到了什么。[受检加法](./images/plus.s)的输入来自 [plus.json](./images/plus.json)。按有符号数解释输入。成功时 a0 返回和，a1 为 0，溢出时返回 0 和错误码 2。两者都正常执行到返回地址。语言层的错误在此由程序主动报告。

随包保留了[求和](./results/sum.txt)、[两文件调用](./results/nested.txt)与[受检加法](./results/plus.txt)的反汇编。若要重建，准备 `llvm-mc-14`、`ld.lld-14` 与 `llvm-objdump-14`，需有 RISC-V 支持。这组实验使用 LLVM 14。以下命令按顺序链接[调用者](./images/nested.s)与[被调用者](./images/twice.s)。

```sh
python3 tools/link.py images/nested.s images/twice.s \
    --state images/nested.json --out linked.json
python3 machine.py linked.json
```

[链接工具](./tools/link.py)不会覆盖已有的 `linked.json`。重复实验时请在两条命令中换用同一个新文件名。

工具调用汇编器生成 RV32 目标文件，再从 `0x1000` 链接，以 `_start` 为入口，关闭链接松弛。仅处理自己用本工具构建的简单程序。按示例关闭压缩指令，使用单个可装入的 `.text`，不依赖额外数据段、系统调用或库启动代码。工具确认入口与布局后提取指令。`--state` 只复用参数和数据，省略时两者为空。目标文件中带重定位的字节不能替代最终映像。

## 读一条指令的四种实现

按你正在排查的现象选择入口。

| 想弄清什么 | 去哪里看 |
|---|---|
| 当前指令应该改变什么 | [指令参考](./spec/reference.py)直接计算一步，按位权恢复分支目标 |
| 一拍内怎么接通各个部件 | [单周期核](./cores/single.py)与[控制译码](./cores/parts.py)使用旧值计算候选，假定数据读口能在本拍回应 |
| 哪些值必须留下 | [多周期核](./cores/multi.py)和[端口](./memory/port.py)逐拍推进，接受前保持载荷，接受后不重复请求 |
| 哪个沿允许写入 | [多周期 RTL](./rtl/core.sv)接入[寄存器堆](./rtl/registers.sv)与[字运算单元](./rtl/word.sv)，[试验台](./tests/cpu.sv)驱动存储与等待 |

Python 路径默认比较前三者。运行时记录 F 取指、D 译码、X 执行、M 访问和 W 提交这五种阶段。终止或成功提交时，[比较器](./cores/compare.py)对齐三者的事件，并逐拍检查 PC、寄存器和内存。成功回应的方向、地址和数据须与随后一拍的提交一致。失败回应当拍检查故障。`--json` 导出逐拍模型的记录，一拍一行。`event` 为空的行仍可能发生一次接受或回应，需读 `pins` 才能辨认。

安装 Icarus Verilog 11 的 `iverilog` 和 `vvp` 后，可以增加真实 RTL 仿真。[仿真接口](./cores/icarus.py)对照沿前的阶段、端口与事件，以及沿后 PC 与寄存器。试验台还会拒绝在没有提交的执行沿打开寄存器写口。RAM 写入核对使能和写口，未逐字读回整个阵列。用 `--rtl` 只比较，`--vcd` 也会启动仿真并保留波形。所有输出路径都请用新文件名。

```sh
python3 machine.py sum --wait 2 1 --seq 2 --json sample.json --vcd sample.vcd
python3 check_machine.py --rtl --link
```

[对照程序](./check_machine.py)可以分别省略 `--rtl` 和 `--link`。前者加入电路，后者重建三份映像。146 次执行包含不同长度与步长、写后读同址、嵌套调用、失败回应、对齐与代码空洞、受检加法等。它检验现有机器，不会替你判断一段自写程序是否完成了自己的任务。拍数也只在给定等待安排下成立，不代表综合后的频率或器件实测。
