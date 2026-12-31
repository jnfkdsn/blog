---
description: 复算四位整数与浮点舍入，对读两个加法器的进位，再从真实采样核对乘法器怎样接收、等待和交付。
---

# 教学处理器 · 数字电路与运算部件

同一份输入，从数学运算、位级电路到时钟沿都能追踪。先用附带的 15 次采样，找出两次乘法分别何时接收、何时交付。再决定要不要重新编译 RTL。

[下载教学处理器实验包](https://jnfkdsn.github.io/blog/examples/labs/processor.zip) · [从波形读两次乘法](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/circuits/trace.html)

若要运行程序或观察整机，请读同一实验包的[从机器字到多周期电路](./MACHINE.md)、[五级流水与按序提交](./PIPELINE.md)和[缓存与主存请求](./STORAGE.md)。

## 先用 Python 读一份真实记录

解压后从含 `examples` 的目录开始。Python 3.10 及以上版本即可，无第三方依赖。

```sh
cd examples/computer-architecture/processor
python3 run.py
```

第一行是按两种端序恢复出的整数。[算术参考](./numbers_lab.py)把四位的 256 对数逐一比较，只看差的符号会错 64 次。接着核对 2048 个前缀进位判断、移位乘法的中间量和七位浮点格式的相邻中点。二进制单精度的两次舍入与一次舍入分别得到 0 和 −2⁻²⁶。最后打印 `recorded trace: completed / cancelled (2, 0)`，表示附带的这段记录有两笔完成，没有复位取消。

此命令不编译硬件。可对读[全部输出](./results/checked.txt)中 `live RTL` 之前的部分。若单独下载一个 Python 文件，缺少同目录模块和记录，无法运行整套对照。请用实验包或完整仓库。

## 从两个整数到一个结果

[字运算电路](./rtl/word.sv)中的 `ripple` 逐位传递，`prefix_adder` 分层合并前缀。两者都接收 x、y 和初始进位。在测试台中，`sub` 这根输入线也用作两个独立加法器的初始进位。它们总是做 `x + y + sub`。另一个 `word_alu` 在减法时会先翻转 y，因而它做的是 `x − y`。减少一根测试输入没有改变三条通路的功能。

[检查程序](./run.py)对第 i 位的输入进位，取 x 和 y 的低 i 位，用数学整数加法加上初始进位，再取第 i 位。这个办法不需要复写两种进位结构。比较信号 `lt`、`ltu` 只在减法时解释为有符号和无符号小于。

[寄存器堆](./rtl/registers.sv)有两个组合读口，一个同步写口。读 [multiply.json](./results/multiply.json) 的 `qa` 和 `qb` 可以看到，前两拍往位置 3 写入 5、9，读口 A 在前三次采样依次读到 0、5、9。第三拍试图向位置 0 写 15，读口 B 仍读到 0。四个部件在测试台中并列接受激励，这里单独检查各自的输入输出。整机另行接入寄存器堆与字运算单元。

## 一列记录对应哪一个沿

[乘法器](./rtl/iter_mul.sv)采用同步高有效复位。应用复位后开始编号。[测试台](./tests/bench.sv)在上升沿采样寄存器更新前的状态，`tick` 从 1 开始。读一行时先看输入、输出两对握手信号，再看这次将要更新的寄存器。

| 记录字段 | 含义 |
|---|---|
| `state`、`left` | 0 空闲、1 迭代、2 等待交付。left 是尚未执行的迭代次数 |
| `p`、`u`、`v` | 沿前的部分和、已左移的被乘数、剩余乘数 |
| `a`、`b`、`in_valid`、`in_ready` | 外部提供的操作数，后两项同为 1 才接收 |
| `result`、`out_valid`、`out_ready` | 结果线，后两项同为 1 才交付 |
| `we`、`dst`、`wd`、`ra`、`rb`、`qa`、`qb` | 寄存器写使能、写地址与数据、两个读地址与读值 |
| `rs`、`ps`、`rc`、`pc` | 逐位与前缀两套和、两套打包进位。最低位是输入进位 |
| `sub`、`value`、`carry`、`overflow`、`lt`、`ltu` | 运算选择、低位结果、最终进位、补码溢出和两种比较 |

在同一工作目录筛出所有发生传输的沿。

```python
import json
from pathlib import Path
for s in json.loads(Path("results/multiply.json").read_text()):
    if s["in_valid"] and s["in_ready"]:
        print(s["tick"], "input", s["a"], s["b"])
    if s["out_valid"] and s["out_ready"]:
        print(s["tick"], "output", s["result"])
```

```text
1 input 13 11
8 output 143
9 input 7 3
14 output 21
```

第一笔输入接收后，经过 j 次迭代，p 应等于 13 乘以 11 的低 j 位，u 应等于 13 左移 j 位，v 应等于 11 右移 j 位。第 5 列的 j 还是 3，最后一轮要做的加法是 39 + 104。第 6、7 列下游都不接收。第 9 列依然能看到旧积，这次结果有效位已经撤下。

## 重新仿真和看波形

参考环境为 Linux x86-64、Python 3.12.4 和 Icarus Verilog 11.0。安装带 `iverilog` 和 `vvp` 的 [Icarus Verilog](https://steveicarus.github.io/iverilog/usage/installation.html)，将两个命令放入 PATH。用 `iverilog -V` 和 `vvp -V` 查看版本。仍在处理器目录运行

```sh
python3 run.py --rtl
python3 run.py --vcd lesson.vcd
```

两条命令都重新编译和运行，任选一条即可。第二条另保存短例的 VCD 波形，文件名须未占用。脚本向编译器传入 `-g2012` 选择 SystemVerilog 语法。若工具不可用，仍可用第一节的命令。没有 FPGA 或 GPU 也能完成这些实验。

在波形查看器中展开 `bench` 和 `bench.dut`，先加入 clk、reset，再选两组握手、p、u、v、left 和 state。操作数 a、b 在测试台叫 x、y。复位沿之后，第一个编号沿的左侧是初态，右侧已经装入 13 与 11。仿真时钟只用来排列事件，不能推断电路的物理延迟。

脚本先重跑 15 个沿并与随包记录逐项比较，再独立检查 1、4、5、32 位。四位穷举全部 256 对，另外包含非二次幂宽度、边界输入、固定种子的随机输入、输出等待、在迭代及等待交付期间的复位。`resets with work pending` 是特意注入的取消次数。位宽增大后只检查有限输入。没有综合、布局布线或实测频率。

## 改动一项控制

保持电路不变，让下游多暂停一拍。`--pause` 后面列出下游不接收结果的沿号，须用 `--record` 将新记录另存。省略 `--pause` 时仍按原来的第 6、7 拍暂停。

```sh
python3 run.py --record other.json --pause 6 7 8
```

把前面提取交接事件的代码改为读取 `other.json`。第一笔现在第 9 拍才交付，第二笔就要在输入线上再多等一拍，第 10 拍接收，第 15 拍交付。脚本在最后一次交付后再留一个空闲沿，这次共 16 列。`lesson` 根据这台四位电路约定的迭代次数和下游暂停推算激励时刻，`review` 再从仿真采样检查实际的接收、交付和等待。两笔都必须完成。除非发生复位，已经送出却没能交接的数据和有效位都要保持到接收沿。

独立实践允许改变接收间隔或内部状态。此时 `review` 对基线寄存器和迭代次数的断言可能不再适合，现成激励也未必按新的就绪信号移动。保留原始工程，另写适合新接口的驱动和观察。交付自己的状态图、可以重放的输入、首次分歧和对运行时间的预测，区分协议违例与合法的时序变化。

[课程目录](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/) · [独立实践题](https://jnfkdsn.github.io/blog/book/courses/computer-architecture/circuits/practice.html)
