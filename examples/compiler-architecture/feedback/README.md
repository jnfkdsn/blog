---
title: 循环切换、帧恢复与剖面反馈
description: 从可暂停的解释执行生成原生循环，复验 V8 的两层恢复、Clang 的调用提升和 PyTorch 的续执行守卫。
outline: [2, 3]
---

# 循环切换、帧恢复与剖面反馈

[下载架构课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [第 27 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/feedback/frames.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/feedback/practice.html)

先把程序停在刚写完一条收据的位置。假如所有局部值都还在手上，重新执行本轮有没有问题？再把一部分局部值拿走，改用另一种执行方式继续。

四组实测各自独立。只读记录时，从[两次退出](./results/native.txt)、[真实引擎的帧](./results/engine.txt)、[调用目标分布](./results/pgo.txt)和[断图后的调用](./results/resume.txt)分别进入。要运行时，解压整个包，从含 `examples` 的目录进入下列位置。后续命令均在同一个目录执行，不要用 `python -O` 关闭检查。

```sh
cd examples/compiler-architecture/feedback
python3 study.py
python3 test_vm.py
```

## 一次能够停下来的执行

这一步只用 Python 3.10+ 标准库。[解释器](./machine.py)提供 `tick`、`record` 和 `run`，分别执行一条指令、记录一轮、运行到指定循环头或程序结束。`tags` 用字符串写出目标表，A 保留 $k$，B 返回 $3k$。$k=2i+1$。输入长度上限为一百万，空串合法。

先读[试算程序](./study.py)的 `counterexamples`。盖住[结果](./results/study.txt)，在 `AAABA` 的第 4 轮写出事件 3 后，写下接下来会弹出哪一帧，返回值放到哪里。然后对照程序的前三种恢复。只看返回值，会漏掉哪两种日志错误？

```python
from machine import head, run, tick

log = []
at = run("AAABA", head(), log, stop=3)
for _ in range(3):
    at, op = tick("AAABA", at, log)
    print(op, at, log)
```

括号内前两项均是下标与旧和。内帧的第三项是 $k$，外帧的第三项是已经返回的 $r$。若只有 `M1` 却没有返回值，就要检查是不是弄丢了内帧。上面的小程序停在 `M1(3,9) / S2(3,9,7)`。

## 把执行的一部分交给新编译的代码

在有 `clang-14` 的 Linux x86-64 上运行。这里只需要 C 工具链和 Python 标准库，无需 LLVM Python 绑定。

```sh
python3 native.py
python3 test_vm.py --native
```

[驱动](./native.py)在第二次到达非空循环的 M0 时记录一轮，取得 `call, odd, emit, A, advance`，随后产生 C 源码，编译进临时共享库并调用。它只接受这一种操作形状及 A、B 两个目标。在循环头转入原生调用，解释器不再逐轮派发，原生代码仍通过回调把事件追加到同一个 Python 列表里。实验假设回调正常返回，日志只追加，无并发修改。

对照[先检查](./results/a-before.c)和[先写出](./results/a-after.c)两份生成代码。`force=-1` 时只有失配才会走侧出口。`return 0` 表示正常完成，1 和 2 分别交还给 M0 和 S2。运行记录中的 `(2, 4, 9)` 是退出号、$p$ 和累计和。它与 `S2(3,9,7)` 采取了不同的表示。

```sh
python3 -c 'from native import demo; demo("ABBAB", "after", warm=2)'
```

改用这组输入前，先预测编译出来的目标是谁，再预测第一次离开专用循环时日志有多长。若想保留源码，可以把 `generate(history, guard)` 的字符串打印出来。每个 `demo` 都重新构建，不拿运行时间比较优劣。

[测试](./test_vm.py)枚举长度 0 到 7 的目标表。原生模式预先从 A、B 各录一轮，分别编译两种守卫位置，从每个合法循环头接手。除了观察自然失配，还在本来能命中的每个位置强制退出。检查退出时的帧与事件，最后用独立求和式和完整事件序列核对结果。小规模枚举不替代对任意长度的证明。

要查退出前后究竟执行了哪些机器指令，另用 binutils 反汇编生成代码。下面的[参考输出](./results/exit-x86.txt)只保留 `trace`，指令偏移和寄存器分配取决于工具链。

```sh
mkdir -p runs
clang-14 -O2 -shared -fPIC results/a-after.c -o runs/a-after.so
objdump -d -M intel --disassemble=trace runs/a-after.so
```

## 在 V8 里找到同一次调用的两层帧

[程序](./loop.js.txt)保留为可下载的文本，交给 Node 执行。记录环境为 Node 20.20.1，V8 11.3.244.8-node.34。运行以下三次，第一份观察执行，另两份定位同版字节码。

```sh
node -p process.versions.v8
node --no-concurrent-recompilation --trace-opt --trace-osr --trace-deopt --trace-deopt-verbose loop.js.txt
node --no-concurrent-recompilation --print-bytecode --print-bytecode-filter=score loop.js.txt
node --no-concurrent-recompilation --print-bytecode --print-bytecode-filter=step loop.js.txt
```

[选录](./results/engine.txt)去掉了机器地址与本地目录，保留了本次的偏移、编译层级和恢复值。先找 `OSR - entry`，再找 `wrong call target`，分开核对 `score` 和 `step` 的字节码数组。最后应该得到 `1600156002 40000`。引擎版本或优化时机改变时，偏移和触发原因不必相同。若只观察到最终和，尚不能据此确认发生了 OSR。改变循环长度还可能先触发整数表示的变化。

将命令中的 `loop.js.txt` 换成[多做一次检查的程序](./live.js.txt)，再看 `score` 的返回值写入哪一个寄存器，紧接着读取什么。对照[外帧的两份输入](./results/live.txt)，注意按函数查编号。比较依据是局部值的用途，不要求复现相同的栈偏移。

## 用同一份剖面编译，再换一批输入

需要 Linux x86-64 的 Clang 14、同版 compiler-rt 剖面运行库、`llvm-profdata-14`。参考环境 Ubuntu Clang 14.0.0。用单独的两个编译单元保留间接调用。运行命令会刷新本目录下的 `runs/pgo`，不会修改随书结果。

```sh
python3 pgo.py
```

[构建脚本](./pgo.py)用 `-O2 -fprofile-generate` 编译[调用点](./calls.c)和[输入驱动](./requests.c)，为两种训练分布分别生成、合并和读取剖面。再用 `-fprofile-use` 编译，分别取出调用提升刚结束的 IR、最终 IR 和汇编。脚本把导出的汇编与另外编译的驱动合在一起，两份可执行程序都要跑两种分布。

| 查看位置 | A 多的训练 | B 多的训练 |
|---|---|---|
| 提升后的直接与间接调用 | [A 的提升](./results/hot-a-promotion.txt) | [B 的提升](./results/hot-b-promotion.txt) |
| 内联以后 | [A 的 IR](./results/hot-a.ll) | [B 的 IR](./results/hot-b.ll) |
| 热路径和循环更新 | [A 的汇编](./results/hot-a-x86.txt) | [B 的汇编](./results/hot-b-x86.txt) |

先用[插桩版本](./results/instrumented.ll)查计数器在循环内还是在退出时更新。再与[无剖面的 IR](./results/plain.ll)对照。两份提升记录只截取 `score`，不是独立模块。沿着实际的比较找直接调用、合流值和最终递推，别用编译器分配的临时编号跨版本对齐。[执行记录](./results/pgo.txt)保留四种组合的结果，事件顺序由 `emit` 检查。不同工具版本可以选择其他代码布局。

`study.py` 后半的模型单独计算 100 条请求包含一次构建的费用。它把历史样本视为已取得，未测 Clang 的耗时。将末项 B 移到首项时，改变的是失配发生的位置。不要把这一项次序试算当成 C 程序的计时。

## 在 PyTorch 的后半段单独换版本

在 PyTorch 2.7.1 CPU 环境运行[续执行程序](./resume.py)。

```sh
TORCH_LOGS=recompiles python3 resume.py
```

结合[标准输出](./results/resume.txt)与[去掉路径和时间戳的守卫诊断](./results/guards.txt)阅读。两条输出流可能有缓冲，按程序在同一列表中记录的 `call`、`emit`、`compile` 排序。先确定第三次写出 5 发生在获取哪张图之前，再看原来的 G2 此后是否仍被调用。这里的 `compile` 指后端收到新图，不能单独证明生成过机器码。

[专题独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/feedback/practice.html)把只读表换成了不可回退的输入源。读者自行安排实现、恢复实验和预算决策。
