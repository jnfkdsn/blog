---
title: 从图分区、布局选择到 CPU 内核验证
description: 用返回边、布局代价、MLIR 分析缓存和一段实际 CPU 循环，复查从图到内核的决定。
outline: [2, 3]
---

# 从图分区、布局选择到 CPU 内核验证

<span id="分析、优化与实现选择"></span>

[正课第 10 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/pipeline) · [下载架构实验](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/practice)

先做一个不需要外部编译器的选择，再分别检查分析失效和生成代码。各部分可以单独运行。解压后在包含 `examples` 的目录执行

```sh
cd examples/compiler-architecture/planning
python3 choices.py
python3 graph.py
```

只需 Python 3.10+ 标准库。保留断言，不加 `-O`。本组的内核是为了检验正课推导单独写的 C 实现。MiniTensor 有自己的编译器，扩展方法见[张量语言手册](https://jnfkdsn.github.io/blog/book/labs/mt-tensors)。

## 图变换与布局的选择顺序

先把[代价实验](./choices.py)的两组输出分开。`return Y` 的图只交付激活。`return C,Y` 还要交付矩阵乘积。`search` 打印已出队的程序和发现的最低代价方案。`layouts` 进一步枚举乘积的布局和后处理认识的布局。末尾的 `shared` 换成两位消费者共用一份输入的分支。三组的代价单位都只用于推导。

```sh
python3 choices.py --budget 2 --copy 2
python3 choices.py --budget 3 --copy 2
python3 choices.py --budget 3 --copy 4
```

第一对只加一次出队预算。检查哪张图终于有机会尝试整层库。后一对只改一次重排的价格。对双输出，检查 `pr` 里的普通副本为什么既够后处理读，又够交付。`chain` 只对没有整层委托的单出口链求解，打印末端布局及代价、路径。[默认输出](./results/choices.txt)包含所有比较对象。

在 `--copy 4` 的 `shared True` 行复算[第 13.4 节的前缀合并](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/frontier)。三个字母分别是 H 的输出布局、P 和 Q 读 H 的布局。先固定首字母为 `p`。第二个字母为 `r` 的两项中，`prr` 最便宜，花 11。第二个为 `p` 时，`ppp` 最便宜，花 12。最后再把 `rrr` 放回比较。

## 从活跃子图确定区域接口

[图分析](./graph.py)把共享层的结果记为 H，两个分支记为 P 和 Q，相加得到 R。T 的两个操作数都取 H。第一次跟踪从只交付 R 到增加 H 的过程。每个三元组依次给出值、旧计数和新计数。`update` 只维护返回列表的变化，`rebuild` 从完整依赖图重算。

在[运行记录](./results/graph.txt)里找相邻的两行，比较 `live` 和 `HPQR out`。

| 函数返回 | `live` | `HPQR out` |
|---|---|---|
| R | HPQR | R |
| R、T | HPQRT | H、R |

`live` 列出整张图还需要执行的操作，`HPQR out` 才是所选区域要交付的值。两次都把五个节点交给 `interface`。它用 `live_graph` 按本次返回列表重新计算需求，只保留计数为正的操作，再检查区域和外部使用者。若跳过这一步，第一行也会把 H 误列为输出。图中只记内部计算，参数和权重省略。

下面只返回 R。枚举区域和检查分区覆盖时也要用同一份活跃子图。这次需要覆盖四个节点，不能再要求哪个区域执行 T。对照 `HPR` 一行，写出一条产生环的原图路径。

## 用一次真实的 Pass 修改验证分析缓存

这部分需要 C++17、CMake 3.20+、Ninja 和 LLVM/MLIR 20.1.8 的开发构建。设置 `LLVM` 为包含 `lib/cmake/mlir` 的目录。

```sh
cmake -S . -B runs/cache -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build runs/cache -j2
runs/cache/cache
```

在 [cache.cpp](./cache.cpp) 中找 `setOperand`。函数从交付 `(R,P)` 改为 `(R,H)`，观察者数的是 H 占的**返回位置**。第二轮有意保留失效的缓存。对照[四次查询](./results/cache.txt)中的 `actual` 和 `constructions`，可以分清 IR 没改、缓存没改、缓存重新建立这几种情况。不要把第二轮的声明移植到实际优化中。

## 在 x86-64 上检查四列一组的循环

用 Linux x86-64、Python 3.10+ 和 GCC。随书记录为 GCC 11.4.0。脚本要求 `gcc` 可执行，并识别这一版英文诊断中的宽度限制。诊断不同请检查 `w3/diagnostic.txt` 和编译命令，先分清工具错误与候选不适用。只装载自己从这份源码生成的库。

```sh
python3 native.py --out runs/cpu
grep -nE 'mulps|addps|mulss|addss' runs/cpu/w4/kernel.s
sed -n '/^project_join:/,/size.*project_join/p' runs/cpu/w1/kernel.s
```

`--out` 选择一个新目录，保留汇编、诊断与共享库。省略该参数可使用临时目录。对照 [C 实现](./kernels.c)、[选择与调用](./native.py)、[标量汇编](./results/scalar.s.txt)、[四路汇编](./results/columns.s.txt)和[实际执行记录](./results/native.txt)。符号和寄存器分配可能变化。

先读 `N 2`。`w4` 的乘法仍然只有四个单列输出。再读 `N 5`，完整的四列组增加到两个，还剩两个单列。列组数来自函数返回值。各行的参数编号在本次计划内有效。`Q(0→1) PR(0,1→1)` 把末尾加法放在点积之后，0 是 H，1 先放 Q 再交付 R。

这里使用规模固定的小输入，乘积下标和计数均能用 C 的 `int` 表示。四种尺寸各试五份执行计划，每次与逐项舍入的结果对照并检查仍持有的早先输出。`QP limit 2` 是预期拒绝。计数没有包括宿主保留的旧结果和外部权重，更没有测量机器的内存流量、程序用时或硬件指令计数。

用 `python3 test_native.py` 可以核对两个容易忽略的条件。[这两项检查](./test_native.py)给宽度 3 的副本再加一个独立的编译错误，确认选择器停止，还输入 0.7 和 −0.6 检查参照程序在加法**之前**就把两个输入转为 `f32`。先用宿主的双精度相加再转一次，会得到另一个低位。

最后回到[新增输出与受限库](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/practice)。自行保存第一次决定的依据，再让另一个条件改变。
