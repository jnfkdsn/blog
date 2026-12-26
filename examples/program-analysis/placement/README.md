# 程序分析实验 · 表达式放置与循环优化

[从部分冗余读起](https://jnfkdsn.github.io/blog/book/courses/program-analysis/placement/checked.html) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/induction/practice.html) · [实验中心与下载](https://jnfkdsn.github.io/blog/book/labs/#program-analysis)

下载整份程序分析实验包，解压后在 `examples/program-analysis/placement` 下运行。保留同包的 `program-analysis/sparse` 和 `traditional`。主实验只用 Python 3.9 及以上标准库。先运行

```sh
python3 lab.py edges
```

每行 `(结果, 调用记录, 各视图的底层数组)` 是可观察行为。右边统计执行到的指令，包括刚刚失败的那条。`path` 是解释这份行为的路径，新增一个块并不自动意味着行为改变。见 [support.py](support.py) 和[解释器入口](../sparse/common.py)。

## 第 18 章　同一个加法能放在哪几条边

在[记录](results/edges.txt)中找 `siblings` 和 `partial`。两份程序分别来自 [scalar.toy](../../traditional/programs/scalar.toy) 和 [cases.toy](../sparse/cases.toy)。[complete](edges.py) 只在缺结果的前驱上补算。对比 `partial` 的 `complete` 和 `before`。两份 SSA 只调换 B2 的调用与加法。接着在 `critical` 中找 R_J，检查 J 的两个 φ 分别从哪条边读数。`both` 拿掉了拆边保护。

```sh
python3 lab.py lazy
python3 lab.py sparse
python3 live.py
```

[同一批图](sites.py)用 `x+1` 代表总能正常结束的表达式，限有符号 32 位的 `x < 2147483647`。赋值只会把 x 写成 0，计数器从 0 开始且仅在 `i<n` 时递增。其余指令不改 x，没有额外的失败或不返回调用。`graph` 的 prefix 是作者提供的透明指令序列，建图器只检查图的形状。不得给 prefix 随意塞入写入或可能失败的操作再沿用这份结论。每条通往合流的边都已拆开。循环演示用小的 n，解释器保留完整路径。

| 图 | 最值得核对的变化 |
|---|---|
| mixed | 最早点在 P，最晚点在 L。B 用 J 的结果，回边不再做这次加法。 |
| exit-use 和 zero-trip | 只差 W 是否要用。对照 H 的下安全性和 AH 的插入。 |
| bypass | J 可以绕过 U，不能替右路补。继续追到 Z。 |
| wait | J 没有真实输入，M 有。检查延迟到 JM 的依据。 |
| relay | 把 L 的使用移到 D，M 不再有直接真实输入。比较只处理第一处合流和继续传播。 |

[密集求解](lazy.py)的 [changes](results/lazy.txt) 按同步扫描的轮次分组。`early` 从空集标真，其他迭代从全集撤销。`first` 是 `early` 与 `down` 的交集。[稀疏求解](factored.py)的 [Phi 行](results/sparse.txt)对每条边列“先前的 Φ / 其后真实求值”。短横线表示缺失。这里只处理一个可能被重写的操作数，合流位置用真实求值和改写点的迭代支配边界近似。

两种算法都交出 `save` 和 `replace`。前者在节点入口计算并保存，后者改变真实使用的来源。`Plan.prepare` 先沿图搜索有无读取失效结果的路径，再生成普通块图并构造 SSA。`adds` 只统计本表达式的动态求值，不把循环计数器也算进来。对照相同输入的次数和事件，注意分清静态站点和实际执行。

[活跃性对照](live.py)对 `mixed` 重建四份 SSA。先读[记录](results/live.txt)的 P 与 L，把求值移过 P 中的调用。`out[P]` 是块出口的静态活跃集合，`across call` 是调用前后都活跃的名字。沿 `LJ -> J` 检查 φ 从左路读谁。下方三行则是分别执行三条路径的次数和调用记录。把 `earliest` 和 `latest` 对照，再用 `ssapre` 核对另一种构造方式。

在 `bypass` 的 `compare optimal / speculative` 两行，一种结构合法的补算把一条路径从 2 次降为 1 次，却让另一条路径从 0 次变成 1 次。在 `relay` 的 `compare propagated / direct only` 行，[direct_only](lab.py) 只给有直接真实输入的 J 放行。去掉传播后，U 前必须重算。两次对照都不改变事件，却能推翻有关求值次数的判断。

## 第 19 章　循环里哪一个定义真的能搬

```sh
python3 lab.py hoist
```

[循环分析与移动](hoist.py)处理教学编译器中的自然循环，一次指定一个循环头。先看 [two latches](results/hoist.txt) 的 Pre，查找初值和两个回边更新，观察 `x`、`small` 分两轮离开 B。然后对照 [ordered、access](loops.toy)，故障选项 `speculate` 允许把可能失败的检查提前。比较 n 为 0 和 1 的记录，此时没有修改数组。

最后的 `rotated` 已把首次进入测试放在循环外。`outside` 只记录整数。无写入时应能移动地址检查和读取。加入对另一视图的写入后，只有第一个地址检查可以移动。`alias` 忽略写入，观察第二个调用以及最终数组。这里使用固定寿命、无并发的普通视图。

## 第 20 章　在最后一次输出处停下来

```sh
python3 lab.py stride
python3 -m unittest test_placement
```

[变换器](strength.py)匹配 `stride` 和带提前退出的一种扩展，只支持单位正步长、正比例和非负偏移。保留原始首次检查和循环测试，不消除 i。[记录](results/stride.txt)只在故障版本的行为确有差异时打印该行。`first` 无条件初始化，`last` 在退出测试前递增，`stale` 让正常出口拿到更新前的 i。用 [回归测试](test_placement.py) 可复查支持范围和拒绝条件。

### 选做 · 真正改变寻址形式的是哪一步

Linux 上另需带 x86 后端的 LLVM 14。执行 `sh llvm.sh` 会重写本目录中对应的 LLVM 文本和汇编记录，若有自己的改动请先保留副本。已用 Ubuntu LLVM 14.0.0，目标 x86-64 generic。只编译，不需要运行目标程序。

1. 由 [kernel.ll](kernel.ll) 到 [lift.ll](results/lift.ll)，找外提的乘积。由 [SCEV](results/scev.txt) 核对地址步长与取回边的次数。
2. 用 `diff -u results/lift.ll results/reduced.ll` 检查[单独的 loop-reduce](results/reduced.ll)。再读 [llc 内部该步的前后 IR](results/backend.txt)。
3. 对比[三个元素](results/lift.s)和[两个元素](results/scale2.s)的寻址。脚本只把 `mul i64 %i, 3` 改成乘二。目标地址步长以字节计，汇编采用 AT&T 写法。此处没有做性能测试。

## 独立实践 · 有失败风险的变换

在自己的文件中导入 `support`。`examples()` 返回函数表和 SSA 表。自己的源程序也可用 `read_module`、`build_ssa` 处理。用 `verify(fn, ir)` 检查结构，用 `execute(ir, *args)` 对照行为、计数和路径。这个入口用于无需其他函数体的程序，支持记录标量的 `outside`。测试可能别名的数组时，以同一列表建立多个 `View`。不要用演示中的错误开关代替自己的候选。

[任务与交付说明](https://jnfkdsn.github.io/blog/book/courses/program-analysis/induction/practice.html)要求一次实际减少求值的变换和一个暴露错误放置的反例。公开测试只覆盖示范，不能据此判定个人变换正确。
