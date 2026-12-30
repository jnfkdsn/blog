---
title: MiniTensor · 从 SSA 使用关系到融合和 CPU 调度
description: 编译同一张图的五种策略，核对工作区现场、权重转换、四列累加和真实输出。
outline: [2, 3]
---

# MiniTensor · 从 SSA 使用关系到融合和 CPU 调度

[下载工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [张量语言](./TENSORS.md) · [独立优化实践](./practice/OPTIMIZATION.md) · [正课的实现选择](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/pipeline)

把 `return Y` 改成 `return C,Y`。乘法、偏置和激活三行都没动。某个优化原本能让整段计算只写一份中间数组，现在它必须让出一部分计算。再把权重打包，临时空间甚至会超过没有任何优化的时候。沿一次真实编译，看看每个决定怎样落到循环与分配。

## 先读一对相差一条返回边的程序

完整解压，以下第一条 Python 命令只使用 3.10+ 标准库。请保留断言。

```sh
cd examples/compiler-architecture/minitensor
python3 schedules.py
```

它解释七份已保存的源图，按同次生成的 `schedule.json` 计算临时数组字节数。它不调用机器代码。[本机重建记录](./results/schedules/allocations.txt)另列了不同策略下实际执行的分配。先对照 [one](./inputs/one.mlir) 和 [pair](./inputs/pair.mlir)。

| 接口 | 逐项实现 | 自动选择 | 强制尝试打包 |
|---|---:|---:|---:|
| 交付 $Y$ | 3 次，48 B | 1 次，16 B | 2 次，40 B |
| 交付 $C,Y$ | 3 次，48 B | 2 次，32 B | 3 次，56 B |

### 从使用关系得到边界

打开[单输出的报告](./results/schedules/one/schedule.json)。`value` 沿用源图编号，前三个参数为 0、1、2。乘积 3 和偏置结果 4 都是 `live_reads=1, returns=0`。因此在激活 5 的循环中，可以先按顺序算完一个点积，接着取这一列的偏置，最后激活并写入目的地。3、4 只需在一次迭代内部传递。对照[实际循环](./results/schedules/one/loops.mlir)，沿 `scf.yield` 出来的值找下一次 `arith.addf`。

切到[双输出报告](./results/schedules/pair/schedule.json)。3 仍有一次内部读取，还要返回一次。只写出 5 的实现无法交付完整的 3。[另一份循环](./results/schedules/pair/loops.mlir)先写出矩阵乘积，再把偏置和激活合进一个循环。两份临时矩阵都复制到各自的外部结果。这里保留了阶段一的结果复制约定。表中不计调用者提供的缓冲区。

[选择器](./lib/Schedule.cpp)在已经验证的单块 SSA 上从返回向前数边。两个操作数读同一个值算两次。不可达的纯计算没有可观察的副作用，当前数值模式也不观察浮点异常标志，可以略过。即使将要删掉，输入操作仍要先通过语言验证。

### 从候选得到一组有序区域

反向看每个尚未被合并的结果。遇到激活，先试吸收独占的偏置操作，再看偏置的左输入能否把乘法也带进来。已合并的原操作不再单独排进执行序列。把得到的区域反转，按各自末尾结果在源图中的顺序生成循环。

这个很小的规则为什么不用重新排拓扑序？每个被吸收的定义只有一条仍需执行的使用边，且不交给外部。把它推迟到消费者处，原来的输入都在消费者之前产生，也没有其他读者被留在前面等它。在下面的多结果行调度中，还会检查额外的结果是否只在末尾交付。每个保留的区域输出都写到单独的临时区，直到函数结束。这个论证依赖纯操作和当前存储政策。共享生产者、多结果区域和提前复用都需要重新分析。

## 按列加偏置的两种写法

现在固定只返回 $Y$，换掉偏置的写法。下面两个函数接收相同的 $X[2,3]$、$W[3,2]$ 和 $b[2]$。

```python
@mt.function
def layer(x, w, b):
    return mt.relu(mt.bias_add(x @ w, b))

@mt.function
def expanded(x, w, b):
    c = x @ w
    return mt.relu(c + mt.broadcast_in_dim(b, c.shape, [1]))
```

第二个函数的 `[1]` 把偏置的下标对应到结果的列号。于是两边在 $(i,j)$ 都先算完同一个点积，再加 `b[j]`，再取激活。没有把偏置移进归约。[第一组输入](./inputs/pair.json)算出的 $Y$ 都是 `[[4,0],[8,4]]`。

这里特意写出广播。若简写成 `c + b`，[构图器](./mt/ir.py)看到矩阵加一个长度与列数相等的向量，会直接生成 `mt.bias_add`。那样两次编译从一开始就拿到了同一种表示。

在[第一阶段的构建环境](./README.md#构建编译器并生成第一份制品)中，运行[两种写法的对照](./bias_forms.py)。`--out` 指定一个新目录，省略它就只打印结果。

```sh
python3 bias_forms.py \
  --tool runs/build/mt-opt \
  --out runs/bias
```

[原生调用记录](./results/schedules/bias.txt)给出每次调用的临时区申请。每张 $2\times2$ 的 `f32` 矩阵占 16 B。最后复制到调用者手里的那块数组另计。

| 源图 | `off` | `auto` |
|---|---:|---:|
| `bias_add` | 3 次，48 B | 1 次，16 B |
| 广播再加 | 4 次，64 B | 3 次，48 B |

逐项执行时，多出的 16 B 是铺满两行的偏置。自动优化后，这份数组消失了，两种写法的差距怎么反而**从一张矩阵扩大到了两张**？

从两个 `auto` 目录的 `schedule.json` 往回查。[保留偏置操作](./results/schedules/one/schedule.json)时，激活的直接输入来自 `BiasAddOp`，选择器记下 `product+post`，只存 $Y$。[展开以后](./results/schedules/expanded/source.mlir)，激活往前看到的却是 `AddOp`。[选择器](./lib/Schedule.cpp)没有把它和广播重新识别为列偏置，所以[这份报告](./results/schedules/expanded/schedule.json)中的 `matches` 为空。等处理加法时，另一条规则仍能把广播标为 `index`。

在[展开版循环](./results/schedules/expanded/loops.mlir)里找到 `memref.load %arg2[%arg8]`。这里直接按列读一维偏置。矩阵乘积、加法结果和激活结果却分别写到了 `%arg3`、`%arg4` 和 `%arg5`。多出的两张恰好是乘积与加法结果。两版点积都选了 `scalar`，差别在于进入调度之前识别出了多大的融合区域。

脚本用 13 组输入逐一对照源图解释器、成品库和同一份汇编重链的计数版。四条路径对每组输入交付的字节都相同。这说明当前匹配规则会让两种写法产生不同的工作区需求。这里没有测量速度。[第 10 章的假想库](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/planning/pipeline)恰好只认展开后的形式，换一套匹配规则，适合提前做的分解也会改变。

## 在三种乘法循环之间选择

[Schedule.h](./include/mt/Schedule.h)中的一个 `Root` 记住输出操作、融合进来的计算和乘法调度。报告的 `regions` 是执行顺序。`scratch` 按调用签名记录每一块临时区的形状。包括标量，`[]` 也占用一个浮点数。

[Lower.cpp](./lib/Lower.cpp)直接消费这份选择。[驱动](./mtc.py)用同一次 `mt-opt schedule` 产生的工作区列表生成 C 描述符。比较 `graph.json` 和 `schedule.json`，前者始终描述原程序，后者只属于这次实现。即使重跑原图解释器，也不会把优化器的融合决定当成参考答案。

### 一次打包让谁读得连续

对 $A[M,K]$、$W[K,N]$，逐项点积按 `W[k,j]` 访问，沿 $k$ 前进时步长为 $N$。打包版先完整写出 `P[j,k]=W[k,j]`，再读 `P[j,k]`。在[窄矩阵循环](./results/schedules/narrow/loops.mlir)里，找第一次从 `%arg1` 读、往 `%arg3` 写的两个下标，再查归约体对 `%arg3` 的读取。即使两张权重矩阵碰巧都是 $3\times3$，下标也已交换。

打包多占 $4KN$ 字节，每次调用都重做。若同一权重供多个乘法使用，这版也逐个乘法处理。没有复用跨调用的打包副本。`K=1` 或 `N=1` 时没有需要修正的跨行遍历。额外参数会超出内部 128 个描述符时，选择器也拒绝打包。

### 前端刚转置的权重，后端为什么又转回去

对第二阶段的 `nn.Linear(3,2)`，[导入适配器](./mt/export.py)拿到的是连续的 $[2,3]$ 权重。它为原生入口准备 $[3,2]$ 的右矩阵，`t().contiguous()` 在这组尺寸下复制 24 B。把批量从 2 换到 5，入口的权重格式不变，内核选择却会变化。

在配置了 PyTorch 2.7.1 CPU 的环境中，可单独重建[这两次真实调用](./results/schedules/linear.txt)。

```sh
python3 schedules.py --tool runs/build/mt-opt --linear
```

批量为 2 时，原生端选普通点积，只申请 16 B 结果暂存。批量为 5 时，原生端选打包，把 `W[k,j]` 转回 $[2,3]$，申请 24 B 打包与 40 B 结果暂存。探针看到两次申请共 64 B，前端的 24 B 在这个统计范围之外。

从整个系统看，原来的权重恰好已经按需要的方向排好。但当前入口只接受 $[3,2]$ 的逻辑右矩阵，直接把第一次转置删掉会造成[形状或内容错配](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/execution/abi)。若想让这两次搬运一起消失，还要让导入、绑定和内核选择共同认识一种新的布局约定。

### 四条独立的累加链

[七列的循环](./results/schedules/tail/loops.mlir)先对每组四列生成带四个 `iter_args` 的归约。同一行的 `A[i,k]` 读一次，分别和四个权重相乘。四个累加器各自按 $k$ 递增更新。剩下的三列进入另一个标量循环。$N<4$ 时没有整组，`tile` 退回标量。这里能确认的是 SCF 循环和复用关系，并未要求机器一定使用 SIMD 指令。

两种调度都保留独立的乘法、加法和最后的偏置，沿用 `--fp-contract=off`。[回归程序](./test_schedules.py)让错误的偏置初始化丢掉 1，也用 $1-(1+2^{-13})(1-2^{-13})$ 检查融合乘加留下的非零残差。

### 把偏好写成可推翻的估计

`auto` 使用一个局部估计。按每次乘法分摊，左操作数读取计 1，连续读权重计 1，跨步读暂计 2。普通点积在 $K,N>1$ 时得 3，退化时得 2，记为 $s$。打包每项权重多读写一次，分给 $M$ 行后得 $2+2/M$。四列一组的主体共读 1 个左值和 4 个相邻的右值。若 $N=4g+t$，尾列仍按普通点积计，因此估计为

$$
(5g+st)/N.
$$

在合法候选中只为严格更低的估计改变选择，依次考察标量、四列、打包。$M=2,N=2$ 时打包与标量持平。$M=5,N=3,K=3$ 时打包估计 2.4，自动选择它，临时空间却从仅融合的 60 B 增至 96 B。$M=2,N=7,K=3$ 时四列方案为 $(5+3\times3)/7=2$。

这些数只表达一项访存偏好，没有时间单位。尤其是复制时跨步写读的实际代价、寄存器压力、缓存及 CPU 生成的机器代码都可能改变排序。选择器也没有搜索全图最低成本。不应把自动选择当成实测最快。

## 广播不再占满一张矩阵

对照[中心化源程序](./results/schedules/center/source.mlir)，先用 `--opt fuse` 编译。求和、除法仍是单独的操作，行均值 4 仍要返回。两个只用一次的广播标成 `index`。读取时按相应的 `dims` 和长度为 1 的轴，直接从原张量找值。标量除数无需铺满两行，行均值也不必再铺满两列。分别少写一块 8 B 和一块 16 B 的临时区，所以 60 B 变成 36 B。

这条规则只在等形四则的直接输入上吸收一次广播。[分支程序](./results/schedules/branches/schedule.json)里同时存在完整融合、共享的激活值和按坐标读取的偏置。看一看哪个边界上的数组仍由两条分支共同读取。

## 从整张行和表到行内标量

`auto` 还能把计算位置前移到每一行内部。这里有一个重要的约束。一个元素的最终值取决于**整行**求和。不能把读一个元素、更新部分和、立刻减去当前均值写成一个循环。第一行 `[1,3]` 的第一个元素要减 2，必须先读过 3。

[真正生成的循环](./results/schedules/center/loops.mlir)在同一轮外层循环内完成下面的工作。

```text
取第 i 行
    从正零开始，按列递增累加整行
    用源图的除数做一次 FP32 除法，得到 q
    如需交付均值，保存 q 到第 i 行第 0 列
    重新读这一行的每个元素，减去 q 并写出
```

第二遍读取的是原行。这里没有把输入原位覆盖，也没假设除数总是宽度。求和、除法、减法的舍入点都保留。与 `fuse` 相比，跨行保存的求和数组消失，少用 8 B。查看[双输出决策](./results/schedules/center/schedule.json)，`emit_rows=true` 时仍写出均值列。工作区为一个标量常量 4 B、一列均值 8 B 和结果 16 B，共 28 B。若[只交付中心化结果](./results/schedules/center-only/schedule.json)，均值只需供当前行使用，工作区降到 20 B。

在 `matchRow` 中，求和与被减数必须来自同一个矩阵，沿轴 1 保留维，广播轴映射必须相符，除数来自标量广播。行和、除数的广播结果和行商的广播结果都只允许一次活跃使用，且不能另行返回。行商本身除这次广播外，还可以在函数末尾返回。若它还要参与另一段计算，当前规则就留给通用路径。单列构图时可能根本没有最后那次广播，因而也不会命中。这些都是这一种实现能识别的范围。

## 实际构建和检查

按[构建说明](./README.md)配置 Linux x86-64、LLVM/MLIR 20.1.8 和 `PATH`，重新构建默认 `mt-opt`。在前面的 MiniTensor 目录执行，输出目录应尚未存在。

```sh
python3 mtc.py inputs/pair.mlir --opt auto -o runs/pair-auto
python3 -S run.py runs/pair-auto/model.so inputs/pair.json --check runs/pair-auto/graph.json
python3 schedules.py --tool runs/build/mt-opt
python3 test_schedules.py --tool runs/build/mt-opt
```

默认 `--opt off` 保留第一阶段的逐项实现及其独立实践入口。`fuse` 启用不可达计算删除、融合和广播索引，乘法仍用标量。`tile` 与 `pack` 分别在此基础上优先尝试一种调度，不符合条件的乘法仍按标量计算。`auto` 才使用上面的比较。Python 与导入模型入口可传 `mt.compile(source, output=..., opt="auto")`。代码生成或链接出现意外错误时会报错，驱动不静默替换产物。

[重建脚本](./schedules.py)先用 `model.so` 实际执行，再把同一份 `kernel.s` 与[带计数的调用端](./runtime/probe.c)重链。两个版本都和源图解释结果对照。计数点只在本次 `mt_run_v1` 工作区的 `malloc` 调用处，记录成功申请的次数和请求字节。它不计外部数组、Python、对齐开销或驻留内存。由于这版集中分配、结束时统一释放，成功调用中这些临时区同时存在。以后若引入分时复用，就不能直接把总申请量当成峰值。

`schedules.py` 的 `--save 新目录` 可与 `--tool` 合用，保留七组自动选择的输入、图、报告和循环。

### 在自己的编译器上继续开发

第一阶段改过 `place` 的读者，可以先用自己的 `mt-opt` 分别编译同一张图的 `off` 和 `auto` 版本。两条路径共用前端生成的源图、方言验证、参考解释器和 `mt_run_v1` 调用约定。它们在[生成循环之前](./lib/Lower.cpp)分开。

- `off` 按源图每个操作准备一个临时参数，再调用 `place` 安排读写位置。构建时的 `MT_PRACTICE` 决定链接[默认实现](./lib/Placement.cpp)还是[第一阶段的实践实现](./practice/README.md)。用 `python3 check.py --tool runs/student/mt-opt --practice` 复查自己的修改。
- `fuse`、`tile`、`pack`、`auto` 都跳过 `place`。选择器可以把若干操作合成一个区域，也可能为打包新增临时区。用同一工具运行 `python3 test_schedules.py --tool runs/student/mt-opt`，单独检查这条路径。

以刚才保留的 `runs/bias/bias_add-auto` 为例。`schedule.json` 的 `scratch` 只剩一块结果暂存，`loops.mlir` 中也只留了一个临时参数。[适配器生成程序](./tools/binding.py)在 `binding.inc` 里用 `STEPS=1` 和 `specs` 表示这块空间的数量和形状，实际申请和释放发生在[宿主入口](./runtime/checked.c)。源图仍有三个操作，`STEPS` 在这里数的是临时区。

第二组检查即使全部通过，也没有执行你的 `place`。若要把以前的复用策略迁到调度路径，先在新的区域顺序上重新找最后一次读取，再检查循环和宿主是否同意每一块存储的用途。下一步可以[自己增加一种候选或改变一次决策](./practice/OPTIMIZATION.md)。
