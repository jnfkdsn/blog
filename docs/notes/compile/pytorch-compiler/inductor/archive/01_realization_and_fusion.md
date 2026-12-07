---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 5
title: GraphLowering 中的表达式与物化
updated: 2026-11-28
---

# GraphLowering 中的表达式与物化

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

[Post-grad](./post_grad.md) 交来一张 FX 图，图中的边说明一个算子使用谁的结果。GraphLowering 按依赖顺序访问节点：遇到张量输入就记录输入 buffer，遇到算子就按目标查找翻译规则。例如翻译逐元素加法时，规则建立一段“给定下标，怎样从两个输入算出这个位置的值”的计算。下一个算子读取这个值时，可以把加法接进自己的表达式，也可以读取一个独立计算的结果。到图出口，编译器已经登记待调度的计算及其输出，接下来由 Scheduler 建立节点依赖。[算子分派](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L1405) · [逐元素规则](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/lowering.py#L732)

GPU 上的一个中间值可能被好几处计算用到。以 `reuse5` 为例，五个输入逐元素相加得到 `a`，一个输出是 `sin(a)`，另一个输出把 `a` 按每行 1024 个元素求和。Lowering 可以在每个使用处展开加法，也可以把它登记为单独的计算，使消费者读取同一份结果。选择哪一种，会同时影响重复计算和中间读写。

<a id="scope"></a>

先看[表达式与物化](#materialization)，比较多一个消费者或多读一个输入时，交给调度器的计算怎样改变。再看[物化时机与重算成本](#cost)，用邻域求和估算提前保存一个中间值能省掉多少次非线性计算。

<div style="background: white; padding: 0.6rem; border-radius: 6px;">

![Lowering 形成计算节点，Scheduler 将兼容的节点合成组](../../images/inductor-two-stage-fusion.svg)

</div>

图的前半段是本章的选择。后半段由 [Scheduler](./scheduler.md) 接手，决定哪些节点能共同执行。两章共用 [U1 实验案例](../../../../../../examples/pytorch-compiler/inductor/u1/cases.py)与[参考产物](../reference_results.md)。

<a id="materialization"></a>

## 一、表达式与物化

### 1.1 内联与物化的选择

假设中间结果 `a` 后面还要参与其他计算。编译器有两种处理方法：**把计算 `a` 的表达式展开到使用它的地方，或者先算出 `a`，让后面的运算读取这个结果。**

第一种叫**内联**。Lowering 处理逐元素运算时，用表达式记录“给定下标 `i`，怎样计算 `a[i]`”。需要 `a[i]` 的运算可以直接接入这段表达式。例如，计算 `a[i] * z[i]` 时，可以把 `a[i]` 展开成 `relu(x[i] + y[i])`，组成一个完整的计算体。

第二种叫**物化**。Lowering 调用 `realize()`，把计算 `a` 的表达式放进一个具名的 `ComputedBuffer`，后面的运算改为读取这个 buffer。Lowering 在编译期记录这种安排，后续调度再确定哪些 buffer 需要保留，生成的程序在运行时准备存储并执行计算。

结果的用途和表达式的大小会触发不同的检查：

- **结果要返回给调用方，或传给要求实体张量的库函数。** 使用方需要拿到数据，编译器因此为结果安排 buffer。
- **中间结果被多个运算使用。** 编译器比较表达式的操作计数和读取数。在 GPU 上，逐元素加法等计算的操作计数大于 30，或不同读取数大于 4 时，复用检查会选择物化；两项都未超过阈值时，保留表达式供消费者内联。这两个数是实验所用 PyTorch 2.14.1 的默认配置。
- **表达式在连续内联中变得过大。** Lowering 还会检查累积的表达式大小和读取情况，通过 `realize_hint` 尝试把一部分计算保存下来。这项检查也会在只有一个消费者时发生。

这些选择是在权衡存储与重复计算的成本。假设 `a` 被两个独立执行的消费者各遍历一次：先保存 `a`，需要计算一次、写出一次，再读取两次；分别内联，则要读取两遍输入、计算两次。**加法便宜，重算可能比保存划算；输入较多或计算昂贵时，保存后复用可能更合适。**

操作计数和读取数是对成本的粗略估计。这项 GPU 复用判断只看数量，`tanh` 和 `add` 各计为一个操作，实际耗时的差别没有反映在计数中。后续 Scheduler 还会尝试合并消费者；合并后的计算可以共享临时值，从而进一步减少重复计算和中间读写。

### 1.2 返回值怎样影响物化

先看两个只相差返回值的程序。输入 `x/y/z` 是长度相同的 `float32` CUDA 张量：

```python
def chain(x, y, z):
    return torch.relu(x + y) * z

def observable(x, y, z):
    a = torch.relu(x + y)
    return a, a * z
```

Inductor 用 `Pointwise` 表示这类逐元素计算。它记录每个位置上的计算方法，用伪代码表示就是：

```python
def a_at(i):
    return relu(add(load(x, i), load(y, i)))

def result_at(i):
    return mul(a_at(i), load(z, i))
```

`a_at(i)` 描述怎样读取 `x[i]`、`y[i]`，相加后计算 ReLU。把它展开到 `result_at(i)`，就得到了 `relu(x[i] + y[i]) * z[i]`。因此，`chain` 可以在一个计算体里完成加法、ReLU 和乘法，最后写出乘法结果。

`observable` 还要返回 `a`。Lowering 为这份返回值建立单独的 `ComputedBuffer`，乘法通过读取它取得 `a`。两份程序的融合前 IR 因而形成了不同的节点：

| 程序 | 节点与含义 |
|---|---|
| `chain` | `op0`：计算 `relu(x+y)*z`，写最终结果 |
| `observable` | `op0`：计算 `a`，写 `buf0`；`op1`：读取 `buf0`，计算乘法并写 `buf1` |

多返回一个 `a`，就多了一份需要交给调用方的数据。这个要求使 `a` 从乘法中的一段表达式，变成了有独立输出的计算。

### 1.3 多个消费者：reuse3 与 reuse5

如果 `a` 只在函数内部使用，编译器就可以根据计算成本决定是否保存它。

下面两个案例中，每个输入都是长度 `N = 2**24` 的向量，占 64 MiB。`a.view(16384, 1024)` 把同一批元素按行组织，再对每行求和：

```python
def reuse3(x1, x2, x3):
    a = x1 + x2 + x3
    return a.sin(), a.view(16384, 1024).sum(1)

def reuse5(x1, x2, x3, x4, x5):
    a = x1 + x2 + x3 + x4 + x5
    return a.sin(), a.view(16384, 1024).sum(1)
```

两种程序都把 `a` 交给逐元素 `sin` 和行归约。差别在于计算一个 `a[i]` 要读取三个还是五个输入。

[reuse3 的融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse3/ir_pre_fusion.txt)包含两个节点：一个计算 `sin(a)`，一个计算行和。它们的计算体可以简写为：

```python
# 示意：reuse3 的两个调度节点
# op0，i 遍历 N 个元素
v = load(x1, i) + load(x2, i) + load(x3, i)
store(buf0, i, sin(v))

# op1，r 遍历 16384 行，j 是长度 1024 的归约维
i = r * 1024 + j
v = load(x1, i) + load(x2, i) + load(x3, i)
# 将 v 沿 j 归约，行和写入 buf1[r]
```

加法出现在两个计算体内。`buf0` 保存的是 `sin(a)`，`buf1` 保存的是行和，`a` 自身保持为可展开的表达式。

[reuse5 的融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/ir_pre_fusion.txt)则有三个节点：

```python
# 示意：reuse5 的三个调度节点
# op0
v = load(x1, i) + load(x2, i) + load(x3, i)
v = v + load(x4, i) + load(x5, i)
store(buf0, i, v)                  # buf0 对应 a

# op1
v = load(buf0, i)
store(buf1, i, sin(v))

# op2
v = load(buf0, r * 1024 + j)
# 将 v 沿 j 归约，行和写入 buf2[r]
```

`op0` 单独计算五个输入的和，结果记为 `buf0`。后面的 `sin` 和行归约都从 `buf0` 读取 `a`，各自的计算体中已经没有这段加法。三个输入和五个输入的区别，由此变成了 IR 中“各自展开加法”和“读取同一份加法结果”的区别。

### 1.4 源码中的物化判断

Inductor 在 Lowering 时就能从 FX 图中看到一个结果被哪些节点使用。`GraphLowering.run_node` 处理完一个节点后，把使用者数量传给 `mark_reuse`，由它决定是否保存这项计算：

```text
GraphLowering.run_node 处理一个 FX 节点
  → 得到该运算的 Inductor 表示 result
  → 查看这个 FX 节点的使用者
  → result.mark_reuse(users)
      → StorageBox.should_realize_on_reuse 作判断
      → 判断成立时，StorageBox.realize 建立 ComputedBuffer
```

这项判断最终在 `StorageBox` 中完成。`StorageBox` 保存着 `a` 当前的计算表示，`mark_reuse` 负责根据判断结果修改它。`torch/_inductor/ir.py` 中的实现如下：

```python
def mark_reuse(self, users: int, *, graph_reuse: bool = True) -> None:
    if self.should_realize_on_reuse(users, graph_reuse=graph_reuse):
        self.realize()
```

`should_realize_on_reuse` 返回 `True` 时，`mark_reuse` 就调用 `realize()`；返回 `False` 时，原来的表达式继续保留。

判断函数首先检查 `users > 1`，以及计算是否属于 `Pointwise` 或 `Reduction`。`reuse3` 和 `reuse5` 中的加法都是 `Pointwise`，使用者都是 `sin` 和行归约，因此会继续检查计算量。它们在 GPU 上执行，最终使用下面两条判断：

```python
# should_realize_on_reuse 中本例经过的分支摘录
if self.has_large_inner_fn():
    return True
return graph_reuse and self.num_reads() > config.realize_reads_threshold
```

`has_large_inner_fn()` 检查内部操作计数是否大于 30。两段加法都没有超过这个阈值，于是继续比较读取数。`graph_reuse` 在这次调用中取默认值 `True`，`realize_reads_threshold` 为 4，最后一行的结果便由 `num_reads() > 4` 决定：

| 中间表达式 | 不同读取数 | 是否超过 4 | Lowering 的结果 |
|---|---:|---|---|
| 三个输入相加 | 3 | 否 | 加法留在两个消费者的表达式里 |
| 五个输入相加 | 5 | 是 | 加法成为独立的 `ComputedBuffer` |

`num_reads()` 统计不同位置的读取。例如，表达式中两次出现 `load(x, i)`，公共子表达式消除（CSE）会将它们合并，计数为 1；`load(x, i)` 和 `load(x, i+1)` 读取不同位置，计数为 2。操作计数同样经过 CSE，除了加法等算术操作，还包括读取和保留下来的标量常量。

对五个输入相加的表达式，判断函数返回 `True`。随后 `realize()` 把这段加法放进 `ComputedBuffer`，为它登记名称，并将它加入待调度的操作。后面的 `sin` 和行归约通过这个名称读取结果。这就形成了上一节看到的三个节点。

### 1.5 练习：阈值与重复计算

在 [cases.py](../../../../../../examples/pytorch-compiler/inductor/u1/cases.py) 中准备以下两个案例，沿用 GPU 默认配置。先回答问题，再运行核对。

**四个输入相加。** 对照 `reuse3` 与四输入的 `reuse4`，保持 `sin` 和行归约两个消费者不变。融合前会有几个节点？加法出现在哪些节点中？

**相邻位置的指数相加。** 设 `x` 是长度 `N > 2` 的一维 `float32` CUDA 张量：

```python
def exp_slices(x):
    a = x.exp()
    return a[:-1] + a[1:]
```

先写出第 `i` 个输出的表达式，再判断：

1. `a` 有几个直接使用者？计算一个 `a[i]` 需要几处读取，是否会触发复用物化？
2. 如果将 `a` 内联，每个输出元素需要计算几次 `exp`？相邻输出之间是否重复计算了同一个值？

在 `CASES` 表中登记尚未注册的案例，输入生成器分别使用 `lambda: _vec(4)` 和 `lambda: _vec(1)`；任务字节统计可设为 `None`。在 blog 根目录使用 GPU Python 环境运行 [observe.py](../../../../../../examples/pytorch-compiler/inductor/u1/observe.py)：

```bash
python examples/pytorch-compiler/inductor/u1/observe.py reuse4 exp_slices
```

分别查看运行目录中两个案例的 `ir_pre_fusion.txt`，核对节点数量和计算体；再查看 `exp_slices/output_code.py`，确认每个输出元素对应几次 `exp`。

<a id="cost"></a>

## 二、物化时机与重算成本

### 2.1 重算与保存的成本

物化阈值决定表达式在哪里被保存，也影响同一项计算会重复多少次。例如，每个输出都需要邻近九个位置的非线性变换，相邻输出又共享其中大部分位置。编译器既可以把变换展开到每个使用处，也可以先保存整份变换结果，让后面的计算读取它。

| 做法 | 省下的工作 | 付出的成本 |
|---|---|---|
| 在使用处展开计算 | 中间张量的写入和读回；可能少一次 kernel 启动 | 为不同使用者反复读取输入、执行变换 |
| 先计算并保存结果 | 多个使用者共享同一次变换 | 中间张量的空间、写入和读取；可能增加启动 |

表达式越昂贵、复用次数越多，保存结果就越可能值得。GPU 复用判断使用的操作计数是一种粗略估计：`tanh` 和加法各计一次，执行耗时的差别没有进入这个数字。因此需要把生成代码中的计算量、读写量与实测时间结合起来比较。

### 2.2 九个偏移的两种计算方案

下面的程序对 `4096 × 4096` 的输入先作五轮逐元素变换，再计算每个 `3 × 3` 邻域的均值，得到 `4094 × 4094` 的输出：

```python
def tone_then_box3x3(img):
    a = img
    for _ in range(5):
        a = torch.tanh(a * 1.1 + 0.05)
    return (
        a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        + a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:]
        + a[2:, :-2] + a[2:, 1:-1] + a[2:, 2:]
    ) * (1.0 / 9.0)
```

把计算 `a` 的表达式展开到九个偏移后，每个输出都需要九组变换，每组有五次 `tanh`，合计 45 次。相邻输出会再次计算其中许多相同位置。

如果先保存完整的 `a`，每个输入位置只做五次 `tanh`。后面的邻域计算读取九个已经算好的值，完成求和与缩放。`tone_box3x3_realized` 使用相同函数，将操作数阈值降到 8：

```python
options={"realize_opcount_threshold": 8}
```

这个选项改变判断时使用的阈值，源码中的判断条件保持原样。`a` 被九个切片使用，完整变换的操作计数是 18，超过新阈值，于是在复用检查时被保存为独立节点。生成的两种程序分别为：

```text
默认阈值：
  kernel 1：对每个输出的九个邻域输入分别做五轮 tanh，再求均值

阈值改为 8：
  kernel 1：对每个输入做五轮 tanh，写入 a
  kernel 2：读取 a 的九个邻域值，求均值并写出
```

[默认代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/tone_box3x3_default/output_code.py)有 45 个 `libdevice.tanh` 表达式，[调整后的代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/tone_box3x3_realized/output_code.py)有 5 个。按有效输入、输出位置计算，两种方案分别需要 `45 × 4094²` 和 `5 × 4096²` 次 `tanh` 求值。保存 `a` 大幅减少了重复变换，同时增加了一份中间张量的读写。

### 2.3 默认规则与表达式切分

默认规则为何保留了这段昂贵的表达式？`OpCounterCSE` 按生成的操作计数，重复出现的相同表达式会先合并。一个位置的五轮变换包含：

| 操作 | 计数 |
|---|---:|
| 读取一个输入元素 | 1 |
| 常量 `1.1` 和 `0.05` | 2 |
| 五轮乘法、加法和 `tanh` | 15 |
| 合计 | 18 |

操作计数 18 小于默认阈值 30，读取数 1 也小于阈值 4。即使九个切片都要使用 `a`，复用检查仍将它保留为表达式。

这些表达式随后进入邻域加法。第一个偏移包含 18 次操作；再加入第二个偏移，要增加一次读取、十五次变换和一次加法，两个常量仍可共用，总计变为 `18 + 1 + 15 + 1 = 35`。

Lowering 对不断展开的表达式还有一次大小检查：

```text
GraphLowering.run_node
  → has_exceeded_max_reads：读取数 > 8，或操作计数 > 30
  → realize_hint：不同的非常量索引读取超过一项时，调用 realize()
```

`realize_hint` 使用的 `nontrivial_read_count` 统计索引会随循环变化的不同读取，例如 `img[i]` 和 `img[i+1]`。两项邻域相加时，操作数已达 35，也包含两个这样的读取，于是 Lowering 将这段部分和物化。后面的加法继续累积，并在类似位置切分。

这得到五个融合前节点，计算体分别包含 10、10、10、10、5 次 `tanh`。节点间传递的是同一输出位置的部分和，Scheduler 可以将它们重新合并：

```text
各偏移中的非线性变换
  → 随加法累积，被分到五个部分和节点
  → 部分和之间按同位置传值，合并为一个 kernel
  → kernel 中保留原来展开的 45 次 tanh
```

这里保存的是邻域加法的部分和，非线性变换已经在各偏移处重复展开；较早保存 `a`，才能让多个邻域共享变换结果。后续 Scheduler 合并部分和节点，省去了部分和的中间存储，展开的变换仍保留在计算体中。合并节点所需的读写条件将在[融合与读写依赖](./scheduler.md#第二节-纵向融合)中展开。

### 2.4 执行时间与读写成本

随文[运行报告](../../../../../../examples/pytorch-compiler/inductor/u1/results/report.json)保存了 RTX 4060 Laptop GPU、PyTorch 2.14.1+cu126、Triton 3.8.0 环境中的一轮测量：

| 配置 | 融合前节点数 | 运行的 kernel 数 | 编译后中位耗时 |
|---|---:|---:|---:|
| 默认物化阈值 | 5 | 1 | 4.823 ms |
| `realize_opcount_threshold=8` | 4 | 2 | 1.214 ms |

在这组输入上，保存 `a` 的方案约快 4.0 倍。生成代码显示它减少了重复的非线性计算；尽管多一次启动并增加了中间读写，总执行时间仍显著下降。寄存器占用、指令吞吐与缓存各自贡献多少，可以进一步用 profiler 和硬件计数器分析。

比较时首先看总耗时与加速比。U0 的任务有效带宽使用固定的输入、输出字节数除以时间，适合比较完成同一任务的速度。若要判断 DRAM 带宽利用率，则需要结合实际流量：中间张量会增加读写，重复读取可能被缓存满足，两种方案的实际流量因而不同。

变换的计算量也会影响结论。若将五轮 `tanh` 换成一次 `a = img * 1.1 + 0.05`，保存结果能省去的计算就少得多。它的操作计数为 5，在阈值 8 下仍会内联；要比较显式保存的方案，可以把阈值降到 4。此时新增的存储与启动成本，可能抵消省下的简单运算，需要重新测量。

### 2.5 练习：物化配置与执行时间

先比较已有的两种配置：

```bash
python examples/pytorch-compiler/inductor/u1/observe.py tone_box3x3_default tone_box3x3_realized
```

对比两份 `ir_pre_fusion.txt` 中各节点的计算体，再在 `output_code.py` 中找到 `tanh`、中间输出和 kernel 调用，并对照报告中的耗时：

1. 默认配置将哪些部分和切成独立节点？为什么这仍会重复计算 `a`？
2. 保存 `a` 的方案增加了哪份存储、减少了多少非线性求值？
3. 交替运行两种配置后，耗时差是否稳定？

再在 `cases.py` 添加一个只做一次线性变换、随后计算相同 `3 × 3` 均值的函数，分别注册默认配置和 `realize_opcount_threshold=4` 的案例。先预测是否保存 `a`、每个输出的线性变换是否会重复展开，再用 `observe.py` 运行这两个案例，核对生成代码与耗时。

在[练习文件](../../../../../../examples/pytorch-compiler/inductor/u1/exercises/u1_fusion_choices.py)中，`predict_stencil_lowering` 要预测给定变换轮数、邻域大小和阈值时的节点操作计数及最终 kernel 数。在 blog 根目录运行下面的命令，只检查本节的计数和预测结果。[横向融合策略](./scheduler.md#横向融合策略练习)可以稍后单独完成。

```bash
python examples/pytorch-compiler/inductor/u1/check_u1_exercise.py --part 1 \
  examples/pytorch-compiler/inductor/u1/exercises/u1_fusion_choices.py
```

<a id="further-study"></a>

视图、共享存储和外部算子对布局的要求，还会影响其他程序中的物化选择。[专题覆盖表](./previous_plan.md#coverage)列出这些进阶方向。接下来进入 [Scheduler 调度](./scheduler.md)，看已经登记的操作怎样形成依赖、融合组与执行顺序。

<a id="materials"></a>

## 文件与源码查阅

| 文件 | 用途 |
|---|---|
| [cases.py](../../../../../../examples/pytorch-compiler/inductor/u1/cases.py) | 输入程序、形状、配置与任务字节数 |
| [observe.py](../../../../../../examples/pytorch-compiler/inductor/u1/observe.py) | 数值对照、导出 IR、统计 kernel 并计时 |
| [参考结果页](../reference_results.md) | 各案例已保存的 FX、调度 IR、生成代码和来源 |
| [report.json](../../../../../../examples/pytorch-compiler/inductor/u1/results/report.json) | 随文引用的历史测量 |
| [练习文件](../../../../../../examples/pytorch-compiler/inductor/u1/exercises/u1_fusion_choices.py) | 本章使用其中的物化计数预测 |

各节命令从 blog 仓库根目录、已激活的 [GPU Python 环境](../reference_results.md#本地运行与结果保存)运行。新结果保存在 `examples/pytorch-compiler/inductor/u1/runs/`，选定的参考产物保存在 `results/`。

在 VS Code 中点击函数名可打开本地文件并定位到相应行；在博客网页中点击同一函数名可打开 [PyTorch 本章版本的源码](https://github.com/pytorch/pytorch/tree/5c4886908584029761b579af026dcfb627c84070/torch/_inductor)。本章实验使用 PyTorch `2.14.1+cu126`（commit `5c4886908584`）。

| 机制 | 源码位置 |
|---|---|
| 多消费者调用 | [`GraphLowering.run_node`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/graph.py#L2239) 调用 `mark_reuse` |
| 物化判断及动作 | [`StorageBox.should_realize_on_reuse`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10823)、[`StorageBox.mark_reuse`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10858)、[`StorageBox.realize`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10738) |
| 读取计数 | [`Loops.num_reads`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L1194)、[`OpCounterCSE.load`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ops_handler.py#L1133) |
| 表达式大小检查 | [`StorageBox.has_exceeded_max_reads`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10798)、[`StorageBox.realize_hint`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/ir.py#L10769) |

新检出 blog 仓库后，激活本章的 GPU Python 环境，从 blog 根目录运行一次即可启用本地源码跳转。脚本将当前安装的 `torch` 目录链接到与其 commit 对应的位置。

```bash
python scripts/link_pytorch_source.py
```

各案例的 `run_info.json` 记录版本、输入、选项与来源，性能表使用随文报告的历史测量。重新实验时，将生成代码和时间一起保存，便于比较程序变化与性能变化。
