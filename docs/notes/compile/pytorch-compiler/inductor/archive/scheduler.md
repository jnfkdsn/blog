---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 6
title: Scheduler 的调度与优化
updated: 2026-11-28
---

# Scheduler 的调度与优化

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

GraphLowering 已经确定了有哪些计算，也描述了每项计算怎样读写数据。Scheduler 接下来要决定两件事：哪些计算可以放在一起执行，各组按什么顺序执行。前一个选择影响中间值要不要写回、输入要读几遍，后一个选择影响同一时刻需要保留多少数据。

## 第一节 调度流程

```text
GraphLowering 登记的操作
    ↓ 把每项操作表示成调度节点，建立读写依赖
初始拓扑顺序                       ir_pre_fusion.txt
    ↓ 形成融合组，在依赖允许的范围内安排各组次序
有序的节点与融合组，带最后使用信息   ir_post_fusion.txt
    ↓ 交给后端生成计算，交给 wrapper 安排分配和调用
kernel 与调用代码                  output_code.py（GPU 实验）
```

### 从操作到依赖图

GraphLowering 登记的一项操作可能是一个逐元素计算、一次归约，或一次外部库调用。Scheduler 为每项操作建立相应的调度节点，记录它读哪些 buffer、写哪些 buffer。对逐元素计算，读写记录还能给出访问下标和该下标的范围。

如果节点 B 读取 A 写出的结果，就建立一条 `A → B` 的边。图输入在函数被调用时已经可用。一个节点如果只读取图输入，也没有其他顺序约束，就可以排在开头。有原地更新时，还要安排需要旧值的读取先于覆盖操作。依赖图因此记录了调度必须遵守的先后关系。[节点创建](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4726) · [依赖建图](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4774)

### 从依赖图到执行安排

按照依赖边排出一条可行顺序，叫作拓扑排序。若 B 和 C 都只依赖 A，`A → B → C` 和 `A → C → B` 都可行。在初次排序和死节点清理之后打印的 `ir_pre_fusion.txt` 里，`writes` 说明节点提供什么，`unmet_dependencies` 说明它还在等哪个节点的结果。此时即使各项计算分开执行，也知道谁先谁后。[初始排序与第一份快照](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4323)

接下来，Scheduler 在可共同执行的节点间尝试融合。合并成功后，组内保留各项计算体，对组外则由一个融合节点表示。接着它安排各组的执行顺序。仍有多种合法顺序时，可以比较哪一种让大 buffer 更早结束使用。最后，调度器从后往前记录每个 buffer 最后在哪里用到，并输出 `ir_post_fusion.txt`。[融合入口](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4366) · [重排入口](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4395) · [最后使用位置](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L9229)

### 调度和代码生成的交接

后端拿到排好顺序的节点。一个普通 GPU 融合组的计算体会一起参与 kernel 生成；外部算子可以交给库调用。生成 wrapper 时，有序的调用和最后使用信息让编译器能够安排输出空间，并在合适的时候回收中间存储。于是，想看计算被分成几组，可以读融合后的 IR；想看运行时具体启动什么、分配什么，可以读 `output_code.py`。这三份产物的生成方法见[实验与参考结果](../reference_results.md)。

调度器已经有了一份可以分开执行的节点列表。它先寻找两类融合机会：[生产者把中间值直接交给消费者](#第二节-纵向融合)，或[两个独立分支共用一次输入加载](#第三节-横向融合)。分组确定后，还可以[调整执行顺序，让大 buffer 的存活时间错开](#第四节-降低峰值显存的节点重排)。

## 第二节 纵向融合

一个节点产生中间张量，下一个节点读取它。让两个节点分开执行，生产者通常要把结果写入数组，消费者再从数组读回。**纵向融合把这两项有依赖的计算安排进同一个 kernel，让消费者在值算出来的地方接着用它。** GPU 少启动一次 kernel，也有机会省去中间张量的读写。

### 中间张量的去向

假设中间张量 `a` 有 N 个 float32 元素，消费者逐元素读取一次。两个 kernel 通过显存中的数组传值，程序要为 `a` 写出 `4N` 字节，再读回 `4N` 字节。如果所有使用者都能在组内取得这个值，数组的这两次访问都可以省下。若调用者还要拿到 `a`，或组外还有一个消费者，生产者就要保留写出，组内消费者仍可省掉自己的读回。这笔账计算的是程序中的数组访问量，实际经过 DRAM 的字节数还受缓存影响。

融合的难点在于**何时、在哪里能取得需要的值**。消费者读的位置要与生产者写的位置相容，组外输入必须能及时就绪，设备后端还要能用一套循环和分块运行两项计算。合并可能让更多临时值同时占用寄存器，因此一个可行的组合也有执行成本。

### 读写相遇的位置

`observable` 计算 `a = relu(x + y)`，返回 `a` 和 `a * z`。生产者在位置 `i` 算出的值，就是消费者做乘法需要的值。合并后，生成代码在同一次迭代里做三件事（下列为语义简写）。

```python
value = relu(x[i] + y[i])
a_out[i] = value
product_out[i] = value * z[i]
```

与分开执行相比，乘法省掉了对 `a[i]` 的读回，也少启动一次 kernel。因为调用者还要拿到 `a`，它的输出写入仍然保留。[observable 生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/observable/output_code.py)

换成 `stencil_observable`，先计算 `a = exp(x)`，再返回 `a` 和 `a[:-1] + a[1:]`。消费者在位置 `i` 需要两个值。融合前的 IR 把区别写得很清楚。

| 案例 | 生产者写什么 | 消费者读什么 |
|---|---|---|
| `observable` | `a[i]`，长度 N | `a[i]`，长度 N |
| `stencil_observable` | `a[i]`，长度 N | `a[i]` 和 `a[i+1]`，输出长度 N−1 |

同位置传值可以满足第一行。第二行还要获得相邻位置的值，需要另一种计算或数据交换安排。具体到这个版本的默认策略，第二行的访问模式得到的共享评分为零，日志记录 `cannot fuse op0 with op1: no shared data`，最终保留两个 kernel。日志里的 “shared” 指评分规则匹配到的访问，两项计算在程序中仍有生产和消费关系。[两项读取的 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/stencil_observable/ir_pre_fusion.txt) · [拒绝日志所在报告](../../../../../../examples/pytorch-compiler/inductor/u1/results/report.json) · [评分为零的筛选分支](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L628)

### 源码怎样检查依赖

调度器用 `MemoryDep` 记录一次访问。下面三项摘自 `stencil_observable` 的融合前 IR。第一项是生产者的写入，后两项是消费者等待的读取。[实际 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/stencil_observable/ir_pre_fusion.txt)

```text
MemoryDep('buf0', d0,     {d0: 16777216})
MemoryDep('buf0', d0,     {d0: 16777215})
MemoryDep('buf0', d0 + 1, {d0: 16777215})
```

三项访问同一个 `buf0`。第二个字段给出元素下标，最后一个字段给出迭代变量的长度。消费者的 `d0` 从 0 到 16,777,214，每次需要当前位置和右邻位置。作对照，`observable` 里乘法的读取与生产者的写入都是 `MemoryDep('buf0', d0, {d0: 16777216})`，同一迭代产生的值可以直接传给乘法。[同位置案例的 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/observable/ir_pre_fusion.txt)

上一小节的错位案例在共享评分处已被筛掉。对于通过筛选的候选，`can_fuse_vertical` 按 buffer 名称收集消费者的读取，调用 `fusable_read_and_write` 检查生产者的写入能否满足它。常规路径比较下标和迭代范围，也检查写操作是否需要同步。匹配成功的读取从待处理集合移除，最后才进行下面的判断。[读写匹配](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8614) · [匹配结果的使用](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8499)

```python
if remaining_deps & node1_buf_names:
    why("memory deps did not match")
    return False
```

若剩余读取仍指向生产者的输出，说明合并后组内有一个值无法按需交给消费者。来自组外的依赖也要能排在组前。设 `A → B → C`，且 `C` 还直接读取 `A`。若只合并 `A` 和 `C`，组外的 `B` 既要排在组后取 `A`，又要排在组前供给 `C`，无法安排。数据顺序成立后，设备后端还会检查迭代范围和分块。行归约就需要一种能让同一行的各列共同参与的执行方式。[调度器与后端检查的调用位置](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8427)

### 一次合并怎样影响下一对候选

合并会改变下一次选择。在 `reuse5` 中，`op0` 计算五输入之和，`op1` 取正弦，`op2` 求行和。假设先把 `op0` 与 `op1` 合并，独立的 `op2` 仍要读 `buf0`，新组必须把加法结果留给它。若 `op2` 也能加入组中，这个数组才可以完全省去。在融合后 IR 中，三个节点已合为一组。生成的 kernel 把同一份加法结果交给正弦与行归约，只写出这两项结果。[reuse5 融合组](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/ir_post_fusion.txt) · [reuse5 生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/output_code.py)

Inductor 用节点类型、预计省下的内存访问和原顺序中的距离等信息给候选排序，再尝试合并。每次合并都用新组代表原来的节点，后面的候选要按当前的组重新检查。`fuse_nodes` 可以做多轮，当普通融合一轮内没有减少节点时便结束这部分搜索。[候选优先级](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L730) · [一轮融合](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L6484)

### 归约结果何时可用

逐元素乘法拿到一个值就能继续，Softmax 的除法却要等整行的指数和。以形状为 `[16384, 1024]` 的逐行 Softmax 为例。图级改写已经把行最大值和指数和表达成一次在线归约的两个结果。融合前的两个归约节点分别取其中一个，最后一个逐元素节点读取两个统计量。三个节点合为一组后，后端需要先得到行最大值，再求指数和，最后才能做除法。[改写后的 FX](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/fx_graph_transformed.py) · [融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/ir_pre_fusion.txt) · [融合后 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/ir_post_fusion.txt)

为什么这一组能交给同一个 GPU 程序？两个归约节点都处理 16,384 行，每行归约 1024 个位置。逐元素节点的 16,777,216 个位置又恰好对应这些行和列。后端检查范围与分块是否兼容，并按归约结果何时就绪安排组内顺序。这份生成代码在一个程序实例内覆盖整行。沿 kernel 里的四个值就能读出计算顺序。[后端融合检查](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/simd.py#L2062) · [组内调度](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/codegen/simd.py#L2247) · [生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/softmax_manual/output_code.py)

```text
tmp0  读入行数据
tmp5  对行求最大值，供减法使用
tmp10 对 exp(x - max) 沿行求和，供除法使用
tmp13 归一化后的值，写回输出
```

行长改变后，后端怎样决定一次读完整行还是分轮归约，见[行归约代码生成](./02_reduction_codegen.md)。另一组行归约与消费者的对照是 [RMSNorm](../../../../../../examples/pytorch-compiler/inductor/u1/results/rmsnorm_manual/output_code.py)，行统计量留在 kernel 里供最终缩放使用。

### 纵向融合练习

1. 用 [reuse5 融合前 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/reuse5/ir_pre_fusion.txt) 画出三个节点的依赖边。假设只合并加法与正弦，哪个节点还要读取加法结果？再对照实际的融合后 IR，判断什么条件改变了。
2. 在 [cases.py](../../../../../../examples/pytorch-compiler/inductor/u1/cases.py) 复制 `stencil_observable` 为 `scale_observable`，保留返回的 `a`，把另一个输出改为 `a * 2`。沿用原输入生成器注册新案例，任务字节统计设为 `None`。预测两个案例能省去哪次读写，再在 blog 根目录运行 `python examples/pytorch-compiler/inductor/u1/observe.py stencil_observable scale_observable`，对照两份 `ir_post_fusion.txt` 和 `output_code.py`。

## 第三节 横向融合

两个计算可以彼此独立，却都需要同一份输入。分开生成 kernel 时，每条分支各自启动、各自加载输入。**横向融合把两条分支放进同一个 kernel；当它们在同一次迭代中读取同一位置时，一次加载就能供两条分支使用。** 两条分支的输出各自保留。

### 一次加载能服务多少计算

纵向融合追踪的是生产者交给消费者的中间结果。横向融合看的是两条分支的读取集合有多大交集。如果都要遍历同一个大数组，就有机会省掉一遍输入读取。如果只共享一个很小的广播向量，大部分访存仍是各分支独有的输入和输出，收益更多来自少启动一个 kernel。

独立的节点也有各自的前置条件。两路计算合并后，都要等组外输入准备好，还要能按兼容的迭代范围一起执行。合并会增加同时活跃的临时值，把原来相距很远的节点拉到一处也可能延长某个输入的存活时间。是否值得合并，取决于这些额外成本与能省下的读取和启动。

### 共享整份输入与共享广播向量

下面是配套检查器的两组输入程序。第一组的 `x`、`y` 各有 2²⁴ 个 float32 元素，两条分支都读它们。第二组的 `x1`、`x2` 形状都是 `[16384, 1024]`，只有 `bias` 共用。

```python
def high_share_horizontal(x, y):
    return torch.sin(x + y), torch.cos(x - y)

def tiny_bias_horizontal(x1, x2, bias):
    return torch.sin(x1 + bias), torch.cos(x2 + bias)
```

在第一组的元素位置 `i`，载入一次 `x[i]` 和 `y[i]` 就能同时算加法和减法。两路共享的不同输入元素共占 128 MiB。在第二组的位置 `(i, j)`，可以共用的只有 `bias[j]`。即使输出有 16384 行，广播向量仍只有 1024 个不同的地址，共 4 KiB。各自的 64 MiB 矩阵还要分别读入，两个输出也要分别写出。4 KiB 描述共享地址覆盖的数据量，缓存命中和线程块的重复加载会影响实测流量。

### 默认策略如何筛选分支

调度器先按共同使用的 buffer 找节点对，再对齐索引和访问范围，估计共享字节数。对普通逐元素分支，`InductorChoices.can_fuse_horizontal` 会比较这个估计与阈值，也会检查两个节点在原图中的距离。课程版本的默认阈值为 10 字节，所以 4 KiB 的广播输入也能通过共享量这一项判断。[候选收集](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L6921) · [共享评分](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8901) · [横向策略](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L708) · [默认阈值](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/config.py#L996)

绝对门槛回答的是“两条分支至少能共享多少数据”。另一种可验证的策略是看比例：用共享字节数除以两节点中较小的读写量。对小 bias，即便只把一条分支的矩阵读入与结果写出算入分母，也已有 128 MiB，4 KiB 占比远小于 1%；对第一组，共享输入占一条分支大部分读写。这个比例会偏向保留共享大输入的融合，也可能错过靠减少启动获益的小 kernel。

### 横向融合策略练习

在[练习文件](../../../../../../examples/pytorch-compiler/inductor/u1/exercises/u1_fusion_choices.py)的 `SelectiveHorizontalChoices` 中保留默认筛选，再加一项条件：共享字节数至少达到两个节点中较小读写量的 5%。用 `scheduler.dep_size_hint(dep, count_bytes=True)` 估计依赖大小。5% 是本练习选用的阈值。

预测两种情况会有几个 kernel：上面的 `high_share_horizontal` 和 `tiny_bias_horizontal`。在 blog 根目录用 GPU 环境单独检查这项策略：

```bash
python examples/pytorch-compiler/inductor/u1/check_u1_exercise.py --part 2 \
  examples/pytorch-compiler/inductor/u1/exercises/u1_fusion_choices.py
```

检查器分别编译默认策略与新策略，检查数值和 kernel 数，并打印耗时。若少融合一次但耗时接近，结合两分支独有的读写量解释这个结果。纵向融合作为对照，用来确认改动只影响选中的横向分支。[检查器](../../../../../../examples/pytorch-compiler/inductor/u1/check_u1_exercise.py)

## 第四节 降低峰值显存的节点重排

融合决定了哪些计算一起执行。组和组之间往往还留有几种合法顺序，选哪个会影响临时存储的峰值。**一个中间 buffer 从产生到最后一次读取之间都要保留。先执行它的最后一个消费者，再开始另一个需要大块存储的计算，两块数据的存活时间就可以错开。**

### 从合法顺序估算峰值

固定已经形成的计算节点与融合组，只在依赖允许的节点之间交换顺序。对一种候选顺序，从头往后跟踪：节点产生一个结果时记入其大小，最后一次使用结束后将它移出活跃集合，图输出保留到返回。执行过程中活跃 buffer 总字节数的最大值，就是要压低的峰值。估算需要考虑运算当时输入和新输出可能同时占用空间。选择目标是容纳这些数据所需的内存，运行时间还会受执行顺序对缓存等因素的影响。

### 两条独立分支的存活时间

设两条独立分支各自产生一块 100 MiB 的临时矩阵 `A`、`B`，各有一个求和节点作最后一次读取，最终只返回两个标量。固定这四个节点，只统计两块临时矩阵，按最后一次使用后即可回收来推算。

| 合法的执行顺序 | 同时需要保留什么 | 临时矩阵的峰值 |
|---|---|---:|
| 生成 A → 生成 B → 求和 A → 求和 B | 生成 B 时，A 还在等自己的求和 | 200 MiB |
| 生成 A → 求和 A → 生成 B → 求和 B | 生成 B 时，A 已经用完 | 100 MiB |

两种顺序计算了完全相同的值。提前执行 A 的最后一个消费者，使两块临时矩阵的存活时间错开。若函数还要返回 A，就必须把它保留到函数出口，这项节省也会随之消失。

### 候选顺序如何比较

Inductor 的 `reorder_for_peak_memory` 把原顺序列为候选，另外试几种拓扑排序，针对每种顺序估计各时刻仍然存活的 buffer 总字节数，选取预计峰值最低的一种。确定顺序后，`compute_last_usage` 从图输出开始倒着走，标出每个 buffer 最后在哪个节点用到。包装代码生成时可以据此释放或复用存储。[比较候选顺序](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/memory.py#L1016) · [记录最后一次使用](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L9229)

这是一项启发式搜索。原顺序也参加比较，所以新的拓扑顺序只有在估计值更小时才需要取代原顺序。运行时究竟能复用哪块存储，还取决于后续分配安排。

### 实验：读取编译器的峰值估计

这个决策也可以在 CPU 上观察。下面用两次矩阵乘产生临时矩阵，两个求和分别消费它们。把下面的程序存成 `sums.py`。用 `TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python sums.py` 启动新进程，空缓存会让这次编译重新经过调度器。

```python
import logging
import torch

log = logging.getLogger("torch._inductor.memory")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
log.propagate = False

def sums(x, w1, w2):
    a = x @ w1
    b = x @ w2
    return a.sum(), b.sum()

torch.manual_seed(0)
inputs = [torch.randn(64, 64) for _ in range(3)]
with torch.no_grad():
    for locality in (True, False):
        torch._dynamo.reset()
        print(f"reorder_for_locality={locality}", flush=True)
        compiled = torch.compile(sums, options={"reorder_for_locality": locality})
        torch.testing.assert_close(compiled(*inputs), sums(*inputs), atol=1e-3, rtol=2e-5)
```

两轮只改变更早的 [post-grad 局部性重排](./post_grad.md)，Scheduler 的峰值优化都开启。固定版本的 CPU 实验得到以下结果。Baseline 是进入 `reorder_for_peak_memory` 时的节点顺序；各列是编译器估算的字节数。

| FX 局部性重排 | Baseline | lpmf | bfs | dfs | 最终选择 |
|---|---:|---:|---:|---:|---|
| 开启（默认） | 16,392 | 16,392 | 32,772 | 32,772 | 保留 Baseline |
| 关闭 | 32,772 | 16,392 | 32,772 | 32,772 | 采用 lpmf |

为什么 Python 先写两次矩阵乘，第一轮 Baseline 却只需约一块矩阵？在这次编译中，FX 阶段已经把每次求和排在对应矩阵乘之后。记录第一次 Scheduler 拓扑排序的输入和输出，两者都是“产生 A → 求和 A → 产生 B → 求和 B”。第二轮关闭前面的局部性重排，进入峰值优化的顺序才是“产生 A → 产生 B → 求和 A → 求和 B”。这时 lpmf 把 A 的求和提前，确实改变了执行顺序。两次运行都通过了与 eager 的数值比较。[FX 局部性重排实现](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L888) · [调度器比较候选](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/memory.py#L1016)

每块矩阵占 16,384 字节，输出标量也会占空间。这组数字量化了调度候选的差异，设备分配器实际占用的内存需在运行时测量。再改变上面的手算条件：现在 B 必须读取 A，而且 B 写入独立的输出空间，仍然只返回两个和。列出合法顺序，找出两块矩阵必须同时存活的那一步。

沿编译流程继续，下一步是[行归约代码生成](./02_reduction_codegen.md)。下面两节选读进一步讨论融合中的循环安排：[转置读写如何对齐](#第五节-使读写对齐的循环重排)，以及[行归约和列归约如何共用一块输入](#第六节-不同方向的归约融合)。

## 第五节 使读写对齐的循环重排

有时两个节点通过同一矩阵传值，写入和读取却用不同顺序遍历行列。若只是迭代维的次序不同，调度器可以**置换一个计算体的循环轴，让同一次迭代产生并消费同一个元素**。重排改变访问的先后，保留每个输出位置对应的输入、运算与写入地址。

### 重排为什么有助于融合

两个逐元素节点共同执行，需要一个两边都能使用的迭代坐标。调度器可以检查共同 buffer 的访问步长与维度，尝试为其中一个节点换一套循环顺序，再计算读写依赖。若两边对同一元素的读写能对应起来，就有机会省去消费者的读回和一次启动。

换序有两个代价：有些依赖要求固定的执行次序，限制了可交换的循环；对一种输入更顺手的遍历，也可能让另一个输出按大步长写入。前者决定变换是否合法，后者影响生成的 kernel 能否更快。

### 用两个坐标描述一次转置

`transpose_consumer` 的输入是 `4096 × 4096` 方阵：

```python
def transpose_consumer(x):
    a = x.exp()
    return a, a.t().contiguous() + 1.0
```

将第二个返回值记为 `b`，用顺序循环表示两个 kernel 各自要完成的计算，`N = 4096`：

```python
# 计算关系示意
# kernel 1：计算 a
for i in range(N):
    for j in range(N):
        a[i, j] = exp(x[i, j])

# kernel 2：转置读取 a，写入连续布局的 b
for u in range(N):
    for v in range(N):
        b[u, v] = a[v, u] + 1.0
```

生产者算出 `a[1, 2]` 时，消费者需要把它加一后写到 `b[2, 1]`。两边可以共同执行，只是描述这项工作的坐标不同：生产者使用 `(i, j)`，消费者使用 `(u, v) = (j, i)`。

将消费者也按生产者的坐标遍历，它的计算就变成：

```python
for i in range(N):
    for j in range(N):
        b[j, i] = a[i, j] + 1.0
```

每个 `b` 元素仍写入原来的结果，消费者的执行顺序发生了变化。现在两边都在当前位置使用 `a[i, j]`，可以合并成：

```python
# 一个 kernel 的计算关系示意
for i in range(N):
    for j in range(N):
        value = exp(x[i, j])
        a[i, j] = value
        b[j, i] = value + 1.0
```

在这个案例中，重排使融合成为可能，省去了消费者从 `a` 读回数据的过程，并减少一次 kernel 启动。`a` 和 `b` 都要返回，两个输出的写入继续保留。`b` 的写入仍对应转置后的地址，GPU 分块和线程布局需要处理这种访问方式。

### 源码与同输入对照

Scheduler 从读写依赖中寻找这种对应关系。[`_try_reorder_loops_for_candidates`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L7514)比较共同 buffer 的访问；[`reorder_loops_by_dep_pair`](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L2490)尝试重新排列逐元素节点的循环，并更新依赖。读取和写入匹配后，候选再接受融合检查。

已有[生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/transpose_consumer/output_code.py)中的核心计算如下。`y0`、`x1` 对应源矩阵的行、列：

```python
tmp0 = tl.load(in_ptr0 + (x1 + 4096*y0), None)
tmp1 = libdevice.exp(tmp0)
tmp2 = tl.full([1, 1], 1.0, tl.float32)
tmp3 = tmp1 + tmp2
tl.store(out_ptr0 + (x1 + 4096*y0), tmp1, None)
tl.store(out_ptr1 + (y0 + 4096*x1), tmp3, None)
```

输入读取一次，`exp` 结果写入 `a`，加一后写入 `b` 的转置位置。这就是循环坐标对齐之后，融合落实到生成代码的效果。

`transpose_no_reorder` 使用相同输入程序，关闭 `loop_ordering_after_fusion` 后，参考产物保留两个 kernel。在 RTX 4060 Laptop GPU 上，对两种配置交替测量六轮，开启重排的中位耗时为 **0.932 ms**，关闭时为 **1.361 ms**。这组输入上，少一次中间读回和一次启动的方案整体更快。耗时给出两种实现的总差异，各项因素的贡献还需要访存与执行计数器来区分。[测量口径与归档记录](../reference_results.md#转置的交替测量)

运行两种配置，比较生成代码中的输入读取、两个输出写入和耗时：

```bash
python examples/pytorch-compiler/inductor/u1/observe.py transpose_consumer transpose_no_reorder
```

对照两个 kernel 的输出地址。固定 `y0`、让 `x1` 连续增加时，哪个输出连续写入？如果保留这条重排规则，评估其收益还应比较哪些数据？

## 第六节 不同方向的归约融合

对同一个矩阵按行和按列归约，两项计算都要遍历整张矩阵。**如果一个程序实例加载的数据块能同时推进两项归约，就可以用一次输入加载做两份工作。** 难点在于，两种归约方向不同，同一块数据对一种结果可能已经完整，对另一种结果却只够算出部分和。

### 一块数据怎样参加两个方向的归约

让每个实例处理一组完整的行。块覆盖了这些行的所有列，因此能就地求出每一行的最终结果。对任何一列，这个块只覆盖部分行，因此只能贡献一个部分和。编译器可以把各块的列部分和写入工作区，再进行一次较小的汇总。

比较两种安排时，分开执行要遍历两次原始矩阵，合并后输入可以遍历一次，但多出部分和的写入、读取和汇总。工作区越小，省下的输入读取越容易抵过部分和的额外读写。分块还要给 GPU 留出足够多可以并行执行的工作。

### 源码怎样选择这种组合

`MixOrderReduction.can_fuse` 检查两个节点是否互相独立、是否有共同读取、归约的迭代方向是否匹配这种组织，还要确认后端支持它。课程版本的常规筛选也考察行列数和数据规模。矩阵很小时两次读取可能命中缓存，合并后写出部分和的成本就更显眼。两次归约若有先后依赖，则需要先满足生产者与消费者的关系。[混合归约的选择条件](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L357)

### 从输入块追到最终列和

```python
def col_and_row_sums(x):
    return x.sum(0), x.sum(1)
```

输入 `x` 的形状是 `[16384, 1024]`。列和 `cols[j]` 要累加第 `j` 列的 16384 个元素，行和 `rows[i]` 要累加第 `i` 行的 1024 个元素。分开计算时，每个元素分别参与一次列归约和一次行归约，两条路径各自读取完整的 `x`。

优化后的主 kernel 每次处理若干完整行。加载一块数据之后，沿列方向求和，得到这几行的最终行和；沿行方向求和，得到各列在这一块中的部分和。生成代码中的关键关系可写成：

```python
# 块内计算示意：tile 覆盖若干行和全部 1024 列
tile = load_input_tile(x)
row_results = tl.sum(tile, 1)      # 每行已经包含全部列
column_parts = tl.sum(tile, 0)    # 每列目前只包含这几行
```

`tile` 同时用于两次求和，共享了输入加载。行和已经完整，可以直接写出；列和还缺其他行块的贡献，需要保存部分和，最后再汇总：

```text
x 的各个行块
    ↓ 每块加载后同时计算
    ├─ 行和 → 直接写入 rows
    └─ 列部分和 → workspace → 跨行块求和 → cols
```

在这组[生成代码](../../../../../../examples/pytorch-compiler/inductor/u1/results/col_and_row_sums/output_code.py)中，一个程序实例负责 64 行，16384 行分为 256 组。主 kernel 写出最终行和，以及形状为 `[256, 1024]` 的列部分和。包装代码随后执行：

```python
# 包装代码中最终汇总的含义
cols = workspace.view(256, 1024).sum(dim=0)
```

因此，完整输入由共同的计算过程读取，后续列归约只需读取较小的部分和。代价是保存和读取这份 workspace，以及安排后续汇总。参考运行记录了一个生成的 Triton kernel 和一个用于汇总的 ATen 归约 kernel。

Scheduler 将这类组合记为 `FusedMixOrderReductions`。在[融合后 IR](../../../../../../examples/pytorch-compiler/inductor/u1/results/col_and_row_sums/ir_post_fusion.txt)中，它包含行归约和列部分归约，最终列汇总仍在融合组之外；最终 workspace 的形状由后端生成方案确定。

```bash
python examples/pytorch-compiler/inductor/u1/observe.py col_and_row_sums
```

对照生成代码，找到同一份 `tmp0` 如何用于两个方向的 `tl.sum`，再在包装代码中找到 workspace 的最终汇总。

输入有 16384 × 1024 个 float32 元素，部分和有 256 × 1024 个元素。算出各自的字节数，再估算少遍历一次输入与读写一次工作区各涉及多少字节。如果每块只负责很少几行，这笔账会怎样变化？
