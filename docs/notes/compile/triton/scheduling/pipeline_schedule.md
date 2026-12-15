---
order: 40
title: 软件流水的依赖与阶段调度
---

# 软件流水的依赖与阶段调度

多缓冲提供了保存未来输入的位置，调度器还要决定提前哪些操作、提前多少轮。一次普通矩阵循环依次执行地址计算、global load、矩阵乘。load 发出后，当前线程可能等待数据；如果能把未来迭代的 load 提到前面，就有机会用当前迭代的计算覆盖等待。

Triton 在构造缓冲区之前，先给原循环中的操作附上一份**流水阶段安排**。它根据 use-def 关系找到加载链，为选中的 load 分配相对延迟，再把 load、依赖它的计算以及地址生成放到相容的位置。输出仍是原循环，额外的 `stage/cluster` 属性交给后面的缓冲构造与展开器。

## 1. 调度操作之间的距离

### 1.1 同轮数据依赖与跨轮递推

对矩阵循环，A/B 的第 t 块 load 必须先于第 t 次 dot 完成；dot 又使用前一轮的累加器。两条依赖分别是：

```text
load_A(t), load_B(t) → dot(t)
                        ↓
                     dot(t+1)
```

第一条连接同一原始迭代中的生产与消费，第二条连接相邻迭代的状态。流水提前加载，但累加顺序仍沿 `dot(0) → dot(1) → dot(2)` 前进。

同一个展开后的循环体可以同时包含 `dot(t)` 与 `load(t+2)`。它们原来属于不同迭代，现在借助两份存储和跨轮值传递共存。这正是[多缓冲](../memory/buffering.md)里两槽输入的来源。

### 1.2 递推与资源给出的吞吐下界

把不同迭代重叠起来，仍然需要尊重每条依赖。经典软件流水模型用 **II（initiation interval）**表示相邻原始迭代的发起间隔。设操作 u 在一轮内的相对时刻为 `τ(u)`，它经过延迟 L 后将结果交给第 d 轮之后的 v，则：

```text
τ(v) − τ(u) + d × II ≥ L
```

同轮加载到使用的 d=0，可以通过提前生产拉开距离。沿一个循环携带依赖环把不等式相加，所有相对时刻抵消，得到 `II ≥ 环上延迟之和 / 跨迭代距离之和`。各递推环给出的最大下界称为 **RecMII**。例如只有一条串行累加链时，准备更多输入仍要等待该链上一项结果；增加独立累加链改变的是依赖图，需要重新考虑数值合并与寄存器成本。

资源也限制发起速度。设每轮需要某资源提供 Q 单位工作，该资源每周期最多提供 C 单位，那么 `II ≥ Q/C`。对各资源取最大并按模型取整，得到 **ResMII**。它表达“每轮搬多少字节、发多少条某类指令”与持续吞吐之间的约束。带宽已经饱和时，增加预取深度主要增加在途数据，无法提高这条供给上限。

在这个模型中，合法 II 至少达到 `max(RecMII,ResMII)`；依赖、资源预约和指令组合还可能使实际安排更慢。一般 modulo scheduling 会围绕候选 II 安排操作，失败后增大 II 或换顺序。这里先用这些约束判断什么瓶颈可能被提前搬运改善，再看 Triton 如何作较粗的阶段选择。

[LLVM MachinePipeliner](https://llvm.org/doxygen/MachinePipeliner_8cpp_source.html)提供了一个对照实现：它计算资源与递推下界，再尝试候选 II。这是理解通用模型的参考；下文追踪的是 Triton 自己的阶段调度算法。

### 1.3 Triton 用 stage 与 cluster 表达相对安排

调度器为操作记录两个坐标：

| 属性 | 描述的问题 | 直接加载的三阶段主例 |
|---|---|---|
| `loop.stage` | 原始同一轮中，操作处于第几阶段 | load 在 0，dot 在 2 |
| `loop.cluster` | 展开后，同一个循环体内怎样排列不同组的操作 | 先消费的 cluster 0，再发出复制的 cluster 2 |

stage 0→2 表示生产提前两轮；cluster 决定把这些迭代交错后，哪个操作先执行。较后的 stage 可以排在较前的 cluster：当前轮先消费旧数据，再准备未来输入，正好可以复用刚读完的槽。

这里的数值衡量相对迭代距离。Triton 当前路径从 `num_stages` 和加载依赖链分配离散距离，没有在这个 Pass 内计算周期精确的 RecMII、ResMII 或资源预约表。它先构造可重叠的工作，后续生成的依赖、wait 和屏障保护正确性；GPU 的指令依赖跟踪与 warp 调度决定实际什么时候能够发射。

这样做适合加载延迟会随缓存、竞争而变化的环境，也避免了给每种输入建立精确周期模型的编译成本。代价是阶段预算与真实延迟可能不匹配：多条长短不同的加载链获得相同粗粒度距离，计算阶段很长时预取可能早已足够，间接寻址则可能让未来地址迟迟不能形成。下面的直接/间接加载对照展示其中一种情况。

## 2. 从原循环到带调度属性的 IR

实验继续使用[同一个矩阵循环](../../../../../examples/triton/software_pipeline/observe.py)：输出 `32×32`、BK=32、FP16 输入、FP32 累加、16B 对齐、4 warps，目标 sm_89。三个相邻 Pass 的交接是：

```text
原循环中的 load → convert_layout → dot
    ↓ AssignLatencies
选中 load，附加相对延迟 tt.latency
    ↓ ScheduleLoops
为操作标注 loop.stage / loop.cluster
    ↓ Pipeline 中的 lowerLoop 与展开器
构造槽、异步复制和等待；交错不同迭代
```

### 2.1 选择可以提前的 load

[AssignLatencies.cpp 的 `loadOpsToIndirectionLevel`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp#L280)从 dot 往输入回溯。转换与地址计算继续向上追踪，遇到 load 时记录一层加载关系。

dot 的 A/B 输入是候选回溯方向。累加器是上一轮结果，代码明确跳过它：

```cpp
if (isa<mlir::triton::DotOpInterface>(op)) {
  // Heuristic: only pipeline A and B operands of the dot op.
  if (operand == op->getOperand(2))
    continue;
}
```

直接供给 dot 的 load 记为间接层数 0；如果它的地址又由另一个 load 算出，后者记为 1。候选还要通过异步复制宽度、shared 布局兼容性等检查。前篇去掉对齐信息后没有形成流水，就是在这里失去合适候选。

对于循环级 `tl.range(..., num_stages=...)`，实现还会考虑没有直接供给 dot 的 load；本例使用 kernel 的 `num_stages` 配置，沿 A/B 依赖链选择候选。

### 2.2 给加载链分配阶段距离

`AssignLoadLatencies::run` 找出候选中的最大间接层数，并计算每一层 load 的相对延迟：

```cpp
unsigned loadLatency = (numStages - 1) / (maxIndirectionLevel + 1);

for (auto [loadOp, dist] : loadOpToIndLevel) {
  opLatency[loadOp] = loadLatency;
}
```

直接加载时，最大间接层数为 0。三阶段配置给每个 load 的距离就是 `(3-1)/(0+1)=2`。[latency.mlir](../../../../../examples/triton/results/software_pipeline/stages3/latency.mlir)中，A 的读取成为：

```mlir
%30 = tt.load %29 {tt.latency = 2 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>
```

B 也得到相同标记。此时操作顺序、循环次数和数学计算都保持原样，IR 增加了后续调度要使用的约束。

## 3. ScheduleLoops 怎样由依赖得到阶段

### 3.1 从消费者向前计算距离

[ScheduleLoops.cpp 的 `scheduleKeyOps`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Pipeliner/ScheduleLoops.cpp#L154)从有 latency 的操作出发，沿使用者递归计算到本轮末端的最长距离。一个操作的距离是自身 latency 加上各使用者距离的最大值：

```cpp
int d = lat + (maxDist < 0 ? 0 : maxDist);
distance[op] = d;
return d;
```

在直接加载主例中，dot 的距离为 0，紧前的 `convert_layout` 也为 0，load 自带 latency=2，所以 load 的距离为 2。最长距离 `maxDistance` 为 2，随后用：

```cpp
opToStage[op] = maxDistance - dist;
```

把离末端更远的操作放在更早阶段：

| 操作 | 自身 latency | 到本轮末端的距离 | 得到的 stage |
|---|---:|---:|---:|
| A/B load | 2 | 2 | 0 |
| 输入布局转换 | 0 | 0 | 2 |
| dot | 0 | 0 | 2 |

stage 1 可以没有这些关键操作；两轮提前距离仍然存在。调度器接着补齐 load 之前的指针和索引计算。

### 3.2 先建立关键操作的顺序，再补依赖

关键操作的 cluster 按 stage 的反向顺序初始化：

```cpp
for (auto [op, stage] : opToStage)
  schedule.insert(op, stage, clusters[maxStage - stage]);
```

因此 stage 2 的消费者在 cluster 0，stage 0 的生产者在 cluster 2。`scheduleDependencies` 把尚未安排的地址生成等依赖接入对应阶段；`scheduleDistanceOneDependencies` 处理由上一轮 yield 传来的输入；其余操作最后安排到末阶段，并维持定义在使用之前的关系。

[调度结果](../../../../../examples/triton/results/software_pipeline/stages3/scheduled.mlir)中，load 的属性变为：

```mlir
%30 = tt.load %29 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x32x!tt.ptr<f16>, #blocked>
```

dot 保留原输入、累加器和结果类型，同时得到 stage 2、cluster 0。整个循环还记录 `tt.scheduled_max_stage = 2`。这个输出提供了两项不同的信息：stage 供展开器定位迭代，cluster 供它排列操作。

缓冲构造读取这份安排，把 A/B 各变成两槽；展开器随后生成起步的两个输入块，并在循环里连接当前消费和未来搬运。到此为止，ScheduleLoops 本身主要写入调度属性。

### 3.3 累加器为什么仍按轮次更新

`acc` 由本轮 dot 经 yield 传给下一轮。调度后的 dot 仍读取那个循环参数，yield 仍提交本轮的新值。因此加载的提前和累加器的递推各自保留自己的依赖。

调度器会拒绝当前展开实现不能处理的结构。`isSafeToPipeline` 检查跨多轮的依赖、外层循环以及特定副作用：

```cpp
if (loopHasDistGreaterThanOne(forOp))
  return false;
// Don't pipeline outer loops.
if (isOuterLoop(forOp))
  return false;
// Skip loops with barriers, asserts or prints
if (containsAny<ttg::BarrierOp, tt::AssertOp, tt::PrintOp>(forOp))
  return false;
```

普通 GEMM 的累加器每轮传一次，属于已处理的情况。包含更远轮次状态或特殊同步的循环，需要另一种展开支持；这种检查让变换只处理已建立合法改写规则的输入。

## 4. 间接加载怎样改变阶段分配

### 4.1 地址也要等待数据

[第二个程序](../../../../../examples/triton/software_pipeline/observe_schedule.py)通过索引数组选择 K 块，核心区别只有一条加载：

```python
block=tl.load(indices+t)
k=block*32+r
av=tl.load(a+i[:,None]*256+k[None,:])
bv=tl.load(b+k[:,None]*32+j[None,:])
acc=tl.dot(av,bv,acc)
```

`indices=[2,0,3,1,7,5,4,6]` 时，第一轮使用 K 块 2，第二轮使用块 0。A/B 地址需要先取得 `block`，因此形成两层 load：

```text
indices[t] 的 load → A/B 地址 → A/B tile load → dot
```

回溯 dot 时，A/B load 的层数为 0，索引 load 的层数为 1。三阶段配置把两轮可用距离分摊给两层：`(3-1)/(1+1)=1`。

### 4.2 同一公式得到不同调度

[三阶段的 latency 产物](../../../../../examples/triton/results/software_pipeline/indirect/stages3/latency.mlir)中，索引读取与 A/B 读取均标为 1：

```mlir
%23 = tt.load %22 {tt.latency = 1 : i32} : !tt.ptr<i32>
```

到本轮末端的最长距离成为：索引 load 为 2，A/B load 为 1，dot 为 0。[调度结果](../../../../../examples/triton/results/software_pipeline/indirect/stages3/scheduled.mlir)于是分别为 stage 0、1、2：

| 操作 | stage | cluster | 稳态中对应的原始迭代 |
|---|---:|---:|---|
| dot | 2 | 0 | t |
| A/B tile load | 1 | 1 | t+1 |
| 索引 load | 0 | 2 | t+2 |

当前 dot 消费此前准备的 A/B[t]；同一时段的 A/B[t+1] 地址使用此前取得的索引；再发出索引[t+2] 的读取。地址链上的生产者和消费者各自间隔一个阶段。

这一关系可以写成下面的逻辑阶段表。列表示推进到下一批重叠工作，表格描述依赖关系，实际耗时由指令执行决定。

| 操作 | 起步 0 | 起步 1 | 稳态 0 | 稳态 1 | 稳态 2 |
|---|---|---|---|---|---|
| 索引 load | I0 | I1 | I2 | I3 | I4 |
| A/B load |  | L0 | L1 | L2 | L3 |
| dot |  |  | D0 | D1 | D2 |

### 4.3 增加配置阶段后，实际安排可能不变

实际编译得到以下结果：

| 配置 | 索引 load latency | A/B load latency | 索引 / A/B / dot 的 stage | 完整 kernel shared |
|---|---:|---:|---|---:|
| 2 | 未标注 | 1 | 0 / 0 / 1 | 4096 B |
| 3 | 1 | 1 | 0 / 1 / 2 | 4100 B |
| 4 | 1 | 1 | 0 / 1 / 2 | 4100 B |

二阶段时，层数为 1 的候选被过滤：它的层数已经达到 `numStages-1`。索引 load 仍然是 A/B 地址的必要依赖，随后被放到 stage 0，与 A/B 读取同阶段；运行时这条链仍需等待索引值。

四阶段时，整数除法计算 `(4-1)/2=1`，三条关键操作依然只铺成三个阶段，所以调度和三阶段相同。shared 中 A/B 各保留一槽，索引值使用额外的 4 字节槽。不同配置的全部产物都保存在[间接加载结果目录](../../../../../examples/triton/results/software_pipeline/indirect/report.json)。

这个例子给出了一个具体取舍：配置提供预算，依赖链和启发式决定怎样使用预算。调整参数时，要查看实际 stage、槽数和指令，再比较性能。

## 5. 静态安排与实际收益

阶段调度为长延迟操作留出时间，但不能增加显存的持续供给带宽。如果搬运一块耗时较长、硬件允许多个请求在途，增加提前距离可能让计算少等数据；如果带宽已饱和，多发几轮请求主要增加在途状态。

回到第 1 节的模型，同轮 load→dot 是 d=0 的依赖，本轮 dot→下一轮 dot 是 d=1 的递推。前者因提前生产而获得等待空间，后者仍要求累加值就绪。分析一次收益时，应先确认受限的是输入尚未到达、计算递推，还是某条资源的持续吞吐。

增加阶段还会扩大数据存活区间，增加 shared、指针或寄存器状态；短循环则只有很少的稳态迭代来摊薄起步开销。因此后续 GEMM 与自动调优会比较多个合法候选，选择适合具体形状的实现。

## 6. 源码观察与练习

[统一实验入口](../../../../../examples/triton/software_pipeline/README.md)给出两个脚本的运行方法。直接加载用 `observe.py`，间接加载用 `observe_schedule.py`；每次改变配置都写入独立输出目录。

1. 对照三阶段的直接与间接 `latency.mlir`、`scheduled.mlir`。列出 load 的层数、分配的 latency、stage 和 cluster，再解释为什么两种程序的 A/B 槽数不同。
2. 间接加载使用 `--stages 5`。先根据整数除法与最长路径推导三种操作的 stage，再运行核对。保持索引数组和数值检查不变。
3. 推演题：dot 的累加器由上一轮传入，A/B 也来自前面准备的数据。两者各自是哪一种依赖，为什么调度器可以提前 A/B 读取，却仍保留原来的累加顺序？

## 验证范围与后续

固定 Triton 3.8.0、提交 `c01b6774b1865984607d89d89d3a10833de92037`。直接加载复用前篇四深度的 80 组 GPU 检查；间接加载的三种主配置共 36 组，五阶段练习另有 12 组，覆盖 0、1、2、3、5、8 次循环与乱序 K 块。原生 Pass 前后 IR 通过 verifier，本文没有性能测量。

下一篇[流水展开](./pipeline_expansion.md)沿这份安排追踪起步加载、循环携带的 token、未来迭代谓词与最后的排空，说明调度表怎样成为可执行程序。
