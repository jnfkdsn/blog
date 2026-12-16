---
order: 7
title: Scheduler：调度与组合优化
updated: 2026-11-30
---

# Scheduler：调度与组合优化

GraphLowering 已经描述了每个结果怎样计算，以及它从哪些存储取数。Scheduler 要把这些计算组成可以执行的程序：**哪些计算一起执行、先执行谁、哪些循环可以调整，以及中间值需要保留多久。**

这些选择会互相影响。先融合两个节点会改变第三个节点可用的融合机会；把结果保留到更晚可能增加峰值存储；把后继激活接进 GEMM 模板又会改变算法选型。因此 Scheduler 在依赖约束下逐轮形成方案，而不是对每一对算子独立作一次决定。

<a id="flow"></a>

## 5.1 从计算体到执行安排

Scheduler 接收具名计算、外部调用和模板节点。它解释逐元素或归约计算体，提取读取、写入和修改关系，建立依赖图。对于普通读写，会记录 buffer 名、下标表达式和迭代范围；外部调用可能只提供整块存储依赖。

```text
GraphLowering 的 operations
    ↓ 建立 SchedulerNode，提取读写、修改和先后依赖
    ↓ 初始拓扑排序、死节点清理、祖先关系
ir_pre_fusion.txt
    ↓ 生成候选 → 检查合法性 → 排优先级 → 比较收益 → 合并
    ↓ 下一轮候选；适用时调整循环顺序再尝试
    ↓ 合并可合并的循环、定稿模板候选
    ↓ 可选峰值显存重排及其他顺序调整
ir_post_fusion.txt
    ↓ 最后使用信息、kernel 分组与执行顺序
Codegen / wrapper
```

对应入口是 [`Scheduler._init`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L4256)。融合前的日志已经经过依赖分析和初始排序；融合后的日志记录调度结构，实际寄存器值、内存访问与启动次数继续由生成代码和运行结果体现。

下面各节分别展开候选搜索、普通融合、循环变换、模板融合、峰值顺序与混合归约。真实案例保存在 [U1 观察脚本](../../../../../examples/pytorch-compiler/inductor/fusion/observe.py)和[阶段 GPU 脚本](../../../../../examples/pytorch-compiler/inductor/stages/gpu.py)中。

## 5.2 融合候选与优先级

### 候选怎样产生

一张图有 n 个节点，任意两两尝试需要约 n² 次检查，而且许多节点没有共同数据。Scheduler 首先按使用的 buffer 分组：读取或写入同一个 buffer 的节点更可能通过融合省去数据访问，再在组内检查候选。配置也可以开放按计算范围分组的更积极搜索，并限制每组尝试数量。

[`get_possible_fusions`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L6921)把这些分组变成候选对，调用 `can_fuse`，保留合法组合，再排序。模板等组合对方向有要求，因此某些候选还会以相反方向重试。

### 为什么顺序会影响结果

假设 A 的结果同时被 B、C 使用。`A+B` 与 `A+C` 都可合法融合；先选 `A+B` 后，新组的计算范围、资源需求和祖先关系发生变化，可能再与 C 融合，也可能只能保留一次跨组输出。

```text
初始：A → B      可选：(A,B)、(A,C)
       └→ C

先选 (A,B)：[A,B] → C
下一次检查的是 ([A,B],C)，条件已经变化
```

[`InductorChoices.score_fusion`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/choices.py#L730)综合模板/归约类型、预计节省的读写、原图距离等信息。它为候选排出优先级；真正合并前还会复查当前组之间的依赖和收益。

这是一种受限搜索。它用启发式快速找到有希望的组合，避免枚举所有合法分组。对于模板融合等昂贵选择，还可以编译并测量候选组合。

### 观察任务

```bash
# blog 根目录；日志记录候选及放弃原因
TORCH_LOGS=fusion python examples/pytorch-compiler/inductor/fusion/observe.py reuse5
```

先在前融合 IR 中确认加法、sin 与行归约，再用日志追踪最先合并的候选。指出第一次合并之后，剩余候选的输入、输出和范围有哪些变化。日志拒绝原因对应实际先遇到的检查条件，后面的条件可能尚未执行。

<a id="fusion"></a>

## 5.3 纵向与横向融合

### 纵向融合：让使用者接着计算

纵向融合连接生产者与消费者。例如先计算 `a[i] = relu(x[i]+y[i])`，再计算 `r[i] = a[i]*z[i]`。独立执行时，a 要写到全局存储再读回来；合并后，同一次元素计算可以直接继续乘 z。

```python
# 合并后的元素计算示意
a = max(x[i] + y[i], 0)
r = a * z[i]
store(out, i, r)
```

这种同位置中间值通常成为 kernel 内的 SSA 临时值，经过后端编译放入寄存器。shared memory 的使用来自具体线程协作、归约或布局变换方案。若 a 同时是函数输出，kernel 仍需写出 a，但后继乘法可以直接使用刚算出的值。

### MemoryDep 怎样描述相遇位置

融合要求使用者在合适的执行点取得正确元素。普通逐元素路径可以通过读写依赖匹配这一关系：

```text
生产者写：MemoryDep('buf0', d0,     {d0: N})
消费者读：MemoryDep('buf0', d0,     {d0: N})
```

名称、地址和范围对齐时，一次生产可以满足该位置的消费。相邻读取则类似：

```text
消费者读：MemoryDep('buf0', d0 + 1, {d0: N - 1})
```

当前实例算出的 buf0[d0] 无法直接充当 buf0[d0+1]。需要额外通信、扩大计算范围或重算，普通同位置融合规则通常放弃这类组合。

[`can_fuse_vertical`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8469)逐个匹配生产者写与消费者未满足的读取，具体交给 [`fusable_read_and_write`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L8614)。匹配成功的依赖被移除；若还存在对生产者结果的未满足读取，则拒绝。原子写等需要全局同步的模式还有单独约束。

<a id="source-decision"></a>

### 从两个 MemoryDep 走到接受或拒绝

这两个函数的输入层次不同：`can_fuse_vertical` 接收两个调度节点，要检查整个生产者与消费者的关系；`fusable_read_and_write` 接收一对读写依赖，回答这次写能否直接满足这次读。调用关系为：

```text
can_fuse：检查候选的依赖、设备、后端等条件
    ↓ 进入纵向组合
can_fuse_vertical(node1, node2)
    ↓ 逐个比较 node1 的写与 node2 的未满足读取
fusable_read_and_write(read, write)
    ↓ 匹配成功则移除该条依赖
检查剩余依赖是否阻止两个节点放到一起
```

取 `N=8`，写依赖为 `MemoryDep('buf0', d0, {d0: 8})`。匹配函数先检查 buffer 名称、间接下标和写入模式，然后调用下面这段真实判断：

```python
@staticmethod
def _same_index_with_prefix_size(read: MemoryDep, write: MemoryDep) -> bool:
    return (
        read.index == write.index
        and len(read.size) >= len(write.size)
        and read.size[: len(write.size)] == write.size
    )
```

`index` 是线性地址表达式，`size` 保存循环变量的范围。比较前已经有依赖变量的表示约定；这里用表达式相等与范围前缀判断能否按同一位置传值。归约消费者可能带有更多循环维度，所以范围用前缀关系，而非要求两个范围元组长度完全相同。

下表直接调用固定版本的 `fusable_read_and_write` 核对这一层条件，关闭可选的索引等价放宽：

| 读依赖 | 写模式 | 具体判断 | 返回 |
|---|---|---|---|
| `buf0[d0]`，范围 8 | 普通写 | 名称、地址、范围前缀都匹配 | True |
| `buf0[d0+1]`，范围 7 | 普通写 | 地址和范围前缀均不匹配 | False |
| `buf1[d0]`，范围 8 | 普通写 | buffer 名称不同，直接退出 | False |
| `buf0[d0]`，范围 8 | `atomic_add` | 写入模式需要同步，在地址比较前退出 | False |

第二项还会经过函数后面的规范化和可选等价检查。本例读写都只有一个循环变量，常规规范化没有改变这一关系；`allow_index_equivalence=False`，最终返回 False。

再回到整个候选。假设消费者需要读取 `buf0[d0]` 和 `buf0[d0+1]`。匹配生产者写之后，同位置读取可以移除，相邻读取仍留在未满足集合中。源码最后取得剩余依赖的名称，执行：

```python
if remaining_deps & node1_buf_names:
    # MemoryDeps didn't match and read different locations of the same buffer.
    # Examples here include:
    #   - MemoryDep("foo", x) != MemoryDep("foo", x + 1)
    #   - MemoryDep("foo", x) != StarDep("foo")
    why("memory deps did not match")
    return False
```

此时两边都包含 `buf0`，意味着消费者仍需要生产者本次局部计算无法直接提供的值，所以这条组合被拒绝。若该集合清空，还要检查其他未满足依赖是否经过生产者与消费者之间的节点，避免合并后形成循环依赖。

完整融合搜索还会做更早的候选筛选，日志记录的是最先退出的位置。例如已有 stencil 案例可能先在共享读写收益筛选处退出；上表单独核对的是进入纵向匹配之后的判断。对照日志时，应沿实际经过的分支定位原因。

**读码题：** 在 `_same_index_with_prefix_size` 中代入上表前两行，再在 `can_fuse_vertical` 中找到匹配成功后移除依赖的位置。若同一个 buf0 同时有一条匹配和一条不匹配的读取，为什么仍然需要拒绝？

<a id="horizontal"></a>

### 横向融合：让独立计算共享一次工作

横向融合处理彼此独立的结果，例如：

```python
return x.sin(), x.cos()
```

两个输出都读取 x。合在一个 kernel 后，一次加载的 x 可以用于两个计算，同时省去一次启动。输出仍然有两份存储。若两个分支仅共享一个广播小向量，能省下的读取可能很少；增加的计算体、寄存器需求和调度限制就更值得考虑。

普通融合的成本可以按三项分析：减少多少全局读写，减少多少启动，增加多少实例内工作和资源。大型归约与逐元素分支合并后，可能引入重复计算、扩大活跃值集合或降低并行度。`can_fuse` 处理合法性与后端约束，`score_fusion` 排序，启用相应路径时 [`speedup_by_fusion`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L5655)进一步测量组合。

### IR 和生成代码的交接

`FusedSchedulerNode` 仍然保留成员节点的计算体，所以打印中可以继续看见一个成员 store、另一个成员 load。代码生成知道这些读写属于同一个组，能够用 kernel 内已知值满足后续读取；只在输出、外部使用或其他约束要求时保留真实写回。

判定实际省掉哪些访问时，可以把三处对应起来：成员的 `MemoryDep`、融合组关系、`output_code.py` 的 `tl.load/tl.store`。这样能区分“调度把计算放在一起”和“最后具体保留哪些访存”。

### 任务

```bash
python examples/pytorch-compiler/inductor/fusion/observe.py observable stencil_observable softmax_manual
```

为 observable 找到中间结果的写回和后继使用；为 stencil 找到相邻下标。softmax 则沿“最大值 → 指数 → 和 → 归一化”追踪 kernel 内数据，并指出哪个结果必须先完成归约。

横向策略练习沿用 [check_u1_exercise.py](../../../../../examples/pytorch-compiler/inductor/fusion/check_u1_exercise.py) 的 `--part 2` 入口：

```bash
python examples/pytorch-compiler/inductor/fusion/check_u1_exercise.py \
  examples/pytorch-compiler/inductor/fusion/exercises/u1_fusion_choices.py --part 2
```

对共享完整 x 与只共享广播向量的两种情况，分别给出自己的融合条件，再检查图、数值与测量结果。

<a id="loops"></a>

## 5.4 循环维度合并、重排与索引等价分析

Scheduler 要组织的是带有迭代范围和读写下标的计算。同一批元素可以用不同坐标描述，坐标的选择会影响索引复杂度、访问顺序以及两个节点能否融合。

这里有两种变换和一项分析：**循环维度合并**用较少的坐标遍历同一批元素；**循环重排**调整各维度的遍历次序；**索引等价分析**检查不同坐标下的访问是否对应同一批数据。前两者改变循环表示，最后一项为变换和融合提供判断依据。

### 循环合并减少维度

设 a、b 和输出均为连续的 `[2,3]` 张量，逐元素加法的循环可以表示为以下伪代码。这里用一维存储偏移写出每次访问：

```python
# 合并前：两个迭代坐标
for i in range(2):
    for j in range(3):
        out[3 * i + j] = a[3 * i + j] + b[3 * i + j]

# 合并后：一个迭代坐标
for p in range(6):
    out[p] = a[p] + b[p]
```

`p=3*i+j` 按顺序覆盖偏移 0 到 5。所有读写使用相同的连续变化关系，因此可以用 p 代替两个坐标。输出仍然是 `[2,3]`，数据保持原来的排列；变化发生在编译器的循环表示中。

这种变换减少了迭代维度，并让访问公式简化为 p。后续分块、向量化和地址生成因此可以处理更简单的迭代空间。它是否减少最终指令，还取决于代码生成对原表达式已有的化简。

合并条件要对全部相关下标成立。例如，将 b 改为长度 3 的广播向量后，它的访问是 `b[j]`：跨行时 j 会回到 0，连续跨度与 `a[3*i+j]` 不同，当前这一合并判断就会保留两个维度。每行独立归约也有分组边界，迭代维度与归约维度需要分别处理。

[`Scheduler.merge_loops`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L5326)在融合后对适用节点整理循环。[`LoopBody.merge_loops`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/loop_body.py#L213)分别处理迭代维度和归约维度，交给 [`_simplify_loops_impl`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/sizevars.py#L449)检查。它先去掉长度为 1 的维度，再对候选维度检查步长关系和代数等价。上例满足“内层步长 1 × 内层长度 3 = 外层步长 3”，随后仍要对全部下标公式核验。根据配置，节点创建时也可能已经做过部分循环整理。

### 循环重排对齐遍历坐标

循环重排改变各维度的遍历次序，可以让相邻计算位置对应更连续的地址，也可以对齐生产者与消费者的坐标。元素在存储中的地址关系保持原样。

例如生产者按 `[i,j]` 写 A，消费者通过转置按 `[j,i]` 读取 A。两者覆盖同一批地址，却使用不同迭代坐标。

对 `A:[M,N]`，消费者转置坐标 `[u,v]` 对应：

```text
u = j，v = i
消费者读取 A[v,u]，偏移 v*N + u
```

把消费者的遍历与生产者坐标统一后，可以再判断同一次计算是否满足读写。源码中的 `reorder_loops_by_dep_pair` 根据依赖对尝试调整，随后重新提取并检查关系。

已有 `transpose_consumer` 与 `transpose_no_reorder` 用同一输入、仅改变 `loop_ordering_after_fusion`。历史交替六轮测量中，开启方案中位耗时 0.932 ms，关闭为 1.361 ms；这组结果及口径见[转置参考记录](./reference_results.md#转置的交替测量)。

### 索引等价为融合提供判断依据

索引等价分析要找出：消费者所读的元素，对应生产者的哪一次写入。地址表达式不同，也可能覆盖相同的生产结果。例如连续二维写地址 `i*N+j` 的逆映射为 `i=p//N, j=p%N`。消费者使用另一种坐标时，可以尝试通过地址反推出生产位置，再核对范围和是否一一对应。

当前 `fusable_read_and_write` 先尝试精确匹配和循环规范化；启用相应索引等价路径后，才检查更宽松的消费者关系。生产写必须满足所需的稠密、单射等条件。广播、间接索引和需要同步的写入会带来额外限制。

**推演题：** A 为连续 `[3,4]`，消费者坐标为转置的 `[u,v]`。写出它读取的偏移；说明为什么简单交换循环坐标可以保持元素关系。若消费者改读 `A[(v+1)%3,u]`，同位置临时值是否仍能直接使用？

## 5.5 GEMM 模板与 epilogue 融合

### 把后处理接到矩阵累加结果

普通库调用把 mm 结果写到全局存储，再由下一个 kernel 计算 bias 与激活。模板开放了矩阵累加结果的写回过程，Scheduler 可以把后继计算放在最后的 store 之前：

```text
库方案：GEMM → 写 C → 读取 C → bias + ReLU → 写 out
模板方案：GEMM tile 的累加结果 → bias + ReLU → 写 out
```

这利用了已经在计算中的 accumulator，省去完整 C 的写读和后处理启动。代码生成仍要在正确位置处理类型转换，以保持模型要求的中间精度。

### 为什么要带着后继选算法

候选包括不同 GEMM 模板，也可能包括库调用。最优 GEMM 本体与最优完整子图可能不同：一个稍慢的模板可以通过融合 epilogue 省回更多时间。因此 `MultiTemplateBuffer` 会把候选带到 Scheduler，后者检查后继的读取、布局、输出需要和模板支持，再比较完整组合。

`speedup_by_fusion` 的模板分支会取得候选时延，生成带 epilogue 的实现并按配置比较。若中间 C 还有外部使用者，方案还必须满足它；若后继是模板不支持的复杂访问，也会保留边界。

### 实际生成结果

第 ④ 章的 `template_fused` 使用 FP16 `256×256` GEMM 接 bias 与 ReLU，显式开放小 GPU 的 Triton 模板候选。观察到前融合 2 个节点、后融合 1 组，生成代码的关键顺序是：

```python
acc += tl.dot(a, b, ...)      # K 分块累加
...
bias = tl.load(bias_ptr + ...)
value = ...                  # 中间类型转换与 bias 相加
value = tl.maximum(value, 0)
tl.store(out_ptr + ..., value, mask)
```

`template_separate` 保留 GEMM 模板和逐元素两个 kernel；`gemm_default` 为库 mm 与逐元素 kernel。三者的 IR、完整代码和计时都保存在[阶段参考结果](./reference_results.md#stage-results)。这些对照显式区分默认路径与实验开放的候选范围。

**任务：** 在同一尺寸下运行三种模式，分别找到 C 的 store/load、最终 out 的 store 和启动位置。再用 `--size 128` 改变尺寸，比较完整调用耗时；记录全部测量轮次，并解释哪部分固定启动成本与尺寸有关的计算成本发生了变化。

<a id="peak-memory"></a>

## 5.6 降低峰值显存的节点顺序

### 从活跃区间计算峰值

一个 buffer 从产生开始，活到最后一次使用完成。按执行顺序累加当前活跃存储，就能估计每个时点的占用；其中最大值是这套模型的峰值。

例如两条独立分支各产生一个大小为 S 的矩阵，再归约成很小的标量：

```text
先算两矩阵再归约：A ─────────┐     大矩阵可能同时存活：约 2S
                    B ───────┤
                         sum(A), sum(B)

每条分支及时归约：A → sum(A)       大矩阵轮流存活：约 S
                         B → sum(B)
```

改变顺序时必须保留依赖、修改及特殊操作的顺序要求。融合之后的一个组只能整体调度，它的内部节点无法再任意穿插。

### 用峰值估计选择顺序

[`reorder_for_peak_memory`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/memory.py#L1016)保留 baseline，并尝试 LPMF、BFS、DFS 等合法拓扑次序，再用同一估计器计算峰值、选择最低方案。LPMF 优先考虑对活跃存储更有利的可执行节点。

如果前面的 FX 局部性重排或初始拓扑排序已把矩阵及时消费，baseline 就可能与最低候选持平。这时保留原顺序是正常选择。要单独观察这个 Pass，实验关闭前面的 FX locality，再比较峰值重排开关。

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py peak_baseline
python examples/pytorch-compiler/inductor/stages/gpu.py peak_reorder
```

本次两条 `256×256` FP16 矩阵乘分支的结果如下：

| 方案 | 调度模型估计峰值 | 运行时增量分配峰值 |
|---|---:|---:|
| baseline：先形成两个矩阵 | 262,176 B | 262,656 B |
| 重排后：先消费一条分支 | 131,106 B | 132,096 B |

LPMF 与 DFS 在这组输入上得到较低估计，BFS 与 baseline 相同。查看 `memory.log` 中的候选估计、`output_code.py` 中两次 mm 和求和的顺序，以及 `report.json` 的 `allocator_peak_increment_bytes`。编译器估计依赖其 buffer 大小和活跃期模型；运行测量还受实际分配粒度、库工作区和已经保留的内存影响，两列按各自口径解释。

<a id="mixed-reductions"></a>

## 5.7 不同方向归约融合

### 共享输入读取的归约组合

两个归约若读取同一份输入、彼此没有数据依赖，就有机会共用一次输入加载。归约方向相同时，二者可以沿相同的归约范围计算；方向不同时，则需要为它们安排共同的数据块，并分别确定哪些结果能在块内完成、哪些结果还要跨块汇总。**不同方向归约融合，就是围绕这份共享输入，把两种归约组织到共同的处理过程中。**

它节省的是重复读取输入的工作，新增成本可能包括部分结果的存储、第二层汇总以及同时维护多组累加值的资源。输入规模、连续访问方向和每块覆盖范围决定这些成本能否被摊薄。

这种组合适用于共享输入的独立归约。若第二个归约依赖第一个的完整结果，就必须先满足那条数据依赖，再讨论怎样安排后续计算。

### 行和与列和共用一个 tile

对于 `return x.sum(0), x.sum(1)`，行和与列和共享整个输入，但归约方向不同。分别运行时会遍历 x 两次；组合后，一次加载的 tile 可以同时贡献行和与列部分和。

假设 x 为 `[M,N]`，一个程序实例覆盖 B 行和全部 N 列：

```text
读取 tile:[B,N]
    ├─ 沿 N 求和 → 这 B 行的最终结果
    └─ 沿 B 求和 → 各列在这 B 行内的部分和
                          ↓
                 跨不同 tile 汇总列部分和
```

当 B 小于 M 时，列结果仍需汇总。代价是 workspace 的写读及后续归约；收益是共享输入读取。B 更大还会增加程序实例的资源需求。

### Scheduler 怎样筛选组合

Scheduler 用 `FusedMixOrderReductions` 表达组合后的节点。[`MixOrderReduction.can_fuse`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/scheduler.py#L357)先检查后端和配置，再检查依赖、共享读取与方向：两个节点都要包含归约、互相没有祖先依赖、有共同的输入访问，并满足实现支持的混合归约顺序。

随后，它寻找适合连续读取的那一侧，并检查能否采用所需的 persistent 组织。当前实现还限制另一侧的归约类型为 `sum` 或 `prod`，带有 `strict_sum` 的节点会退出此融合路径。因此，行和与列和是一个满足类型条件的例子，其他归约需要继续核对相应分支。

源码中的规模检查承担收益筛选：默认严格筛选路径要求输入至少有 `5 * 2**20` 个元素，且连续归约对应的逻辑行数至少为 4096、至少是列数的两倍。小输入可能已被缓存较好地复用，此时减少第二次遍历带来的收益较小，workspace 和额外汇总仍要付出成本。这些阈值是该实现的策略，归约组合的语义条件由前面的依赖与计算关系决定。

### 参考产物与任务

已有 `col_and_row_sums` 使用 `[16384,1024]`。参考代码中一个实例覆盖 64 行，写出行和与 `[256,1024]` 的列部分和，随后再归约 workspace。源码和产物分别说明“组合条件”和“最后采用了怎样的执行分工”。

```bash
python examples/pytorch-compiler/inductor/fusion/observe.py col_and_row_sums
```

**任务：** 在生成代码中找到同一加载值进入两个 `tl.sum` 的位置，再找到最终列汇总。计算 workspace 元素数；将行数缩小后重新观察，解释共享读取与额外汇总的相对成本怎样变化。

## 5.8 交给代码生成的内容

Scheduler 最终提供有序节点、融合组、循环关系、模板选择与最后使用信息。接下来，代码生成要把每个组的迭代空间分给程序实例，构造实际地址和 mask，选取归约组织与启动配置。

下一章：[Kernel 生成与调优](./06_kernel_codegen.md)。
