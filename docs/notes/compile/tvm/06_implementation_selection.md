---
order: 6
title: 自动调度、测量数据库与外部实现
updated: 2026-12-13
pageClass: compact-tables
---

# 自动调度、测量数据库与外部实现

给第五章的矩阵乘法挑一个列宽。两列、四列、八列、十六列都能整除 32。先不插入额外的复制，保留同样的循环顺序，把这四种都编译一遍。只要用同一组数据和同一种计时办法，就能挑一份在这台机器上先用起来。

很快我们就会想把行也分组，再把归约拆成几段，选一处写回结果。每一项只有几个选项，放在一起就很难试完了。更何况，若已有的库能接下整段计算，也许一份循环都不用编译。怎样把有限的试验花在值得改的地方？

## 1. 给手写调度留一个空位

上章把列分成了四组，每组八个。把 `split(j, factors=[None, 8])` 里的 8 留给一次选择，其余几步照旧。

```python
parts = s.sample_perfect_tile(
    j, n=2, max_innermost_factor=16,
    decision=[4, 8],
)
jo, ji = s.split(j, factors=parts)
s.reorder(i, jo, k, ji)
s.vectorize(ji)
s.decompose_reduction(block, k)
```

先想象省去 `decision`。对这里的 32 列，`sample_perfect_tile` 会抽取两个乘起来恰好是 32 的正整数，抽到的内层因子至多 16。代码里明确给出 `decision=[4,8]`，就能重放四组八列的选择。换成 `[8,4]`，同一段调度程序就会每组处理四列。执行完的 `trace` 既记录了**允许在哪里选**，也记录了**这次选了什么**。测到一份好程序，以后还能把它重建出来。

有个实现细节在手填决定时很有用。这里的 16 约束[重新采样的过程](https://github.com/apache/tvm/blob/v0.20.0/src/tir/schedule/primitive/sampling.cc#L300-L344)。本版重放已有决定时，会修正不能整除的因子，却不会按这个上限再筛一次。要限定手工试验的范围，自己列出要试的值更直接。

这个范围有个明显的盲点。重复采样一万次，也不会出现上章那种宽度 7、最后四列带条件的循环。这里要求恰好分完。要考察尾块的代价，得允许另一种拆分。要比较两行四列和一行八列，还得允许分行，改变循环顺序。调度程序限定了搜索能到达的范围，这就是**设计空间**。

[对照实验](../../../../examples/tvm/compare_schedules.py)只挑内层宽度 2、4、8、16，逐个给出决定，核对它们生成的模块与手写版相同。再给宽度 8 保留几份走到一半的程序，连同原版一起测。这样就能分辨收益可能出在哪一步。

| 交给构建的循环 | 每次调用，微秒 |
| --- | ---: |
| 原始 `i → j → k` | 12.694 |
| 分成八列一组，交换内层 | 8.173 |
| 继续标记向量化 | 1.993 |
| 再把清零提到 `k` 之前 | 1.673 |

从第二行到第三行，取数顺序没有再变。查[每次构建的输入和 LLVM 记录](../../../../examples/tvm/results/compare_schedules.txt)，交换内层后已经有标量和四路乘加，主动标记之后出现了八路乘加。最后两份都有八路乘加，耗时仍有差别。只问有没有向量指令，很难据此选出实现。

保留全部步骤，再看四种列宽。

| 一组几列 | 同时累加的数据量 | 每次调用，微秒 |
| ---: | ---: | ---: |
| 2 | 8 字节 | 4.491 |
| 4 | 16 字节 | 2.361 |
| 8 | 32 字节 | 1.673 |
| 16 | 64 字节 | 1.249 |

在这份 32×32 的程序上，我会先留下宽度 16，作为继续试验要超过的基准。它还不能回答换成 33 列怎么办。这四种宽度届时一个也不能整除，目标机器也未必擅长处理同样宽度的向量。

这些是一次 CPU 实验的观察。八个版本在同一进程使用同一组数组，先用 NumPy 核对 1,024 个输出，再打乱各版本的先后顺序，重复九轮。每轮用 `time_evaluator` 批量计时，表中取九个单次平均耗时的中位数。第八份程序来自一次新的自动搜索，稍后再看它。计时不含编译和准备数据。

## 2. 从几个列宽到成千上万种分块

怎样让编译器自己提供更多候选？TVM 的 MetaSchedule 让调度规则给出可选的变换序列，搜索策略从中生成具体的程序。构建器（builder）把候选编译出来，测量器（runner）在目标设备上运行和计时。把时间连同调度记录存下来，稍后就可以按记录重建选中的循环。

![两批候选分别从相同设计空间抽取，测量结果写入同一个库，最后按耗时选出记录并重放其中的决定。](./images/tuning-loop.svg)

下面先沿 [`selection.py` 的一次完整搜索](../../../../examples/tvm/results/selection.txt)读懂图中的过程。这次用 `ReplayTrace` 策略，分两批，一共测了八份程序。第四节会回到第一节的对照实验，那里单独搜了一次，把选中的程序和手写版放在一起重新计时。

从 `Best record` 开始，先看这份记录给列循环 `l3` 选了什么。在 `get_loops` 取出的 `i, j, k` 三层循环里，它排第二，代表列循环 `j`。先只看它的拆分，把下列代码和刚才的两层拆分放在一起读。

```python
factors = sch.sample_perfect_tile(
    loop=j, n=4,
    max_innermost_factor=64,
    decision=[1, 2, 2, 8],
)
j0, j1, j2, j3 = sch.split(
    j, factors=factors
)
```

`sample_perfect_tile` 要求选出四个因子，乘起来刚好是 32。这一次选中了 `1 × 2 × 2 × 8`。`split` 用它们把列循环拆成四层。最后一层每次走完八列，和手写方案有点像，却多了几个可以与其他循环交错安排的层次。

四个因子会带来多少种选择？`32 = 2⁵`。把五个相同的 2 分到四层，每层拿到零个或多个，乘起来就是这一层的长度。比如 `[1,2,2,8]` 拿到的个数分别是 `[0,1,1,3]`。用三道隔板把五个 2 分成四段，允许空段，等价于在八个位置里挑三个放隔板，共有 56 种分法。

记录中的行也拆四层，归约拆两层。后一种只要决定把五个 2 中的几个分给第一层，有 6 种可能。若只看因子的乘积约束，三组选择合在一起已经有 `56 × 56 × 6 = 18,816` 种。这里还没考虑缓存、展开和向量化，也没剔除后续检查不通过或最后生成相同代码的情况。这个数只用来理解选择为什么增长得快。

实际的调度规则还提出了组织这些层的办法。看记录中的 `SSRSRS`。一个 `S` 对应一对行列分块，一个 `R` 对应一层归约。照着它把十层循环排开，就能读懂紧接着的 `reorder`。

```text
  S       S     R     S     R     S
i0,j0   i1,j1   k0  i2,j2   k1  i3,j3
```

保留这个次序，重新抽取十层的长度，就能得到许多种分块。想把最后一对行列循环移到 `k1` 之前，需要让规则提供另一种次序。采样因子和改变规则解决的是两件不同的事。

::: details 用第 19 列核对这一次究竟选了什么

能从后面的 `Input to tir.build` 找回这四个数吗？看 `C_update`。在记录里，行循环的四个因子是 `[1,1,16,2]`。最外面的 `i0,j0,i1,j1` 四层被合并成了一层，长度依次为 `1,1,1,2`，只有 `j1` 在变。所以那个名字里还带着 `i` 的两轮循环，实际只是在选左半或右半的 16 列。将它简写成 `p`，组内位置记为 `lane`，就能读出列坐标

```text
vj = 16 × p + 8 × j2 + lane
     p 取 0、1
     j2 取 0、1
     lane 取 0 到 7
```

例如 `p = 1, j2 = 0, lane = 3` 就是第四章的第 19 列。这里 `lane` 所在的一层确实是 `T.vectorized(8)`。类似地，归约轴选了 `[8,4]`，于是 `vk = 4 × k0 + k1`。再往下还能看到宽度 16 的向量循环。它属于从 `C_global` 写回 `C` 的另一个块，不能据此把累加的向量宽度也读成 16。

`T.parallel(2)` 在这里给出两次可并行的迭代。实验设置了 `TVM_NUM_THREADS=1`，这两次迭代也可以由同一工作线程完成。循环长度、目标里的核数信息和运行时实际启用的线程数各有含义。
:::

## 3. 只有八次试验的预算

测完一批以后，时间记录有两个可能的用途。一个是决定接下来试什么，另一个是决定最终采用哪一份。两者可以分开做。

本次让一个任务试八次，每批四次。[脚本](../../../../examples/tvm/selection.py)中 `sample_eight` 的配置摘录如下。

```python
target = "llvm -num-cores=1"
database = ms.tune_tir(
    mod=Matmul, target=target,
    work_dir=work_dir,
    max_trials_global=8,
    num_trials_per_iter=4,
    num_tuning_cores=1, seed=0,
    cost_model="random",
    strategy="replay-trace",
    # 本地构建与测量配置见脚本
)
```

假定第一批已经测出四个时间了。要是把其中最快和最慢的时间对调，第二批会变吗？

沿 [`ReplayTrace`](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/search_strategy/replay_trace.cc#L146-L185) 看两处代码。产生候选时，它从设计空间抽取一条 trace，用原来的指令和一份空的决定表重新执行。收到结果时，`NotifyRunnerResults` 只把批次的起止位置往前移，没有读取各个耗时。固定随机状态和其他条件，只改耗时，第二批仍会按原样产生。**最后选谁却可能改变。** 比如第一批里原有全局最快的记录，交换后这个时间就落在另一份候选上。

虽然参数里出现了 `cost_model`，这次生成下一批候选并没有用它打分。[进化搜索](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/search_strategy/evolutionary_search.cc#L714-L729)会利用历史表现好的候选和成本模型预测，反馈方式就不同。也可以像 [DLight](https://github.com/apache/tvm/tree/v0.20.0/python/tvm/dlight) 那样在适用的计算和目标上按规则给出调度，省去现场搜索。

::: details 日志中的 1.541 与数据库中的 1.577 从哪里来

`selection.txt` 最上面的 `Total latency` 是 **1.541 微秒**。往下看，按数据库顺序列出的八行里，第一名却是 **1.577 微秒**。拿出前三行，每一行是一份候选的三次计时，单位都是微秒。

| 名次 | 计时 1 | 计时 2 | 计时 3 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.671 | 1.519 | 1.541 | 1.577 |
| 2 | 2.030 | 1.921 | 1.943 | 1.965 |
| 3 | 2.029 | 1.986 | 1.975 | 1.997 |

第一行三个数加起来除以三，四舍五入得到 1.577。这是[数据库比较记录](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/utils.h#L473-L491)用的算术平均值。把三个数排好序，居中的是 1.541。任务调度器[对每个候选取中位数](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/task_scheduler/task_scheduler.cc#L109-L117)，本次只有一个任务，日志报告的是其中的[最小值](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/task_scheduler/task_scheduler.cc#L288-L300)。假如第一行的 1.671 突然增加到 10 微秒，另两次不变，就可能保住中位数第一，丢掉均值第一。

八条记录这次都有有效计时。一般情况下，构建失败的候选会[跳过运行](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/task_scheduler/task_scheduler.cc#L53-L94)，默认[入库回调](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/measure_callback/add_to_database.cc#L36-L54)在没有用时的情况下用 `[1e10]` 占位。这样的记录[不会入选](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/database/database.cc#L116-L128)。看到数据库有八条记录，得检查它们的内容才知道到底测成了几份。
:::

## 4. 从库里取出来，交给哪次构建

```python
sch = ms.tir_integration.compile_tir(
    database, Matmul, target
)
if sch is not None:
    lib = tvm.tir.build(
        sch.mod, target=target
    )
```

[`compile_tir`](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/meta_schedule/tir_integration.py#L247-L271) 这个名字很容易让人误以为第一行已经得到机器代码。它先把模块规范化，再查库。命中时，数据库按选中记录里保存的决定重放变换，交回 `Schedule`。这就是第二节展开的那份循环的来历。真正用来计算矩阵的 `lib` 来自后面的 `build`。

再查两次，每次只换一个条件。

| 输入模块 | 查询目标 | 本次结果 |
| --- | --- | --- |
| 原来的 `Matmul` | `num-cores=1` | 命中 |
| 原来的 `Matmul` | `num-cores=2` | 命中，调度后结构相同 |
| 预先把列拆成四组八列的 `Matmul` | `num-cores=1` | `None` |

库里的八条记录全是为第一个目标测的。为什么换目标仍然能查到，换成数学上相同的循环反倒不行？这个版本的[默认查询](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/database/database.cc#L177-L202)按规范化后模块的结构寻找工作负载，再取 [JSON 数据库中的最佳有效记录](https://github.com/apache/tvm/blob/v0.20.0/src/meta_schedule/database/json_database.cc#L122-L142)。这条路径没有按 `target` 过滤，预拆分却改变了模块结构。

所以要按目标管理记录，或在选择前显式筛选，换机器还要重新验证。这里仅给 `llvm -num-cores=1` 构建并算了一组输入，和 NumPy 的最大绝对误差约 `1.9e-6`。没有测第二个目标，也没有证明这八次就找到了最快方案。

### 搜索得到的程序值得换上去吗

回到第一节的对照实验。`compare_schedules.py` 在临时目录重新做了一轮八次搜索，把选出的 `fresh_search` 和手写版一起构建、验算、计时。它的中位数是 **1.714 微秒**，高于手写宽度 16 的 **1.249 微秒**。如果只打开数据库，根本看不到这个更快的对手。也不能把刚才另一轮日志里的 1.541 直接填进这张表，候选和计时方式都可能不同。

换一个新进程，在同一台机器[再跑一轮](../../../../examples/tvm/results/compare_schedules_repeat.txt)。宽度 16 的构建输入一字未变，中位数却变成了 2.278 微秒。这次 `fresh_search` 为 2.368 微秒，九轮里也有它更快的时候。还有一个变化藏在两份构建输入里，搜索选出的程序从 `T.parallel(16)` 换成了 `T.parallel(2)`，里面的循环也变了。固定随机种子，不能固定测出来的时间，更不能保证每次选出同一份程序。

两轮分别比较，宽度 16 都值得留下来。至于能稳定快多少，还得固定要比较的两份实现，在更受控的环境里复测。要是把第一轮搜索的 1.714 和第二轮手写的 2.278 摆到一起，甚至会得到相反的印象。

这时继续增加预算，要看有多大机会收回成本。举个假设，额外搜索花了 20 秒，最终比手里现成的方案每次省 0.5 微秒，需要约四千万次调用才能抵掉这 20 秒。若这份模块只执行几百次，直接用已有实现更合算。若许多部署都能复用同一份记录，就值得先弄清楚它们到底能不能命中、换机器以后优势还在不在。

### 让模型用上一份记录

第三章的 `zero` 会自动让小模型也用上这份调度吗？看[流水线末尾](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/pipeline.py#L61-L74)，有当前数据库时，它会尝试给融合后的 TensorIR 函数应用记录。第三章没有设置这样的数据库。这次用下面的写法连同[该 Pass 要求的当前目标](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/meta_schedule.cc#L103-L109)一起提供。

```python
zero = relax.get_pipeline("zero")
cpu = tvm.target.Target(target)
with database, cpu:
    attempted = zero(AffineRelu)
```

结构比较显示，结果和没有数据库时一样。`fused_matmul_add_relu` 的形状、参数和函数体都和独立的 `Matmul` 不同。这份记录用不上。

现在把查询方向转过来。先让小模型经历分组和函数组合，取出**它实际要调用的计算函数**，为这个函数测一份调度。为了让变化容易辨认，只给一个选项，内联第五章的加法。

```python
name = "fused_matmul_add_relu"
original = zero(AffineRelu)
db = measure(original[name], directory)
with db, tvm.target.Target(target):
    changed = zero(AffineRelu)
exe = tvm.compile(
    changed, target=target
)
```

[`measure` 的实现](../../../../examples/tvm/apply_record.py)把只有 `compute_inline` 的调度函数交给 `tune_tir`，实测一次。第二次运行 `zero` 时，[应用记录的变换](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/meta_schedule.cc#L125-L167)找到了对应的计算函数，重放这条指令。[前后两份程序](../../../../examples/tvm/results/apply_record.txt)中，`main` 的调用保持原样，加法块消失，融合函数还多了 `tir.is_scheduled` 标记。把同一标记加到手动内联的版本，两份完整模块结构相同。将 `changed` 编译后，VM 也算出了预期的四个数。

只给一个候选，可以核实记录确实用上了，却没有比较快慢的依据。若改了模型的返回值，融合边界也可能随之改变。继续调优之前，先取出新边界下的函数，才知道测量的对象还是不是原来的那一份。

## 5. 当调用者手里只有一个函数名

继续看 `relu(x @ weight + bias)`。刚才我们能调整循环，是因为手里有计算函数的实现。如果已有的库恰好提供一个算完这三步的函数，情况就不同了。它内部怎样组织循环，由函数提供者负责。

这里先想清楚库接多大一段。若只接矩阵乘法，下游加法需要拿到整个乘积，第三章原本可能留在计算函数里的中间值又得交出来。若能一直算到 ReLU，模型只要 `Y` 时正合适。可一旦模型还要激活前的 `A`，把三步一并交给只返回 `Y` 的库就丢了信息。**库接管的范围会改变图里还需要传递哪些张量，也会改变哪些地方还轮得到我们调度。**

先取只返回 `Y` 的情形，另写一份入口 `ExternalAffine`，把原来的三行计算换成一行调用。

```python
result = R.call_dps_packed(
    "course.affine_relu",
    (x, weight, bias),
    out_sinfo=R.Tensor(
        (2, 2), "float32"
    ),
)
```

`dps` 指 destination-passing style，即调用者把放结果的地方也传给函数。从 Relax 看，`result` 仍然是普通张量值，可以继续参与 `R.add` 或交给其他算子。名字前的 `course` 是这里约定的一部分。即使还找不到这个函数，TVM 已知道输入、输出形状、元素类型和调用方式，足够把调用者编译出来。

试着把注册这件事推迟。在一个新进程里先做两步。

```python
exe = tvm.compile(
    ExternalAffine, target=target
)
vm = relax.VirtualMachine(
    exe, tvm.cpu()
)
```

第一行成功。第二行就报 `Cannot find PackedFunc course.affine_relu`，还没机会传数据。`PackedFunc` 是 TVM 运行时统一调用不同实现的函数接口。[创建 VM](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L465-L492) 时，`InitFuncPool` [先查导入模块，再查全局注册表](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L707-L724)。两处都没有这个名字。

捕获这次错误，在同一进程注册下面的函数，再用原来的 `exe` 建一次 VM。

```python
@tvm.register_func(
    "course.affine_relu"
)
def affine_relu(
    x, weight, bias, output
):
    mm = x.numpy() @ weight.numpy()
    value = np.maximum(
        mm + bias.numpy(), 0
    )
    output.copyfrom(value)

vm = relax.VirtualMachine(
    exe, tvm.cpu()
)
```

这次函数被装进了函数池。等到调用 `main`，VM 按[指令中的索引](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L774-L782)取出它。看记录 `[2]` 的最后几条指令，省去分配参数。

```text
call alloc_tensor ...        dst: %4
call course.affine_relu
     in: %0, %1, %2, %4      dst: %5
ret  %4
```

`%4` 是新准备好的输出张量，和三个输入一起传给了 Python 函数。直接返回值的位置是 `%5`，`main` 交回的却是 `%4`。如果把 `output.copyfrom(value)` 改成 `return tvm.nd.array(value)`，即便成功返回了一个算对的 TVM 张量，也没有把结果写进调用者要的地方。

还可以直接检查“找到函数”发生在什么时候。脚本给原实现记上标签 A，建好 VM 后，用 `override=True` 把[全局表中的同名条目](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/registry.cc#L65-L76)换成 B。沿用同一个 `exe` 再建一个 VM。按旧、新、旧的顺序调用，数值相同，实际执行的却依次是 **A、B、A**。已有 VM 继续使用自己函数池里的实现。这也是验证库调用的一个办法。让两个版本都算对，再从函数体内部留一条执行记录，才能分辨程序到底进了哪一个。

这次用 NumPy 演示调用约定，包含数据复制。把它换成真正的设备库，还要核对布局、类型、设备、执行流和同步约定。假如一段计算从 10 微秒降到 6 微秒，进出库却各多出 4 微秒布局转换，调用者要等 14 微秒。测完整段才能发现这项代价。

## 6. 谁在图上划出交给外部后端的部分

还有一个空缺。前面是我们亲手删去三行计算，换上外部函数名。如果交给 TVM 的仍然是原模型，谁来挑出库能处理的那一段？

看记录 `[3]`。脚本用 [`FuseOpsByPattern`](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/transform/transform.py#L901-L938) 寻找“矩阵乘法的结果再做加法，和再交给 ReLU”。在原始 `AffineRelu` 上，TVM 把它提取成一个函数。展开打印结果，能看到两层标记。

```text
Codegen = "course"
  Composite = "course.affine_relu"
    matmul → add → relu
```

外层 `Codegen` 指定后端，内层 `Composite` 标出认出的计算组合。再试两次，各自改变一个条件。

- 保持 `R.dataflow()`，换成 `ExternalAffine` 的显式外部调用。即使函数名与 `Composite` 相同，匹配器也看不见那三次计算，模块没有改变。
- 保持三次运算，用 `ToNonDataflow` 改成普通绑定。[识别出相连的表达式](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/fuse_ops.cc#L1105-L1115)和[把它们提取为融合函数](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/fuse_ops.cc#L765-L785)是两步。这一版的提取只处理 dataflow 块，普通绑定即使匹配成功，也没有生成新函数。

还有一种更难发现的情况。保留三个运算，但把加法结果也交给调用者。模式仍然匹配，库却只答应写出 `Y`。所以匹配成功后，要让一个检查函数决定能否接受这次替换。

第五章的[单列实验](../../../../examples/tvm/placement.py)使用了同样形状的模式，并在 `FusionPattern` 上加了下面的检查。这里把 `has_leaking_intermediate_variables` 简写为 `leaks`。

```python
def check(ctx):
    return not leaks(ctx)
```

[这个检查](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/backend/utils.py#L77-L96)正好用到第二章的两种出口。中间变量本身就能出数据流块，要拒绝。它若留在块内，还有没有组外的表达式要用它，例如构造返回元组？有也要拒绝。[实验开头](../../../../examples/tvm/results/placement.txt)的 `ReturnMM` 和 `ReturnAdded` 都原样保留。单列版则允许提取。那次设置了 `annotate_codegen=False`，提取后交给 TVM 自己生成循环，才有机会继续做 `compute_at`。

外部库往往还要检查形状、精度、偏置广播和布局。TVM 的 [cuBLAS 接入代码](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/backend/cuda/cublas.py#L49-L83)就先做了上面的中间值检查，再考虑具体的矩阵条件。本章的 `course` 只是用于观察调用和分组的例子。

这种让外部后端参与生成代码的方式称为 BYOC（Bring Your Own Codegen）。本实验做到了提取和标注。要完成接入，还需要后端提供代码生成器，由 [`RunCodegen`](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/run_codegen.cc#L73-L86) 改写入口调用，调用外部代码生成器，把生成的运行时模块挂到模型上。例如，外层的 `course` 会让编译器[查找代码生成器 `relax.ext.course`](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/run_codegen.cc#L189-L202)。前面注册的 `course.affine_relu` 供 VM 调用，不能用来生成代码。

回看开头的两条路。查到调度时，我们手里有一份可继续修改的循环，还要把它编译成可调用函数。写好外部调用时，循环已经藏在接口另一边，得保证创建 VM 时能找到实现。两条路最终都要回答同一个问题，计算函数写进的那块空间，怎样成了调用者手里的张量？[下一章](./07_runtime.md#_3-为计算函数准备输出参数)会沿 `%4` 把它追到底。

### 实验复现

复现模型成功用上记录的实验时，把 [apply_record.py](../../../../examples/tvm/apply_record.py) 与 [first_build.py](../../../../examples/tvm/first_build.py) 放在一起，运行 `TVM_NUM_THREADS=1 python apply_record.py`。三份脚本都用独立的临时目录，新进程之间不会沿用别的实验的数据库。

[手写与搜索的同场对照](../../../../examples/tvm/compare_schedules.py)另需 [loops.py](../../../../examples/tvm/loops.py)、`selection.py` 和 `first_build.py`，在同一目录运行 `TVM_NUM_THREADS=1 python compare_schedules.py`。[记录](../../../../examples/tvm/results/compare_schedules.txt)从 `[comparison]` 开始，保存所有构建输入、误差和九轮计时。使用的是 Ryzen 9 7945HX、LLVM 14，`OMP_NUM_THREADS` 和 `OPENBLAS_NUM_THREADS` 也设为 1。

单独复查调优数据库和外部函数时，把 [selection.py](../../../../examples/tvm/selection.py) 与 [first_build.py](../../../../examples/tvm/first_build.py) 放在一起。使用启用 LLVM 的 TVM v0.20.0、NumPy 和本地 C++ 工具链，新开进程运行 `TVM_NUM_THREADS=1 python selection.py`。调优使用临时空目录。[输出节选](../../../../examples/tvm/results/selection.txt)从最后一轮汇总开始，保留了这一次的排名、采样决定、构建输入和两次外部接入实验。重新测量时，排名、选中的循环与耗时都可能变化。
