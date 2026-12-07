---
order: 4
title: AOT 与联合图优化
updated: 2026-11-30
---

# AOT 与联合图优化

Pre-grad 已经整理了高层图。接下来，AOT 把张量修改、别名和求导关系转成后端可以处理的计算图。这个阶段有两组紧密相关的选择：**怎样改写图中的计算，以及反向究竟保存哪些值、重算哪些值。**

例如，同一段 Attention 可以展开为矩阵乘、缩放和 softmax，也可以用 SDPA 表达；同一个 sigmoid 梯度可以读取前向保存的结果，也可以从输入重新求 sigmoid。这些程序表达相同的计算关系，却给后端留下了不同的融合、存储和算法选择机会。

## 2.1 阶段流程

AOT 的输入仍是 FX 图。它分析输入是否被修改、哪些输出共享存储，把适用的操作函数式化，并按分解表把复合操作展开。需要梯度时，AOT 借助 autograd 记录前向和反向，得到一张**联合图**：图中同时有产生输出的计算，以及由输出梯度计算输入梯度的计算。

```text
Pre-grad 后的 FX 图
    ↓ 分析修改/别名，函数式化，按配置分解算子
    ├─ 推理：得到待编译的前向图
    │           ↓ Joint graph 这组图规则
    │        前向编译回调
    │
    └─ 训练：记录联合前反向图
                ↓ Joint graph 这组图规则
             选择保存集合，切出前向图和反向图
                ↓                    ↓
             前向编译回调          反向编译回调
                └─────────┬──────────┘
                     Post-grad → 后端
```

训练路径中的“保存集合”会改变函数接口。假设用户只返回一个 loss，编译后的前向还可能返回反向需要的张量；AOT 的运行包装把这些额外结果保管起来，在反向调用时传入。用户看到的返回值仍按原函数组织。

[`compile_fx.partition_fn`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2466)先运行联合图规则，再调用划分器。推理通过 [`compile_fx_forward`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2674)运行同一组适用的图规则。因而名称中的 Joint graph 也会出现在推理日志中。

规则驱动 [`joint_graph_passes`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/joint_graph.py#L699)的主要顺序是：

```text
ATen 表达规范化 → 自定义前置规则 → 无效操作清理
    → uniform 常量折叠 → early patterns
    → 可选 AutoChunker → 分组执行 pattern 规则
    → 随机数相关改写 → 自定义后置规则 → 图收尾
```

Attention 和 pad_mm 注册到图规则集合中。下面按常量、计算模式、尺寸选择和训练划分展开；两个 pattern 的相对执行由注册到的规则集合及匹配情况决定。

## 2.2 常量传播与折叠

### 常量怎样沿计算图传播

**常量传播把已知值传给后续节点；常量折叠利用这些值提前完成计算，再用结果替换原节点。** 按依赖顺序处理图时，一个节点的输入若都已知，而且操作的行为允许提前求值，它的输出就可能继续成为下一个节点的已知输入。这样可以消去一整段运行时计算。

已知信息可以来自程序中的字面量、常量张量，以及采用固定权重的推理编译。shape 和 dtype 用于判断计算的形状与类型，张量的元素值还需要单独确定。例如，形状已知的 `x * 3` 仍依赖每次传入的 x。

常量结果的表示会影响折叠是否划算：

| 常量结果 | 保存方式 | 主要成本 |
|---|---|---|
| 标量，如 `2 * 3` 的结果 | 直接保存数值 6 | 少量编译期计算 |
| 元素各不相同的张量 | 保存求值后的常量数据 | 编译期求值、常量存储与产物体积 |
| 所有元素相同的张量 | 保存形状、dtype 和一个填充值 | 后续生成或使用这些元素的成本 |

编译器会在省下的运行时工作与提前求值、保存结果的成本之间作选择。操作的副作用、数值行为和共享存储关系也要得到保留。

参数冻结提供了更多可提前求值的输入：在启用 freezing 的推理路径中，满足条件的模型参数可以作为固定权重参与优化。相关入口是 [`freeze`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/freezing.py#L74)。训练中持续更新的参数则需要保留其运行时读取。

### Joint graph 中的 uniform 常量折叠

Joint graph 的 [`constant_fold_uniform_value`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/joint_graph.py#L501)选择了上表中“所有元素相同”的结果作为替换对象，使用一次 `full` 表达它们。这个具体策略可以减少常量运算，同时控制常量数据的保存成本。

考虑长度为 4 的输入 x：

```python
c = torch.full((4,), 2.0)
y = x + c * 3
```

`UniformValueConstantFolder` 沿依赖求值，发现 `c * 3` 的每个元素都是 6。替换后，后端处理的是 `x + full((4,), 6)`：

```text
full(shape, 2) → 乘 3 → 每个位置都是 6
                     ↓
               full(shape, 6)
```

后续 Lowering 还可以把填充值 6 直接放入使用它的表达式。若结果是 `[2, 3, 5, 7]`，就需要另一种常量表示与相应的折叠路径；uniform 规则处理的是常量折叠中的这一类结果。

替换前还要检查能否保持原张量的布局、dtype 和别名关系。当前实现要求待替换结果为连续布局，并统计常量存储的别名数量。一个常量若与其他值共享存储，重新构造 `full` 可能改变可观察的修改关系，因此该规则会保留它。这些条件解释了为什么“值已知”之后还需要一次替换合法性判断。

### 对照任务

[graphs.py](../../../../../examples/pytorch-compiler/inductor/stages/graphs.py)直接运行真实常量规则，并捕获下一节需要的前反向图。以下命令从 blog 根目录、课程 Python 环境运行：

```bash
python examples/pytorch-compiler/inductor/stages/graphs.py aot
```

查看 `constant_before.py`、`constant_after.py` 和 `runtime_after.py`。把常量乘数从 3 改成 5，再运行；指出哪一部分在编译时改变，哪一部分仍依赖调用时的 `x`。完整参考输出见[阶段实验](./reference_results.md#stage-results)。

## 2.3 计算模式识别与替换

### 从运算组合恢复整体语义

同一种计算可以由多个基础操作组合表达，也可以由一个复合操作表达。基础操作便于逐个分析和变换；复合操作保留了整段计算的含义，让后端有机会选择专门的算法。**计算模式识别与替换，就是在图中找到符合某条规则的操作组合，并把它改写成另一种等价表达。**

一条规则包含三部分：**待匹配的计算结构、替换后的计算，以及允许替换的条件。** 计算结构描述操作之间怎样连接，输入参数留作占位；条件检查形状、类型、标量参数和使用关系；替换描述如何用匹配到的输入构造新计算。

规则执行时，匹配器从候选节点出发，沿输入连接检查操作和参数，把模式中的占位参数对应到实际图节点。匹配成功后，再执行额外条件检查。通过检查的规则构造替换子图，将原结果的使用者接到新结果上，并清理已无用途的旧节点。若中间结果还被子图之外的操作使用，规则需要保留这些结果，或放弃这次替换。

```text
规则：计算结构 + 适用条件 + 替换计算
                         ↓
实际 FX 子图 → 结构匹配 → 条件检查 → 构造替换子图 → 更新结果的使用关系
```

在 Inductor 中，[`register_replacement`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/pattern_matcher.py#L1828)支持用函数描述原计算和替换计算，再将它们追踪成规则所需的图。[`PatternMatcherPass.apply`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/pattern_matcher.py#L2609)负责寻找匹配并执行规则；规则可以通过 `extra_check` 补充适用条件。Joint-graph 和 Post-grad 都能使用这套机制，各自注册适合该阶段的规则。

优化收益取决于替换后怎样执行：有的规则减少重复计算，有的合并原本分开的操作，还有的恢复整体计算语义，使后端能够采用访存更少的算法。专用实现通常对形状、dtype 或设备有要求；匹配阶段检查可用性，后续实现选择与调优继续决定怎样执行。

### Attention 的整体识别

Attention 的核心计算结构是：

```python
scores = (q @ k.transpose(-2, -1)) * scale
prob = scores.softmax(dim=-1)
out = prob @ v
```

若 `q` 为 `[B,H,L,D]`，`k` 为 `[B,H,S,D]`，`scores` 的形状就是 `[B,H,L,S]`。最后一维是每个 query 要归一化的 key 范围。把这组操作替换成 SDPA 后，后端得到“计算缩放点积注意力”的整体请求，可以选用避免完整写出分数矩阵的实现。

这个机会来自整体语义：只看单个 `mm` 或 `softmax`，优化器很难把沿 key 维度的归约和随后乘 `v` 组织成分块 Attention。

### 匹配结构之后还要检查什么

[`_sfdp_pattern_2` 与 replacement](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/fuse_attention.py#L65)直接体现了“乘缩放因子”的版本。注册器把示例函数追踪成模式，匹配时检查真实子图，随后通过额外条件验证参数。

几个条件各自对应具体语义：

| 信息 | 决定 |
|---|---|
| 两次矩阵乘和转置的连接、softmax 维度 | 是否确实在每个 query 的 key 范围上归一化 |
| 缩放因子的乘/除方式 | replacement 应传 `scale` 还是它的倒数 |
| mask 的形状、dtype、广播和运算方式 | 哪些位置被屏蔽，或加上怎样的偏置 |
| Q/K/V 的 dtype、device，精度配置 | 可否使用对应实现并遵守精度要求 |
| dropout、额外使用者 | 是否存在相应模式，原子图的其他结果能否保留 |

[`_sfdp_params_check`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/fuse_attention.py#L946)检查 dtype、device、mask 和 CUDA FP32 精度要求；[`_sfdp_extra_check`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/fuse_attention.py#L1006)还检查缩放因子的形式。某些条件由模式结构直接限制，另一些由这些函数检查。

把 softmax 改成逐元素 sigmoid 后，各位置独立计算激活，整行概率和为 1 的归一化关系消失，原 SDPA 模式应当保留为普通运算。另一种容易忽略的变化是返回 `prob`：调用方需要整张概率矩阵时，编译器还必须产生这份结果。

### 归一化轴的回归对照

softmax 的轴决定哪些分数共同归一化。对 `[B,H,L,S]`，`dim=-1` 沿 key 计算；改成 `dim=-2` 就改成了沿 query 计算，即使 L 与 S 相同也具有不同语义。

本次固定环境中，输入为 `[2,4,32,64]` 的 Q/K/V，`dim=-1` 经 SDPA 替换后通过数值检查；`dim=-2` 也发生替换，但相对 eager 的最大绝对误差为 **0.6694**，数值检查失败。这个版本相关的反例保存在[报告](../../../../../examples/pytorch-compiler/inductor/stages/results/attention-axis-regression/report.json)中，可用 [attention_axes.py](../../../../../examples/pytorch-compiler/inductor/stages/attention_axes.py)重现。其具体缺陷位置还需进一步隔离；改变归一化维度时，应把该行为作为待修复的正确性问题追踪。

### 源码与实验任务

[gpu.py](../../../../../examples/pytorch-compiler/inductor/stages/gpu.py)提供相同输入下的两个版本：

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py attention
python examples/pytorch-compiler/inductor/stages/gpu.py attention_sigmoid
```

比较 `joint_before.py`、`joint_after.py` 中的 softmax、bmm 与 SDPA 节点，再看 `output_code.py` 最终调用的实现。解释逐元素 sigmoid 与沿 key 维度 softmax 的差别。数值比较采用浮点容差，因为不同 Attention 实现的归约次序和中间精度可能不同。

## 2.4 矩阵尺寸 padding

### 对齐为什么可能更快

矩阵乘实现通常按 tile 处理数据。尺寸与实现的分块、向量访问要求匹配时，能够减少尾块处理并采用更合适的计算路径。padding 把边界补齐，让矩阵乘处理更规整的尺寸；随后取回原输出范围。

设 `A:[M,K]`、`B:[K,N]`。若只把 K 补到 K′，需要给 A 的额外列和 B 的额外行填零：

```text
A′ = [A | 0]       B′ = [B]
                       [0]
A′B′ = AB
```

这使乘加数从约 `2MKN` 增加到 `2MK′N`，还可能增加输入复制和临时存储。如果 M、N 也补齐，输出只取前 M 行、N 列。尾部零保证原区域的数学结果，浮点实现仍按容差比较。

### 合法候选和有收益候选

[`can_pad`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pad_mm.py#L97)检查设备、dtype、尺寸和候选条件；[`_should_pad`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pad_mm.py#L498)进一步判断性能：

```text
计算要补的长度
    → 是否强制观察 padding
    → 特定形状规则 / 计算强度筛选
    → 查已有决策缓存
    → 构造代表输入，测量原方案和 padding 方案
    → 按收益余量选方案，缓存决定
```

实际成本取决于输入来自哪里。已有输入需要显式补零时，要计算搬运成本；上游计算能够直接生成 padded 布局时，额外复制可能被后续优化吸收。`should_exclude_padding_time` 正是在判断这类上下文。

当前 [`is_padded_faster`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pad_mm.py#L438)默认要求原耗时大于 padding 耗时的 1.1 倍，给额外内存操作留出余量。这个数是该版本的启发式参数。

```bash
python examples/pytorch-compiler/inductor/stages/gpu.py pad_default
python examples/pytorch-compiler/inductor/stages/gpu.py pad_forced
```

两次使用 `256×255` 乘 `255×256` 的 FP16 输入。先找 `joint_after.py` 中尺寸和补零的变化，再比较实际代码与耗时。`pad_forced` 显式打开 `force_shape_pad`，用途是观察改写结果；默认选择另由 `pad_default` 记录。改变 K 到已经对齐的 256 后，预测还剩下什么改写机会。

## 2.5 保存集合与重计算

### 前向结束时留下什么

求导确定梯度的计算关系，前反向之间传递什么仍有选择。以 `loss = sigmoid(x).sum()` 为例，令 `s = sigmoid(x)`：

```text
上游传入 loss 的梯度 g
每个 x 的梯度 = g × s × (1 - s)
```

反向需要 s，可以在前向保留 s，也可以保留 x 并在反向重算 s。保存意味着延长存储活跃期，并在反向读取；重算意味着再次读取依赖、增加算术。对于容易融合的逐元素链，重算可以减少中间值的保存与读取。矩阵乘等代价较高的计算往往更值得保存结果。

在 `graphs.py aot` 的实际输出中，采用同一套 Inductor 分解规则：

```text
default_partition：
    forward(x)  → loss, saved_s
    backward(saved_s, g) → dx

min_cut_rematerialization_partition：
    forward(x)  → loss, saved_x
    backward(saved_x, g) → 重算 sigmoid(saved_x) → dx
```

这里 s 与 x 一样大，因此两种保存集合的张量字节数相同。差别在于保存的是哪个值、反向包含什么计算；其他图中还会改变保存字节数。脚本同时比较三组输入的前向结果和梯度。

<a id="source-decision"></a>

### 最小割怎样把保存代价变成决定

保存集合必须足够支持反向。可以把每个可保存的张量想成一个接口：接口前面是产生它的计算，接口后面是使用它的计算。跨过前反向边界的接口需要传递张量，并承担存储成本。

划分器据此建立网络：为值建立输入侧和输出侧节点，二者之间的边赋予保存成本；计算依赖以及必须位于前向/反向的节点添加约束。切断一组有限成本的边，相当于选择把这些值作为接口保存，其余允许的计算在反向重建。最小割寻找满足约束、估计成本较小的集合。

若网络只按字节数收费，可能选择在反向重做很昂贵的矩阵乘。因此 [`solve_min_cut`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L2442)还结合可重算操作集合、随机性、使用距离、融合机会等约束，并调整节点权重。它是在一套受约束的成本模型内选择保存集合。

这条调用路径中，三个函数各完成一步：

```text
min_cut_rematerialization_partition：识别前向需要和反向需要的节点
    ↓
choose_saved_values_set：根据内存预算配置本次选择
    ↓
solve_min_cut：添加约束和保存成本，求出要保存的 FX 节点
    ↓
从联合图提取新的 forward / backward
```

[`choose_saved_values_set`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L3446)在默认预算 1 下采用一次受约束的最小割结果。较低预算会继续尝试更积极的重算方案。下面保持默认预算，跟踪长度为 4、dtype 为 FP32 的 x。

**先决定哪些操作可以重算。** `solve_min_cut` 内的 [`should_ban_recomputation`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L2536)包含以下判断，两段之间还有 view 等专用处理：

```python
if node.meta.get("recompute", None) == CheckpointPolicy.MUST_SAVE:
    return "marked MUST_SAVE"
```

```python
if min_cut_options.ban_if_not_in_allowlist:
    if not op_types.is_recomputable(node):
        return "not in recomputable allowlist"
```

输入 x 必须从调用方获得，不能在反向凭空重新产生。sigmoid 属于可重算的逐元素操作；这个例子没有强制保存标记，反向使用它的乘法、减法也适合逐元素组合。因此它能进入“保存结果或重新计算”的比较。矩阵乘通常会受到重算集合的限制，即使其结果很大，也需要先通过这一层判断。

**再计算保存一个值的成本。** [`get_node_weight`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_functorch/partitioners.py#L2601)从张量字节数出发，按离反向的距离调整权重。已经需要独立存储的值使用调整后的权重；原本可以融合的值再乘 2：

```python
if is_materialized(node):
    return mem_sz, None
else:
    return mem_sz * 2, None
```

保存一个原本能融进计算链的值，可能增加写出和再次读取；这个倍数用来表达这种额外成本。它是划分器的估计权重。这里的 `is_materialized` 分析联合图中的融合可能性，GraphLowering 的 buffer 还没有建立。

本次实际捕获到的选择为：

| 候选值 | 张量数据量 | 距离与物化启发式调整后的保存权重 | 最小割选择 |
|---|---:|---:|---|
| x（`primals_1`） | 16 字节 | 19 | 保存 |
| s（`sigmoid`） | 16 字节 | 34 | 在反向重算 |

网络为每个值 v 添加 `v_in → v_out`，这条边的容量就是保存权重。依赖和禁止重算等约束采用无限容量。求解后，源码把跨越割的值边还原成 FX 节点，组成保存集合。这个例子选中了 x 对应的边；前向仍计算 s 来得到 loss，反向则从保存的 x 再次求出 s。

可以用[练习入口](../../../../../examples/pytorch-compiler/inductor/stages/practice.py)查看这一决定的真实记录：

```bash
python examples/pytorch-compiler/inductor/stages/practice.py aot --policy baseline
```

`n4/report.json` 中的 `cuts` 保存边、权重和是否被割开；`forward.py`、`backward.py` 保存实际函数。对照它们回答：哪条边使 x 必须来自前向？最终割开的边又如何对应前向的额外返回值？

### 返回值与反向保存值

把模型改成 `return s.sum(), s`，s 本身就成为用户输出，必须由前向产生并保持可用。反向也有机会利用它。当前实验中，划分后的前向返回 loss、用户需要的 s，以及供反向使用的 s 的别名表示；反向直接用保存结果求导。

由此要同时追踪三件事：用户输出、反向保存集合、底层共享存储。只数前向返回了几个 FX 节点，会漏掉别名共享关系。

### 保存策略的局部修改

在 [local_policies.py](../../../../../examples/pytorch-compiler/inductor/stages/exercises/local_policies.py) 完成 `should_save_activation(node)`：对结果至少有 64 个元素的 `aten.sigmoid.default` 返回 True，其他节点返回 False。这里只使用静态形状，大小从 `node.meta["val"].numel()` 取得。64 是练习设置的分界，用来比较两种策略。

运行器已经把这个判断接到 AOT 的 partition 回调。你的函数选中节点后，回调执行下面一行，再调用原来的划分器：

```python
node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
```

```bash
python examples/pytorch-compiler/inductor/stages/practice.py aot
```

对比 4、63、64 个元素的输出，检查标记出现在哪个节点、反向是否重新计算 sigmoid、前向具体保存了什么。运行器会比较三组数值和梯度，并打印保存集合。策略只作用于本次联合图。

`MUST_SAVE` 在上述判断中约束 sigmoid 的重算。划分器仍会选择具体的保存位置：例如可以把只依赖 s 的 `s*(1-s)` 提前到前向，再保存这个派生结果。顺着前向返回值和反向参数确认实际接口，能看清一项局部约束怎样影响整张图。

### 可选：改变梯度所需的值

比较 `save_sigmoid_fw.py`、`recompute_sigmoid_fw.py` 及对应的反向文件，画出 s 和 x 跨过前反向边界的路径。再查看 `returned_sigmoid_*`，解释为什么图中额外的别名节点可以引用同一份 s。

然后在 `partition_case` 的函数中把 loss 改成 `(s * s).sum()`，保留“是否返回激活”的分支：

```python
s = x.sigmoid()
loss = (s * s).sum()
return (loss, s) if return_activation else loss
```

保持两种划分器都运行，预测反向会保存或重算什么，并用梯度检查核对。记录前后向各自的输入、输出及关键计算。

## 2.6 进入 Post-grad

AOT 完成后，后端收到一张具有明确输入、输出和修改约定的 FX 图。训练时前向图、反向图分别继续编译。下一章会把这些图中的冗余操作、可替换子图和安全的原地更新进一步整理，为构造循环与存储 IR 做准备。

下一章：[Post-grad：面向后端的图优化](./03_post_grad.md)。AOT 的整体机制也可对照 [PyTorch 官方重计算教程](https://docs.pytorch.org/functorch/stable/notebooks/aot_autograd_optimizations.html)；具体函数与配置以上文固定版本源码为准。
