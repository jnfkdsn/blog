---
order: 3
title: Pre-grad：高层图改写
updated: 2026-11-28
---

# Pre-grad：高层图改写

Inductor 拿到 FX 图后，首先可以改变的，是图中计算的组织方式。卷积后面的 BatchNorm 可以转移到卷积参数上；拆开后原样拼回的张量可以直接使用原输入；几个独立的小矩阵乘可以组织成一次批量矩阵乘。这些选择改变了后端将要实现的计算，因此适合在高层算子及其连接关系还清楚时进行。

Pre-grad 就承担这部分工作。它接收 FX 图、参数和输入元信息，匹配可改写的结构，检查形状、使用关系和状态，再生成新的 FX 节点。处理后的图交给 AOT，继续进行函数式化、分解和训练图处理。

本章依次展开这四类优化：Normalization Pass、独立分支批量化、split/cat 整理、高效 Conv–BN 参数变换。源码和实验使用 PyTorch `2.14.1+cu126`，commit `5c4886908584029761b579af026dcfb627c84070`。完整阶段位置见[编译流程](./pipeline.md#map)。

## 1.1 阶段流程

### 图、规则与改写结果

FX 节点保存一次调用的目标、参数，以及谁使用它的结果。节点的 `meta` 还可以提供形状、dtype 和设备。例如下面的图中，BN 的输入指向卷积节点，卷积节点的 `users` 中记录 BN：

```text
x ──→ conv ──→ bn ──→ output
       ↑       ↑
      W, b    γ, β, running_mean, running_var
```

规则用这些信息回答三个问题：是否出现了目标结构；改写能否保持这段程序的行为；该生成哪些节点、把原来的使用者接到哪里。Conv–BN 规则沿 BN 的输入找到卷积，再检查 BN 是否使用运行统计量、卷积结果是否还有其他使用者，最后用一个新调用替换二者。

Pre-grad 此时仍要面对原地修改、共享存储和模块状态。比如 BN 在训练模式下会使用当前 batch 的统计量并更新状态；`split` 的结果与输入共享存储。这些行为都会影响规则能够采用的变换。

### 规则的执行顺序

[`pre_grad_passes`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pre_grad.py#L336)组织这一阶段。默认 Torch IR 路径的主要顺序如下，图中箭头表示同一张 FX 图依次接受处理：

```text
输入 FX 图 + example_inputs / 节点元信息
    │
    ├─ 基础整理、fuse_fx
    │    处理兼容调用形式；固定参数 Conv–BN 折叠等（1.5 节）
    │
    ├─ 根据配置和设备选取规则
    │
    ├─ normalization_pass                         1.2 节
    │    统一调用目标、参数和维度写法
    │
    ├─ group_batch_fusion_passes                   1.3 节
    │    寻找可以组合的独立分支，生成批量运算
    │
    ├─ 按配置顺序执行其余 pattern passes          1.4 节
    │    例如 merge_splits_pass、split_cat_pass
    │
    ├─ efficient_conv_bn_eval_pass 等专用规则     1.5 节
    │
    ├─ 自定义 Pass、拓扑顺序整理及其他收尾
    │
    └─ graph.lint() → gm.recompile()
            ↓
        更新后的 FX GraphModule → AOT
```

规则顺序有实际作用。规范化先把切分尺寸和维度写明确，后面的 split/cat 规则就能比较区间。分支批量化会新建 `stack`、`split` 等操作，后续整理规则又有机会化简它们。

规则在 `lazy_init()` 导入实现模块时完成注册。对于 pattern 规则，注册信息把“要匹配的结构”和“匹配后执行的改写函数”放入一个 `PatternMatcherPass`；`PRE_GRAD_PATTERNS` 再按 Pass 名称保存它们。驱动调用所选 Pass 的 `apply(gm.graph)`，匹配器从候选节点沿输入关系识别结构，检查条件后调用改写函数。分支批量化另外使用候选分组与独立性搜索，第 1.3 节会展开这条路径。

改写还可能把新节点插到其输入节点前面。收尾的拓扑排序把定义放到使用之前；`graph.lint()` 检查节点顺序、归属等图结构；`gm.recompile()` 根据更新后的图重建 Python `forward`。数值关系由具体规则和数值对照检查。

这些规则由配置选取。当前环境中，`pre_grad_fusion_options` 初始为 `{}`，高效 Conv–BN 规则的开关也为关闭。运行特定实验时会显式开启相应选项；设备过滤在 [`_resolve_pre_grad_fusion_options`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pre_grad.py#L302)中完成。另有 `is_predispatch` 路径，采用另一组 ATen 图规则。

### 实验入口

[models.py](../../../../../examples/pytorch-compiler/inductor/pre_grad/models.py)保存输入模型，[observe.py](../../../../../examples/pytorch-compiler/inductor/pre_grad/observe.py)用 `symbolic_trace` 构造便于阅读的 FX 图，并调用上述真实规则。形状等元信息由小输入执行一次得到；Dynamo 正常捕获时会提供对应元信息，常借助 FakeTensor 推导。Conv–BN 实验保留模块调用，以便直接观察模块模式的检查。

脚本保存每一步的 FX `forward`，并更换三组输入数值检查结果。后面的命令均从 **blog 仓库根目录**运行，使用已配置的 PyTorch 环境；观察规则只需要 CPU。GPU 性能实验另用 [benchmark.py](../../../../../examples/pytorch-compiler/inductor/pre_grad/benchmark.py)，将改写前后的图交给相同设置的后端编译。运行输出写入 `pre_grad/runs/`，选定结果已保存在[参考材料](./reference_results.md#pre-grad-results)中。

## 1.2 Normalization Pass：统一算子调用形式

### 规范化处理什么

同一个张量操作可以有多种 Python 写法：既可以调用张量方法，也可以调用函数；维度可以用负数表示；有的参数还可以省略。Normalization Pass 根据操作的语义和节点元信息，把这些写法整理成统一、明确的表示，方便后续规则识别和处理。

例如，输入 `x.shape == (2, 12)`，下面是同一次 split 调用在规范化前后的写法：

```python
# 规范化前
parts = x.split(4, dim=-1)

# normalization_pass 之后
parts = torch.split(x, [4, 4, 4], dim=1)
```

两种写法都沿第二维切出三个 `[2,4]` 的张量，元素内容和顺序相同。变化发生在编译器对这次调用的描述上：

| 变化 | 整理后的信息 |
|---|---|
| `x.split(...)` → `torch.split(x, ...)` | 方法调用统一为函数调用，输入张量显式放在参数中 |
| `4` → `[4,4,4]` | 从“每段最多 4 个元素”展开为每段的具体长度 |
| `dim=-1` → `dim=1` | 根据输入 rank，将最后一维换成明确的维度编号 |

split 操作仍在图中。编译器现在可以直接读出各段长度和切分维度，后续规则无需再分别解释这些写法。

### 元信息与源码中的决定

[`normalize_split_base`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/split_cat.py#L169)从 split 节点的 `example_value` 取得各段形状，构造尺寸列表；负维度则根据输入 rank 换算。接着它新建规范形式的函数调用，把使用者转接过去、复制元信息，最后删除旧调用节点。

这里使用的是张量形状。`x` 中装的是随机数还是全零，都得到 `[4,4,4]`；若第二维变为 10，同样的 `split(4)` 会得到长度 `[4,4,2]`。这个实现遇到无法写成具体整数的切分长度时，会保留原形式。

Normalization Pass 还注册了其他算子的规范化规则。例如 [`normalize_cat`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/split_cat.py#L319)整理拼接的调用形式与维度。在配套案例中：

```python
# 规范化前
joined = torch.cat([parts[0], parts[1], parts[2]], dim=-1)

# 规范化后
joined = torch.cat([parts[0], parts[1], parts[2]], dim=1)
```

此时 split、取出各段的节点和 cat 都保留下来。规范化把它们表达得更明确；第 1.4 节的 split/cat 规则会进一步利用这些信息判断能否消除整段拆分与拼接。

### 规范化的作用与成本

统一表示让后续优化共用一套参数解释。否则，每条规则都要重复处理方法调用、函数调用、负维度和尺寸推导，规则实现和匹配分支都会增多。

规范化需要在编译时读取元信息、改写节点。对上面的 split 和 cat，运行时承担的张量工作保持相同，收益主要体现在后续规则更容易识别可优化的结构。

### 观察与修改

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py split_ordered
```

打开生成的 `split_ordered.txt`，对照 `before` 和 `normalized` 两段：找到 split 的调用形式、切分长度、维度，以及 cat 的维度。检查这两段各保留了哪些操作。

在 `models.py` 的 `SplitRoundtrip.forward()` 中，把 split 调用改成 `torch.split(x, [4,4,4], dim=1)`，重新运行同一命令。规范化还会修改哪个操作的参数？

## 1.3 独立分支的批量化

### 批量化怎样改变计算

计算图中经常有多个互不依赖、执行同一类操作的分支。分别处理这些分支，会重复准备和提交计算；每份工作较小时，也可能难以充分利用设备。分支批量化把这些工作组织成一份更大的计算，再将各部分结果交给原来的使用者。

一种常见做法是增加一个批量维，用它区分原来的分支：

```text
改写前：输入 0 → 运算 → 结果 0
        输入 1 → 运算 → 结果 1
        输入 2 → 运算 → 结果 2

改写后：输入 0、1、2 → 堆叠输入 → 批量运算 → 拆出结果 0、1、2
```

批量运算中第 `i` 份结果要与原来第 `i` 个分支的结果对应。对于逐元素操作，新增维度只是多组织了一批元素；对于带归约的操作，还要保持各分支原来的归约范围。例如组合 LayerNorm 时，每个分支仍分别计算自己的均值和方差。

规则据此选择可以组合的节点：它们执行的操作及参数需要兼容，输入形状要支持选定的打包方式，分支之间没有先后依赖，改写还要保持输出的使用和修改行为。具体怎样打包由操作决定；共享输入时，也可以通过拼接参数扩大一次计算的规模。

收益来自更集中的计算组织和可能减少的调用开销，新增成本主要是输入或参数的打包、临时存储及结果处理。后端会为这些工作生成具体的 kernel 或库调用。比较最终程序时，需要把打包和计算一起计时。

### 批量化规则的范围与分工

`group_batch_fusion_passes` 根据配置选取已注册的规则。当前 Pre-grad 中的代表规则包括：

| 操作 | 规则名 | 组合方式与关键条件 |
|---|---|---|
| Linear | `batch_linear`、`batch_linear_lhs` | 堆叠为批量矩阵乘，或共享输入并拼接权重；检查形状、输入关系及使用者 |
| ReLU、Sigmoid、Tanh | `batch_relu`、`batch_sigmoid`、`batch_tanh` | 堆叠同形状输入，执行逐元素运算，再拆出结果；规则还区分原地操作等属性 |
| LayerNorm | `batch_layernorm` | 保持各分支的归一化范围；检查输入、参数形状、`normalized_shape` 和 `eps` |
| Clamp、NaN 替换 | `batch_clamp`、`batch_nan_to_num` | 堆叠输入统一处理；检查形状、上下界或替换参数及使用者信息 |

这些规则通过 [`register_fusion`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L118)登记到 Pre-grad 注册表中。每条规则提供两项工作：`match` 判断节点是否适用，并产生候选分组键；`fuse` 为选中的节点生成组合后的计算。公共驱动负责搜索候选、筛选互不依赖的节点和检查组大小，再调用对应的 `fuse`。

不同规则共用这套搜索流程，生成的操作各有区别。[逐元素规则](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L1170)生成 `stack → 原逐元素操作 → unbind`；linear 则需要组织矩阵乘的输入和权重。下面用 linear 展开分组、改写和成本分析。

### Linear 案例：独立输入的批量矩阵乘

设三个输入均为 `[M,K]`，三个权重均为 `[N,K]`，无偏置。原程序分别执行：

```python
y0 = F.linear(x0, w0)  # x0 @ w0.T
y1 = F.linear(x1, w1)
y2 = F.linear(x2, w2)
return y0, y1, y2
```

批量化后，计算关系为：

```python
xs = torch.stack([x0, x1, x2], dim=0)      # [3, M, K]
ws = torch.stack([w0, w1, w2], dim=0)      # [3, N, K]
ys = torch.bmm(xs, ws.transpose(1, 2))     # [3, M, N]
y0, y1, y2 = torch.unbind(ys, dim=0)
return y0, y1, y2
```

批次下标选择原来的分支，矩阵乘的两条维度仍然完成同一个点积。最后的 `unbind` 把每个分支的结果交回原来的使用者。

[`PreGradBatchLinearFusion.match`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L636)把节点放入候选组。键中包括输入与权重形状、是否有偏置，以及输入取自哪个容器等条件。同组节点才能构造上面的 stack；`[16,8]` 和 `[12,8]` 两种权重会进入不同组。

候选组还要经过 [`find_independent_subset_greedy`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L1490)：沿节点的输入查找传递依赖，逐个选出互不依赖的节点。下面的第二层必须等待第一层结果，所以无法与第一层一起构成这次批量计算：

```python
a = F.linear(x, w1)
b = F.linear(a, w2)
return a, b
```

输出的使用方式也参与检查。[`is_linear_node_can_be_fused`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L619)要求输入和权重是二维张量，并排除结果被原地修改的使用者；改写后新增的多输出视图 `unbind` 涉及 autograd 对原地修改的约束。

### Linear 案例：共享输入与权重拼接

如果几个分支使用同一个 `x`，还有更直接的组织：

```python
# x: [M,K]，w0: [N0,K]，w1: [N1,K]，w2: [N2,K]
w = torch.cat([w0, w1, w2], dim=0)
y = torch.mm(x, w.T)                       # [M,N0+N1+N2]
y0, y1, y2 = torch.split(y, [N0,N1,N2], dim=1)
```

每段输出列对应原来一组权重，输入 `x` 直接供大矩阵乘使用。三个输出宽度可以不同，权重拼接要求其输入维度 `K` 相同。

[`BatchLinearLHSFusion`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/group_batch_fusion.py#L489)的分组键包含 **输入 FX 节点本身**。两个张量数值相同，只有在图上表达为同一个输入节点时，才满足这条共享输入规则。变换随后新建权重 cat、矩阵乘和输出 split，转接原分支的使用者。有偏置时还会相应拼接偏置并使用 `addmm`。

### 筛选条件与实际收益

分支批量化按照候选键、依赖和组大小等条件选择组合。当前默认最小组大小为 5；配套小实验显式设成 2，以三个分支展示全过程。这个门槛控制什么时候尝试组合，具体形状下的打包与计算成本需要看生成程序。

以三个 `[4,64]` 输入、三个 `[64,64]` 权重为例，实际生成的调用从：

```text
mm(x0,w0) → mm(x1,w1) → mm(x2,w2)
```

变成：

```text
输入打包 kernel → 权重打包 kernel → bmm(xs,ws)
```

三个矩阵乘调用变成一次批量调用，同时新增了两个打包 kernel。程序仍提交三次设备工作，只是工作内容和计算组织发生变化。源码中的候选判断解释了为什么尝试合并；[最终代码](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/batch_small/after/output_code.py)则显示了为合并付出的成本。

RTX 4060 Laptop GPU 的参考结果如下。使用 float32，关闭 TF32 和 CUDA Graphs；每轮预热后用 CUDA Event 计时 100 次宿主调用，六轮交替顺序并取中位数：

| 三个分支，每个分支的 `M,K,N` | 三次 mm | 打包后 bmm |
|---|---:|---:|
| `4,64,64` | 0.0947 ms | 0.0925 ms |
| `256,256,256` | 0.1095 ms | 0.1034 ms |

这轮结果的差距较小，并包含宿主提交成本。分析更大的计算或固定参数时，可以继续检查：打包是否能提前完成，库的批量算法是否更有效，公共输入方案是否更合适。这些问题都从当前改写新引入的工作出发。

### 观察与修改

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py batch_equal batch_mismatch batch_dependent batch_lhs
```

`batch_equal` 显示 stack、bmm、unbind；`batch_mismatch` 中两个分支的权重尺寸不同；`batch_dependent` 存在前后依赖；`batch_lhs` 则显示共享输入下的 cat、mm 和 split。先对照前后图，再读对应 `match` 的候选键和 `fuse` 中新节点的参数。

接着完成两项修改：

1. 用 `--min-branches 5` 重跑 `batch_equal`，预测候选是否足够。然后在 `observe.py` 的该案例中同时增加权重宽度列表和输入列表，使它包含五个同形状分支，再运行同一选项。
2. 在 `models.py` 的 `LinearBranches.forward()` 中，让公共输入的其中一个分支使用 `shared + 1`，其余两个仍使用 `shared`。用默认组大小运行 `batch_lhs`，预测会形成几组矩阵乘，并解释输入节点身份的作用。

需要比较性能时，修改 `benchmark.py` 的矩阵尺寸，并运行：

```bash
python examples/pytorch-compiler/inductor/pre_grad/benchmark.py batch_small batch_large
```

记录矩阵乘调用、打包 kernel 和耗时。两种实现使用相同输入与编译设置，先通过数值检查，再比较成本。

## 1.4 split/cat 的消除与合并

### 用区间判断拼接结果

`split` 为张量的不同区间建立视图，`cat` 按给定顺序把它们组合成结果。优化要找出：哪些连续区间能够直接交给消费者，哪些切分边界还被其他使用者需要，以及拼接是否改变了元素顺序。

若切开后按原顺序拼回，元素排列与输入相同。消去这次往返可以省去拼接复制，后端也会得到更简单的索引关系。嵌套 split 则可以直接合成一次更细的 split，减少视图层次。

对于 `[2, 12]` 的 `x`，沿第二维切成三段，每行对应：

```text
x：  [0 1 2 3 | 4 5 6 7 | 8 9 10 11]   这里的数字表示列下标
         a         b           c
区间：  [0,4)     [4,8)      [8,12)

cat(a,b,c)：[0,12) 的原顺序
cat(c,b,a)：[8,12)、[4,8)、[0,4) 的重新排列
```

第一种程序的 `cat(a,b,c) + 1` 可以改成 `x + 1`。对应的图变化是：

```text
Normalization Pass 后：x → split → 取出三段 → cat → 加一 → 返回
split_cat_pass 后：    x ───────────────────────→ 加一 → 返回
```

第二种程序改变了排列，需要保留重排工作。

如果还返回 `a * 2`，就有两个消费者：一个需要整个 `[0,12)`，另一个需要 `[0,4)`。当前简化器用一组不重叠的新区间表示所需切分；这两个需求重叠，它会放弃这次整体简化。理论上可以分别保留 `a` 的视图、把拼接结果替换成 `x`，这需要更细的改写处理。这个例子同时展示了语义要求和当前实现采用的简化条件。

### 简化器如何作决定

[`SplitCatSimplifier`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/split_cat.py#L676)沿 split 的 `getitem` 找到后续使用者，把连续且递增的分段编号合成区间，再用尺寸前缀和换算成元素范围。尺寸 `[4,4,4]` 对应边界 `[0,4,8,12]`；编号 `0,1,2` 合在一起就是 `[0,12)`。

其 `get_simplified_split_ranges` 有以下关键检查：

```python
if not self.has_non_overlapping_ranges(split_ranges):
    return None

split_ranges = self.fill_gaps(split_ranges, 0, cumulative_sizes[-1])
if len(split_sections) == len(split_ranges):
    return None
```

第一项对应刚才的重叠需求。第二项检查这轮整理是否真的减少了分段：反向拼接中的三个片段不能合成一个递增连续区间，于是保留原分段及拼接。范围确定后，简化器才重建 split、替换 cat 的输入并清理旧节点。

### 嵌套切分的合并

另一条规则 [`merge_splits`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/split_cat.py#L599)处理同一维度上连续的两次切分：

```python
# 改写前，x.shape == (2, 12)
a, b = torch.split(x, [8, 4], dim=1)
p, q = torch.split(a, [4, 4], dim=1)
return p + q, b + 1

# 改写后
p, q, b = torch.split(x, [4, 4, 4], dim=1)
return p + q, b + 1
```

它把外层第一段的长度 8 展开成内层的 4、4，并更新其余使用者的分段编号。`b` 仍然覆盖原输入的 `[8,12)`，只是取段编号从 1 改成了 2。这个变换主要简化视图及索引结构：split 本身返回视图，消去一个 split 节点通常不会直接省下一次整张量复制。

### 从图变化检查到生成代码

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py split_ordered split_reversed split_shared nested_splits
```

`split_ordered.txt` 还保存了规则顺序的对照：直接对原始图执行 `split_cat_pass`，图保持原样；先执行 Normalization Pass，再执行它，就得到 `return x + 1`。对应的 [`TorchSplit`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/split_cat.py#L551)匹配器要求切分尺寸是列表或元组，并检查取出各段的 `getitem`。规范化先准备好这种表示，简化规则随后使用它。

运行 `observe.py stage_ordered` 可以查看完整 `pre_grad_passes` 入口开启这两项规则后的结果。

四组参考结果为：

| 案例 | 规则后的计算 |
|---|---|
| 原顺序拼回，再加一 | 直接 `x + 1` |
| 逆序拼回，再加一 | 保留 split 和 cat |
| 原顺序拼回，额外返回第一段乘二 | 当前规则保留 split 和 cat |
| 先切 `[8,4]`，再切第一段 `[4,4]` | 一次 split，尺寸 `[4,4,4]` |

GPU 对照使用 `[262144,12]` 的 float32 输入。改写前的[生成代码](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/split/before/output_code.py)已把 split/cat 与加一组合进一个 kernel；改写后的[生成代码](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/split/after/output_code.py)也只有一个 kernel。两边都没有独立的拼接 buffer，六轮调用耗时的中位数均约为 0.0278 ms。早期规则消去了 FX 结构，而后端原本也有能力省去这次复制。

任务：在 `SplitRoundtrip` 中，把顺序改成 `(0,2,1)`，预测哪些区间还能合并；再运行 `split_ordered` 检查。随后修改 `NestedSplits`，把内层 `[4,4]` 换成 `[2,6]`，并将返回值改成 `(p, q, b)`，预测最终的切分尺寸与编号，再运行 `nested_splits`。

## 1.5 高效 Conv–BN 参数变换

### 把特征图上的变换移到参数上

eval 模式下，BatchNorm 使用已保存的均值和方差，对每个输出通道施加固定的缩放和平移。卷积本身也是线性计算加偏置，两者可以合成一组新的卷积参数。

设卷积输出通道为 `o`。BN 保存的均值、方差为 `μ[o]`、`v[o]`，可学习的缩放、平移参数为 `γ[o]`、`β[o]`：

```text
z[o] = Conv(x, W)[o] + b[o]
y[o] = γ[o] × (z[o] − μ[o]) / sqrt(v[o] + ε) + β[o]
```

先把 BN 的缩放系数记成 `α[o]`，再把它分配进卷积：

```text
α[o]  = γ[o] / sqrt(v[o] + ε)
W′[o] = α[o] × W[o]
b′[o] = α[o] × (b[o] − μ[o]) + β[o]

y = Conv(x, W′, b′)
```

原来 BN 要处理整张输出特征图，现在缩放主要发生在卷积权重上。对普通 Conv2d，`α` 按输出通道广播到权重的 `[C_out, C_in, K_h, K_w]` 形状。

```text
原计算：x → Conv(W, b) → 特征图 z → BN → y

改写后：W, b, BN 参数 → W', b'
                           ↓
                 x → Conv(W', b') → y
```

当输出特征图很大、卷积权重较小时，参数变换处理的元素数会少很多。反过来，小特征图、较大的权重或额外 kernel 启动开销，都可能使这项选择收益不足。

### 两种参数处理时机

[`efficient_conv_bn_eval`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/efficient_conv_bn_eval.py#L24)在**每次执行时**根据当前参数生成 `W′`、`b′`，再用它们调用卷积。这样参数发生变化后，下一次调用会使用新的变换结果。`.eval()` 选择 BN 的统计量行为，模型参数仍然可以变化。

参数固定之后，还可以提前计算 `W′`、`b′`，直接保存融合后的卷积。当前 [`fuse_fx`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pre_grad.py#L456)中有一条 CPU、关闭梯度且开启 freezing 时的 Conv–BN 折叠路径。`conv_frozen` 实验调用这条路径；执行结果已经是一层参数更新后的 Conv2d。

| 方式 | 编译后程序每次做什么 | 需要承担的额外成本 |
|---|---|---|
| Conv 后接 BN | 卷积，再对特征图归一化 | 处理输出特征图，可能有中间读写 |
| 运行时参数变换 | 生成 `W′, b′`，再计算卷积 | 权重变换、临时权重及相应调用 |
| 固定参数预计算 | 使用事先保存的 `W′, b′` 卷积 | 预计算在执行之前完成；参数更新时需重新准备 |

### 合法性与源码中的决定

[`efficient_conv_bn_eval_graph_transform`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/efficient_conv_bn_eval.py#L373)先匹配 BN，再检查它的输入。两个关键判断直接对应上述语义：

```python
if not bn_mod.track_running_stats or bn_mod.training:
    return

# 中间还有卷积类型等检查
if len(conv_node.users) > 1:
    return
```

第一项保证公式使用的是 BN 的运行统计量。第二项保护原始卷积结果：如果程序同时返回 `bn(z)` 和 `z`，改成融合卷积后只剩 `y`，原来的 `z` 仍有使用者，规则就保留原计算。

通过检查之后，规则新建 `efficient_conv_bn_eval(bn, conv, x)`，把 BN 的使用者转接过去，最后依次删除 BN 和卷积节点。新调用内部实现刚才推导的参数变换。浮点乘加次序发生了变化，实验用容差比较结果。

这条规则采用开关与语义检查决定是否改写，具体输入上的收益通过测量核对。例如 `[8,8,3,3]` 权重有 576 个元素，而下面两组输出特征图分别有 128 和 131,072 个元素，变换两种数据的工作量差别很大。后端还会继续决定调用和访存安排。

### 产物、代价与任务

```bash
python examples/pytorch-compiler/inductor/pre_grad/observe.py conv_eval conv_extra conv_train conv_frozen
```

四个文件分别显示：eval 且单消费者时出现参数变换调用；额外返回卷积输出时保留 Conv 和 BN；BN 训练模式保留二者；固定参数路径保留一层 Conv。阅读 `conv_eval.txt` 后，打开上述变换函数，把其中的 `users` 判断与 `conv_extra.txt` 对照。

GPU 端还会继续分解、选择卷积实现和安排布局。参考实验中，运行时参数变换后的生成程序仍有卷积后的逐元素 kernel：选中的卷积调用使用 `bias=None`，新的偏置计算与输出布局处理被安排到后续 kernel。可以在[改写后代码](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_large/after/output_code.py)中找到这次调用，再与[改写前代码](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/conv_large/before/output_code.py)对照。

因此，推导中的“把 BN 移到参数上”，到设备上会表现为具体的权重计算、卷积调用和输出处理。RTX 4060 Laptop GPU 上，这两组程序的调用耗时如下：

| 输入，权重均为 `[8, 8, 3, 3]` | 原程序 | 运行时参数变换后 |
|---|---:|---:|
| `[1, 8, 4, 4]` | 0.0831 ms | 0.0978 ms |
| `[4, 8, 64, 64]` | 0.0831 ms | 0.0983 ms |

数据来自[六轮交替测量](../../../../../examples/pytorch-compiler/inductor/pre_grad/results/gpu/report.json)：float32，关闭 TF32 和 CUDA Graphs，每轮预热后用 CUDA Event 计时 100 次宿主调用，取六轮中位数。时间包含宿主提交间隙，这两组小计算中调用成本影响明显。生成代码解释了仍然存在的工作；精确区分各 kernel 的时间需要进一步看 profiler。

任务：在 `observe.py` 的 `conv_eval` 案例中传入 `ConvBN(track_running_stats=False).eval()`，预测改写结果并只运行 `conv_eval` 检查。再在 `benchmark.py` 中增大 `conv_large` 的空间尺寸，运行下面的命令，记录权重规模不变时两种程序的耗时变化：

```bash
python examples/pytorch-compiler/inductor/pre_grad/benchmark.py conv_small conv_large
```

## 1.6 阶段交接与理解检查

Pre-grad 结束时，图中可能保留融合参数的卷积调用、更简单的切分关系，或新的 bmm。输出仍是一张 FX 图。接下来的 AOT 会处理修改与别名语义、执行配置的算子分解，并在训练时组织前向与反向；后端随后决定这些运算怎样落到循环、库调用和 kernel 上。

完成上述实验后，可以集中回答三个问题：

1. `normalization_pass` 把 `dim=-1` 改成 `dim=1`，后面的 `split_cat_pass` 又删除了拼接。这两次变化分别利用什么信息，改变了什么工作？
2. Conv–BN 的公式成立后，为什么规则还检查卷积结果的使用者？参数固定和只调用 `.eval()`，分别允许把哪部分工作移到执行之前？
3. 三个 linear 被改成一个 bmm 后，如何从生成代码判断它节省了哪些调用、增加了哪些搬运？输入都指向同一个 FX 节点时，还有哪种组织可选？

章节的规则图、数值对照和 GPU 编译结果见[实验与参考结果](./reference_results.md#pre-grad-results)。后续范围见[第二章 AOT 与联合图优化规划](./coverage.md#aot)。
