---
order: 5
title: Post-grad：面向后端的图优化
updated: 2026-11-29
---

# Post-grad：面向后端的图优化

AOT 已经确定一张图的输入、输出，以及训练时跨越前反向边界的数据。Post-grad 继续整理这张图：把相关计算放得更近，消除多余操作，把子图改成后端容易处理的表达，并恢复安全的原地更新。它的输出仍是 FX 图，下一阶段才开始构造 Inductor 的循环和存储 IR。

这一阶段同时掌握算子语义和张量元信息，因此能够回答：“这次复制是否有用”“旧值后面还会不会被读”“换一种表达是否能打开更好的 kernel 实现”。

## 3.1 阶段流程

训练时，前向与反向分别运行 `post_grad_passes`；推理时处理推理图。下面是普通单设备路径中与本章有关的顺序：

```text
AOT 交出的 FX 图及张量元信息
    ↓ 可选死代码清理、FX 局部性重排
    ↓ 自定义前置规则
    ↓ 批量化、无效操作清理、内置 pattern 与配置选取的规则
    ↓ 自定义后置规则
    ↓ 拓扑排序、构造操作的设备调整、更新 FakeTensor 元信息
    ↓ reinplace：恢复安全修改
    ↓ 处理函数式化包装等收尾
整理后的 FX 图 → GraphLowering
```

[`post_grad_passes`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L177)将 reinplace 放在靠后的位置，因为它会重新引入修改。前面的多数规则可以利用函数式图的稳定值关系；后面的修改则需要严格的别名和生命周期分析。

FakeTensor 元信息提供尺寸、步长、dtype、device 以及分析所需的存储关系。规则新建或替换节点后，`FakeTensorUpdater` 补齐信息，使后续判断使用改写后的图。

以下 CPU 实验直接调用相应上游规则。它们保存真实改写前后的 `forward`，对三组输入比较输出及输入修改：

```bash
# 在 blog 根目录，使用课程 Python 环境
python examples/pytorch-compiler/inductor/stages/graphs.py post
```

入口为 [graphs.py](../../../../../examples/pytorch-compiler/inductor/stages/graphs.py)，选定输出见[参考结果](./reference_results.md#stage-results)。

## 3.2 FX 局部性重排

### 缩短值的等待时间

图中两个互不依赖的计算可以采用不同顺序。若一个很大的中间结果算出后要等待许多其他操作才被消费，它会长期占用存储。把生产者移动到消费者附近，可以缩短这段活跃期。

例如下面两次矩阵乘互相独立：

```python
a = x @ w1
b = x @ w2
sa = a.sum()
sb = b.sum()
return sa, sb
```

按代码顺序执行时，a、b 可能同时存活。FX 局部性重排得到：

```python
a = x @ w1
sa = a.sum()
b = x @ w2
sb = b.sum()
return sa, sb
```

a 被归约成标量后就可以结束活跃期，再为 b 准备存储。操作数量相同，改变的是结果保留的时间。

<a id="source-decision"></a>

### 反向遍历怎样找到安全的移动位置

[`reorder_for_locality`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L888)从后向前遍历消费者。对一个生产者，只有它的使用者都已被纳入反向遍历范围，才把它移动到当前消费者前；同时要求处于相同的修改区域。这样既靠近使用处，又保持定义先于所有使用。

先看函数末尾的遍历。`node` 是当前访问的消费者，`seen_nodes` 记录反向遍历已经遇到的节点：

```python
for node in reversed(graph.nodes):
    seen_nodes.add(node)
    if not past_mutating_epilogue:
        past_mutating_epilogue = node is first_copy
        continue

    torch.fx.map_arg((node.args, node.kwargs), visit)
```

`map_arg` 找出参数中的 FX 节点，对每个直接生产者调用 `visit`。上例没有输入修改，`first_copy` 为 None，`past_mutating_epilogue` 从开始就是 True。若函数末尾有回写输入的 `copy_`，循环先越过这段回写区域。

下面是 [`visit`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L911) 的源码。`other_node` 是当前生产者，`node` 和 `seen_nodes` 来自外围函数：

```python
def visit(other_node):
    if (
        other_node.op == "call_function"
        and other_node.target != operator.getitem
        and all((n in seen_nodes) for n in other_node.users)
        and get_mutation_region_id(graph, node)
        == get_mutation_region_id(graph, other_node)
        and check()
    ):
        if consumes_rng_state(other_node):
            return
        node.prepend(other_node)
```

这里的三个关键决定是：

- **所有使用者都已访问：** 反向遍历先遇到后面的使用者。等使用者都已访问，再把生产者放到当前消费者前面，就能让定义继续位于所有使用之前。
- **修改区域相同：** 图中存在会改变数据的操作时，移动需要保留读到的版本。`check()` 还处理分布式 wait 节点的特殊限制。
- **生产者不消耗随机状态：** 两个随机操作交换次序，会改变各自取得的随机数，因此保留它们的顺序。

`prepend` 修改 FX 图的节点顺序，计算依赖仍由原节点之间的引用表示。把前面的程序代入，关键几步如下。a、b 对应图中的 `mm`、`mm_1`，sa、sb 对应 `sum_1`、`sum_2`：

| 当前消费者 | 检查的生产者 | 生产者的使用者是否都已访问 | 动作 |
|---|---|---|---|
| output | sa、sb | 都只由 output 使用，成立 | 保持两份返回结果在 output 前 |
| sb | b | b 的唯一使用者 sb 已访问 | 把 b 放到 sb 前，得到 `a, sa, b, sb` |
| sa | a | a 的唯一使用者 sa 已访问 | 把 a 放到 sa 前 |

于是 a 可以在计算 b 前完成最后一次使用。这个 Pass 依据使用关系移动节点，峰值降低来自结果寿命缩短；它没有在这里计算每个候选顺序的显存峰值。

再把第二份输出改成 `(a+b).sum()`。访问 `add(a,b)` 时，a 还有一个尚未访问的使用者 sa，`all(...)` 为 False，a 暂时留在原处。继续反向访问到 sa 后，sa 与 add 都已在 `seen_nodes` 中，a 才能移动到 sa 前。实际顺序成为 `a, sa, b, add, sb`，其中 a 仍需保留到 add。

这是一次根据图依赖进行的局部调整。进入 Scheduler 后，节点形态和融合关系会变化，编译器还会重新排序，并可以进一步比较峰值显存。两次排序处理的是不同阶段的程序。

### 读码与对照

比较 `locality_before.py` 和 `locality_after.py`，在 `reorder_for_locality` 中找到反向遍历、`all(...)` 和 `prepend`，用 a、b 对应的实际节点名走一遍。再推演额外返回 a 时的情况：节点能否移动，a 的最后一次使用又在哪里？需要观察这组变化时，再修改 `graphs.py` 的 `sums` 并运行 `graphs.py post`。

## 3.3 冗余计算与无效操作清理

### 冗余操作的来源

**一个操作是否多余，取决于它对后续计算和程序可观察行为的影响。** 编译器要证明：删除这个操作，或者让使用者改用已有的值，仍能得到所需的数值、布局和存储关系。

真实程序中的冗余经常来自模块组合。一个通用模块会整理 dtype、补齐尺寸或复制输入，以满足自己的接口约定；接到某个具体调用方后，输入可能已经具有目标 dtype，padding 的宽度可能恰好全为零，复制得到的独立存储也可能始终只被读取。模块掌握的是局部信息，编译器把这些模块放进同一张图后，才能判断哪些准备工作可以省去。

编译变换也会产生新的清理机会。例如，函数式化为了表达修改与别名关系，可以将操作展开成新值计算和复制；选择移除视图时，还会生成 `view_copy`。[官方函数式化示例](https://docs.pytorch.org/docs/stable/generated/torch.func.functionalize.html)展示了这类变化。后续分析再依据实际使用关系，决定哪些存储和复制需要保留。

因此，最小测试程序往往只剩两三个操作。它把原本分散在模块和编译步骤中的关系单独展示出来，便于逐项验证删除条件。

### 用通用条件覆盖一类操作

冗余清理可以按证明方法组织：

| 方法 | 判断依据 | 改写方式 |
|---|---|---|
| 死代码清理（DCE） | 结果无人使用，操作也没有需要保留的副作用 | 删除节点 |
| 公共子表达式消除（CSE） | 已有等价计算，输入和相关状态一致，共用结果符合语义 | 将使用者接到已有结果 |
| 无效操作清理 | 当前操作的结果可以由某个输入代替，数值、元信息与存储约定都允许 | 将使用者接到该输入 |

这些方法各自覆盖一类程序。`remove_noop_ops` 实现的是表中的第三类：它共享遍历、元信息与别名检查，每种操作只登记自己的候选输入和额外条件。

例如，[类型转换规则](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L1262)的专属判断很短：

```python
@register_noop_decomp(torch.ops.prims.convert_element_type)
def convert_element_type_noop(x, dtype: torch.dtype):
    return x.dtype == dtype
```

输入已经具有目标 dtype 时，转换具备被消除的条件。同一注册表还包含重复次数全为 1 的 `repeat`、只有一个输入的 `cat` 等规则。后续消费者可以是不同的算子，这些规则都能复用。

[`remove_noop_ops`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L1305)先收集图输入和输出的存储信息，再对注册的节点执行以下判断：

1. 找到可以代替当前节点的输入 `src`。
2. 检查替换是否会引入新的输入—输出或输出—输出别名，并保留所需的对象关系。
3. 用 FakeTensor 元信息确认 shape、dtype、device、layout、stride 等一致，再检查该操作的专属条件。
4. 条件通过后，将使用者改接到 `src`，删除当前节点。

前面的检查通过后，函数末尾执行：

```python
if same_meta(node, src) and cond(*args, **kwargs):
    node.replace_all_uses_with(src)
    graph.erase_node(node)
```

`same_meta` 负责共享的元信息约束，`cond` 是注册表中的操作专属判断。这样，新增一种可简化操作时，可以沿用已有的检查与改写机制。

### clone 的删除与保留

`clone` 产生元素相同的新存储。优化器要判断的是这份独立存储是否有用。取连续的 FP32 张量 x，比较下面两个最小程序：

```python
# A：复制结果只在图内部被读取
return x.clone().sin()

# B：复制结果和原输入一起返回
return x.clone(), x
```

A 的复制结果只被 sin 读取，sin 又产生自己的输出。让 sin 直接读取 x，取得的元素相同，最终输出依然有自己的存储。替换后的程序是 `return x.sin()`。

B 把复制结果和 x 一起交给调用方，两者原本可以独立修改。替换成 `(x, x)` 会让两个输出共享存储，因此存储检查阻止这次删除。

这条规则登记的是 `clone`，消费者的名字没有参与上述判断。把 A 中的 sin 换成 cos 或 square，在相同的元信息和存储条件下，也可以由同一条规则处理。若复制同时改变了布局，或者复制结果需要作为独立输出保留，相应的检查会让它继续留在图中。

已有的 [CPU 规则实验](../../../../../examples/pytorch-compiler/inductor/stages/results/graphs/report.json)记录了 A 从 `clone → sin` 变成 `sin`，B 保留 clone，并对三组输入比较数值。实验还修改 B 的第一个输出，确认第二个输出和原输入保持原值。

### 规则的取舍与最终收益

规则设计通常先利用通用分析和操作级简化，再为高收益的复合计算增加专门匹配。规范化把等价写法整理成相近结构，也能扩大已有规则的覆盖范围。选择是否新增、保留一条规则时，需要考虑：

- **来源与频率：** 它是否出现在常用模型、库封装或反复执行的编译变换中？从一个测试用例发现规则后，再检查其他消费者、形状和使用关系。
- **正确性条件：** 能否清楚说明数值、布局、别名和副作用方面的前提，并用改变条件的程序验证边界？
- **完整编译后的收益：** 最终少了哪些计算、读写、分配或 kernel 启动？图清理是否让后续分析和编译更省时？
- **维护成本：** 匹配开销、特殊分支和规则间的相互影响有多大？能否把新规则并入现有机制？

以大小为 S 字节的张量复制为例：若原程序确实单独分配临时 buffer 并执行复制，删除它可以省去这份临时存储，以及逻辑上 S 字节的读取和 S 字节的写入。sin 对输入的读取和自身输出的写入仍然存在。

如果后续融合本来就会将复制消去，两条编译路径可能生成相同的 kernel。此时，提前清理的价值主要在于简化图和后续处理。评价运行收益时，应比较完整编译后的分配、访存与耗时；上面的 CPU 实验直接验证的是单项规则的改写和语义保持。规则的价值由这些实际变化决定，而不是由它删除了多少种特殊写法决定。

### 任务

复制 [graphs.py](../../../../../examples/pytorch-compiler/inductor/stages/graphs.py)到同目录下的练习文件，依次修改 `clone_internal`，每次用 `post` 参数运行：

1. 将 sin 换成 cos，预测 clone 是否保留，对照前后图与数值结果，并在 `remove_noop_ops` 中指出相应的判断。
2. 改成 `return x.clone(), x.sin()`，预测 clone 是否保留。比较前后图与数值后，再修改第一个返回值，检查输入 x 是否保持原值。

## 3.4 子图替换与后端友好表达

### 一组计算可以有几种表示

模式规则可以消除冗余，也可以把若干操作换成一个后端专用原语，或者把复合操作拆开以便与邻居融合。选择依据包括运算关系、shape、dtype、使用次数和目标实现。

例如，在线 softmax 的准备阶段可以把“先求最大值、再对平移后的指数求和”的两个归约，表达为联合维护 `(最大值, 指数和)` 的归约。合并两段数据时，假设各自状态为 `(m₁,s₁)`、`(m₂,s₂)`：

```text
m = max(m₁, m₂)
s = s₁ × exp(m₁ - m) + s₂ × exp(m₂ - m)
```

这保留了相对于全局最大值计算指数和的含义，同时让后端有机会在一次遍历中维护状态。它增加了状态合并时的指数运算，是否划算与行长、并行度和实现有关。

[`prepare_softmax_pattern`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L490)及 replacement 把这一选择连接到 `prepare_softmax_online` 原语，`prepare_softmax_extra_check` 检查配置、设备和形状等条件。普通的最终除法仍由后续计算使用求出的指数和。

另一个方向是把 bias 从 `addmm` 中拆出。若后面还有激活，先计算 mm，再把 bias 加法与激活合在同一个后处理 kernel 中，可以省去两者之间的中间写读。源码中的 [`unfuse_bias_add_to_pointwise`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/post_grad.py#L1905)检查这种上下文。下游还可以考虑把整个 epilogue 接到 GEMM 模板，详见第 ⑤ 章。

### 注册、匹配和替换

一个 pattern Pass 保存“待识别的结构、额外条件、替换函数”。`apply` 从可匹配的根节点出发，沿输入关系检查结构，条件通过后调用替换函数。

实验采用一个容易核对的规则：将内部的 `relu(relu(x))` 改成 `relu(x)`。这是幂等性改写；第二次截断没有改变第一次的结果。以下就是脚本中的注册主干：

```python
patterns = PatternMatcherPass(pass_name="chapter_double_relu")

@register_graph_pattern(
    CallFunction(aten.relu.default,
                 CallFunction(aten.relu.default, KeywordArg("x"))),
    pass_dict=patterns,
    extra_check=lambda m: m.kwargs["x"].meta["val"].dtype == torch.float32,
)
def replace(match, x):
    match.replace_by_example(lambda a: torch.relu(a), [x])
```

外层 `CallFunction` 是匹配根。匹配器找到整段结构后，把根的使用者接到 replacement 的输出。内层节点的使用次数也参与结构匹配：这个模式默认要求单个使用者，因此 `a = relu(x); return relu(a) * 2, sin(a)` 中的 a 被额外使用时，当前规则放弃匹配。

这里设置的 FP32 条件是实验规则自己的范围约束；ReLU 的数学性质还可以适用于其他类型，但每个实现都需要决定并验证自己支持的范围。

源码阅读集中在 [`register_graph_pattern`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/pattern_matcher.py#L2331)和 [`PatternMatcherPass.apply`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/pattern_matcher.py#L2609)。前者登记规则，后者调度匹配。`graph.lint()` 检查改写后的图结构，输入输出与别名测试检验规则所需的行为。

### 可选：扩展规则支持的类型

保留 `double_relu` 与 `double_relu_shared` 两个对照，把 `relu_pass()` 的 dtype 条件扩展到 FP16，并给这两个案例各增加一组 FP16 输入。检查普通链发生替换、共享输入案例保留原结构，并比较负数、零和正数输入的结果。先复制脚本作为练习文件，保留原实现供对照。

## 3.5 reinplace：恢复安全的原地更新

### 从函数式计算回到可写存储

函数式化把一次修改转成产生新值的计算，使图优化容易追踪依赖。到了后端前，如果旧值和其视图都不会再被需要，编译器就可以让新值写回原来的存储，省去一次分配和复制。

以索引更新为例：

```python
base = x + 1
updated = base.index_put((idx,), src)
return updated
```

base 是内部新结果，唯一用途就是被更新。当前真实规则将 `aten.index_put` 改成 `aten.index_put_`，updated 直接使用 base 的存储。

如果写成：

```python
updated = base.index_put((idx,), src)
return updated, base.sin()
```

后面的 sin 仍需要更新前的 base，规则保留函数式操作。若后面读取的是 base 的视图，也要沿底层存储检查这次读取。

### 输入修改如何表达

函数式图中，输入受到的修改通常通过末尾 `copy_` 表达。原函数为：

```python
x.index_put_((idx,), src)
return x.sin()
```

函数式化后的主干是：

```text
new = index_put(x, idx, src)
result = sin(new)
copy_(x, new)
return result
```

`copy_` 告诉后端：调用方应该看到 x 的更新。若依赖和别名检查通过，reinplace 就可以将更新直接写到 x，删除末尾重复回写：

```text
index_put_(x, idx, src)
result = sin(x)
return result
```

相反，普通的 `return x.index_put(...)` 没有输入回写语义。即使图内不再读取旧 x，调用方仍持有它，规则会保留输入。

### 判断依据与代价

[`reinplace_inplaceable_ops_core`](../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/reinplace.py#L489)建立存储到视图、节点到顺序、输入到回写节点的关系，然后对登记的操作调用 `can_inplace`。关键条件包括：

- 要更新的存储和可能重叠的视图后续是否还使用旧内容。
- 张量是否有内部重叠，例如多个逻辑元素指向同一位置。
- 若来源是输入或其视图，是否存在合法的回写约定。
- 对应操作是否具有可用的原地版本及额外检查。

原地形式可以省复制，也可能要求提前把计算变成实体 buffer，从而缩小后续融合机会。view-scatter 的 `should_reinplace_scatter` 会考虑这类代价。因此判断分为两层：先确认改写保持语义，再判断这条实现路径是否值得采用。

### 对照任务

运行结果中，`index_local`、`index_live`、`index_input`、`index_mutating` 四组依次对应内部旧值死亡、旧值仍活跃、输入需保留、输入需回写。比较其前后图中的下划线版本和 `copy_`。

将 `index_live` 的最后一个返回值改成 `base[:2]`，保留对两个返回值的数值比较。指出该视图覆盖哪些位置，预测规则是否允许覆盖 base，并在图中确认。

## 3.6 进入 GraphLowering

Post-grad 完成后，图中已经体现了较好的计算表达、必要的复制及明确的修改关系。下一步要决定每个元素怎样求值、采用怎样的索引和布局，以及何时为结果建立独立的存储节点。

下一章：[GraphLowering：计算与存储选择](./04_lowering.md)。
