---
order: 3
title: 操作实现转换与图融合
updated: 2026-12-13
---

# 操作实现转换与图融合

先把第三个运算接到第二个运算的末尾。对第一章的模型，下面两段伪代码都能算出正确的激活结果。`M` 是乘积矩阵，`A` 是加完偏置的矩阵，`Y` 是模型输出。

```text
先算完一张矩阵，再算下一张

每个位置 i,j
    A[i,j] = M[i,j] + bias[j]
每个位置 i,j
    Y[i,j] = max(A[i,j], 0)
```

```text
一次算完一个位置

每个位置 i,j
    a = M[i,j] + bias[j]
    Y[i,j] = max(a, 0)
```

第二种写法只需留住刚算出的那个和。算右下角时，−3.5 刚刚产生，马上就能用它得到 0。等到算下一个位置，谁还需要这个 −3.5 呢？

若只返回 `Y`，没有人需要。对这张 2×2 的矩阵，第二段循环省掉了向 `A` 写四个数、再从 `A` 读四个数的工作。若调用者还要 `A`，可以在算出 `a` 时顺便写一份 `A[i,j]`，仍然省得再读一次。这是在比较两段程序里的数组访问，实际有多少数据要进出内存，还要看后端怎样编译、处理器怎样执行。

这就是图融合想争取的机会。原先加法和激活若各由一个独立的函数完成，双方约好了传递一整张矩阵。把这段计算交给同一个函数，既能少一次调用，也给了编译器改变中间值存法的自由。**先划出放在一起的运算，才有机会重新安排内部的循环。** 我们就用开头这两段循环，去辨认 TVM 在图融合这一步究竟做到了哪里。

先从第二章留下的 `bias[j]` 开始。下面以手写的 `AffineRelu` 为准，可以并排打开[六个模型的源码](../../../../examples/tvm/fusion.py)和[逐步打印的程序](../../../../examples/tvm/results/fusion.txt)。复现时把 [first_build.py](../../../../examples/tvm/first_build.py) 和 `fusion.py` 放在同一目录，运行 `python fusion.py`。

## 1. 谁来实现一次加法

在 Relax 里，`added = R.add(mm, bias)` 给出了加法的两个输入。第二章已经算出它的结果是 2×2。若把加法单独交给一段 C 程序来做，还得交代两件事。四个位置各取偏置的哪一项？结果写到哪里？

TVM 的 `LegalizeOps` 按操作名查找实现规则。对这里的两个张量，[加法规则](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/transform/legalize_ops/binary.py#L32-L44)把工作交给 `topi.add`。TOPI 是 TVM 提供的一组算子实现。这份实现用张量表达式（TE）描述如何从输入元素算出一个输出元素。

第二章从两个输入的形状推导输出形状。现在把方向倒过来，站在输出 `(i,j)` 上，逐个输入找要读的元素。把形状靠右对齐。输入上和输出等长的维度照用输出下标，只有一个元素却要扩展的维度取 0，原本就没有的维度直接略去。

```text
输出位置          (i, j)
M    形状 (2, 2)  M[i,j]
bias 形状    (2)  bias[j]
```

在[广播的实现](https://github.com/apache/tvm/blob/v0.20.0/include/tvm/topi/detail/broadcast.h#L63-L149)里，`BroadcastShape` 找出共用的坐标，`InputIndexFromBroadcast` 为两边分别拼出下标。偏置没有行维，所以第一个坐标连占位的 0 都不需要。后面的 `call_te` 据此[生成计算函数](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/utils.py#L350-L369)，[把它加入模块并生成调用](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/block_builder.py#L348-L362)。

在记录的 `[1]` 里找到 `add`，把下标名缩短，略去类型标注。

```python
@T.prim_func(private=True)
def add(mm, bias, T_add):
    for i, j in T.grid(2, 2):
        with T.block("T_add"):
            vi, vj = T.axis.remap(
                "SS", [i, j]
            )
            T_add[vi, vj] = (
                mm[vi, vj] + bias[vj]
            )
```

`T.grid(2, 2)` 表示两层循环。这里把 `vi, vj` 当作当前的行和列就够了。算左下角时取 `mm[1,0]` 和 `bias[0]`，算右下角时换成 `mm[1,1]` 和 `bias[1]`。再换一行，偏置仍按列取。这就是广播在循环里的样子。函数接收第三个缓冲区 `T_add`，把四个和写进去。

同一份模块还有 `matmul` 和 `relu` 两个这样的函数。它们都用 TensorIR 描述，称为 `PrimFunc`。回到 Relax 的 `main`，加法所在的那一行却只传了两个张量。

```python
added = R.call_tir(
    cls.add, (mm, bias),
    out_sinfo=R.Tensor(
        (2, 2), dtype="float32"
    ),
)
```

`cls.add` 指向刚才的实现。`out_sinfo` 说明需要返回什么样的张量。现在的调用者仍可以把 `added` 当作一个新值来用。等调用关系定下来，编译器才会把“准备输出张量，把它也传进去”写进调用者。眼下就分配加法结果会有点早，马上就有一次机会让这个张量从 `main` 里消失。

矩阵乘法也有自己的[转换规则](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/transform/legalize_ops/linear_algebra.py#L25-L103)。它要描述每个输出怎样对许多项乘积求和。本例三个操作都找到了实现，其他操作能否这样展开取决于有没有适用的规则。

## 2. 同样加偏置，为什么一次合得起来，一次合不起来

先看两个模型最终在 VM 里调用了哪些数值函数。函数名之间的竖线代表一次调用结束。

```text
原例       fused_matmul_add_relu
只留一列   matmul | fused_add_relu
```

“只留一列”指保留原权重的第一列，把权重从 3×2 改成 3×1。矩阵乘法每行只算出一个数，长度为 2 的偏置仍然要求输出两列。第二行的乘法结果是 1。给它分别加上 0.5 和 −0.5，得到 1.5 和 0.5。现在，**两个输出还要共用同一个乘法结果**。这里的单列维度确实存在，所以刚才的下标规则要为它填一个 0。

```text
原例       A[i,j] = M[i,j] + bias[j]
只留一列   A[i,j] = M[i,0] + bias[j]
```

如果沿用开头“一次算完一个位置”的写法，把 `M` 的求值也搬进去，单列版的第二行就要把同一个内积算两次。换一种写法，先求这一行唯一的乘积，再扫两列偏置，却只用算一次。可见单列版也能写成一个函数，怎样利用同一个乘积成了新问题。

TVM 在图上分组时，还没有为这两种写法生成循环或测过时间。它先让 `AnnotateTIROpPattern` 检查 TensorIR 的读写，把分类结果写进函数的 `op_pattern` 属性。对照记录里的 `[2]`，分类恰好在这两行索引不同的地方发生了变化。

| 函数 | 原例 | 只留一列 |
| --- | --- | --- |
| `matmul` | 4，乘加归约，输出可以接逐元素计算 | 4 |
| `add` | 0，按逐元素处理 | 1，按广播处理 |
| `relu` | 0，每个位置独立取最大值 | 0 |

原例明明也广播了偏置。为什么标成 0？[分类器](https://github.com/apache/tvm/blob/v0.20.0/src/relax/analysis/tir_op_pattern_kind.cc#L93-L145)把每次读和写逐一比较。在这类加法里，只要有一路输入与输出逐位置对应，另一路只需要广播，就可以按逐元素处理。原例有 `M[i,j]`。改后一边少了随 `j` 变化的列下标，另一边根本不看 `i`，两边都不满足逐位置对应。数字表示模式类别，大小不表示性能。

## 3. 从矩阵乘法向后看

有了分类，`FuseOps` 才能判断一段计算是否适合放进同一个函数。先沿最简单的一条使用路径走。

```text
matmul  ───→  add  ───→  relu
   4         0 或 1         0
```

从 `M` 出发，所有通向输出的路都经过 `add`，最近的必经点就是它。图算法把这样的点叫作**直接后支配点**。如果沿路把运算都收入同一组，组内就有机会用完 `M`。还要看这些运算的读写是否适合组合。建图时，[从输入通向调用的边](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/fuse_ops.cc#L161-L220)记下了使用者的模式。这里从 `M` 到 `add` 的边在原例是 0，在单列例是 1。

沿 [TVM v0.20.0 的分组代码](https://github.com/apache/tvm/blob/v0.20.0/src/relax/analysis/graph_partitioner.cc#L389-L429)走一遍。这里只取与这两张小图有关的条件。

**原例。** 模式 4 的乘法要往后合，先要求到必经点的关系是逐元素的，再检查沿途的组是否都允许合入。到 `add` 的边是 0，`add` 也通过了检查。合并发生后，[乘法的标记传给整个组](https://github.com/apache/tvm/blob/v0.20.0/src/relax/analysis/graph_partitioner.cc#L166-L180)。接下来从 `add` 往后看，起点已经是一个带着乘法的组，仍要按 4 的规则判断。到 ReLU 的边也是 0，第二次合并成功。

```text
[乘 4]  →  [加 0]  →  [激活 0]
[    乘、加    4]  →  [激活 0]
[        乘、加、激活       4]
```

**单列例。** 到 `add` 的边是 1，第一项检查就没通过。虽然第二项检查允许途中有广播，这里走不到那一步。此时 `add` 仍是独立的组，轮到它往后合时用的是模式 1 的规则，允许接上逐元素的 ReLU。于是两个组的分界落在乘法之后。

把权重保持在一列，只将偏置复制成两行相同的 2×2 矩阵。这就是 `FullBias`。加法变成 `M[i,0] + bias[i,j]`，乘积依旧复用，逐位置对应的输入却回来了，这次是偏置。分类回到 0，三个运算又合到了一起。这个对照说明了分类器究竟认什么。若真考虑用复制偏置来改变分组，模型的输入规格、额外的存储和复制成本也都得算进去。

### 两条支路在哪里重新汇合

如果乘积矩阵同时交给两处使用，任选一条路往下追就可能漏算。看 `Diamond`，先把 `M` 送给两条支路，最后把对应位置加在一起。

![乘积矩阵的每个元素分别取正部和乘偏置。两条路径都要经过最后的加法才能到达输出。](./images/fusion-paths.svg)

从 `M` 经过 ReLU 可以绕开乘法，经过乘法也可以绕开 ReLU。两边都绕不过去的第一个节点才是 `add`。若只把乘积和 ReLU 合到一起，另一支仍得拿到乘积，或再计算一遍。等两条支路都走到 `add`，就可以把它们放在一起考虑。[沿两条路径找汇合点](https://github.com/apache/tvm/blob/v0.20.0/src/relax/analysis/graph_partitioner.cc#L35-L100)时，算法还要把途中各条边的模式取最大值。哪怕终点是 0，只要有一条支路经过模式 1 的边，汇总出来就不会是 0。这里两支和终点都标为 0，实际只调用一次 `fused_matmul_relu_multiply_add`。取 `M[0,1] = 8` 验算，一路得到 8，另一路得到 −4，最后得到 4。分叉本身没有阻止融合。

## 4. 如果调用者也要取走一个值

第二章曾让模型同时返回激活前后的结果。现在保持权重和偏置不变，只移动第二个用途，看边界会跟着谁走。下面三份程序的分类全是 `4 → 0 → 0`。

| dataflow 区域交出去的值 | 实际调用，按执行顺序 |
| --- | --- |
| `Y` | `fused_matmul_add_relu` |
| `M, Y` | `matmul` → `fused_add_relu` |
| `A, Y` | `fused_matmul_add` → `relu` |

在 `ReturnAdded` 里，`R.output(added, result)` 让 `A` 和 `Y` 都能在区域外使用。右下角一个是 −3.5，一个是 0。若只保留激活结果，调用者无从恢复 −3.5。

保留这个值是语义要求。怎样保留它，还有实现上的选择。[一个函数也可以同时写出两份结果](./07_runtime.md#_5-3-一次调用也可以交出两张矩阵)。这里的[建图和后支配分析](https://github.com/apache/tvm/blob/v0.20.0/src/relax/analysis/graph_partitioner.cc#L82-L103)把区域出口当作外部可见节点，向后寻找汇合点到这里为止。于是上游矩阵乘法还能合到加法里，加法却不再继续并入激活。把出口前移到 `M`，切开的位置也随之前移。

若读的是[从 FX 导入的双返回版本](../../../../examples/compiler_comparison/results/from_fx.txt)，还要追进元组。加法的结果一路交给 ReLU，另一路直接进入元组，两条路在组装元组时才汇合。这个版本把[该元组绑定](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/fuse_ops.cc#L240-L250)视为无法穿过的节点。实际同样得到 `fused_matmul_add` 和 `relu`，可这次带出区域的是整个元组。

单列例和 `ReturnMM` 的调用列表完全相同。遇到这份列表，先看 `M` 有没有被带出区域，再去查加法的两个读下标。只从调用列表反推融合规则，恰好会把两种原因弄混。

## 5. Relax 分组与 TensorIR 函数组合

现在可以看开头的加法矩阵去了哪里。把原例的两次变换分别打印出来。两份程序里，`main` 都只调了一次 `fused_matmul_add_relu`。

```python
p = relax.transform
legal = p.LegalizeOps()(AffineRelu)
tag = p.AnnotateTIROpPattern()
tagged = tag(legal)
folded = p.FoldConstant()(tagged)
groups = p.FuseOps()(folded)
joined = p.FuseTIR()(groups)
print(groups.script())
print(joined.script())
```

这五步取自本版的 `zero` 流水线。中间的 `FoldConstant` 尝试把已知的常量计算提前做完。权重和偏置都是函数参数，这六个模型上该步前后结构都相同。脚本还把每个模型最后的模块和直接运行 `zero` 的结果做了结构比较。

打开 `[4]`，`main` 调的是一个带 `Primitive: 1` 标记的 **Relax 函数**。标记的含义可以从函数体读出来，编译器把以下三次调用看作接下来要一起处理的单位。这里省去每行的输出类型。

```python
mm = R.call_tir(
    cls.matmul, (x, weight), ...
)
added = R.call_tir(
    cls.add, (mm, bias), ...
)
gv = R.call_tir(
    cls.relu, (added,), ...
)
```

再打开 `[5]`，同名函数的装饰器变成了 `@T.prim_func`。`main` 改用一次 `R.call_tir` 调它。`FuseTIR` 把前一个函数的输出接到后一个函数的输入，原本由 Relax 名字 `mm`、`added` 传递的两份结果，变成这个函数内部的两张临时矩阵。把三段循环缩写如下。

```text
分配 M[2,2] 和 A[2,2]
每个 i,j   M[i,j] 从 0 起累加三项
每个 i,j   A[i,j] = M[i,j] + bias[j]
每个 i,j   Y[i,j] = max(A[i,j], 0)
```

这正是开头**先算完一张矩阵，再算下一张**的版本。融合后，`main` 不再经手 `A`，计算函数仍然一写一读。把加法代入最后一行，才能在这层程序里消掉整张 `A`。单列例则值得再做一次实验，主动把三个运算合起来，让一次内积服务一行里的两列。

能不能索性把激活也移到乘积累加里面？试试两项 −2 和 3。先加再激活得到 1，每加一项就激活却得到 3。这个反例把我们带到循环内部，得先分清哪一步已经给出了完整的输出元素。

[第四章](./04_tensor_ir.md)从一个位置的三次累加讲起。[第五章](./05_schedule.md)会取回这里的 `joined`，把加法代入激活，再[比较单列乘法放在两处的代价](./05_schedule.md#_6-让一行共用一个内积)。想先追完这份模型，也可以直接看[第七章的输出参数和 VM 调用](./07_runtime.md#_3-为计算函数准备输出参数)，看看最后一张矩阵究竟由谁准备。
