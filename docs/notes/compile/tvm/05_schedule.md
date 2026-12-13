---
order: 5
title: TensorIR 调度：程序变换、计算位置与存储
updated: 2026-12-13
pageClass: compact-tables
---

# TensorIR 调度：程序变换、计算位置与存储

上一章算完 `C[0,0]` 再去算 `C[0,1]`，要把 `A` 的第 0 行从头读起。若已经取出了 `A[0,0]`，何不让它乘上 `B` 的头八个数，一起给八个和贡献第一项？

```text
     B[0,0]  B[0,1]  …  B[0,7]
         ×       ×           ×
      同一个数 A[0,0]
         ↓       ↓           ↓
     C[0,0]  C[0,1]  …  C[0,7]
```

第二步才轮到 `A[0,1]`。现在得同时保留八个还没算完的和，换来的是每一步都可以连续读八个 `B` 元素，按相同的方式更新八个 `C` 元素。**选择同时推进哪几项，就会改变哪些数据一起使用、哪些结果需要保留。** 这正是调度要安排的事情。

八列是一个试探。用 `float32` 同时保留八个和，数据本身占 32 字节。只算四列，部分和只要 16 字节，但要走八组，每组都得用到 `A` 的同一行。一次算完三十二列，`A` 一行只要走一遍，代价是同时保留 128 字节的部分和。要是手里只够放八个和，除了排成一行八列，还可以排成两行四列。先从最容易连续读写的一行开始。

## 1. 把想要的访问顺序写成循环

在原来的 `i → j → k` 顺序里，最里层每走一步，`B[k,j]` 就要跳到下一行。这里按行连续存放，每行 32 个数。`B[k,j]` 距起点 `k*32+j` 个元素，所以两次读取相隔 32 个元素。我们希望最里层走到同一行的下一列。

先把列号拆成组号 `jo` 和组内位置 `ji`。`j = 8 × jo + ji`。反过来，给出任意一个列号，除以 8 的商和余数就唯一确定了这两个新坐标。所以四组各八列，既不会重复也不会漏算。

```text
拆分前      i → j       → k
拆分后      i → jo → ji → k
交换内层    i → jo → k  → ji
```

只拆分依然是每次算完一个和，还没有得到图里的访问顺序。交换最后两层才改变了相邻两次运算的关系。固定 `i, jo, k` 后，`A[i,k]` 不变，`B[k,8*jo+ji]` 和 `C[i,8*jo+ji]` 一起向右走。对任何一个 `C` 元素，乘积仍按 `k = 0, 1, …, 31` 的顺序加入。

现在把这份安排交给 TVM。运行 [`python loops.py`](../../../../examples/tvm/loops.py) 可以看到调度记录和关键阶段的程序。脚本中 `tiled` 做前半段，`vectorized` 继续后两步。

```python
sch = tir.Schedule(Matmul)
block = sch.get_block("C")
i, j, k = sch.get_loops(block)
jo, ji = sch.split(
    j, factors=[None, 8]
)
sch.reorder(i, jo, k, ji)
sch.vectorize(ji)
sch.decompose_reduction(block, k)
```

这里的 `i` 和 `j` 是指向程序中循环的句柄。执行 `split`，原先的一层循环变成两层，`None` 留给 TVM 推算组数。`reorder` 调整循环顺序。`vectorize` 标记希望一起执行的迭代。最后，把清零提到 `k` 循环之前。

![调度把 Matmul 改为 sch.mod。构建这个模块得到的函数才接收输入数组并写 C。](./images/schedule-input.svg)

调度程序运行时还不需要输入矩阵。`sch.mod` 里放着改过的程序，`sch.trace` 则记下这份程序是怎么改出来的。沿[运行记录](../../../../examples/tvm/results/loops.txt)找到 `[3] width 8`，先看 trace，紧接着的 `Input to tir.build` 就是实际交给构建的程序。`j_0` 和 `j_1` 分别对应这里的 `jo` 和 `ji`。

```python
target = "llvm -num-cores=1"
lib = tir.build(sch.mod, target=target)
lib["main"](a, b, c)  # 三个 TVM 数组
```

若把 `tir.build` 的第一个参数误写成 `Matmul`，哪怕先前打印出的 trace 一行不少，这次构建也没有用到手写调度。两份程序都能算出正确的 `C`，只检查数值发现不了这种错误。

## 2. 同时推进八列，需要通过哪些检查

读 `sch.mod` 时先找 `C_init` 和 `C_update`。两处都有一层宽度为 8 的向量循环，一处给八列清零，另一处更新它们。

```text
for i, jo:
    一起清零 C 的八列
    for k:
        取 A[i,k]
        用 B 的八列更新 C 的八列
```

明明只调了一次 `vectorize`，怎么会有两条向量循环？拆出初始化时，`k` 消失了，算列坐标的 `8 * jo + ji` 却还需要 `ji`。于是[拆分原语](https://github.com/apache/tvm/blob/v0.20.0/src/tir/schedule/primitive/reduction.cc#L211-L288)在 `k` 之前为清零复制了一层组内循环，给它加上 `_init` 后缀，也沿用了向量化标记。如果要求在 `ji` 之前才拆，清零就会落在 `k` 里面。这个位置会被[拒绝](../../../../examples/tvm/results/block.txt)，否则就会真的犯上一章每轮清零的错误。

再看记录 `[4]` 里的两条诊断。这里的调度器[先检查作用范围里的计算块](https://github.com/apache/tvm/blob/v0.20.0/src/tir/schedule/primitive/for_kind.cc#L146-L182)是否符合要求，再查[循环变量参与了哪些轴的绑定](https://github.com/apache/tvm/blob/v0.20.0/src/tir/schedule/primitive/for_kind.cc#L89-L109)。在 `reorder` 之后，`C` 仍是一个有初值的归约块，第一项能过。`ji` 只参与空间轴 `vj` 的绑定，向量化成功。换成 `parallel(k)`，`k` 参与的是归约轴 `vk` 的绑定，于是失败。

第二条诊断更出人意料。先拆出清零，再把原来的 `ji` 向量化，这次连 `ji` 也被拒绝了。

```python
# 从刚完成 reorder 的程序重新开始
sch.decompose_reduction(block, k)
sch.vectorize(ji)  # ScheduleError
```

这次连第二项检查都没走到。诊断里的 `compact dataflow` 指向第一项。这个版本的[向量化原语](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/tir/schedule/schedule.py#L1181-L1212)要求作用范围内的子块能按规定的形式分析。拆分前，`C` 有归约轴和初始化，能被识别为归约块。拆分后，`C_update` 还带归约轴，达不到所有轴都数据并行的完整块要求。它同时失去了自己的初始化，也不再符合这里的归约块要求。

若只去向量化拆出来的初始化循环，里面的 `C_init` 全是空间轴，又可以通过。八列的数学关系没变，调度器此刻能从块结构证明的事情却变了。先向量化再拆初始化，恰好让每一步执行时都具备它需要的条件。

### 留下四列的那一组

把宽度从 8 改成 7，组号要跑到 4。最后一组从第 28 列开始，`ji` 取 0、1、2、3 就已经走完了矩阵。只给更新加条件还不够，初始化也会写到第 32、33、34 列。

在 `[3] width 7` 里，`C_init` 和 `C_update` 各有一个 `T.where`，分别约束自己的组内下标。等到 `tir.VectorizeLoop` 真正处理向量化时，这个目标上的两段循环都保留了逐项检查。以下缩短了下标名。

```python
for ji in range(7):
    if jo * 7 + ji < 32:
        C[i * 32 + jo * 7 + ji] = 0
```

对比宽度 8，同一步已经能把同一个 `A[i,k]` 广播到八个位置，与连续的八个 `B` 分别相乘，结果逐位置加入八个和。令 `j = 8 * jo`，按原来的二维下标写成切片，就像这样。

```text
C[i,j:j+8] += A[i,k] * B[k,j:j+8]
```

再往下看 LLVM IR。`llvm.fmuladd.v4f32` 末尾的 `v4f32` 表示四个 `float32` 组成的向量，这次乘加同时更新四个位置。省去 `v4` 的 `llvm.fmuladd.f32` 每次更新一个位置。宽度 7 那份记录里两种都出现了。那条最显眼的四元素 `store` 却只在清零，不能用它推断乘加的宽度。

所以查“是否向量化”时，得说明看的是调度标记、TVM 展开的运算，还是 LLVM 后续生成的代码。[第七章](./07_runtime.md)会用第四章的第 19 列继续算地址。

## 3. 把 A 放近一点，为什么反而多搬了三遍

下面的实验每次都从宽度 8、刚做完 `reorder` 的程序开始。先把数据搬运单独写进程序，观察它放在哪一层才合算。

```python
producer = sch.cache_read(
    block, 0, "global"
)
sch.compute_at(producer, k)
```

对照上一章未拆分的 `T.reads(A[vi,vk], B[vk,vj])`，编号 0 指向 `A`。第一行新建缓冲区 `A_global` 和一个把 `A` 复制进去的生产块，让 `C` 块改读这个副本。`"global"` 是缓冲区的存储作用域。这里人为增加了一次复制，便于研究生产范围，CPU 的硬件缓存并不由这两行代码直接控制。

第二行把生产块放到 `k` 循环内部。它没写“复制一个数”。调度器把[绑定代进消费者的读区域](https://github.com/apache/tvm/blob/v0.20.0/src/tir/schedule/primitive/compute_at.cc#L657-L746)，像[上一章](./04_tensor_ir.md#_5-从一个点的读写推到一片区域)那样把此次迭代所需的范围合起来。外面的 `i, jo, k` 已经固定，里面八个 `ji` 全部只读同一个 `A[i,k]`。据此重建生产块的循环，一次就只需要复制一个元素。

如果从已经拆出初始化的程序开始，`C_update` 的第一个读缓冲区已经变成 `C`。照抄编号 0，[这次会报错](../../../../examples/tvm/results/block.txt)，因为 `C_init` 和 `C_update` 都写它，`cache_read` 在这里要求只有一个写块。指名 `sch.cache_read(block, "A", "global")` 仍能取到想要的输入。

这个推断先要满足[移动条件](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/tir/schedule/schedule.py#L2030-L2049)。例如还有一个消费者留在 `k` 循环外，就不能把这个生产块直接移进去。保持现在的循环，换成缓存 `B` 试试。八个 `ji` 分别读 `B[k,8*jo+ji]`，一次就要搬八个相邻的数。记录 `[5b]` 里能找到这段复制。

![固定一行和一项 k，放在 i 内的一次搬运服务四组，放在 k 内则每组各搬一次。](./images/compute-at-scope.svg)

回到缓存 `A` 的实验。把第二行的 `k` 换成 `jo`，此时 `k` 还没开始走，必须备齐整行的 32 个数。再换成 `i`，也只需一行，因为增加的四个列组仍共用这行。按循环嵌套数一遍，三种安排的差别就出来了。

| 复制放在哪里 | 每次复制 | 执行几次 | 共复制几个元素 |
| --- | ---: | ---: | ---: |
| 每个 `i` 开头 | 32 | 32 | 1,024 |
| 每个 `jo` 开头 | 32 | 32 × 4 | 4,096 |
| 每个 `k` 开头 | 1 | 32 × 4 × 32 | 4,096 |

再看记录 `[5]`。三份 `sch.mod` 中 `A_global` 的声明**都是 32×32**。看[后续两步](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/tir/pipeline.py#L32-L42)。`PlanAndUpdateBufferAllocationLocation` 先把分配移到相应的循环层，尺寸仍是 32×32。到了 `CompactBufferAllocation`，编译器才根据每次需要同时保留的区域，把它们分别缩成 `(1,32)`、`(1,32)`、`(1,1)`。最后一种只需一个槽位，循环却要给这个槽位填 4,096 次。判断一种安排省不省，至少要分开算临时空间和复制总量。后端还可能继续消除复制，表中的数量只对应这里的循环。

## 4. 把同一个问题反过来，何时写回 C

输入这边是计算块要用到哪些数据，就提前生产哪些。输出这边可以让计算块先写一块临时区域，再安排另一个块把结果送回 `C`。这次移动的是消费结果的块，原语也换了方向。

```python
writeback = sch.cache_write(
    block, 0, "local"
)
sch.reverse_compute_at(writeback, jo)
```

现在的 0 指第一个写出的缓冲区 `C`。在 `[6] C writeback at jo` 中，一个列组先用 `C_local` 累加 32 项，然后写回八个数。把 `jo` 换成 `k`，写回就跑到了归约循环里面。

```text
放在 jo 内           放在 k 内
for i, jo:           for i, jo:
  for k:               for k:
    更新八个和           更新八个和
  写回八个和             写回八个和
```

后者会写出还没完成的部分和。为什么也能通过验算？后续更新仍读 `C_local`，写回后没有清掉它，也没人使用中途的 `C`。最后一次写回仍会覆盖前面的值。即使每轮都写回，`C_local` 的分配也留在 `jo` 之内、`k` 之外。它得活过整段归约，才能在下一轮接着加。两份程序压缩后的临时区都是 `(1,8)`，可循环里写 `C` 的元素次数从 1,024 变成了 32,768。`local` 也不能保证这八个数最后恰好占用八个物理寄存器。

回想开头只能放八个和的设想。每个 `k`，一行八列要用 1 个 `A`、8 个 `B`，两行四列要用 2 个 `A`、4 个 `B`。后者只用六个不同的输入元素，其中四个 `B` 各用两次。可是每行只有四列连续了。单靠这个数，决定不了多一点复用和更长的连续运算谁更划算。

这些计算还能用来推演更大的分块。若同时保留 8 行 8 列的结果，沿归约维每次走 4 项，一轮就需要 8×4 的 `A` 和 4×8 的 `B`。现在每个 `B` 元素也能服务八行，代价是要保留 64 个和。要把这个设想放到 GPU 上，还要决定哪些线程协作、数据放在哪里、何时能安全读取。这里的 CPU 实验只验证了前面几种循环及数值。

## 5. 回到原模型，能否直接去掉加法矩阵

现在换回[第三章](./03_graph_optimization.md)的 `joined`。这一次不拆列。融合函数内部有三段循环，末两段可以缩写成

```text
T_add     A[i,j] = M[i,j] + bias[j]
compute   Y[i,j] = max(A[i,j], 0)
```

`compute` 每次只要 `A` 的一个元素，而 `T_add` 的右侧已经完整给出了这个元素。把右侧代入使用处，就可以去掉生产这张临时矩阵的块。这项变换叫作内联。

```python
zero = relax.get_pipeline("zero")
joined = zero(AffineRelu)
sch = tir.Schedule(joined)
add = sch.get_block(
    "T_add",
    func_name="fused_matmul_add_relu"
)
sch.compute_inline(add)
exe = tvm.compile(
    sch.mod, target="llvm -num-cores=1"
)
```

现在模块里还有 Relax `main`，所以用 `func_name` 指定要改的 TensorIR 函数，构建时把整个模块交给 `tvm.compile`。

两次构建入口的差别也可以在[分派代码](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/driver/build_module.py#L71-L111)中看清。只有 `PrimFunc` 时，`tvm.compile` 也能用，它调用 `tir.build` 再包装结果。直接调用这个矩阵乘法就能写 `C`，没有模型入口需要 VM 执行。含有 Relax 函数时，`tvm.compile` 走 `relax.build`。本例还要编译 `main`，才能在运行时安排那一次数值调用。两边的 `target` 都告诉编译器面向什么目标生成代码，建立 VM 时传入的 `tvm.cpu()` 才是这次运行使用的设备。

打开[这次构建的记录](../../../../examples/tvm/results/runtime.txt)，对照 `[2] Build input zero` 和 `[2] Build input inline`。末段变成了

```text
Y[i,j] = max(M[i,j] + bias[j], 0)
```

每次从未经内联的 `joined` 重来，另外两块都不能用同一个[内联原语](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/tir/schedule/schedule.py#L2215-L2252)。`matmul` 报 `has init statement`，一次更新只给出部分和，没法像加法那样直接替换。`compute` 报 `is an output block`，它要给函数外的调用者写结果，删掉写入就没人交付这张矩阵了。

| 实际交给 `tvm.compile` 的模块 | VM 的数值调用 | 融合函数里声明的临时矩阵 |
| --- | --- | ---: |
| 原始 `AffineRelu` | 乘、加、激活各一次 | 还没有这个函数 |
| `joined` | 一次 | 2 |
| 内联后的 `sch.mod` | 仍是一次 | 1 |

[脚本](../../../../examples/tvm/runtime.py)还比较了两版 `main`，结构完全相同。改动发生在它所调用的函数内部。三次构建都算出了 `[[0.5, 7.5], [1.5, 0]]`。要复现这部分，把 [first_build.py](../../../../examples/tvm/first_build.py)、[fusion.py](../../../../examples/tvm/fusion.py) 与 `runtime.py` 放在一起，运行 `python runtime.py`。

少声明一张矩阵有多少好处，得看后端本来能否消掉那次写入。[第七章](./07_runtime.md#_2-2-回到小模型-追两张临时矩阵)会对照两版的 LLVM 代码。现在先试一次更可能吃亏的融合。

## 6. 让一行共用一个内积

第三章的 `OneColumn` 只有一列权重，每行算出一个数，分别加两项偏置。第三章使用的 `zero` 把乘法留在了外面。假如确实想省去两次调用之间的那张乘积矩阵，可以要求把三步放进一个函数，再决定内积放在哪里算。

回到最初的 Relax 图。[脚本](../../../../examples/tvm/placement.py)里的 `partition` 用 `FuseOpsByPattern` 指定要找的子图，沿着 `matmul → add → relu` 一直找到末尾。它还检查乘法与加法的结果都只在这段子图内使用。`OneColumn` 满足，`ReturnMM` 还要返回乘积，就保留原图。

```python
groups = partition(OneColumn)
p = relax.transform
legal = p.LegalizeOps()(groups)
joined = p.FuseTIR()(legal)
```

这里先指定分组，再生成并组合实现。和第三章先读下标、再由 `FuseOps` 选组的顺序不同。看[记录](../../../../examples/tvm/results/placement.txt)里 `[1]` 和 `[2]` 的数值调用，原先分开的 `matmul` 与 `fused_add_relu` 已经变成一个函数。到此，内部仍有三段循环。

先照上一节的做法内联加法。然后拿到写 `Y` 的行、列循环和生产 `M` 的块。

```python
row, col = sch.get_loops(final)
sch.compute_at(product, row)
```

`compute_at` 刚才移动的是复制块，这次移动的是一整个内积。先按行放置，再从同一份程序重来，把最后一个参数换成 `col`。读两份循环时，留意求和在第几层重新开始。

```text
按行
for i:
    m = 第 i 行与权重列的内积
    for j:
        Y[i,j] = max(m + bias[j], 0)

按列
for i:
    for j:
        m = 第 i 行与权重列的内积
        Y[i,j] = max(m + bias[j], 0)
```

固定 `i` 后，两列需要的乘积区域恰好相同，只有 `M[i,0]`。放在行里，区域合起来还有一个元素。放到列里，每次也只要一个元素，却要生产两遍。于是长度为 3 的内积，按行版有 `2 × 3 = 6` 次乘积更新，按列版有 `2 × 2 × 3 = 12` 次。两版的 Relax `main` 完全相同，运行时都只调用一次数值函数，结果也完全相同。

伪代码里只写了一个 `m`，实际程序要到哪一步才只给它留一个位置？在[同一份记录](../../../../examples/tvm/results/placement.txt)里找 `matmul_intermediate`。两版交给构建时都还声明了 2×1。和第三节复制输入时一样，先移动分配，随后 `CompactBufferAllocation` 才把两版都缩成 1×1。只指定分组的 `[2]` 则保留了 2×1。可见即使临时区一样小，用这个位置反复算几次仍然有区别。

如果要挑一份交给后端，我会先选按行版。它在循环里明确保留了两列共用的乘积，换个内积长度也用得上。至于按列版最后是否真要多算，先看[第七章在两种长度上得到的不同答案](./07_runtime.md#_2-3-两列共用的内积算了几遍)。

这里动了两次手。第一次改分组，才有机会在同一个函数里安排内积和激活。第二次定位置，才决定这份循环有没有利用同一行的共享。两种安排都能通过合法性检查。像这样的选择越来越多，[下一章](./06_implementation_selection.md)从一个可以穷举的小范围开始，研究编译器怎样替我们试。

复现这组对照时，把 `placement.py` 与 `first_build.py`、`fusion.py` 放在一起，执行 `python placement.py`。[记录](../../../../examples/tvm/results/placement.txt)里的 `[1]` 沿用 `zero`，`[2]` 只指定分组，`[3]` 和 `[4]` 才是这里的两种安排。
