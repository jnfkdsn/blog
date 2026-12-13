---
order: 7
title: TIR Lowering、目标代码与 Relax VM
updated: 2026-12-13
pageClass: compact-tables
---

# TIR Lowering、目标代码与 Relax VM

从第一章模型同一次构建得到的两份程序中，各摘一行。第一行摘自 LLVM 生成的计算函数，第二行摘自调用它的虚拟机程序。

```text
store <4 x float> %32, <4 x float>* %33
ret   %4
```

上面写了四个数，下面返回了一个张量。**怎样知道返回的就是刚才写进去的那四个数？**

两个百分号后面的编号不能互相对照。LLVM 函数给自己的值编号，Relax VM 也给自己的寄存器编号。我们先跟着计算函数找到那次写入，再回到调用它的地方，看看目的地址是怎样传进去的。

## 1. 同一次构建里的两份程序

这次取第五章已经融合、尚未手工内联的模块。可以从[实际记录](../../../../examples/tvm/results/runtime.txt)的 `[2] Build input zero` 开始，对照下面两行。

```python
zero = relax.get_pipeline("zero")
joined = zero(AffineRelu)
exe = tvm.compile(
    joined, target="llvm -num-cores=1"
)
```

`joined` 里有两个函数。Relax `main` 有三个输入，调用一次 `R.call_tir` 得到结果。TensorIR `fused_matmul_add_relu` 有四个缓冲区参数，最后一个用来写结果。

在本例的[字节码构建路径](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/vm_build.py#L246-L268)中，编译器先变换 Relax 程序，生成 VM 指令，再把留下的 TensorIR 函数交给 [`tir.build` 和链接步骤](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/vm_build.py#L149-L167)。因此在同一份 `exe` 上可以从两边查。

```python
print(exe.as_text())  # VM 执行的指令
libs = exe.mod.imported_modules
cpu = next(m for m in libs
           if m.type_key == "llvm")
print(cpu.get_source("ll"))
```

CPU 模块既有负责接收和检查调用参数的入口，也有实际做运算的内部函数。下面统计写入时只看名字以 `_compute_` 结尾的内部函数。它和第五章名叫 `compute` 的 ReLU 块不是同一个范围，矩阵乘法与加法也在这个函数里。

## 2. 一条向量写入到底写了什么

### 2.1 先拿已知的八列认一下地址

用已经手工分好组的独立 `Matmul` 来读一次生成代码。在[循环实验](../../../../examples/tvm/results/loops.txt)里搜 `[3] width 8`，固定行 `i = 1`、组号 `jo = 2`。这一组是第 16 到 23 列。数组按行排，每行 32 项，于是

```text
起点   1 × 32 + 2 × 8 = 48
终点   48 + 7 = 55
第 19 列在这一组的第 3 号位置，偏移 51
```

`tir.FlattenBuffer` 把 `C[i,8*jo+ji]` 改成一维的 `C[i*32 + 8*jo + ji]`。偏移量按元素计，起点距离数组首地址 `48 × 4 = 192` 字节。`tir.VectorizeLoop` 再把八次更新写成对一段连续元素的运算。沿用刚才选的行和组，省去类型后相当于

```text
C[48:56] += broadcast(A[32+k], 8)
            × B[32*k+16 : 32*k+24]
```

切片右端不包括在内，八个乘法共用同一个 `A` 元素。接着就能在这次 LLVM IR 的节选里认出 `load <8 x float>`、`llvm.fmuladd.v8f32` 和 `store <8 x float>`。它们说明 LLVM IR 已经用向量表达了这段访存和乘加。要数最后用了几条 CPU 指令，还得看目标汇编。

### 2.2 回到小模型，追两张临时矩阵

现在换回 `[2] Build input zero`。小模型的输出**一共才四个数**。从这里开始，先前给独立矩阵安排的八列循环就不能用来解释这个函数了。

看第三章留下的两个名字，`matmul` 保存乘积，`T_add` 保存加上偏置后的值。构建期间，[脚本](../../../../examples/tvm/runtime.py)在两个 Pass 之后打印了当时的程序。

| 打印位置 | 在函数内部找到了什么 |
| --- | --- |
| `tir.FlattenBuffer` | `matmul` 和 `T_add` 各有一次长度为 4 的 `T.allocate` |
| `tir.StorageRewrite` | 剩一次长度为 4 的分配，`matmul_1` 和 `matmul_2` 都指定 `data=matmul` |

还有两段读写，却只剩一份空间。把加法简写成 `matmul_2[p] = matmul_1[p] + bias[j]`，就能看出复用的条件。读取旧的第 `p` 项后才写入新值，后面算别的位置也不会再用到这个旧值。若下一步还要看左邻的旧乘积，这种覆盖就需要重新论证。

继续找 `LLVM compute body`。这里连那一份临时矩阵的写回也找不到了。把临时编号保留下来，省略向量的拼接和调试信息，可以把数据一路跟到输出。

```text
%21 → %24 → %27    三次四路乘加
%30 = fadd ...     加上按列排好的偏置
%31 = fcmp ogt ... 哪些和大于 0
%32 = select ...   取对应的和或取 0
%33 = bitcast ...  转成向量指针
store <4 x float> %32, <4 x float>* %33
```

开头的 `%33` 来自函数的输出参数 `%compute`。结果向量 `%32` 的四个位置依次对应 `0.5, 7.5, 1.5, 0`。这次输入没有 NaN，比较和选择就可以这样读。

再看 `[2] Build input inline`。手动内联从一开始就少声明了一张矩阵，两份最终的计算函数却都只有上面这样一条向量 `store`。这解开了第五章的疑问。减少一次 VM 调用、让两段循环共用一块空间、把中间写回完全消掉，分别要查调用指令、存储改写后的 TensorIR 和生成的计算代码。单凭这里的写入条数，还不能说手工内联提速了多少，也算不出内存总线的实际流量。

### 2.3 两列共用的内积算了几遍

上一节，手写调度消掉了后端自己也能消掉的写入。现在换成第五章最后的[单列权重](./05_schedule.md#_6-让一行共用一个内积)，看看多出来的乘法会怎样。

只取权重的第一列，输出仍然有两列。按行版先算好 `M[i,0]` 再用两次，按列版的内积却写在列循环里面。打开[两种长度的记录](../../../../examples/tvm/results/placement.txt)，先在 `K = 3` 下面找到 `[3] row` 和 `[4] column`。两份 TensorIR 数出来是 6 次和 12 次更新。可是对照这两段 `LLVM compute body`，各自只有三条 `llvm.fmuladd.v2f32`，没有跳回去再执行它们的循环。一条同时算两个数，合计都是六项。最后也都只用一条向量写入交出四个数。

只把内积拉长到 64 项，行数、列数和两种放置方式不动。在 `K = 64` 下，这次有循环了。以按行版的第一段 `for_body_ax0` 为例，略去取数和地址计算，把循环尾部读成下面的意思。

```text
用第 k 项更新部分和
紧接着用第 k+1 项再更新一次
下标往前走 2
若还没到 64，回到这一段开头
```

这里有两条标量乘加，每条要走 32 遍。沿着 `br i1` 指向的目标查找，按行版有两段这样的循环，按列版有四段。合计 128 项和 256 项。两种长度下，VM 都只发起了一次数值调用。长度为 3 时，看起来把内积放在哪一层都无所谓。换成 64，这个判断就失效了。

这一回，写出哪些值能共用是有用的。它让按行版无须依靠后端去发现两次计算其实相同。这个观察限于本次 LLVM 14 生成的 IR，不能把两倍的乘积数直接换算成两倍的运行时间。

## 3. 为计算函数准备输出参数

从这里开始跟第一章的小模型，计算函数是 TVM 生成的 `fused_matmul_add_relu`。它有一个输出指针，Relax 调用里却只有 `x, weight, bias`。打开[运行记录](../../../../examples/tvm/results/runtime.txt)的 `[2] Build input zero`，找到 `CallTIRRewrite`，看看第四个参数在哪里出现。下面把函数名缩短为 `fused`。

```python
# 之前
gv = R.call_tir(
    fused, (x, weight, bias),
    out_sinfo=R.Tensor(
        (2, 2), "float32"
    ),
)

# 之后，省略设备和作用域参数
alloc = R.builtin.alloc_tensor(...)
fused(x, weight, bias, alloc)
gv = alloc
return gv
```

这里的改写发生在编译时。编译器把申请张量和传入张量的动作写进了程序。每次运行 `main`，才真的给这次调用准备输出。

为什么要先有“申请张量”这一步，后面又出现了“申请存储”？看接下来三个位置。

1. `StaticPlanBlockMemory` 考虑不同张量能否复用空间。这里的输出还要返回给调用者，[规划器把函数返回值排除在内部复用之外](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/static_plan_block_memory.cc#L496-L506)。这一步之后，还能看到原来的 `alloc_tensor`。
2. `LowerAllocTensor` 将剩下的申请拆成两步。先请求 16 字节存储，再从偏移 0 开始，把它看成形状为 2×2、类型为 `float32` 的张量。如果用第二章的符号行数 `B`，输出所需的数据量则是 `8 × B` 字节。
3. `KillAfterLastUse` 在建好张量之后插入 `kill_storage(storage)`。这句恰好出现在计算函数**之前**。

把指令读到这里，乍看像是给函数准备好目的地址，转眼又把它释放了。先把这几行在 VM 里的编号找出来。

## 4. VM 怎样执行一次模型调用

打开 `VM zero`。`%0, %1, %2` 是输入，`c[...]` 引用常量表里的信息。跳过开头的输入检查，把内建函数的前缀和部分常量省掉，主体只有以下五步。

```text
alloc_storage                → %3
alloc_tensor(%3, 0, …)       → %4
null_value()                 → %3
fused(%0, %1, %2, %4)        → %void
ret %4
```

[构造 VM](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L707-L724) 时，函数池已从导入的 CPU 模块找到了 `fused_matmul_add_relu`。执行到第四行，VM 按函数索引取出这个入口，把四个寄存器里的对象传下去。入口再把数组中的数据指针交给内部计算。`%void` 表示调用者没有接收这次调用的直接返回值。计算结果写进了传入的 `%4`。

中间还有一处转手，值得专门查证。在记录里搜两次 `LLVM wrapper`，读入口解包后的 `%p_output0`、取出的 `%compute_void_ptr103` 和调用内部函数的 `tail call`。在本次 64 位构建中，参数槽各占 8 字节。`%args` 起点加 24 字节就是第四个槽。把指针名缩短，得到

```text
VM → 入口     x, weight, bias, output
融合版内部    x, weight, bias, output
内联版内部    x, weight, output, bias
```

内联版的内部计算函数把 `%compute` 放到了第三位，入口调用它时也一起换了顺序。两版对 VM 的接口仍然一致。跨过一个函数边界，就得重新看实参和形参怎样对应。

第六章手工指定的 `course.affine_relu` 来自进程注册表，指令把直接返回值放在另一个槽位。对照两份程序的最后一行，交给模型调用者的都是 `%4`。要找结果，沿着传入的输出参数和 `ret` 查，不能只盯着调用的 `dst`。

还可以在运行时核对这条路径。`vm.set_instrument` 让脚本在调用前看到四个参数。对于这里的连续 CPU 数组，用 `data + byte_offset` 求数据起始地址，和实际返回张量的起始地址逐项比较，得到

```text
x        weight    bias     第四个参数
False    False     False    True
```

所以写入的目的地就是返回张量所指的位置。这个比较使用的是仍然存活的 TVM 数组。若先各自转成 NumPy 再比较，转换时产生的副本就会干扰判断。若旧张量已失效，后来分配的张量也可能恰好拿到相同地址。因此脚本在三次调用的未融合版只比较最后一次调用和返回值。

## 5. 输出张量与底层存储

### 5.1 清空 storage 后，output 为什么仍然有效

关键在 `alloc_tensor`。它让同一块存储多了一条可以到达它的路径。

![创建张量后，%3 直接持有存储，%4 经张量也持有存储。清空 %3 后第二条路径仍然存在。](./images/vm-storage.svg)

在这个版本的 CPU 路径中，[`StorageObj::AllocNDArray`](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/memory/memory_manager.cc#L118-L136) 创建数组容器，把存储对象记在 `manager_ctx`，并通过 `IncRef` 增加引用。现在 `%4` 里的数组自身就能让这块存储保持有效。

编译器把清理操作[翻译成向寄存器写入空值](https://github.com/apache/tvm/blob/v0.20.0/src/relax/backend/vm/codegen_vm.cc#L343-L352)。这清掉了 `%3` 持有的引用，`%4` 仍然活着。`ret %4` 之后，即使本次调用的寄存器都不再需要，调用者仍能持有返回的数组。等到[数组容器销毁](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/memory/memory_manager.cc#L59-L67)时，才会减去它持有的那份引用。所有持有者都放手后，分配器还可能缓存这块内存供后续使用。

形状也不必跟存储一一对应。把这四个连续的 `float32` 仍从偏移 0 开始看，原来 `[1,0]` 的数，在长度为 4 的一维视图中就是第 2 号元素。两种下标都指向起点后 8 字节。运行时的 [`vm.builtin.reshape`](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/builtin.cc#L410-L415) 用 `CreateView` 建立这样的视图。模型写了 `R.reshape` 是否就会走到这个内建函数，还要沿实际调用检查。

### 5.2 谁还需要旧的数

再改回第二章的双输出版本。现在必须同时交出激活前的 −3.5 和激活后的 0。能不能仍然像第二节那样，读一个位置就覆盖一个位置？

看记录 `[4]`，这里有两次存储申请。省略建张量的细节后，留下

```text
fused_matmul_add(%0, %1, %2, %4)
relu(%4, %6)
make_tuple(%4, %6) → %7
ret %7
```

`%4` 被 ReLU 读过后，还要作为返回值的第一项交出去。若让 ReLU 原地覆盖它，调用者就丢了激活前的数。脚本核对过，ReLU 的输入和输出分别对应两项返回值，起始地址不同。

把这段代码和第二节的单输出版本放在一起看。下表只用最初的两列权重。`A` 表示加完偏置的和。

| 要交出的值与构建方式 | VM 调用数值函数几次 | 在哪里还能看到 `A` |
| --- | ---: | --- |
| `Y`，直接构建 | 3 | `main` 把加法的输出传给激活 |
| `Y`，先融合 | 1 | 函数内部有临时数组，LLVM 已消掉它的写回 |
| `Y`，融合后再内联 | 1 | 构建前就只剩表达式，LLVM 同样只写 `Y` |
| `A, Y`，先融合 | 2 | 第一份输出也交给了调用者，必须保留 |

最后一行即使把加法和激活写成一个循环，也得交出两份数据。这个限制最早来自第二章的 `return`。第三章沿使用关系决定在哪里分组，到这里终于可以从实参地址看见它的后果。

这里有两种“最后一次使用”。`%3` 里的存储对象引用在创建张量后就用完了，张量里的数据却还要写、还要读，甚至要留到函数外。讨论空间能否再用时，必须检查还有谁能通过其他名字看到这些数据。

### 5.3 一次调用也可以交出两张矩阵

第三章曾经设想，把两次写入放在同一段循环里。现在有办法把这个设想接到模型上了。[`runtime.py`](../../../../examples/tvm/runtime.py) 中的 `Pair` 手写了一个名叫 `both` 的计算函数。它顺序访问四个位置，每个位置先算完内积，再从同一个值分出两条路。把计算写成伪代码就是

```text
for i, j:
    acc = 0
    for k:
        acc += x[i,k] * w[k,j]
    v = acc + b[j]
    A[i,j] = v
    Y[i,j] = max(v, 0)
```

两个地方都用到 `v`，它却只需活到当前这一轮结束。必须保存整张 `A` 的原因是调用者要拿走它。如果第一条支路只需要把 `v` 加进行和，就有机会只保留当前行的累加值。

在 Relax 入口里，把两项输出的说明依次列出来。

```python
result = R.call_tir(
    Pair.both, (x, w, b),
    out_sinfo=[
        R.Tensor((2, 2), "float32"),
        R.Tensor((2, 2), "float32"),
    ],
)
return result
```

每份说明对应一个输出参数。这里碰巧都是 2×2，若某项改成每行一个数，那一项就要改成一维，计算函数也要跟着改。看[同一份记录](../../../../examples/tvm/results/runtime.txt)最后的 `[5]`。VM 在三个输入之后接上两个输出参数，调用一次 `both`，再组装元组。

```text
both(%0, %1, %2, %4, %6)
make_tuple(%4, %6) → %7
ret %7
```

第四、第五个实参的数据地址分别与返回的第一、第二项相同。两项数值和 `[4]` 一致。模型要求的两份结果一份也没少，改变的是由谁来写。这里用的是我们自己写的实现，`zero` 对原始双输出图的分组仍然是上一节那两次调用。

## 6. 模型装进共享库以后

记录 `[3]` 的实验把融合版导出到临时目录，再从文件加载。无需重新生成 Relax 和 TensorIR。

```python
exe.export_library(path)
loaded = tvm.runtime.load_module(path)
vm = relax.VirtualMachine(
    loaded, tvm.cpu()
)
```

第一次运行得到原来的四个数。保留这份结果，把偏置改成 `[0.5, 4]`，再用同一份载入的模块创建 VM 运行，右上角变成 12，右下角变成 1。第一份结果仍然是 7.5 和 0。脚本还故意给了两种不合约定的输入。

| 改动 | 失败时最后进入的内建函数 |
| --- | --- |
| `x` 只有一行，类型正确 | `vm.builtin.match_shape` |
| `x` 两行三列，换成 `float64` | `vm.builtin.check_tensor_info` |

两次都还没走到 `alloc_storage`。若报错在这里，先回到第二章查导入时的输入说明。若 VM 还没建好就找不到外部函数，先查第六章的实现来源。导出这个共享库不会顺带把另一个例子里注册的 Python 函数变成库内代码。

以上都是 LLVM 14 的 CPU 构建。换成 GPU 时，主机端还要准备设备参数和启动内核，设备端另有线程映射、存储和同步要求。一次 VM 调用不能说明设备上启动了几个内核，也不能当作它们已经执行完的证据。

复现时把 [first_build.py](../../../../examples/tvm/first_build.py)、[fusion.py](../../../../examples/tvm/fusion.py) 和 [runtime.py](../../../../examples/tvm/runtime.py) 放在一起，运行 `python runtime.py`。第 2.3 节的单列实验在同一目录运行 [placement.py](../../../../examples/tvm/placement.py)。八列实验单独运行 [loops.py](../../../../examples/tvm/loops.py)。若两次执行的输入检查都通过，结果却不符合预期，[下一章](./08_investigation.md)会从不同的中间程序里找第一次发生偏差的地方。
