---
order: 7
title: 在生成的程序里找那张矩阵
updated: 2026-12-15
pageClass: compact-tables
prev: false
next: false
---

# 在生成的程序里找那张矩阵

同一段 Python，编译两次。生成的调用长得几乎一样。

```python
cpp_fused_add_amax_sub_0(arg0_1, arg1_1, buf0, buf1)
```

```python
cpp_fused_add_amax_sub_0(arg0_1, arg1_1, buf0, buf1, buf2)
```

都只调用一次，计算函数的名字也相同。第二版多传进去一块空间。找出它装了什么，就能知道两版分别用了[中间张量的保存与重算](./graph_ir_basics.md)里的哪种算法。

输入是 `X` 和按列偏置 `b`。元素类型为 `float32`。直接把下面的函数交给 PyTorch 2.7.1 的 CPU 编译后端 Inductor。

```python
def center(x, b):
    t = x + b
    return t - t.amax(dim=1, keepdim=True)
```

[编译脚本](../../../../examples/ai-basics/realize.py)给 `torch.compile` 传入 `center` 函数，拿回可调用的 `fn`。脚本第一次调用 `fn` 时，记录编译器生成的代码。`run_and_get_code` 是这个版本里用于取出代码的内部工具。

```python
fn = torch.compile(
    center, backend="inductor",
    fullgraph=True, dynamic=False,
)
output, codes = run_and_get_code(fn, x, b)
```

两次试验固定输入形状、步长、数据和 CPU 线程数。两版输出都是 `[[-3,0,-2],[0,-2,-2]]`。可以打开[完整的调用包装与 C++ 循环](../../../../examples/ai-basics/results/realize.txt)一起看。先读 `threshold 4`，再跳到 `threshold 1`。

## 顺着返回值找指针

第一版生成了一个 Python 函数 `call`，负责为本次调用准备参数和空间。下面摘出它的主要语句。

```python
arg0_1, arg1_1 = args
assert_size_stride(arg0_1, (2, 3), (3, 1))
assert_size_stride(arg1_1, (3, ), (1, ))
buf0 = empty_strided_cpu((2, 1), (1, 2), torch.float32)
buf1 = empty_strided_cpu((2, 3), (3, 1), torch.float32)
cpp_fused_add_amax_sub_0(arg0_1, arg1_1, buf0, buf1)
return (buf1, )
```

前两个参数很容易认。步长为 `(3,1)` 的两行三列表是 `X`，长度为 3 的向量是 `b`。`buf1` 被直接交给调用者，应该装着 `Y`。还剩形状为 `[2,1]` 的 `buf0`，看起来正好够存每行一个最大值。

要确认猜想，按参数顺序走进 C++。`in_ptr0` 和 `in_ptr1` 分别接到 `X` 和 `b`，`out_ptr0` 和 `out_ptr1` 对应 `buf0` 和 `buf1`。先看外层循环变量 `x0` 表示的这一行。编译器把三次加法展开了，下面六行是原文中的连续片段。

```cpp
auto tmp2 = decltype(tmp0)(tmp0 + tmp1);
auto tmp5 = decltype(tmp3)(tmp3 + tmp4);
auto tmp6 = max_propagate_nan(tmp2, tmp5);
auto tmp9 = decltype(tmp7)(tmp7 + tmp8);
auto tmp10 = max_propagate_nan(tmp6, tmp9);
out_ptr0[static_cast<int64_t>(x0)] = tmp10;
```

`tmp0` 和 `tmp1` 刚从 `X` 和 `b` 的第 0 列读来，`tmp2` 就是这一列的和。后两对输入同理。第一行得到 −5、−2、−4，两次比较选出 −2。它被写进 `out_ptr0[0]`。这就认出了 `buf0`。步长 `(1,2)` 里的 2 好像很反常。可是它只有一列，列号只能取 0，偏移 $i\times 1+0\times 2$ 恰好就是行号 $i$。

接下来的小循环把 `x1` 从 0 走到 2。取其中的计算部分，去掉类型转换，把 `x0,x1` 改名为 `i,j`，就能读出下面的程序。

```cpp
// 按原循环的读写关系简写
auto a = in_ptr0[3*i + j];
auto b = in_ptr1[j];
auto m = out_ptr0[i];
auto t = a + b;
out_ptr1[3*i + j] = t - m;
```

写第一格时，`a` 是 −6，`b` 是 1。**刚刚参与过比较的 −5，又被算了一遍。** 这次和 −2 相减，写出 −3。做完三列才轮到下一行。两行合计在求最大值时加了六次，写答案时又加了六次。整张 `T` 没有获得独立的存储。

## 同名函数里的另一种算法

在第二版里，`call` 新分配的三个缓冲区形状依次是 `[2,3]`、`[2,1]`、`[2,3]`。这次返回 `buf2`。C++ 先用一对嵌套循环填满 `out_ptr0`，然后才从头开始扫行。把指针换回缓冲区名字，循环关系如下。

```python
# 用二维下标还原循环
for i in range(2):
    for j in range(3):
        buf0[i,j] = x[i,j] + b[j]

for i in range(2):
    buf1[i,0] = max(buf0[i,0], buf0[i,1], buf0[i,2])
    for j in range(3):
        buf2[i,j] = buf0[i,j] - buf1[i,0]
```

从调用列表看，多出来的是末尾的 `buf2`。按**用途**对齐，新增的工作空间却在最前面。

| 值 | 第一版 | 第二版 |
| --- | --- | --- |
| `T` | 在两处分别计算 | `buf0`，六个元素 |
| `M` | `buf0` | `buf1` |
| `Y` | `buf1` | `buf2` |

第二版少算六次加法，同时多保存了六个单精度数，共 24 字节。这里数的是生成的 C++ 表达式和包装代码申请的空间。后续的 C++ 编译器还有机会消除重复运算，数据也可能命中缓存。要知道机器真正执行了几条加法、内存传了多少字节，得继续看机器码或做测量。

## 是哪一步改变了决定

两次编译之间，只改动了一个内部配置 `realize_reads_threshold`。要理解这个名字，想象编译器手中还只有一份“如何计算 `T[i,j]`”的表达式。

```text
load X[i,j] + load b[j]
```

拿着这个表达式，遇到使用者就可以代进去。另一种选择是把它变成一个有名字、能被后面读到的计算结果。Inductor 在这里称后一个动作叫 `realize`。这时决定的是内部表示，最终是否还有独立存储，需要像上面那样去查生成代码。

[处理图节点的代码](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/graph.py#L1677-L1682)把 `len(n.users)` 交给 `mark_reuse`。对 `T` 来说，求最大值与减法共两个使用者。[接下来的判断](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/ir.py#L7172-L7192)还会看是否包含某些代价高的操作，表达式是否太大。这里的加法很小，起作用的一项是

```python
self.num_reads() > config.realize_reads_threshold
```

对这个逐元素表达式，读 `X` 和读 `b` 各贡献一项，计数为 2。它衡量表达式里有多少读取，跟矩阵总共有六个元素是两件事。脚本暂时给判断函数套上一层记录代码，照常返回它本来的答案。为了弄清相等时走哪一边，还把阈值设为 2 试了一次。

| 阈值 | `T` 的使用者数 | 读表达式计数 | 此处决定物化 `T` | 生成代码为 `T` 申请空间 |
| ---: | ---: | ---: | --- | --- |
| 4，原设置 | 2 | 2 | 否 | 否 |
| 2 | 2 | 2 | 否 | 否 |
| 1 | 2 | 2 | 是 | 是 |

中间一行确认了严格大于这一点。这个阈值是针对编译器内部多处决定的启发式参数。在这一小段程序里，可以沿着记录看见它改变了 `T` 的去向。拿这组数字直接给别的形状调参，没有速度上的依据。

::: details 为什么记录里还有一行 users 3
那是 `M` 在参与减法前，从 `[2,1]` 广播到 `[2,3]`。这次调用 `mark_reuse` 的是[广播处理代码](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/lowering.py#L1106-L1117)，传入的是输出与原张量的元素个数之比，$6/2=3$。图上仍然只有一次减法用到 `M`。

`T` 还没有物化时，展开一行最大值会读三个 `X` 和三个 `b`，得到 `reads 6`。有了已存好的 `T`，只要读三个 `T`，于是变成 `reads 3`。这两版最终都能在包装代码里找到 `M` 的空间。
:::

## 改一次接口，追一列旧值

把配置恢复到原设置。现在让调用者多取 `T` 的第 0 列，正好回到[视图和存储的关系](./storage.md)。[第二份实验](../../../../examples/ai-basics/inductor_rows.py)按 `only`、`view`、`copy`、`whole`、`strided` 分段打印了[调用和循环](../../../../examples/ai-basics/results/inductor_rows.txt)。

`view` 的包装代码返回

```python
return (buf1, reinterpret_tensor(buf2, (2, ), (3, ), 0), )
```

这里依次给出了原存储、形状、步长、起点。`buf2` 有六格，视图只取偏移 0 和 3。既然已经有了整张表，是不是就不重算加法了？

翻到同一段的 C++ 末尾。求最大值时算过一次加法，之后的向量循环又把 `X` 和 `b` 读来相加。`tmp2` 是新算出的三个和，`tmp5` 是减完最大值的三个答案。两条 `store` 分别写出这三个答案和三个和。**保留 `T` 和重算 `T` 同时发生了。** 这一次，保存它是为了满足返回接口，发生在求最大值之后。

`copy` 只需要独立的两个数。在求最大值那一段，`tmp2` 恰好已经是本行第 0 列的和，代码随手把它写进长度为 2 的输出。最后看 `whole`。它直接返回 `T`，程序先把六格算完存下。可它只申请了两块 `[2,3]` 的空间，装着 `T` 和 `Y`。那两个行最大值到哪里去了？

```python
# whole 中的 x0 走行，x1 走列
for i in range(2):
    for j in range(3):
        a = t[i,j]
        m = max(t[i,0], t[i,1], t[i,2])
        y[i,j] = a - m
```

只有第一条读取用到了列号。和[从图直接写出的第一份循环](./graph_ir_basics.md#怎样从图写出循环)一样，两次比较都留在列循环里。同一行的最大值在生成的 C++ 中重做三遍。这回省去重算的是 `T`，被重算的是 `M`。

这个现象也能用前面的阈值来理解。`T` 直接作为输出时，前面那段代码的[输出处理分支](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/graph.py#L1677-L1682)就要求它物化。求最大值只需读三个 `T`，计数 3 没有超过原阈值 4。和阈值 1 时的第二版对照，那里同样只读三个 `T`，却单独存下了 `M`。

## 这份代码下一次还能用吗

编译器从整张表的运算走到元素表达式、循环、具体地址和函数调用，这个逐步落实的过程叫 **lowering**。这里用的是生成的 C++ 计算函数。遇到矩阵乘法，后端也可以把参数、尺寸和步长交给已有的库函数。[TVM 的实现选择](../tvm/06_implementation_selection.md)给出了另一种实例。

编译可以在部署前完成（AOT），也可以像这里的 `torch.compile` 一样，在运行期间按需完成（JIT）。可执行代码要装入进程，调用时仍要拿到这一次的参数。这里的包装函数承担了检查、空间准备、调用和交还输出的一部分运行时工作。

::: details 换到异步设备，临时空间什么时候能再用
主机把一块空间交还给分配器时，旧任务可能还在执行。要保证的是下一次覆盖发生在旧任务最后一次读写之后。在 [PyTorch 的 CUDA 分配器](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_tensor_docs.py#L4070-L4081)里，同一执行流的操作顺序就能提供这种保证。跨流使用还要安排相应的等待。
:::

再次调用时，换一批数，`3*i+j` 这样的地址计算仍能用。保持六个数不变，却把步长换成 `(1,2)`，原来的地址就错了。`strided` 那一段的检查已经换成 `(1,2)`。在它最后的减法循环里，`x0` 走列，`x1` 走行，访问 `X` 的偏移也换成了 `x1 + 2*x0`。

所以缓存着一份编译产物，还得知道它适用于哪些调用。挑选旧版本、触发重编译的[外层条件检查](../pytorch-compiler/03_specialization.md)，和已经进入某个版本后看到的 `assert_size_stride`，处在不同的位置。到这里，我们已经能从一份产物中读出它对输入布局的假设。

[把一行分到两台设备](./sharding.md)把同一行的两半交给不同的设备。那时即使地址算得完全正确，一台设备也可能看不到该读的数。


[回到张量计算专题选读](./index.md)
