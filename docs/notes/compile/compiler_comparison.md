---
order: 80
title: TVM 与 PyTorch Compiler 的系统对照
updated: 2026-12-13
pageClass: compact-tables
---

# TVM 与 PyTorch Compiler 的系统对照

把下面这个函数分别交给 TVM 和 PyTorch Compiler。在 TVM 里显式打开图融合，PyTorch 选用 Inductor 后端。编译完，看看两份程序各调用了哪些计算函数。

```python
def single(x, w, b):
    m = x @ w
    t = m + b
    y = torch.relu(t)
    return y
```

```text
TVM         [矩阵乘 + 加偏置 + ReLU]
Inductor    [矩阵乘 + 加偏置] → [ReLU]
```

方括号表示一次计算调用。上面一行来自 TVM 虚拟机，下面一行来自 PyTorch 的 Inductor 后端生成的调用程序。两份程序都只为结果显式分配了一块存储。**下面一行调用两次，中间那个带偏置的矩阵放在哪儿？**

把最后一行改成 `return t, y`，再编译一次。

```text
TVM         [矩阵乘 + 加偏置] → [ReLU]
Inductor    [矩阵乘 + 加偏置] → [ReLU]
```

这一次 TVM 多了一次调用。Inductor 的两个方括号看起来纹丝不动，但如果还用原来的办法存结果，交给调用者的 `t` 就会错。要解释这两处变化，需要看见方括号里外各发生了什么。

## 同一个函数，两条编译路径

沿用[技术全景](./stack.md)的输入，三个张量都是 CPU 上的 FP32。实验用 TVM 0.20.0 和 PyTorch 2.7.1+cpu，关闭梯度记录。初次对照可以先读到[三种返回方式的汇总表](#三种返回方式对照)。后面再看两个更容易漏掉的要求。返回后能否独立修改两份结果？下次调用能否复用程序？

```text
x = [1  −2   3]    w = [1   0]
    [0   1  −1]        [2  −1]
                       [1   2]
b = [0.5  −0.5]
```

盯住输出的右下角。`x` 的第二行和 `w` 的第二列做点积，得到 `0×0 + 1×(−1) + (−1)×2 = −3`。加上偏置变成 −3.5，经过 ReLU 变成 0。下面用这三个数分别代表 `m`、`t`、`y` 的同一位置。

### 导入已有图与捕获一次调用

给 TVM 准备模型时，我们主动执行 `torch.fx.symbolic_trace(single)`，得到一张 FX 图。FX 把函数中谁用谁的结果记录成节点之间的连接。接下来调用 `from_fx`，告诉导入器三个输入的形状和类型。它把节点翻译成 TVM 的图表示 Relax。此时还没有送入上面那些具体的数。

```text
FX     matmul → add   → torch.relu
Relax  R.matmul → R.add → R.nn.relu
形状      2×2      2×2      2×2
```

我们随后选择 CPU 目标，编译这个已经有明确输入输出的模块。等到真正需要结果时，用编译产物创建[虚拟机（VM）](./tvm/07_runtime.md)，把三份数组传给 `main`。VM 按编好的指令检查输入、准备张量、调用计算函数，最后返回结果。

走 PyTorch 这条路时，先包装函数。这里要求整段捕获，并先固定形状。

```python
run = torch.compile(
    single, backend="inductor",
    fullgraph=True, dynamic=False,
)
```

手里得到的是一个仍能像原函数那样使用的 Python 可调用对象。第一次执行 `run(x, w, b)` 时，TorchDynamo 才根据这次调用捕获 FX 图，同时记下使这份图成立的条件，叫 **guards**。例如本次编译可以依赖输入的形状和步长。以后再调用，条件仍成立时就能直接用已有版本。

捕获的图经过 [AOTAutograd 的处理](./pytorch-compiler/04_normalization.md)，这次推理中可以看到 `aten.mm`、`aten.add`、`aten.relu` 这组更基础的算子。Inductor 根据它们选择已有实现、生成其余计算代码，还生成一段负责准备张量和调用函数的程序，通常叫 **wrapper**。第一次调用就会运行它，把结果交还给 Python。再次调用时，外面的 Python 入口先判断可以用哪个版本，选中的版本才运行自己的 wrapper。

把两条路并排看，最有用的对应关系是它们**各自把哪件事交给了谁**。

| 决定 | TVM | PyTorch |
|---|---|---|
| 输入条件 | 导入时给出类型和形状 | 调用时捕获并记录 guards |
| 计算依赖 | 导入后的 Relax 函数 | 捕获及规范化后的 FX 图 |
| 实现计算 | 用 TensorIR 描述循环，交给 LLVM | 外部矩阵运算和生成的 C++ |
| 实际执行 | VM 指令调用编好的函数 | 通过检查后执行 wrapper |

FX 在两边都出现了，来源不同。左边若图里漏了运算，先检查 `symbolic_trace` 的结果。图完整，导入后才变，查 `from_fx` 对应的翻译规则。右边若某段 Python 没进入预期的图，先看 [Dynamo 的捕获过程](./pytorch-compiler/02_capture.md)。

## 只返回 y，跟到最后一次写入

### TVM 合成一个函数

打开[同一份 FX 导入实验](../../../examples/compilation-principles/graphs/results/from_fx.txt)的 `single`。先看标着 `Control` 的一段。直接用 `tvm.compile` 编译导入结果，VM 依次调用 `matmul`、`add`、`relu`，一共三次。开篇的一次调用从哪里来？

我们在编译前显式跑了[五个 Relax 变换](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/python/tvm/relax/pipeline.py#L48-L100)。这版默认的构建流程没有其中最后两个融合步骤。跟着第一步 `LegalizeOps` 往下看。此时 Relax 已经能用 `R.call_tir` 调用三个具体的计算函数。每个函数用 TensorIR 写出循环、索引和读写的缓冲区，这样的函数叫 `PrimFunc`。下面省略类型和模块前缀。

```text
m = R.call_tir(matmul, (x, w))
t = R.call_tir(add,    (m, b))
y = R.call_tir(relu,   (t,))
```

图中 `m` 只送给加法，`t` 只送给 ReLU。矩阵乘法后面接的这两步都能按输出元素计算。TVM 给计算函数标注这些特征后，接下来做了两次容易混淆的合并。

1. `FuseOps` 把三次调用圈进一个 Relax 函数，取名 `fused_matmul_add_relu`。从外面看只有一次调用，打开这个函数，里面还有三次 `R.call_tir`。
2. `FuseTIR` 把计算本身放进同一个 `PrimFunc`。再打开同名函数，里面已经是三段循环。第一段把 −3 写入 `matmul_intermediate`，第二段读它、加上偏置、把 −3.5 写入 `T_add_intermediate`，第三段做 ReLU。

这时有两处 `T.alloc_buffer`，每处都描述一个 2×2 临时数组。如果读到这里就停下，很容易认定融合后的程序还要在内存里存取两个完整矩阵。

再往下翻到 `LLVM`。在这次针对小尺寸生成的计算函数里，LLVM 用一个含四个浮点数的向量就能装下整块结果。下面保留原来的值编号，省去类型和调试信息。

```text
%30 = fadd %shuffle, %27    加偏置
%31 = fcmp ogt %30, 0       找正值
%32 = select %31, %30, 0    选结果
store <4 x float> %32, …    写四项
```

`%27` 带着四个点积，`%shuffle` 把两个偏置排成两行。右下角的 −3.5 作为 `%30` 的一项直接交给比较和选择。**整个计算函数只剩最后一条向量存储**，已经找不到前面两个数组的读写。这是沿着同一份程序从 TensorIR 读到优化后 LLVM IR 得到的结论。换尺寸、调度或目标之后要重新查，机器的缓存流量还要另测。

回到外层。VM 执行的关键步骤可以简写为

```text
alloc_storage           → %3
alloc_tensor(%3, …)     → %4
fused_matmul_add_relu(x, w, b, %4)
return %4
```

`%3` 是存储，`%4` 是在上面构造的张量。VM 把它作为第四个参数传进去，里面那条 `store` 就有了写入的目的地。

### Inductor 的两次调用

[另一份记录](../../../examples/compilation-principles/graphs/results/returns.txt)中，`aot_graphs` 里还有三步。到 `post_grad_graphs`，矩阵乘法和加法已经变成 `aten.addmm`，它一次算出 `b + x @ w`。这里的改变发生在图上。

从图到代码还有一步。Inductor 要给外部调用准备接收结果的缓冲区，还要把 ReLU 这样逐个位置的计算写成元素表达式。接着，调度器根据哪些计算读写哪些缓冲区来安排执行，检查旧空间能否交给下一个结果。这里的 `addmm` 已经选成普通外部调用，[调度器](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/scheduler.py#L3549-L3560)不会把它与后继合成一个内核。打开 `output_code`，就能看到这两次调用。

```python
# 简写输入名和分配参数
buf0 = empty_strided_cpu(...)
extern_kernels.addmm(
    b, x, w, out=buf0
)
buf1 = buf0
cpp_fused_relu_0(buf1)
return (buf1,)
```

`addmm` 交给外部实现，右下角写入 −3.5。`buf1 = buf0` 只换了名字。生成的 C++ 函数从这个地址读出旧值，计算 ReLU，再往原处写入 0。对每个位置来说，读过它就不再需要旧值，别的位置也不会回头读它。外面只取 `y`，这一次覆盖就安全了。

这样就能解释开头那一行。TVM 把三个计算的循环交给同一套代码生成过程，最后在向量里直接传递中间值。Inductor 这里选用的外部函数把 `t` 写成了完整的矩阵，下一次调用又用同一块存储接住 `y`。只数最外面分配了几份，分不出这两种做法。

实现选择会改变接下来能做的优化。拿到循环，编译器可以安排[分块与向量化](./tvm/05_schedule.md)。拿到现成的 `addmm` 接口，调用方能指定输出放在哪里，却不能直接去改内部循环。TVM 也能把子图[交给外部实现](./tvm/06_implementation_selection.md)，Inductor 也能[自己组织逐元素循环](./pytorch-compiler/05_inductor_ir.md)。换个模型时，先认出这一段计算究竟交给了谁。

## 多返回一项，哪一步必须变

先只看右下角。要同时交出 `t, y`，必须保住 −3.5 和 0。若改成 `m, y`，就要保住 −3 和 0。两种写法都交出两个数，但阻止的优化不同。

### 返回 t 和 y

原来只有 ReLU 用 `t`，现在还有一条路绕过 ReLU，直接去组成返回的元组。

```text
m --> t --> ReLU --> y
      |              |
      +--> (t, y) <--+
```

TVM 的 [FuseOps](./tvm/03_graph_optimization.md) 会沿使用关系寻找各条路径都要经过的下游节点，再判断能否把沿途的运算分在一起。这里从 `t` 出发，ReLU 已经不在所有路径上了。两条路直到组装元组才汇合。这个版本把[这种元组绑定](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/relax/transform/fuse_ops.cc#L240-L250)当成无法穿过的操作，[分组规则](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/relax/analysis/graph_partitioner.cc#L387-L425)没有把 `t` 和 ReLU 合在一起。矩阵乘法与加偏置仍在同一组。

于是 VM 调用 `fused_matmul_add` 把 `t` 写进 `%4`，再调用 `relu` 把结果写进 `%6`。最后 `make_tuple` 把这两个张量一起交出去。刚才只在向量里短暂停留的 −3.5，现在成了第一个函数必须写出的结果。

Inductor 仍能用 `addmm`。真正失效的是 `buf1 = buf0`。调度器把[图的输出也记成使用者](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/scheduler.py#L2352-L2355)，这时 ReLU 不再是 `buf0` 唯一剩下的使用者，不能通过[原地复用检查](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/scheduler.py#L515-L549)。在 `with_bias` 的 wrapper 里，`buf1` 有了自己的一次分配。`cpp_fused_relu_0(buf0, buf1)` 现在有两个参数，分别用来读和写。

从 [`ir_post_fusion` 日志](../../../examples/compilation-principles/graphs/results/returns.txt)可以直接看出这处差异。`op1` 是做 ReLU 的任务，`can_inplace` 表示这个使用者能否原地更新。下面简写了 `buf0.users`。

```text
只返回 y    op1        True

返回 t, y   op1        True
            OUTPUT     False
```

两个版本中，ReLU 自身都能原地做。第二个版本多了一个要把原值带出去的使用者，这才改变了分配决定。

看到两边都调用了两次，能推出双输出一定要分两次算吗？设想我们可以自己写一个计算函数。每个点积结束后，在同一个循环里这样收尾即可。

```python
v = dot + b[j]
T[i, j] = v
Y[i, j] = max(v, 0)
```

这一次就能交出两份结果。接口要求两个值都能读到。具体分成几次调用，还取决于分组算法和可用的实现。

### 改成返回 m 和 y

现在绕开加法的那条路从 `m` 分出去。

```text
m --> add --> ReLU --> y
|                      |
+------> (m, y) <------+
```

假如照旧只用一次 `addmm`，右下角能拿到 −3.5，调用者要的 −3 却没有出口。

看 Inductor 的 [`addmm` 改写规则](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/fx_passes/post_grad.py#L982-L1022)。它在加法下面匹配一个 `mm`，这个内部节点默认[只允许一个使用者](https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/torch/_inductor/pattern_matcher.py#L530-L561)。如今加法和图输出都在用 `m`，匹配失败。

在 `with_product` 的 `post_grad_graphs` 里，`mm`、`add` 和 `relu` 仍是三个节点。生成的程序却只有两次计算调用。第一次调用外部 `mm` 保存乘积，第二次调用的 C++ 循环里有这样几步，下面简写了索引。

```text
tmp0 = m[i,j]
tmp1 = b[j]
tmp2 = tmp0 + tmp1
tmp3 = max(tmp2, 0)
y[i,j] = tmp3
```

加法从第一个方括号移进了第二个。即使图上没有一个名叫 `add_relu` 的算子，生成的循环也能逐个元素把两步连起来。若想定位它们具体在哪一步合到一起，还可以比较[调度前后的表示](./pytorch-compiler/05_inductor_ir.md)。

TVM 这边也在 `m` 处分开。`matmul` 单独写出矩阵，剩下的 `add` 和 `relu` 又能连成一组。打开 `fused_add_relu`，可以再次从 TensorIR 里的临时数组跟到 LLVM 里的加法和选择。

### 三种返回方式对照

把[三份 VM 程序](../../../examples/compilation-principles/graphs/results/from_fx.txt)和[三份 wrapper](../../../examples/compilation-principles/graphs/results/returns.txt)放在一起，表里每个箭头都分隔两次计算调用。表中简写了函数名，最后一列写两次调用间传的值。

| 返回 | TVM | Inductor | 传递 |
|---|---|---|---|
| `y` | 三步合一 | addmm → relu | 右侧覆盖 t |
| `t, y` | matmul_add → relu | addmm → relu | 都保留 t |
| `m, y` | matmul → add_relu | mm → add_relu | 都保留 m |

从第一行到第二行，盯住 `t` 的最后一次使用。从第二行到第三行，盯住 `m` 能否藏在 `addmm` 里面。遇到更长的图，也可以先在返回值上做这个判断，再去找实际调用。

## 数值相同就能共用存储吗

刚才靠 −3.5 和 0 不同，立刻就能看出为什么不能覆盖。把问题推到另一个极端。下面两个输出的每个元素都相等。

```python
def pair(x):
    a = torch.relu(x)
    b = torch.relu(a)
    return a, b
```

给 `x` 一个普通 FP32 张量 `[-2, 0, 3, 8]`。两次 ReLU 都得到 `[0, 0, 3, 8]`。删掉第二次计算，直接 `return a, a`，数值测试会通过。在调用者那里再写一行就能看出差别。

```python
first, second = pair(x)
first[0] = 99
print(second[0].item())
```

原程序读到 **0**，改写后读到 **99**。两个名字指向同一份数据，经由其中一个写入，另一个也能读到。即使两个对象不同，只要它们能访问同一处存储，这样的**别名**也可能改变程序行为。

### 两条改写规则的检查

这里先看两条手写的改写规则。FX 实验换用了一个直接执行改写后图的小后端，暂时离开前面的 Inductor 路径。

[PyTorch 课程的 FX 规则](./pytorch-compiler/06_codegen.md)匹配两次显式、非原地的 `torch.relu`。沿 `a.users` 看，外层 ReLU 和图的 `output` 都用到了 `a`。这条规则要求内层节点只有一个使用者，于是跳过双输出版本。换成只返回 `b`，它才删掉外层 ReLU。调用者仍只拿到一个新张量。

[TVM 课程的示例](./tvm/08_investigation.md)从手写 Relax 开始，给定的要求是调用者只读两项数值。把两次 ReLU 改成一次，块内只需要带出一个值 `R.output(a)`，函数仍可 `return a, a`。在这个要求下两项都正确。要做同样的写入测试，得把改过的 NumPy 副本用 `first.copyfrom(data)` 写回 VM 返回的原数组。实测第二项在改写前仍是 0，改写后也变成 99。把这个实现接回允许独立修改两项的 Python 接口，就还欠一份独立存储。

### 加上 clone 之后

可以只算一次，复制一次。试试把下面这段函数交给开头那条 TVM 导入路径。这次不运行上面的示例改写。

```python
def copied(x):
    a = torch.relu(x)
    return a, a.clone()
```

在 PyTorch 直接执行，改第一项后第二项仍是 0。换回 Inductor 编译，结果也一样。翻到[生成的 C++ 节选](../../../examples/compilation-principles/graphs/results/cpu.txt)就能看到前面那种“一次计算交两份结果”的实际例子。`cpp_fused_clone_relu_0` 算出一份 `tmp1`，接着对 `out_ptr0` 和 `out_ptr1` 各写一次。wrapper 给它准备了两块独立的存储。

同一个 `copied` 函数经 TVM 导入、编译和执行，改完第一项再看第二项，却又读到 99。沿[这次实验的三份记录](../../../examples/compilation-principles/graphs/results/cpu.txt)往前找，下面简写了变量名。

```text
FX         clone = a.clone()
           return (a, clone)

Relax      gv = (lv, lv)
           return gv

VM         make_tuple %2, %2
```

变化早在导入时就出现了。这个版本的 [`from_fx` 对 `clone` 的翻译](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/python/tvm/relax/frontend/torch/fx_translator.py#L808)直接取原值。再去改后面的循环调度，已经找不到复制的要求了。若在 VM 返回后、交给调用者之前执行 `second = second.copyto(tvm.cpu())`，再做同一次写入，第二项就保住了 0。复制的时间和空间也要由这个接口承担。

## 再来五行输入

回到最初只返回 `y` 的函数。权重形状为 `[3,2]`，把 `x` 的行数 B 依次换成 2、5、2。每次结果都是 `[B,2]`。

两边早在编译时就用到了形状。[Relax 的 StructInfo](./tvm/02_relax.md#_3-structinfo-与后续决策) 描述张量的形状和类型。PyTorch 追踪时可以用 FakeTensor 模拟运算，推得形状、类型和步长。比如偏置若有三个数，只看末维 2 和长度 3 就能知道无法广播。行数 B 却可以变化。上一次编好的程序还能不能用，要看它对各维的长度和维度之间的关系作了哪些假设。

### TVM 的形状参数

TVM 的 VM 收到数组时，`main` 的接口已经编好了。若导入时写死 `[2,3]`，第二次就会在入口报出 `shape[0]` 不匹配，VM 不会回去重新追踪 Python。我们也可以在 `from_fx` 的输入说明里把 2 换成符号 `tvm.tir.Var("B", "int64")`。这次生成的 Relax 从 `[B,3]` 推出 `[B,2]`，编译一次，同一个 VM 就跑完了三批。两次都走了 FX 导入，差别在编译之前交给它的形状信息。

代价也能在原来的例子里看见。两个版本都只调用一次 `fused_matmul_add_relu` 来算数值，符号版还要计算形状。翻到[符号版本的 LLVM 节选](../../../examples/compilation-principles/graphs/results/batches.txt)，可以找到 `%B` 左移 3 位。这里要申请的临时空间是 `8 × B` 字节，正好放下 B 行、每行两个 FP32。矩阵乘法写入这块空间，加偏置就地更新，ReLU 再读它、写最终结果。即使传回两行，这份代码也和前面固定两行、只剩一次向量写入的版本不同。

### 动态形状也会带上条件

PyTorch 这边先接到五行的是包装后的 Python 函数。某个版本的 guards 不满足，还有机会找别的版本，或捕获新图。为了把这件事单独看清，下面把 Inductor 换成一个收到图就记一次、随后直接执行 FX 的小后端。每行从空缓存开始，表里写的是**累计交给后端的图数**。

| 权重 | dynamic | 2 行 | 5 行 | 再来 2 行 |
|---|---|---|---|---|
| 3×2 | False | 1 | 2 | 2 |
| 3×2 | True | 1 | 2 | 2 |
| 3×4 | True | 1 | 1 | 1 |

第一行限制了具体形状，五行需要另一个版本。意外的是第二行。已经打开动态形状，五行怎么还得交一张图？看[重新捕获的日志](../../../examples/compilation-principles/graphs/results/batches.txt)，首先报告的失败条件是

```text
w.size()[1] == x.size()[0]
```

矩阵乘法只要求 `x` 的列数等于 `w` 的行数。上面检查的却是**输出列数和批量**。第一次它们恰好都是 2。这个版本的符号形状处理会让一些初值相同的维度共用一个符号，并用相等条件保护这份假设。第二次 2 不等于 5，原来那份图就用不上了。

只把权重改成 3×4，偏置随之改成四个数，第一次就能分开这两个维度。第三行只收到一张图。[特化一章](./pytorch-compiler/03_specialization.md)选用 7×3 的权重也避开了第一次的巧合。这里测到的是捕获与复用，无法由这些次数推出 Inductor 编译耗时或生成的内核数量。

换成[提前导出的程序](./pytorch-compiler/07_export_aot.md)，就得看导出时声明的范围和加载入口如何检查它，不能照搬 `torch.compile` 的缓存行为。

## 偏置变了，两份输出恰好相同

最后再用 `return t, y` 的版本。保留权重和输入，只把偏置的第二项从 −0.5 改成 3。右下角成了 `−3 + 3 = 0`，其余三项也都非负。现在整张 `t` 和 `y` 逐项相等。能让调用者拿到两份指向同一块存储的结果吗？

在[两份编译程序](../../../examples/compilation-principles/graphs/returns.py)的原始返回值上各试一次。先写 `t[1,1] = 99`，再读 `y[1,1]`。两边都读到 0，符合原函数两个输出能独立修改的行为。再把偏置换回去，送给同一个 VM 和同一个 `run`。右下角又要同时交出 −3.5 和 0。如果只在那批相等的数据上比较返回瞬间的数值，就会漏掉误覆盖和共享存储这两种错误。

这里可以沿两条路径反过来查。谁负责判断新输入适不适用？接口上的两项在哪一步各自得到存储？如果已经在导入时丢了复制，去查循环调度就太晚了。如果要知道最后到底写了几次，只读最初的图又太早了。

### 复现这些观察

在 Linux 上使用 PyTorch 2.7.1+cpu 和 C++ 编译器。TVM 部分使用带 LLVM 14 的 TVM 0.20.0，目标为 `llvm -num-cores=1`。把三个脚本放到同一目录，`batches.py` 会从 `returns.py` 导入模型。

- [三种返回方式](../../../examples/compilation-principles/graphs/returns.py)的 TVM 入口为 `python returns.py --tvm`。PyTorch 使用下方命令，用一份空缓存，以免复跑时跳过中间图日志。对照 [Inductor 节选](../../../examples/compilation-principles/graphs/results/returns.txt)和 [TVM 各阶段](../../../examples/compilation-principles/graphs/results/from_fx.txt)。[相邻 TVM 课程的原始记录](../../../examples/compilation-principles/graphs/results/tvm.txt)中还有手写 Relax 的独立实验。
- [双输出与复制](../../../examples/compilation-principles/graphs/observe.py)加上 `--inductor` 和 `--relax` 两个选项，对照[写入前后与导入结果](../../../examples/compilation-principles/graphs/results/cpu.txt)。
- [批量变化](../../../examples/compilation-principles/graphs/batches.py)运行 `TORCH_LOGS=recompiles python batches.py --tvm`，对照[图数与失败条件](../../../examples/compilation-principles/graphs/results/batches.txt)。`python batches.py --llvm` 还会打印两份 VM 的完整 LLVM IR。后两个脚本去掉参数就能单跑 PyTorch。

```bash
(
  export TORCH_LOGS=aot_graphs,\
post_grad_graphs,ir_post_fusion,\
output_code
  export TORCHINDUCTOR_CACHE_DIR
  TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
  python returns.py 2>returns.log
  python observe.py --relax \
    --inductor 2>alias.log
)
```
