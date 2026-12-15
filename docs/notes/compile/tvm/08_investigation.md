---
order: 8
next: false
title: Relax 改写、调度修改与问题定位
updated: 2026-12-14
---

# Relax 改写、调度修改与问题定位

下面有两次实验。我们想删掉一次多余的 ReLU，一次把规则放在图优化的前面，一次往后挪了一步。给它们同样的输入 `[−2, 0, 3, 8]`，得到

```text
第一份    ([0, 0, 3, 8], [0, 0, 3, 8])
第二份    ([0, 0, 3, 8], [0, 0, 3, 8])
```

只有一次真的删掉了运算。更意外的是，成功的那次还改变了两个返回值之间的关系。要判断这次修改能不能用，得先说清调用者希望保留什么。

## 1. 删掉一次计算，保留两个返回位置

这是待改写的函数体。

```python
with R.dataflow():
    a = R.nn.relu(x)
    b = R.nn.relu(a)
    R.output(a, b)
return a, b
```

上一章也返回了激活前后的值。那里的输入可能是 −3.5，这里的第二次激活接收的却已经是一次激活的结果。对一个有限实数，ReLU 留下正数，把负数变成 0。`a` 已经非负，再对它做一次 ReLU，值不会改变。若只关心读出的数，第二个位置也可以直接返回 `a`。

![输入 −2 时，改写前第一项读取 a、第二项读取 b，改写后两个位置都读取 a。](./images/relu-uses.svg)

从两个返回位置分别往回读，有两种很容易写错的规则。

**第一种，匹配对了，却替换得太远。** 把 `b` 替换成最初的 `x`。输入 −2 时，两个返回位置就变成 `(0, −2)`。如果测试只检查第一项，错误会漏过去。

**第二种，替换位置对了，却匹配得太宽。** 如果只看最外面是 ReLU，就把它替换成自己的输入，那么下面这段也会被改掉。

```python
a = R.negative(x)
b = R.nn.relu(a)
```

这次应当试一个正数。`x = 3` 时，`a = −3`，`b = 0`。去掉外面的 ReLU 会把 −3 暴露出来。恰好前一例里好用的 −2 在这里试不出错，取负后已经是正数。

## 2. 怎样越过变量名找到两次调用

下面用 TVM 的数据流模式语言（DPL）写一个函数 Pass。第六章用模式选出准备交给后端的区域，这里还要给出匹配后用什么替换。

```python
from tvm import relax
from tvm.relax.dpl import (
    is_op, wildcard, rewrite_call
)

@relax.transform.function_pass(
    opt_level=0
)
class RemoveRepeatedRelu:
    def transform_function(
        self, func, mod, ctx
    ):
        x = wildcard()
        relu = is_op("relax.nn.relu")
        inner = relu(x)
        outer = relu(inner)

        def replace(call, matched):
            return matched[inner]

        return rewrite_call(
            outer, replace, func
        )
```

装饰器 `function_pass` 让 TVM 把这段代码当作逐函数执行的变换。稍后写 `RemoveRepeatedRelu()(RewriteInput)` 时，第一对括号创建 Pass，第二对把它应用到模块。TVM 会把 `main` 和取负的对照函数 `negative` 分别交给 `transform_function`，在每个函数里执行 `rewrite_call`。

`x`、`inner`、`outer` 在这里是三个模式对象。`wildcard()` 允许第一次 ReLU 接收任意表达式。`outer` 则要求第二次 ReLU 的输入来自第一次 ReLU。

实际代码里 `b = relu(a)` 的参数明明只是一个变量。这两次调用写在同一个数据流块里，匹配器会[沿绑定查找它的定义](https://github.com/apache/tvm/blob/v0.20.0/src/relax/ir/dataflow_matcher.cc#L100-L116)，所以它能从 `a` 找到 `relu(x)`。用输入程序中的名字表示，匹配到的关系是

| 模式 | 这一次找到的表达式 |
| --- | --- |
| `x` | 函数参数 `x` |
| `inner` | `relu(x)` |
| `outer` | `relu(a)` |

`replace` 接到的 `call` 是最后一行的外层调用。`matched[inner]` 取回中间一行的表达式。若取 `matched[x]`，就犯了第一种错误。换成 `negative` 那个函数，查到 `a` 的定义就已经不匹配，根本不会进行这次替换。

查找范围也有限。这个版本[按块或块内可一同处理的绑定建立查找表](https://github.com/apache/tvm/blob/v0.20.0/src/relax/ir/dataflow_expr_rewriter.cc#L914-L959)。在脚本的 `AcrossBoundary` 里，让 `R.output(a)` 先把 `a` 交出数据流块，在外面再写 `b = R.nn.relu(a)`。两次计算仍相连，这个 Pass 却没有跨过块边界，前后结构保持不变。

还差一步。回调交回的是 `relu(x)`，为什么最后看见的是 `return (a, a)`？把替换刚发生时的效果先写在纸上。

```text
a = relu(x)
b = relu(x)
return (a, b)
```

两处表达式相同，已经可以共用第一次的结果。[改写器](https://github.com/apache/tvm/blob/v0.20.0/src/relax/ir/dataflow_expr_rewriter.cc#L819-L843)还会整理绑定、消除公共子表达式和移除不再使用的绑定。上面三行是帮助理解的中间推演。实际打印的 `Early` 只留下一个 `a`，区域出口是 `R.output(a)`，函数仍返回两项。

## 3. 让规则晚到一步

打开[实验脚本](../../../../examples/tvm/investigate.py)和[运行记录](../../../../examples/tvm/results/investigate.txt)。`RewriteInput` 里有主函数和取负的对照函数。把完全相同的规则放在两个位置。

```python
remove = RemoveRepeatedRelu()
early = remove(RewriteInput)

p = relax.transform
legal = p.LegalizeOps()(RewriteInput)
late = remove(legal)
```

第一次传进去的是 `R.nn.relu`。第二次传进去的程序已经长成了这样，省去了输出类型。

```python
a = R.call_tir(relu, (x,), ...)
b = R.call_tir(relu, (a,), ...)
```

名字里还能看见 `relu`，可这两行的调用操作都是 `relax.call_tir`。`relu` 已经是指向实现函数的参数。匹配器寻找的 `relax.nn.relu` 消失了。`structural_equal(legal, late)` 得到 `True`，这一遍没有改变图。反过来看早到的规则，`main` 变了，取负的函数结构保持原样。

现在再把原版和两份修改版分别交给 `tvm.compile`。脚本先核对返回项数，再逐项比较两份结果，还单独比较取负函数。混合正负数、全负数、全正数和含特殊浮点值的四组输入都通过。对 NaN、无穷和负零这一组，比的是三份程序在本次 CPU 构建上的结果，对应的 NaN 视为相等，没有检查 NaN 的位模式或零的符号位。

接下来用[第七章比较调用实参的方法](./07_runtime.md#_4-vm-怎样执行一次模型调用)，在两项结果都还活着时比较数据起始地址。

| 版本 | 返回的两个值 | 起始地址相同吗 |
| --- | --- | --- |
| 原版 | `a, b` | 否 |
| 先改写 | `a, a` | 是 |
| 实现转换后再改写 | `a, b` | 否 |

为验证地址变化的实际影响，脚本还用开头的输入重新运行三份程序，记录 VM 真正发出的数值调用，再往第一项里填四个 9。原版和晚改写版都调用了两次 `relu`，第二项仍然是 `[0, 0, 3, 8]`。早改写版只调用了一次，第二项也变成了 `[9, 9, 9, 9]`。

若接口只保证可读的张量值，允许共享，例子里的替换满足这项要求。若调用者还要能单独修改第一项而不影响第二项，`return (a, a)` 就改变了可观察的行为。这样的接口要保留独立存储，或在边界上明确复制。单靠 `relu(relu(x)) = relu(x)` 证明不了两份结果可以共用一块可写内存。

## 4. 调度记录也会给人错觉

图改写可能到得太晚。手工调度即使确实执行过，也可能没有交给正确的构建。

记录 `[2]` 只打印了一条宽度 7 的调度 trace，然后用两个模块分别构建。下面两行都能运行，并且 1,024 个元素都与参考矩阵相同。

```python
lib1 = tir.build(
    Matmul, target=TARGET
)
lib2 = tir.build(
    sch.mod, target=TARGET
)
```

哪份使用了手工调度？从两行调用各自的第一个参数往回找。第一份还是一个 `C` 块，第二份有 `C_init` 和 `C_update` 两个块，且两处各有一个保护尾列的 `T.where`。现在把宽度换成 6，最后一组从第 30 列起，只有前两项有效。去[第五章的记录](../../../../examples/tvm/results/loops.txt)找 `width 6`，就能验证两个块是否都排除了多余的位置。

所以程序仍然算对时，要查的常常是**下一步拿到的究竟是哪份程序**。若编译器已经明确拒绝了 `parallel(k)`，排查位置又得前移，回到[块的归约轴](./04_tensor_ir.md)检查哪些迭代会写入同一元素。这时还没产生那份并行程序，讨论它的运行结果为时过早。

## 5. 同样算出 8.5，错误可能在哪里

现在回到第一章。给定输入和权重，矩阵乘积与偏置是

```text
M = [[0,  8],       bias = [0.5, −0.5]
     [1, −3]]
```

本来右上角应该是 `max(8 − 0.5, 0) = 7.5`，实收 8.5。两份有问题的程序都给出了相同的整张矩阵。

```text
期望                  实际
[[0.5, 7.5],          [[0.5, 8.5],
 [1.5, 0  ]]           [0.5, 0  ]]
```

先挑一个有辨别力的位置。左上角行列号相同，按行和按列取偏置都会读第 0 项。右下角还会被 ReLU 截成 0。右上角既不在对角线上，激活又保留了加法的结果。用 8.5 减去 8，正好得到第 0 项偏置。很像是用了行号，怎样证实？

先查 `exe.as_text()`。若只剩第七章的 `fused_matmul_add_relu`，监听一个叫 `add` 的函数，一次也看不到。记录 `[3]` 用了 `LegalizeOps`，跳过第三章的分组和组合，保留了独立的矩阵乘法、加法和激活调用。在 VM 即将调用 `add` 时读它的第一个参数，三份程序的整个乘积矩阵都和 `x @ weight` 一致。右上角确实交来了 8。接着对照加法的两个输入和实现。

**第一份，源程序就要求按行加。** `changed source` 中多了一步 `R.reshape(bias, (2, 1))`。第二章的右对齐规则告诉我们，2 对齐行，1 扩展到两列。加法读 `column[i,0]` 正好是在实现这个要求。如果模型本来要按列加偏置，偏差最早已经出现在 Relax 里。

**第二份，源程序正确，换进去的加法实现错了。** `changed implementation` 从正确的 `LegalizeOps` 结果复制模块，只在副本里人为替换 `add` 函数。逐个比较，`main`、`matmul`、`relu` 结构都相同。打开两个加法函数才能发现

```text
正确实现    out[i,j] = M[i,j] + bias[j]
替换版本    out[i,j] = M[i,j] + bias[i]
```

如果这里用的是自动生成的函数，就可以回到[第三章的广播下标生成规则](./03_graph_optimization.md#_1-谁来实现一次加法)，查看生成时收到的形状。长度为 2 的一维输入应当略去行号，`(2,1)` 的输入才要保留行号、在列上填 0。

特意选用 2×2 输出，两种下标都合法，形状检查帮不上忙。若再把偏置改成 `[0.5, 0.5]`，这两个错误连数值测试都能躲过。改成 `[1, 4]`，右上角立刻分成了 12 和 9。这里的错误来自实验特意改动的两份程序，TVM 原本生成的加法通过了全部三组检查。

若分开的版本算对了，只有融合版算错，调查就从两份程序开始不同的地方继续。先查 `FuseTIR` 后的 `T_add` 怎样读偏置，再看第五章内联后 `max` 里面的下标。一直对照到实际传给构建的模块。手动改过循环时，还要把 `T.reads` 声明的区域和赋值右侧真正使用的下标对一遍，防止只改了一处。这样即使运行时没有单独的加法调用，也能追到那次读取。

## 6. 给一份没见过的程序找证据

在[另一对短程序](../../../../examples/tvm/compare_bindings.py)中，连续存放的 256 个数先被看成 64 行 4 列，再计算 `add(y, y)`。两份都只返回和，区别是其中一份把 `y` 留在 `R.dataflow()` 内。经过 `LegalizeOps`，两份模块里都有名叫 `reshape` 的函数。

这能证明运行时都复制了 256 个数吗？查一次 `main` 里调用对象的变化，再查传给加法的两个输入实参和原输入是否共用数据。地址比较的第三项是加法的输出缓冲区。还要分清 `y` 和最后返回的和。可以先自己判断，再翻看[每次 `main` 打印内容改变时的记录](../../../../examples/tvm/results/compare_bindings.txt)。脚本在 `main` 的文本变化时才打印全文。`RewriteDataflowReshape` 还会单独报告这一步有没有改变文本。

::: details 核对一次真实构建中的两条路径

在 `Inside` 中，`RewriteDataflowReshape` 把 `y` 的调用从 `R.call_tir` 改回 `R.reshape`，模块里的 `reshape` 函数这时还在。该[改写](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/rewrite_dataflow_reshape.cc#L58-L149)只处理块内没有作为出口的局部绑定，还要检查实现实际读取的输入、索引模式、元素类型和元素总数。最终 VM 调用了 `vm.builtin.reshape`，加法两个输入的起始地址都与 `x` 相同。

在 `Ordinary` 中，这个 Pass 也运行了，`main` 没有变化。VM 先让 `reshape` 写出 256 个 `float32`，需要 1,024 字节，随后加法读的是这份结果。两份程序中加法的第三个参数都和返回张量同址，都与 `x` 分开。仅查最后的输出地址，会漏掉中途的差别。
:::

沿用这套方法，还可以判断两次维度置换能否消掉。给三维张量连续做两次置换，若有两个维度大小相等，仅看最后的形状是否足够？尝试选一对置换和一组能区分各轴的数据，分别检查坐标、调用和返回值的共享关系。

前五节的实验使用 TVM v0.20.0 和 LLVM。把 [first_build.py](../../../../examples/tvm/first_build.py)、[loops.py](../../../../examples/tvm/loops.py) 和 [investigate.py](../../../../examples/tvm/investigate.py) 放在同一个目录，运行 `python investigate.py`。本节的对照可单独运行 `python compare_bindings.py`。

## 7. 把一部分计算交给库

回到[课程开头](./index.md)那个小模型。现在要交付一个能同时返回 `x @ weight + bias` 和它的 ReLU 结果的版本。团队有两个现成的函数可用，一个算到加偏置为止，另一个连激活也一起做了。它们都只写出最后一张矩阵，任取一个接入。余下的工作由 TVM 完成。

有位同伴已经写好了一段矩阵乘法调度，希望也用进来。如果要给他一份可以接着实现的方案，你会怎样画出这次调用，他的调度用得上吗？拿到一个能运行的版本后，什么现象会让你打回去重做？可以先不看下面的实现。

::: details 一份接入方案，以及用来否决它的实验

把三个输入记为 `x, w, b`。如果用了带激活的版本，遇到输出 0 就无法还原激活前的负数。可以再算一遍取得原值，但模型本来只需要做一次矩阵乘法。这里选只做乘法与加法的函数，让它直接写出第一项结果 `A`，再让 TVM 为第二项生成循环。

```text
库函数(x, w, b)
    ↓
    A ───→ ReLU ───→ Y
    ↓                ↓
    第一项            第二项
```

在 Relax 中，这一段很短。

```python
with R.dataflow():
    a = R.call_dps_packed(
        "course.affine", (x, w, b),
        out_sinfo=R.Tensor(
            (2, 2), "float32"
        ),
    )
    y = R.nn.relu(a)
    R.output(a, y)
return a, y
```

现在整个模块只有激活需要从 TVM 取得循环。去给这份模块套第五章的矩阵乘法调度，连那个块都找不到。要改库里乘法的算法，需要库本身提供选择。

[完整脚本](../../../../examples/tvm/handoff.py)用 Python 注册一个模拟库函数，和第三章全由 TVM 实现的 `ReturnAdded` 对照。两版都先经过 `zero` 再构建。打开[运行记录](../../../../examples/tvm/results/handoff.txt)里的 `Mixed`，可以看到

```text
course.affine(%0, %1, %2, %4)
relu(%4, %7)
make_tuple(%4, %7) → %8
ret %8
```

先把两个版本的两项返回值都与独立计算的结果比较。第一组偏置下，右下角须同时保留 −3.5 和 0，能发现第一项被覆盖。换成 `[−4, 5]`，右下角应变成 2 和 2，左上角变成 −4 和 0。要是函数只写第一行、用错偏置或第二次拿到旧数据，就有机会在整张矩阵的比较中暴露出来。

即使全部算对，仍可能从头到尾都用了 TVM 自己的乘法。两个版本的数值调用次数也恰好相同。实验还在模拟库入口计数，原版两次执行都没进库，改版两次都进了。再比较实参地址，库的最后一个参数、ReLU 的输入和第一项返回值指向同一处，第二项另有存储。至此才能把图中 `A` 的两条去路和真实调用对上。

这份验证支持数值和接入方式。模拟库含 NumPy 复制，若按速度选实现，需要用实际目标库测量整个模型。复现时把 `handoff.py`、[runtime.py](../../../../examples/tvm/runtime.py)、[fusion.py](../../../../examples/tvm/fusion.py) 和 `first_build.py` 放在一起，新开进程运行 `python handoff.py`。
:::

过了几天，模型换成了 13 列输出。调用者想拿到完整的激活结果，但对激活之前的数，只关心**每行有几个严格小于零的值**。库仍然提供上面的两种函数，支持新尺寸。团队也可以自己写计算函数。

这次有个值得把两种方案并排画出来的地方。给一行的计数加 1 时，那个负数刚刚在哪里算出来？试着让一行里的 13 个位置都走完，看看哪些数据得一直留着。若手边只有八列一组的旧调度和旧计时，凭什么决定下一次值得测哪一份程序？

同一行 `a = x @ weight + bias`，在纸上只是给中间结果起了名字。它可以是紧接着就被用掉的一个数，可以是两个函数之间传递的矩阵，也可以是必须交到调用者手里的结果。读一份陌生的程序时，顺着这个值走下去，就能发现哪一步还有选择，哪一步已经作出了承诺。

沿[编译器总目录](../index.md)继续，接下来可以读[控制流图](../../../book/courses/traditional-compiler/control-flow/expressions.md)与 [SSA](../../../book/courses/traditional-compiler/control-flow/ssa.md)。刚才追的是一个计算结果，遇到分支和循环后，得先看程序沿哪条路径抵达使用它的地方。

想看另一套编译系统怎样处理这段计算，可以接着读[从同一个函数比较两套编译系统](../compiler_comparison.md)。
