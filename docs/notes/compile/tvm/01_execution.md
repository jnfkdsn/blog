---
order: 1
title: 从张量模型到 TVM 执行程序
updated: 2026-12-14
---

# 从张量模型到 TVM 执行程序

先看 TVM 为一个小模型编译出的最后两条指令。为了看清参数，把第一条分行写。

```text
call fused_matmul_add_relu
     in:  %0, %1, %2, %4
     dst: %void
ret  %4
```

`call` 调用计算函数，`dst: %void` 表示调用者不用接住它的返回值。紧接着，`ret` 却把一个算好的张量交给了用户。结果是怎么回来的？

线索在参数列表末尾的 `%4`。它在调用**之前**就已经有了。我们从模型开始，亲手编译一次，看看调用前后这个张量里有什么。

这次用 TVM v0.20.0 和 LLVM 14 在 CPU 上运行。可以一边读一边打开[完整打印结果](../../../../examples/tvm/results/first_build.txt)，文中的编号 `[1]` 至 `[5]` 对应该文件里的五段输出。

要自己运行，准备好启用了 LLVM 的 TVM v0.20.0 和 NumPy，把[完整脚本](../../../../examples/tvm/first_build.py)保存为 `first_build.py`，执行 `python first_build.py`。也可以把下文的 Python 代码块依次写进一个文件。正文代码省略了打印版本信息和分段标题的语句。

## 先算一个会变成零的数

模型计算 `relu(x @ weight + bias)`。`@` 表示矩阵乘法，`bias` 给每一列加一个固定的数，ReLU 把负数换成零。

```python
import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

x = np.array([
    [1, -2,  3],
    [0,  1, -1],
], dtype="float32")
w = np.array([
    [1,  0],
    [2, -1],
    [1,  2],
], dtype="float32")
b = np.array([0.5, -0.5], "float32")
```

跟着右下角的元素走。下标从 0 开始，`x` 的第 1 行与 `w` 的第 1 列相乘再相加。

```text
0 × 0 + 1 × (−1) + (−1) × 2 = −3
−3 + b[1] = −3.5
max(−3.5, 0) = 0
```

把另外三个位置也算出来，给中间结果各取一个名字。

```text
M = x @ w  A = M + b     y = relu(A)
[[0,  8],  [[0.5,  7.5], [[0.5, 7.5],
 [1, -3]]   [1.5, -3.5]]  [1.5, 0.0]]
```

手算时我们把三张矩阵并排写下了。程序是否也要先算完一整张、存好，再开始算下一张？算式只要求每个位置的乘积累加完，才能给这个和加偏置、做激活。不同位置的计算顺序还有选择的余地。

## 把模型交给编译器

下面用 TVMScript 写出这项计算。它借用 Python 语法构造一份供编译器分析和改写的程序，叫作中间表示（IR）。这里写的是 TVM 的高层表示 Relax。

```python
@I.ir_module
class AffineRelu:
    @R.function
    def main(
        x: R.Tensor((2, 3), "float32"),
        weight: R.Tensor((3, 2), "float32"),
        bias: R.Tensor((2,), "float32"),
    ) -> R.Tensor((2, 2), "float32"):
        with R.dataflow():
            mm = R.matmul(x, weight)
            added = R.add(mm, bias)
            result = R.nn.relu(added)
            R.output(result)
        return result


print(AffineRelu.script())
```

装饰器 `@I.ir_module` 把这段定义变成一个装有函数的模块，名字叫 `AffineRelu`。其中只有一个入口函数 `main`。它的三个形参描述张量的形状和元素类型，等到调用时才分别接收 `x`、`w` 和 `b`。即使把前面创建 NumPy 数组的三条语句挪到编译之后，这份模块也完全一样。

在输出 `[1]` 里，打印器把模块统一写作 `class Module`。往下找 `mm` 和 `added`。它们正是手算的 `M` 和 `A`，打印出来都带着 `(2, 2)`。矩阵乘法取左边的行数和右边的列数，长度为 2 的偏置按列相加，两行共用同一份偏置。只看参数声明就足够推导这些形状。

同一行里还有个 `out_dtype="void"`。这是说没有给乘法另指定输出类型。看等号左边，`mm` 的类型已经从两个输入[推导](https://github.com/apache/tvm/blob/v0.20.0/src/relax/op/tensor/linear_algebra.cc#L67-L70)成了 `float32`。开篇的 `dst: %void` 则说的是一次调用的返回值要不要接收。

`R.dataflow()` 把这几步计算圈在一个区域里。`R.output(result)` 让区域外的代码可以使用 `result`，接着 `return result` 才把它作为整个函数的结果。`mm` 和 `added` 都只在区域内使用。

| 读完这段程序已经知道 | 留给编译器决定 |
|---|---|
| 每个乘积加到哪个输出位置 | 用什么循环顺序累加 |
| `added` 要用 `mm`，激活要用 `added` | 中间值存在哪里，能否立刻用掉 |
| `main` 返回一份 2×2 的结果 | 执行期间要调用几个计算函数 |

## 同一份模块里的两个函数

让 TVM 为三个运算生成实现，再试着把它们合到一起。这里显式选择了一组名叫 `zero` 的编译变换。改写程序的一步通常叫作 Pass，把若干步按顺序组合起来就是一条 pipeline。

```python
zero = relax.get_pipeline("zero")
optimized = zero(AffineRelu)
print(optimized.script())
```

执行 `zero(AffineRelu)` 时，TVM 接收一份程序，交回的仍是一份程序。两份都可以打印，稍后也可以分别编译。到现在还没有把任何一组矩阵的数值传给 `main`。

输出 `[2]` 比刚才长了许多。先从底部的 `@R.function` 找回 `main`，它原来写着矩阵乘法、加法和 ReLU 的地方，现在只剩一次调用。下面给打印出来的这行换了行。

```text
gv = R.call_tir(
    cls.fused_matmul_add_relu,
    (x, weight, bias),
    out_sinfo=R.Tensor(
        (2, 2), dtype="float32"
    )
)
```

`cls` 指向当前模块。`R.call_tir` 说，用这三个输入调用模块里的 `fused_matmul_add_relu`，得到一个名叫 `gv` 的张量。`out_sinfo` 说明它有四个 `float32` 元素。`main` 最后返回的就是 `gv`。

再往上找同名的函数定义。它带有 `@T.prim_func`，这是一段用 **TensorIR** 写出的计算程序，TVM 称这样的函数为 `PrimFunc`。它的参数按顺序列出了四个缓冲区（Buffer），每个都描述一块可以按下标读写的数组。

```text
fused_matmul_add_relu(
    x, weight, bias,
    compute_intermediate
)
```

最后一个名字很容易让人以为它是临时数组。判断的方法是找谁写它、写的是什么。沿 `[2]` 里的三组循环读下去，把两个长名字 `matmul_intermediate` 和 `T_add_intermediate` 简写成 `M` 和 `A`。

这里有一处容易按 Python 缩进读错。`T.init()` 写在包含 `k` 的循环里，标记的是[每个输出位置的初值](./04_tensor_ir.md#_4-归约初始化与更新)。对固定的 `(i, j)`，只清零一次，随后累加三个乘积。把这个执行顺序写开，便能认出手算时的三张矩阵。

```text
对每个 i, j
    M[i,j] = 0
    对每个 k
        M[i,j] += x[i,k] * weight[k,j]

对每个 i, j
    A[i,j] = M[i,j] + bias[j]

对每个 i, j
    v = max(A[i,j], 0)
    compute_intermediate[i,j] = v
```

`M`、`A` 在函数里面通过 `T.alloc_buffer` 声明。最后一行却把激活后的值写进了从外面传来的第四个参数。到这里可以认定，**这第四个数组就是用来装最终结果的**。

现在两边都看得见了。Relax 的 `main` 把结果写在等号左边，TensorIR 的计算函数却要从参数里接收一块地方，才能把结果写进去。谁把它补进参数表？

## 编译时安排调用，运行时填入结果

要看第四个参数从哪里来，可以在编译的中途停下来读一次 `main`。下面的 `ShowRewrite` 只做观察。每当一个 Pass 结束，TVM 都会通知它，只有刚做完 `CallTIRRewrite` 这一步时，它才打印 `main`。

```python
@tvm.instrument.pass_instrument
class ShowRewrite:
    def run_after_pass(self, mod, info):
        if info.name == "CallTIRRewrite":
            print(mod["main"].script())


target = "llvm -num-cores=1"
with tvm.transform.PassContext(
    instruments=[ShowRewrite()]
):
    executable = tvm.compile(
        optimized, target=target
    )
print(executable.as_text())
```

这次 `tvm.compile` 接过改写好的模块，接着做默认的构建工作。`target` 里选了 LLVM 来生成 CPU 代码。同一个模块里还有一件很不同的工作要做。即使已经能把 融合函数里的每条算式都翻译成机器指令，调用它的 `main` 仍得准备好第四个参数。

### 先看编译到一半的 main

在输出 `[3]` 中，原来那行 `gv = R.call_tir(...)` 已经展开了。省略类型标注和分配细节，函数末尾变成了下面这样。

```text
alloc = R.builtin.alloc_tensor(...)
fused_matmul_add_relu(
    x, weight, bias, alloc
)
gv = alloc
return gv
```

原来的 `out_sinfo` 告诉编译器该准备什么样的张量。现在 `main` 先申请这个张量，再把它交给计算函数当第四个参数。接下来的 `gv = alloc` 给同一个张量起了另一个名字，没有复制数据。于是原来的 `return gv` 就能把函数写过的张量交出去。

在 [`CallTIRRewrite` 的实现](https://github.com/apache/tvm/blob/v0.20.0/src/relax/transform/call_tir_rewrite.cc#L77-L165)里，可以顺着 `outs` 核对这处改写。`outs.push_back(...)` 记下刚创建的输出变量，`args.insert(args.end(), ...)` 把它放进参数表。最后的 `return outs[0]` 告诉编译器，用这个输出变量替换等号右边的调用表达式。这样就有了 `gv = alloc`。

此时编译器知道四个元素要占 `4 × 4 = 16` 字节，写下了申请空间、传参和返回的步骤。等到每次运行 `main`，才要为那次调用准备张量。

### 再看编译好的程序

接下来两个函数会分别编译。

- 对 `main`，生成虚拟机（Virtual Machine，VM）执行的指令，安排输入检查、准备输出、调用和返回。`as_text()` 打印的就是这部分。
- 对计算函数，把刚才看到的循环编译成 CPU 代码。这里选 LLVM 生成目标代码。VM 调用它时，CPU 才真正执行这些乘加。

构建器把两部分[连到同一份 `executable` 里](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/vm_build.py#L151-L166)，所以稍后只要把它交给 VM 就可以运行。

看 `[4]` 中输入检查之后的几条指令。这里省去内置函数的 `vm.builtin.` 前缀和部分参数。`%0`、`%1` 等是 VM 用来存放值的编号，`in` 后列出传进去的参数，`dst` 指明把调用的返回值放到哪里。

```text
call alloc_storage ...        dst: %3
call alloc_tensor in: %3, ... dst: %4
call null_value               dst: %3
call fused_matmul_add_relu
     in:  %0, %1, %2, %4
     dst: %void
ret  %4
```

前两条指令先取得一块存储，再用它创建输出张量。现在 `%4` 里放的正是 `[3]` 中 `alloc` 和 `gv` 指向的那个张量。此时可以往里写数，里面还没有这次计算的结果。第三条指令清掉了 `%3` 里的引用，[`%4` 仍持有这块存储](./07_runtime.md#_5-1-清空-storage-后-output-为什么仍然有效)，所以可以继续用。

接下来把 `x`、`weight`、`bias` 分别从 `%0`、`%1`、`%2` 取出，连同 `%4` 一起交给计算函数。当循环处理到右下角，就把手算出的 0 写到 `%4` 的 `[1,1]` 位置。调用结束时，四个位置都已经填好了。

这就是开头两条指令能够同时成立的原因。**计算函数把结果写进传入的张量，`main` 再把这个张量返回。** 即使调用指令用 `%void` 丢弃直接返回值，下一条 `ret %4` 仍有完整的结果可交。

## 同一份程序，换一组偏置

创建 VM，传入刚才用于手算的数组。`tvm.nd.array` 把 NumPy 数据装进 TVM 的运行时数组，`y.numpy()` 把结果取回来和 NumPy 比较。

```python
def run(vm, x, w, b):
    y = vm["main"](
        tvm.nd.array(x),
        tvm.nd.array(w),
        tvm.nd.array(b),
    )
    result = y.numpy()
    expected = np.maximum(x @ w + b, 0)
    np.testing.assert_array_equal(
        result, expected
    )
    print("bias", b.tolist())
    print(result)


vm = relax.VirtualMachine(
    executable, tvm.cpu()
)
run(vm, x, w, b)
```

```text
bias [0.5, -0.5]
[[0.5 7.5]
 [1.5 0. ]]
```

现在把第二列的偏置从 −0.5 改成 4。右下角原先被截成了零，这次应该是 `max(−3 + 4, 0) = 1`。同一列的另一个数也会变，`8 + 4 = 12`。第一列应当原样保留。

```python
changed = np.array(
    [0.5, 4.0], dtype="float32"
)
run(vm, x, w, changed)
```

```text
bias [0.5, 4.0]
[[ 0.5 12. ]
 [ 1.5  1. ]]
```

这次的 1 还帮我们检查了对 `T.init()` 的理解。如果每次乘法前都清零，右下角只会剩下最后一项 `(−1) × 2 = −2`。用原偏置，−2 和 −3 加完偏置再过 ReLU 都是 0，只看右下角就发现不了错误。换成 4，错误的算法就会给出 2。

两次调用之间没有编译动作。`bias` 一直是入口参数，改变它的元素仍符合原来的形状和类型约定。如果多给 `x` 一行，事情就不同了。`[4]` 前面的 `match_shape` 会检查行数，而这里的 `main` 写明只接收两行。

## 同一组数据，换一份程序

还有一个容易漏掉的选择。刚刚传给 `tvm.compile` 的是 `optimized`。如果直接把起初写的 `AffineRelu` 交给它，`%4` 里还会是最后的结果吗？

```python
direct = tvm.compile(
    AffineRelu, target=target
)
print(direct.as_text())
other_vm = relax.VirtualMachine(
    direct, tvm.cpu()
)
run(other_vm, x, w, b)
run(other_vm, x, w, changed)
```

两组数据都通过了数值核对。打开输出 `[5]`，只摘出数值计算和返回，省略分配与清理指令。

```text
call matmul in: %0, %1, %4 dst: %void
call add    in: %4, %2, %6 dst: %void
call relu   in: %6, %8     dst: %void
ret  %8
```

顺着第一行的 `%4` 往下找，它成了第二行的输入。这里它装的是矩阵乘法的结果 `M`，右下角仍是 −3。加完偏置的 `A` 放在 `%6`，最后 `%8` 才装着 `y`。**同一个编号在两份程序里扮演了不同角色。看谁写它、谁接着用它，才能认出它是哪张矩阵。**

省去 `zero` 这一步，为什么就多了两次调用？两次 `tvm.compile` 都会走[默认构建流程](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/driver/build_module.py#L71-L110)。第一次交给它的模块已经过 `zero` 处理，第二次交给它的是原始模块。对照 TVM v0.20.0 的[两组变换](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/pipeline.py#L62-L106)，能看到 `zero` 里多了 `FuseOps` 和 `FuseTIR`。本例经过它们，`M` 和 `A` 就从 VM 在三次调用间传递的张量，变成了一个计算函数内部的两个临时数组。

想象现在改动一个要求，要把加完偏置的 `A` 一并返回。直接构建的程序在调用激活时手里已经有 `%6`，只要让它一直活到返回时，就有机会交出两项。融合版的 `main` 却从来没拿到过 `A`。仅改最后的 `ret` 不够，计算函数得把 `A` 交出来，或者分开计算。

再看 `[2]`，这版 TensorIR 里仍然能逐行找到 `M` 和 `A` 的写入和读取。后端生成 CPU 代码时还可以继续改写这些访问。仅凭 `[4]` 少了两次调用，推不出 CPU 最终少读写了多少内存，也推不出哪版更快。

初次认识编译器，走到这里已经看完了一次从模型到返回值的过程。换成另一套编译器，调用程序可以直接写在 Python 里。对照[同一层的三种返回方式](../compiler_comparison.md#三种返回方式对照)，看看当调用者也要取走加完偏置的数，哪些内容无论如何都得保留。也可以从[编译器目录](../index.md#从-tvm-第一章出发)转入传统编译、模型编译或 GPU。

要追究三个运算怎样合到一起，可以直接对照[第三章里 `FuseOps` 和 `FuseTIR` 各自产生的程序](./03_graph_optimization.md#_5-relax-分组与-tensorir-函数组合)。按顺序读，下一步先从[一份已有的 PyTorch 模型](./02_relax.md)出发，看看怎样导入一份表达同一计算的 Relax 程序。随后再用手写的 Relax 试一试，怎样让输入的行数也可以变化。
