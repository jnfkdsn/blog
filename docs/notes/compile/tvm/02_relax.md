---
order: 2
title: 模型导入、Relax 数据流与形状信息
updated: 2026-12-13
---

# 模型导入、Relax 数据流与形状信息

第一章的程序只接受两行输入。把同一个模型写回 PyTorch，找不到任何地方规定了行数。

```python
import torch

class Model(torch.nn.Module):
    def forward(self, x, weight, bias):
        return torch.relu(x @ weight + bias)
```

给它两行，它算两行。给它五行，只要每行仍有三个数，照样可以和那份 3×2 的权重相乘。**两行这个限制究竟是在哪里加上的？**

把模型交给 TVM，要先取得一份计算图，再把图翻译成 Relax。分开观察这两步，就能看到每一步给程序添了什么信息。

## 1. 一张图，两份输入说明

用 PyTorch 的 FX 跟踪上面的 `forward`。本章的导入实验都可以在[完整脚本](../../../../examples/tvm/import_relax.py)里找到。也可以直接打开[运行记录](../../../../examples/tvm/results/import_relax.txt)，从 `[1] FX` 开始读。

```python
from tvm.relax.frontend.torch import from_fx

fx = torch.fx.symbolic_trace(Model())
print(fx.graph)
```

跟踪时，代替真实输入的对象会记录它们参与了哪些运算。这里没有送进任何矩阵。将打印出的节点略写如下，百分号后面是图中的名字。

```text
%x      = placeholder[target=x]
%weight = placeholder[target=weight]
%bias   = placeholder[target=bias]
%matmul = matmul(%x, %weight)
%add    = add(%matmul, %bias)
%relu   = relu(%add)
return %relu
```

这张图已经足以回答“加法用到哪两个值”，还回答不了“加法要算多少个数”。在这次导入里，形状和元素类型由调用 `from_fx` 的人另行提供。

```python
spec = [
    ((2, 3), "float32"),
    ((3, 2), "float32"),
    ((2,),   "float32"),
]
two = from_fx(fx, spec)
print(two.script())
```

三个 `placeholder` 是等待实参填入的位置。导入器按图中出现的顺序读它们，依次取用 `spec` 里的说明。所以第一项给 `x`，第二项给 `weight`，第三项给 `bias`。这里的顺序有意义，换了图的参数顺序就要一起改。

现在只换第一项，把同一个 `fx` 再导入一次。

```python
five = from_fx(fx, [
    ((5, 3), "float32"), *spec[1:]
])
print(five.script())
```

对照记录的 `[2]` 与 `[3]`。第一份 `main` 接收 `(2, 3)`，返回 `(2, 2)`。第二份接收 `(5, 3)`，返回 `(5, 2)`。两份各自编译后都能算对。把五行数据交给第一份，日志里出现 `match_cast error, shape[0] mismatch`。这是第一章 VM 指令里的 [`match_shape`](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/builtin.cc#L133-L150) 报出的错误。第一个输入的第 0 维实际为 5，要求为 2。

`symbolic_trace` 的名字里有 symbolic，指这里可以借助代理对象记录计算。导入时写进 `spec` 的那个 2 仍然是确定的整数。要让**同一份编译产物**接受不同行数，得把行数之间的关系留在程序里。还可以给这张图第三种输入说明。

```python
import tvm

batch = tvm.tir.Var("B", "int64")
dynamic = from_fx(fx, [
    ((batch, 3), "float32"), *spec[1:]
])
```

这次给行数留了一个符号 `B`。静态说明要求“输入两行，输出两行”，符号说明只要求“输入几行，输出就几行”。[独立的 FX 导入实验](../../../../examples/compilation-principles/graphs/batches.py)用同一份构建产物依次算了两行、五行、两行。第六节会把这个符号一路追到循环边界。

## 2. 跟着一项加法读导入器

先回到两行的版本，沿 `%add` 的第一个参数往前找。它指向 FX 节点 `%matmul`，而 Relax 的加法要接收一个 Relax 值。把两个名字联系起来的是导入器里的一张表 `self.env`。

| 刚读完的 FX 节点 | 表中相应的 Relax 值 |
|---|---|
| `%x`、`%weight`、`%bias` | `inp_0`、`inp_1`、`inp_2` |
| `%matmul` | `lv`，由前两个参数相乘得到 |
| `%add` | `lv1`，由 `lv` 和 `inp_2` 相加得到 |
| `%relu` | `lv2`，激活后的结果 |

翻译 `%add` 时，最后两行还没填。导入器拿着 `(%matmul, %bias)` 分别查表，得到的恰好是 `(lv, inp_2)`。接着建立 `R.add(lv, inp_2)`，把这个表达式的结果绑定到新变量 `lv1`，再把 `%add` 和 `lv1` 的对应关系记下来。后面的 ReLU 就能引用它了。整个过程都不需要算出 `lv` 里面的四个数。

这里的 `lv1 = R.add(lv, inp_2)` 称为一次**绑定**。右边的表达式定义一个值，左边的变量给这份值起名。在这个数据流块里，同一变量只有一处定义，可以有多处使用。把每个变量的定义和所有用到它的地方连起来，就得到数据流图。打印出来的程序按行排列，我们仍可以沿它问两种不同的事。

- 从 `lv1` 往前读，知道它从哪两个值算来。输入的形状一旦确定，就能继续推导这个和的形状。
- 从 `lv1` 往后读，知道它要送给谁。若除了 ReLU 还有别的使用者，只把加法移进 ReLU，另一个使用者就会找不到原来的和。

在源码里沿这一次加法走，先看[遍历节点的循环](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/fx_translator.py#L896-L948)怎样把转换结果写入 `self.env[node]`。`operator.add` 的名字是 `add`，[转换表](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/fx_translator.py#L708-L731)把它交给 `_binary_op`。其中的 [`retrieve_args`](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/base_fx_graph_translator.py#L89-L104) 负责查表，[`block_builder.emit`](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/base_fx_graph_translator.py#L379-L391) 建立新绑定。

现在能分辨两种失败了。若跟踪时 Python 就要根据一个未知元素决定往哪条分支走，普通 FX 跟踪可能连图都取不到。若 `fx.graph` 已经能打印，翻译时遇到没有转换规则的函数，才需要回到导入器查找它支持什么。本例用的是普通 FX 跟踪，Dynamo 和 `ExportedProgram` 各有不同的入口与约束。

## 3. StructInfo 与后续决策

`lv1` 除了告诉下一步该取哪个值，还带有一份结构信息。把记录 `[2]` 中的一行断开看。

```text
lv1: R.Tensor((2, 2), dtype="float32")
    = R.add(lv, inp_2)
```

等号左边的 `(2, 2)` 是推出来的。`lv` 由 2×3 与 3×2 相乘得到，里面的两个 3 指定每个内积累加三项，留下两行两列。现在再加长度为 2 的偏置。广播从最右边的维度开始对齐。

```text
             两行版本       五行版本
              行   列        行   列
lv             2    2         5    2
inp_2               2              2
结果           2    2         5    2
```

列数相等，偏置没有行维，因而同一列上的所有行共用同一项 `bias[j]`。用两行版本的数据，第 0 行第 1 列取 `8 + (−0.5)`，第 1 行第 1 列取 `−3 + (−0.5)`。这就是下一章要在循环里找的索引。

Relax 用 **StructInfo** 记录一个值已知的结构。这里是 `TensorStructInfo`，能查到它是二维张量，元素类型是 `float32`，两个维度各长 2。对输出而言，这些信息足够算出四个元素的数据占 16 字节。两个完全不同的矩阵也能共用这份描述。单看 `StructInfo`，看不出哪个位置为负，也看不出这 16 字节是否需要单独分配。别的程序可能只知道维数，或知道某一维和另一个张量相等。能做哪项推断，取决于手里已有的信息。

再做两个很接近的改动。这次保持矩阵不变，只动偏置。

- **改成一项。** 重新导入时，长度 1 可以扩展到两列。把唯一的数设成 0.5，右上角从 7.5 变成 8.5。但把同一份一项偏置直接交给原来的 VM，入口会拒绝，原先约定的长度是 2。
- **改成三项。** 即使重新导入，末维 2 和 3 也无法对齐。两个长度已经是常数，[广播检查](https://github.com/apache/tvm/blob/v0.20.0/src/relax/op/op_common.cc#L120-L144)在建立加法时就能报告冲突，等不到调用 VM。

前一种失败可以换一份适合的输入说明重新构建。后一种需要先弄清模型到底想把哪三个数加到哪几个位置。

## 4. 区域里的值怎样交出去

打印结果里还有一处容易忽略的变化。运算只有三步，`R.dataflow()` 里却有四个绑定。下面保留原名，略去形状与类型。

```text
with R.dataflow():
    lv  = R.matmul(inp_0, inp_1, …)
    lv1 = R.add(lv, inp_2)
    lv2 = R.nn.relu(lv1)
    gv  = lv2
    R.output(gv)
return gv
```

先看记录中紧跟函数的四行变量信息。`lv` 到 `lv2` 都是 `DataflowVar`，只能在这个数据流块里引用。这个块给编译器划出一段可以按纯数据依赖分析的计算。一个会改写外部状态的调用，就不能只凭返回值没人用而把它消掉。

导入器[把 `lv2` 交给 `emit_output`](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/fx_translator.py#L907-L926)，建立了可以在块外引用的普通 `Var`，这里叫 `gv`。`gv = lv2` 让这个张量多了一个名字。它没有要求复制四个数，离开块也没有要求释放存储。`R.output` 指出哪些名字可以离开这个块，`return` 决定哪一份值离开整个函数。

[第一章手写的程序](./01_execution.md)直接用 `R.output(result)`，为什么少一行？写 TVMScript 时，构造器可以[把列出的输出改成普通变量](https://github.com/apache/tvm/blob/v0.20.0/src/script/ir_builder/relax/frame.cc#L150-L174)。FX 导入器则是在已有局部变量后再建一个输出绑定。还有一处小差别，导入版给乘法显式写了 `out_dtype="float32"`，手写版让 TVM 从输入推导。这里两种写法算的是同一个模型。

### 若还想拿到激活之前的值

保留第一章的形参，去掉原来只返回单个张量的返回类型标注，让 TVM 推导新的返回类型。下面是[下一章脚本中的 `ReturnAdded`](../../../../examples/tvm/fusion.py) 的函数体。

```python
with R.dataflow():
    mm = R.matmul(x, weight)
    added = R.add(mm, bias)
    result = R.nn.relu(added)
    R.output(added, result)
return added, result
```

现在右下角要同时交出 −3.5 和 0。如果在保存 −3.5 的唯一位置直接写入 0，第一个返回值就错了。至于要调用几个函数才能交出两份结果，单看这段代码还不能确定。[下一章](./03_graph_optimization.md)会实际编译这个版本。

再看[从 FX 导入双返回模型的记录](../../../../examples/compilation-principles/graphs/results/from_fx.txt)，找到 `with_bias`。导入器在块内先写 `gv = (lv1, lv2)`，接着只写 `R.output(gv)`。交出去的是一个元组，里面仍有两项。要数模型交给调用者的张量，得看 `return` 返回的值里装着什么。

这里还有一层区别。手写版的 `added` 自己就是区域出口。导入版的 `lv1` 仍是局部变量，可是除了 ReLU，**构造元组的表达式也用到了它**。如果想把三次运算换成只交出激活值的库调用，光查加法变量能否离开数据流块，会漏掉后一个用法。

## 5. 权重放在哪里，会改变函数签名

主例的三个输入都是 `placeholder`。如果把权重和偏置存成 PyTorch 模块的 `nn.Parameter`，`forward` 就只需要传入 `x`。看记录里的 `%weight = get_attr[target=weight]`。原先的 `placeholder` 变成了 `get_attr`，表示从模块上取得权重，偏置同理。这样一来，输入说明只给 `x`，另外两项的形状和值可以从模块读出。

运行记录 `[4]` 用同一份参数做了两次导入。对照生成的 `main` 签名。

| 调用 `from_fx` 的方式 | `main` 接收的参数 |
|---|---|
| 默认 | `inp_0` |
| `keep_params_as_input=True` | `inp_0, bias, weight` |

默认情况下权重和偏置已经作为常量出现在模块里。固定权重并不能算出整份矩阵乘法。例如第一列的计算仍然是 `x[i,0] + 2*x[i,1] + x[i,2]`，要等输入到来。若经常更换权重，可以保留参数入口。

第二行的顺序也值得留意。这个版本[按名字排序后追加模块参数](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/frontend/torch/fx_translator.py#L871-L895)，所以 `bias` 在 `weight` 前面。脚本用 `detach_params` 取出参数并按返回顺序调用。开头那个显式写成三个形参的模型不会因这个开关丢掉两个输入。

## 6. 让同一份程序接受五行

回到第一节的符号行数。现在直接把这种关系写成 Relax，方便对照导入后程序中的符号。权重和偏置仍然作为输入。把 `x` 声明中的 `(2, 3)` 改成 `("batch", 3)`，返回值中的 `(2, 2)` 改成 `("batch", 2)`。两个位置用同一个符号，表示输入和输出的行数必须相等。

看 `[5]` 中第一次出现的 `batch`，它从 `x` 的第一维取得。沿着它往下找，乘法、加法和 ReLU 的结果都写着 `(batch, 2)`。执行 `zero` 以后，计算函数的缓冲区和循环仍然保留这个关系。略去整数类型，乘法那一行是

```text
for i0, i1, k in T.grid(batch, 2, 3)
```

当本次输入有五行，外层要算五行，内积仍是三项。每行两个 `float32`，输出元素一共占 `5 × 2 × 4 = 40` 字节。

| 同一个 VM 的三次调用 | 输出形状 | 输出元素占用 |
|---|---|---:|
| 一行 | `(1, 2)` | 8 字节 |
| 两行 | `(2, 2)` | 16 字节 |
| 五行 | `(5, 2)` | 40 字节 |

三次都通过了 NumPy 核对。第一节的 FX 导入版和这里的手写版，给符号起的名字不同。两份程序都可以从本次输入取得行数，把它同时用在输出形状和外层循环上。

下一步先固定两行，用第一章的手写模块分别返回一份和两份结果。要解释它们的分组差异，先得看[谁把高层加法变成了对 `bias[j]` 的读取](./03_graph_optimization.md)。

复现时使用 TVM v0.20.0（启用 LLVM）、PyTorch 2.7.1 CPU 和 NumPy，运行 `python import_relax.py`。脚本有意捕获两种输入不匹配和一次非法广播。最后一种在构造块的中途退出，TVM 还可能打印一条 `BlockBuilder` 未完成的警告。可用最后三次动态调用的输出核对脚本是否正常结束。
