---
title: MiniTensor · 把两种前端接到同一份原生库
description: 从 Python 符号值和 PyTorch 导出程序得到可独立重放的图，检查参数准备、返回结构及跨调用状态。
outline: [2, 3]
---

# MiniTensor · 把两种前端接到同一份原生库

一个调用者愿意传入三个数组，另一个只有模型和一批输入。我们给两人用同一份数值库。第一位从返回的元组取第 0 项，第二位从字典取 `pre`。随后只改第二位模型里的偏置。数值库的文件始终没有换。

[下载完整工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [文件入口与构建](./README.md) · [第二项独立实践](./practice/FRONTEND.md)

## 一次不需要 MLIR 和 PyTorch 的构图

完整解压，在含 `examples` 的目录运行。标准库路径使用 Python 3.10+。后续命令都留在 `minitensor` 下。运行检查和示范时不要加 `-O`。

```sh
cd examples/compiler-architecture/minitensor
python3 test_frontends.py
python3 run.py frontends/graph.json frontends/bound.json --trace
python3 run.py frontends/graph.json frontends/updated.json --trace
```

第一条测试命令只运行构图与解释部分，依赖原生工具和框架的部分会显示跳过。后两条使用已经导入的单输出图，预期第 0 列从 `[4,8]` 变为 `[5,12]`。先记住其中变化的一个数，一会儿要追它的来源。

现在启动 `python3`，逐行运行以下片段。它构造的是另一份双输出图。

```python
import mt
from demo_frontends import DATA, SPECS, forward

src = mt.trace(forward, SPECS)
print(src.program.mlir)
print(src.program.schema)
print(src.reference(*DATA))
```

[示范函数](./demo_frontends.py)的定义是

```python
@mt.function
def forward(x, w, b):
    c = x @ w
    return c, mt.relu(mt.bias_add(c, b))
```

`SPECS` 给三个形参依次指定 `mt.TensorSpec((2,3))`、`mt.TensorSpec((3,2))` 和 `mt.TensorSpec((2,))`。默认类型为 `f32`。`@mt.function` 包装函数，`trace` 才执行函数体。执行期间 `x` 持有当前图的身份、输入编号和形状。运算符 `@` 记录矩阵乘。矩阵加等宽向量的 `+` 记录 `bias_add`。第三阶段还支持[一般二元运算和广播](./TENSORS.md)。静态循环和辅助函数由 Python 展开。

翻到 [mt/ir.py](./mt/ir.py) 的 `Builder.emit`。它检查操作数来自同一次构图，推导结果形状，把记录放进列表，返回新的符号值。`Value` 会拒绝转布尔、取元素、`item()` 和就地加法。Python 的打印、全局修改和外部函数调用仍能在构图时发生。只使用可信的构图函数，不要依靠这些动作处理请求。构图器也没有把闭包里的任意宿主数组转换成模型参数的约定。

对照[生成的方言文件](./frontends/dsl.mlir)和[调用说明](./frontends/dsl.json)。`%v3` 引用乘积，`%v5` 引用激活。`loc` 让两条表达式可以指回示范文件的相应行。在另一个文件定义同样的计算，位置自然会变。`returns` 仍然是 `[3,5]`。

## 编译一次，分开接入三个调用者

按[第一阶段手册](./README.md#构建编译器并生成第一份制品)准备 Linux x86-64 的 LLVM/MLIR 20.1.8 工具。第一次使用参考版，在当前目录执行 `export MT_OPT="$PWD/runs/build/mt-opt"`。若已在[第二项实践](./practice/FRONTEND.md#先取得能够重复的起点)中选定自己的编译器，直接沿用那里的 `MT_OPT`。

下面的命令显式传入所选工具。标准库版和框架版可任选一条，也可用不同目录分别运行。每次示范都要求新的输出目录。

```sh
python3 demo_frontends.py --tool "$MT_OPT" --output runs/dsl
python3 test_frontends.py --tool "$MT_OPT"
```

若有 Python 3.12、PyTorch 2.7.1+cpu 的 [torch-cpu 环境](../../environments/README.md)，再做框架部分。可在独立虚拟环境用 `python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu` 安装 CPU 版，并安装 `numpy==1.26.4`。

```sh
python3 demo_frontends.py --torch --tool "$MT_OPT" --output runs/frontends
python3 test_frontends.py --torch --tool "$MT_OPT"
```

框架示范先调用 `mt.compile(forward, inputs=SPECS, output=..., tool=args.tool)`。在[驱动](./mtc.py)中，方言文件仍然交给第一阶段的 `mt-opt` 解析、验证、导出图并降低。编译前端还把工具读回的图与刚构造的计算逐项比较。打开 `runs/frontends/pair`，能看到 `source.mlir`、`graph.json`、`call.json`、各层 IR 和 `model.so`。第一阶段手写文件入口也能单独编译这份 `source.mlir`。

接下来的两个导出模型都接到刚才的库。可以在同一目录开一个新 Python 进程，执行下面一段。

```python
import torch
import mt
from demo_frontends import DATA, named_block

x = torch.tensor(DATA[0], dtype=torch.float32)
module = named_block(torch, "dict")
ep = torch.export.export(module, (x,), strict=True)
src = mt.from_export(ep, numerics="ordered_f32")
fn = mt.attach(src, "runs/frontends/pair/model.so")
print(fn(x)["post"])
ep.state_dict["bias"][1] += 20
print(fn(x)["post"])
```

[tuple.json](./frontends/tuple.json) 与 [dict.json](./frontends/dict.json) 记录各自的绑定与恢复方式。沿一次字典调用看三处对应。

| 来源 | 图里用到的位置 | 谁恢复或提供 |
|---|---|---|
| 用户的第 0 项 `x` | 实参 0 | 调用者 |
| `weight` 与 `bias` | 实参 1、2 | 入口在这次调用时从导出状态取 |
| 乘积与分数 | 有序结果 0、1 | 字典按 `pre`、`post` 还原 |

`call.json` 记录当前前端的说明，便于检查。真正执行包装的是内存中的 [Source 和 Executable](./mt/__init__.py)，它们持有绑定对象。单靠一份说明文件无法恢复状态字典里的数据。`attach` 从可信库的 `mt_graph_v1` 读出图，与新来源的输入形状、操作、数值模式、ABI 和有序返回比较。返回次序不同就拒绝，元组和字典之分留给自己的包装。这里没有在磁盘上自动寻找或复用程序的缓存。

[调用记录](./frontends/demo.txt)中，第二列从 `[0,4]` 变到 `[6,24]`。乘积第二列一直是 `[-16,2]`，变化来自偏置 2 变成了 22。示范还会改动上一次的输出、用另一批输入再调、反向检查两份结果互不覆盖。

## 导入器实际承诺什么

输入是可信、有效的 PyTorch 2.7.1 导出程序。使用静态推理图和普通 CPU 张量，关闭自动混合精度，不要求梯度，不在调用期间改变状态或并发写入。用户通过位置传入张量，参数和持久缓冲区必须可按名取得。实际张量都是连续的正尺寸 `f32` 向量或矩阵。输入形状、类型、连续性和梯度要求在绑定时复查。图与签名在导入后保持不变。当前只讨论约定的形状、值、状态和结果观察，不提供通用 Python 行为、训练或框架级异常兼容。

还要核对两项靠形状看不出来的约定。

- 绑定后交给 C 的首元素地址要满足 `float` 的自然对齐，本机为 4 字节。即使用一段字节缓冲区从第 1 字节的偏移开始构造连续张量，步长也能全部合格，地址却可能未对齐。绑定器会指出实参槽和来源。C 入口也独立检查。
- MiniTensor 的解释与原生调用都交付独立、可写的普通张量，即使在 `torch.inference_mode()` 内调用，离开后仍然能写。直接运行原框架时，在该模式中产生的推理张量可能不允许离开模式后原地写入。这里选择了 MiniTensor 的交付约定。若要和原模块对比写入行为，请使用普通无梯度环境，不能把适配器当成保留推理张量身份的透明替代。

读 [mt/export.py](./mt/export.py) 可从三个方向检查它的边界。

- `imported_inputs` 对照图占位符与 `graph_signature`，检查 `call_spec.in_spec`。先安排用户实参，再按相对次序安排提升的状态。每一个槽都保留原来源，不能依赖名字前缀猜测。
- `import_graph` 接受两个矩阵的 `mm.default`、`matmul.default`，`alpha=1` 的 `add.Tensor`（矩阵加等宽向量，或第三阶段起支持的等形相加），向量或矩阵的 `relu.default`，以及下节所述的直接 `linear.default`。当前要求位置张量操作数，除已解释的 `alpha` 外不接受其他关键字。翻译后检查源结果的类型和尺寸。未知重载、其他广播、视图、`clone`、原地操作和带更新种类的输出都拒绝。
- `container` 恢复单张量、非空扁平元组或固定字符串键的扁平字典。当前操作都产生新结果。导出程序若直接返回输入或重复返回同一节点，需要保留的共享关系超出本入口的能力。原生 DSL 自己规定每个返回位置可独立修改，所以允许 `return y, y`。不能把它的约定强加给另一门语言。

`numerics="ordered_f32"` 表示调用者接受[按 MiniTensor 规则重新求值](./README.md)。测试先在小整数上比较框架、图解释和原生结果，再构造可能因乘加收缩而有分歧的输入。当前 CPU 样本中 `mm` 的一格为 `1.4901161193847656e-08`，另两条路径同为正零。换机器，第一项可能变化。测试要求后两者遵守图语义，不把前者固定成普遍真值。不支持的源图和不接受的数值要求由入口报告，是否回到原框架由宿主决定。

## 分开检查导出与导入

假设原程序要计算 `torch.mm(x, y)`。两次导出的样本内容一样，一次把同一个张量传两次，另一次把第二项换成副本。运行[边界实验](./audit_export.py)。第一条只需上述 PyTorch 环境，第二条再用所选编译器检查原生库，产物放在临时目录中。

```sh
python3 audit_export.py
python3 audit_export.py --tool "$MT_OPT"
```

看[本机记录](./frontends/export.txt)的 `same` 与 `clone`。先看 `mm operands`，再读 `probe` 这一行。两张图都有两个输入，第一张的乘法却两次读取 `y`。改用不同矩阵后，左下角从原模型的 1 变为 2。图解释和原生程序都忠实算出了这张图的 2。若需求允许两个形参独立变化，仅核对最后两项就会遗漏第一次分歧。使用第二张图时，四处都给出 1。

`mt.from_export` 从收到的图开始工作。它不知道模型作者希望支持哪些实参关系，也不能从一个未使用的形参断定导出有误。请在保存图时一并保存导出样本的构造方法，再从**预期支持的调用范围**里另选输入核对原模型。这个例子只改变了导出时是否共用同一对象，不能据此推断任意视图共享存储时图会怎样变化。

## 线性层的准备成本落在哪里

`demo_frontends.py` 最后单独编译 `nn.Sequential(nn.Linear(3,2), nn.ReLU())`。它只交付一个张量。查看[绑定记录](./frontends/linear.json)的槽 1。状态键为 `0.weight`，原尺寸 `[2,3]`，`transform` 要求转置。[图文件](./frontends/linear.mlir)中右矩阵的类型已经变成 `tensor<3x2xf32>`。矩阵乘和偏置加法都能追到同一个 `linear` 源节点。

只有在权重是专门供这种操作使用的具名矩阵参数、有一维偏置、输入为矩阵时才走这一条路径。若同一参数又被当作普通矩阵使用，它在两处需要的方向可能不同。这个版本不为同一来源增加第二个槽。再看边界实验末尾的 `direct` 和 `decomposed`。PyTorch 在本次输入上都给出 `[[4,0],[8,4]]`。第二条路径先执行 `run_decompositions()`，导入器在 `permute` 就停下了。后面的 `addmm` 也没有接入。

每次调用，`TorchAdapter.bind` 重新取出当前参数，执行 `t().contiguous()`。若两维都大于 1，本例要复制 6 个数，得到 24 字节的连续数据。若有一维为 1，转置视图可能已经连续。测试覆盖了两种情况。对这种长度为一的轴，合法坐标只能是 0，因此在组装 C 描述符时可以填写第一阶段要求的标准步长，不会改变任何有效地址。

`adapter.preparations` 保存最近一次绑定的准备记录。`shared` 比较这次转置前后的起始地址，`copied_bytes` 只计新增有效数据。`ns` 围住这次转置与连续化调用，包括 Python 调用开销，不包含整个入口，更不能据两个小样本比较性能。原生调用直接读绑定后的张量地址。局部列表一直持有对应张量到同步调用结束，输出由包装逐项新建。

在两次调用之间修改原权重。先前的转置副本仍是旧的，代码却可以继续执行。变的是第 0 个特征的第一个系数，输入的两行分别以 1 和 4 开始。这解释了手册开头的 $4+1=5$、$8+4=12$。

## 在没有 PyTorch 的进程里重放

每次绑定时，`src.flatten(x)` 可以把当前原生入口需要的张量按槽序复制为 Python 数据。示范把本次有限值样本保存成 JSON。下面从已发布文件重建一个新库，或在已运行完整示范后直接使用 `runs/frontends/linear/model.so`。

```sh
python3 mtc.py frontends/linear.mlir --tool "$MT_OPT" -o runs/replay
python3 run.py runs/replay/model.so frontends/bound.json --check frontends/graph.json --trace
python3 run.py runs/replay/model.so frontends/updated.json --check frontends/graph.json --trace
```

两次都应看到 `ordered_f32 OK`。这个进程不必导入 PyTorch，不必知道什么是 `Linear`。它能重现这批图输入经过编译器和运行时的结果。未记录原始状态和输入时，仅凭这份重放无法判断前端是否选对了参数。带着这条限制进入[独立实践](./practice/FRONTEND.md)。
