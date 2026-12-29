# 独立贯通的算子实践

三个入口可以单独读。先选一个问题，用 [reference.py](./reference.py) 中的 `examples` 预测输出，再同 [calls.txt](./results/calls.txt) 中相应的行核对。数组按行展平，同一次返回的多个结果分别列出。

| 选题 | 要解释的一项变化 | 从哪份程序开始 |
| --- | --- | --- |
| Softmax | 只有概率时能借用输出区，同时返回权重时怎么办 | [命名操作](./softmax.mlir)和[四个行内入口](./rows.mlir) |
| 矩阵乘法 | 怎样让右操作数跨行复用，同时保留尾部和非零初值 | [两行四列的微内核](./panel.mlir) |
| Attention | 分数只留一个块，怎样处理空行和更高的分数 | [完整表和在线循环](./attention.mlir) |

## 复算或从 MLIR 重建

在解压后的 `examples/mlir/kernels` 中运行。复算只需 Python 3.10+ 标准库，不要用 `-O` 关闭断言。

```sh
python3 check.py
```

用独立公式检查随包的 16 行调用结果和 16 行申请列表，另试 8 组非法输入。这个命令没有执行 MLIR。要从源程序生成库，请用 Linux x86-64、64 位 Python、带 X86 目标的 LLVM/MLIR 20.1.8 Release，以及支持 `--wrap` 的 GNU 兼容链接器、C 编译器 `cc` 和数学库。无需 GPU 或 Python 扩展。

```sh
export LLVM=/path/to/llvm-20.1.8
export PATH="$LLVM/bin:$PATH"
python3 check.py --build
```

[构建程序](./build.py)需要 `mlir-opt`、`mlir-translate`、`opt` 和 `llc`。它把四个模块各自降到循环、LLVM 方言、LLVM IR 和汇编，产物保留在 `runs/`，再把目标文件链接为 `runs/cases.so`。`opt` 使用 O2，关闭循环向量化、SLP 和循环展开，使显式向量代码便于跟踪。`llc` 用基础 x86-64。另存一份打开 AVX 和 FMA 的面板汇编，只做静态对照。

`--build` 实际调用前述 16 个例子，另测不同尺寸与掩码，比较分解前后两种 Pass 次序，编译三种故障对照，并复查长行舍入和点积抵消。若还要逐字比较 15 份随书记录，改用 `python3 check.py --build --compare`。编译器配置或数学库变化可能改变文本或末位，先区分数值断言与文本差异。重建会覆盖同名 `runs/` 文件，保留 `results/` 原件。

## 单独重放一组调用

重建后可以在同一目录另起 Python，直接调用某个入口。比如只看双行内核。

```sh
python3 - <<'PY'
from pathlib import Path
import execute, reference
lib = execute.load(Path("runs/cases.so").resolve())
args = dict(reference.examples())["panel"]
actual, requests = execute.invoke(lib, "pair", args)
print(actual, requests)
assert actual == [reference.panel(*args)]
PY
```

要改输入，用 `matrix_input` 生成新的 `args`。另两组可把样例名和入口名分别换成 `"soft"` 与 `"both"`、`"head"` 与 `"stream"`，配合 `reference.soft` 或 `reference.attention` 取参照。后两者返回两份结果，`stream` 只交付第一份。浮点数值的比较见 [check.py](./check.py)。

## 调用约定和观测范围

[入口检查](./reference.py)面向普通整数维度和数值序列。实数先转单精度再检查有限性及范围，动态长度均为 0 至 4096 的整数，行宽或块宽的额外限制见下。按默认舍入运行，观察数值，不比较零的符号、浮点异常标志或数学库状态。假定分配成功。

[调用程序](./execute.py)仅为这些合法参数构造无别名、偏移为零、末维连续的稠密描述符。私有辅助函数可以按各自约定在内部复用空间。`_mlir_ciface_*` 接口本身不检查形状、容量、权限或任意指针。不要用不合法的描述符试错。每次分配新的输入和输出，核对输入字节和输出两端的哨兵。双结果的调用还修改第一个结果并重读第二个。哨兵与实调不能证明所有访问都合法。

[requests.c](./requests.c)给单线程实验记录本次调用经链接器转向的 `malloc` 字节参数。[记录](./results/requests.txt)中的 `[]` 表示没有这种请求。调用者的数组、栈、已链接库内部的分配及实际峰值另计。这里不测速度。

### Softmax

`soft_input(R, N, X)` 要求列数正、分数绝对值不超过一百万。`whole` 经过[分解脚本](./decompose.mlir)、[四段计算](./results/expanded.mlir)与[缓冲化](./results/buffers.mlir)。[晚执行](./results/destination.mlir)在分解之后消除空张量，[早执行](./results/early-tensor.mlir)在分解之前指定目的地。看[早执行的缓冲 IR](./results/early.mlir)，再查 [whole.ll](./results/whole.ll) 中的对齐处理。三条管线都经 [contrast.py](./contrast.py) 调用，使用相同的 `whole` 函数名与不同的共享库，申请数见 [contrast.txt](./results/contrast.txt)。

`scratch`、`borrow`、`redo` 都只返回概率，分别暂存一行、借用结果和重算指数。`both` 另返回减去行最大值后的指数。对照 `3×5` 的请求列表，说明还有哪些空间不在其中。另行实践可改为每行各有有效长度的接口。

### 矩阵乘法

`matrix_input(K, A, B, C)` 要求 `2×K`、`K×4`、`2×4`，各项绝对值不超过一百万。`C` 含初值，返回更新后的内容。`plain` 是 `linalg.matmul` 降得的循环。`single`、`pair` 每次分别维护一行和两行。`columns` 由调用端提供转置存储。后三项保持逐项乘、加分别舍入。

从 [SCF](./results/panel-loops.mlir) 找到 [LLVM IR](./results/panel.ll) 里的 `_mlir_ciface_pair`，再比较[基础目标](./results/panel.txt)与[附加目标特性](./results/avx.txt)。试在余块开始处说出两个累加器里的内容。`round` 组另测只有一次乘加的输入。独立延伸可让列数也带余块。

### Attention

`head_input(Q, K, V, keep, limit, width)` 的查询和键各宽 4，值宽 2，各分量绝对值不超过 32。`keep` 每个键一位，取整型 0 或 1，`limit` 每个查询一个边界，允许 0 到键数，`width` 为正。无有效键时概率和输出均填零。`full` 用整张表，`stream` 用一块，`table` 另将概率交付给调用者。在 [LLVM IR](./results/attention.ll) 和[基础目标汇编](./results/attention.txt)里定位 `_mlir_ciface_stream` 的末次除法，比较分母为零时的控制流。另行实践可增加区间概率查询。

[check.py](./check.py) 中的矩阵参照在每项乘、加后换回单精度，测试比较数值相等。Softmax 与 Attention 用 Python 浮点及 `fsum` 计算参照，常规样例的逐项绝对误差阈值为 `2e-5`。它只用于这些样例。另看 [contrast.py](./contrast.py) 和[独立对照](./results/contrast.txt)中一千个相同值的输入，分别模拟两种舍入顺序。最后一组只用两个键，观察点积先行损失的低位。此处不假设前述阈值适合所有行长。

三道独立实践的具体协议见课程第 70、71、72 章末节。工程给出原接口的可执行对照，新增实现与验证方案由读者设计。
