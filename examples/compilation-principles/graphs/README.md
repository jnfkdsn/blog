# 从模型生成程序，再检查它能接受哪些输入

[AI 编译通用原理第 1–3 章](https://jnfkdsn.github.io/blog/book/courses/compilation-principles/) · [环境与版本](../../environments/README.md)

在 `examples/compilation-principles/graphs` 运行。前三个程序只需 Python 3.10 以上的标准库，不依赖前一次命令的输出。做完这部分就可以试最后的[读图任务](#只给一张图和一次运行)。有 PyTorch 环境时再对照真实捕获。

## 生成一份程序，给它两批数据

```sh
python3 layer.py
```

先看[打印的程序](./results/layer.txt)。在它的形参中找 `x, w, b`，在循环里找三个整数边界。换输入 B 时，哪一行还会去读一个与 A 不同的数？`same program, calls 2` 是第一个可调用对象的计数。下面另一份带 `t` 形参的代码来自一次新的 `build`。

再在这个目录启动 `python3`，只换权重。先根据修改的位置判断哪一列可能受影响，再看结果。

```python
from layer import A, W, BIAS, build
run = build(2, 3, 2)
old = run(A, W, BIAS)
other = [row.copy() for row in W]
other[2][1] = 0
new = run(A, other, BIAS)
print(old, new, run.calls)
```

接下来分别试 `run(A[:1], W, BIAS)` 和 `build(1, 3, 2)(A[:1], W, BIAS)`。第一种会报告形状不符。回到 `Program.__call__`，找出它在哪一行拒绝了实参，计算函数此时是否已经开始执行。

## 让跟踪结果接受别的输入

```sh
python3 record.py
```

[第一行](./results/record.txt)是 `pair` 的图。先遮住输出，按 `v1`、`v2` 的顺序计算，最后按 `outputs` 排列答案。图中的运算作用于矩阵元素，程序用列表保存矩阵。直接把列表传给 `pair` 做乘法和加法会得到 Python 的列表重复和拼接。

再看 `one` 和 `many`。两次跟踪的样例分别有一行和两行。打印的 `unguarded` 始终使用第一张图，`guarded` 根据行数选图，`source` 由 `original` 逐元素算出。每次只打印第一行，断言比较整个矩阵。找出两次行数都为 2 的试验，解释为何只有一次暴露遗漏的路径。

再看末尾的 `scale_by_rows`。它的图与 `one` 逐项相同。把其中一个乘数 2 分别追溯到分支里的字面量和跟踪时的行数。假如只检查输入有两行，对于哪一个原函数，复用这张图能保证算对？

`trace` 只演示一个矩阵参数、读取具体形状、逐元素加乘以及一个结果或结果元组。它不会把宿主的一般控制流、外部读写或形状检查自动编入图。`replay` 只用来解释本实验构造的记录。

## 把一次追加也算进结果

```sh
python3 resume.py
python3 -m unittest -v test_unit
```

在[四批的结果](./results/resume.txt)中，`extra` 是额外交出的表的右下角，没有额外表时显示 `None`。先找出两批 `y11` 相同，是否交表却不同的输入。再逐批比较 `resume` 与 `restart` 的最后一列。两种方式的数值都和原函数相等。负数路径从头重跑时，已经追加过的记录又出现一次。这个错误分支专为对照保留。

`test_unit.py` 还会用不同形状与参数对读数学定义和生成函数，检查激活前后的两份结果能否独立修改，并把选图条件放到一个有限输入集合上验证。对任意整数的论证见第 3.2 节。

## 对照 PyTorch 的计算图

下面两项采用 Python 3.12.4、PyTorch 2.7.1+cpu，不需要 TVM 或本机 C++ 编译。没有对应环境也可以直接读下列记录。

```sh
python3 uses.py
TORCH_LOGS=guards,recompiles python3 capture.py
```

- [FX 的使用位置](./results/uses.txt)　对照 `single t+t` 和 `pair t+t`。加法的两个输入和返回值各占哪个位置？只改加法的第二个位置时，比较 `before recompile` 与 `z`。再看 `replace all inputs in add`，这次改了几个位置？最后两段是第一章的全连接层。先找出哪份函数在 `torch.relu` 后把 `add` 设为 `None`，再对照 `score users` 和 `return`。两份函数都在输入 A、B 上和第一章生成的循环对读。
- [四种捕获结果](./results/capture.txt)　先在 `trace` 和 `script` 的代码中找原函数的分支。再沿 `rows`、`graphs`、`ran` 读三次调用。`record` 后端保存收到的图并执行它，不测编译速度。
- [形状检查摘录](./results/guards.txt)　来自上面第二条命令的标准错误流，只取两次张量检查和一次形状不符的原因，删去日志前缀与源文件位置。图编号由程序单独记录。跟踪警告和对错误结果的断言针对参考版本。

## 进一步读 CPU 生成代码

第 1.4 节使用已有记录。要重新生成 Inductor 代码，另需本机 C++ 工具链。

```sh
python3 observe.py --inductor
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS=aot_graphs,post_grad_graphs,ir_post_fusion,output_code python3 returns.py
TORCH_LOGS=recompiles python3 batches.py
```

- [输出共享](./results/cpu.txt)　先核对数值，再改写一份输出，观察另一份是否一起改变。
- [三种返回方式](./results/returns.txt)　分别让调用者拿到激活、偏置相加后的值或矩阵乘积。记录摘录了生成代码，省去日志前缀。
- [批量变化](./results/batches.txt)　输入行数依次为 2、5、2。重新进入函数和重新生成代码是两件事。

在另一个能导入带 LLVM 后端的 TVM v0.20.0 及 PyTorch 的环境里，用 `python3 observe.py --relax` 检查共享，再运行 `python3 returns.py --tvm` 和 `python3 batches.py --tvm`。分别对照 [CPU 记录](./results/cpu.txt)、[FX 导入结果](./results/from_fx.txt)和[批量变化](./results/batches.txt)。[较早的 TVM 阶段摘录](./results/tvm.txt)来自另一套程序，只供对读。`returns.py` 明确列出所用的五个 Relax 变换，单独保留直接编译的对照。

## 只给一张图和一次运行

<!-- #region trace -->

同事交给你的是一张通过跟踪取得的图、一份调用记录。它处理两列的整数矩阵，加法和乘法都逐元素执行。源函数暂时拿不到。

```text
s = add(x, 3)
u = mul(s, s)
return u, s

x = [[-1, 2], [0, -3]]
返回 ([[4, 25], [9, 0]], [[2, 5], [3, 0]])
```

现在调用者想把每批改成三行，仍要求与源函数行为一致。给他写一份简短的判断。指出 `s` 有哪些用途，说明在这张图里能否直接用平方结果覆盖 `s`，再判断能否批准三行输入。若你觉得证据不足，试着构造两段都符合现有记录的源程序，给出一项最值得向同事索取的材料，并说明拿到它以后怎样作出决定。

<!-- #endregion trace -->
