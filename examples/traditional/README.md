# Toy Compiler · 传统编译原理实验

[教材与三次实践](https://jnfkdsn.github.io/blog/book/labs/traditional.html) · [各章复现手册](./GUIDE.md) · [从零实现的独立包](https://jnfkdsn.github.io/blog/book/labs/traditional.html#workshop)

从仓库或解压目录进入 `examples/traditional`。只需 Python 3.9 以上的标准库就能读入源码、执行两种中间表示、打印汇编。

`shadow` 和 `update` 都会调用 `outside(7)`。打开[前者](./programs/shadow.toy)和[后者](./programs/update.toy)，找到声明与赋值的区别，想想函数退出时还读得到哪一个 x。

```sh
python3 -m toycc programs/shadow.toy --run true 10
python3 -m toycc programs/update.toy --run true 10
```

两行都应该看到 `calls=[7]`，返回值依次是 10 和 7。想看这个差别存在于程序的哪一层，可以沿同一份输入走下去。

```sh
python3 -m toycc programs/update.toy --emit ast
python3 -m toycc programs/update.toy --emit bound
python3 -m toycc programs/update.toy --emit cfg
python3 -m toycc programs/update.toy --emit ssa --method idf
python3 -m toycc programs/update.toy --emit asm
```

在普通图里，两条路径能给同一个变量写入不同的值。到了 SSA，返回用的值有了唯一的定义。把上面第四条的文件名换成 `shadow.toy`，找一找那条 φ 还在不在。想看内存共享的影响，下一份输入选 [mark.toy](./programs/mark.toy)。[完整手册](./GUIDE.md)还给出了分步优化、寄存器预算和链接实验。

## 从一条命令读进源码

[cli.py](./toycc/cli.py)处理输入参数和打印。[driver.py](./toycc/driver.py)连接各阶段。想直接拿到可分析的对象，在当前目录运行 `python3`，逐行输入

```python
from pathlib import Path
from toycc.driver import read_module, build_ssa
from toycc.ir.ssa_ir import verify

trees, functions = read_module(Path("programs/update.toy").read_text())
fn = functions["update"]
print(fn.graph)
ir = build_ssa(functions, method="idf")["update"]
verify(fn, ir)
print(ir.phis)
```

| 你想追踪的变化 | 可以从哪里开始 |
|---|---|
| 名字 x 何时有了声明编号 | [词法](./toycc/frontend/automata.py)与[语法](./toycc/frontend/syntax.py)保留位置。[Source.bind](./toycc/frontend/source.py)收集签名，[tree.bind](./toycc/frontend/tree.py)为局部读写确定声明 |
| 嵌套语句怎样变成边 | [lower](./toycc/ir/lower.py)构造普通图。[图解释器](./toycc/ir/paths.py)按路径执行，[对照程序](./toycc/interpreter.py)检查返回、调用和共享存储 |
| 谁决定 φ 的位置 | [数据流与支配](./toycc/analysis/dataflow.py)支持[迭代支配边界](./toycc/transforms/construct.py)。[按需构造](./toycc/transforms/sealed.py)走另一条路，共用 [SSA 表示与验证](./toycc/ir/ssa_ir.py) |
| 一道变换怎样影响下一道 | [优化器](./toycc/transforms/optimizer.py)组织[标量](./toycc/transforms/scalar.py)、[内存](./toycc/transforms/memory_opt.py)与[循环](./toycc/transforms/loop_opt.py)变换，`--emit ssa --opt --trace` 可查每一步 |
| 何时出现具体寄存器 | [选指与调度](./toycc/backend/x86/machine.py)先保留虚拟名字，再由[分配器](./toycc/backend/x86/allocate.py)决定位置，[发射器](./toycc/backend/x86/x86.py)安排栈帧与移动 |

## 各自从哪里开始

- **自己实现编译器**时，只下载独立包，把 `starter/main.py` 复制到自己的项目里，或用另一种语言实现同一接口。验收器在独立包内运行，`--` 后面传自己的程序。保留自己的版本历史。独立包贯穿第 1–11 项，支持标量、位置和一维视图，参考包与独立包可以分别解压。
- **只看一个算法**可以从[文法与分析表](./experiments/parsing/lr.py)、[手写树转普通图](./experiments/control_flow/lowering.py)、[数据流与 SSA](./experiments/ssa/ssa_demo.py)、[优化](./experiments/optimization/opt_demo.py)或[后端](./experiments/backend/backend_demo.py)开始。用 `python3 -m experiments.parsing.lr` 运行第一项。各实验共用 `toycc`，可以沿导入找到实际算法。
- **比较外部工具**可用 [Clang](./comparisons/clang/functions.c)、[LLVM 的两次读取](./comparisons/llvm/check_loads.py)、[循环变换](./comparisons/loop_optimization/README.md)和[块参数](./comparisons/mlir/verify.py)。从相同的输入和可观察结果比较，工具版本见手册。跨课的树到 MLIR 构造随 MLIR 包提供。
- **复验修改**先运行 `python3 -m unittest tests.test_driver`。完整测试用 `python3 -m unittest discover`。原生执行另需 Linux x86-64、GCC 和 binutils。[原生对照](./toycc/native.py)使用 [运行时](./runtime/runtime.c) 与[调用约定探针](./runtime/probe.s)，只在可信代码上执行。历史记录在 `results/`，自己的输出放在 `runs/`。
