---
title: 分阶段求值、模型导入与表示对照
description: 拆开 JAX 的跟踪与实调，核对导出程序的状态和结果结构，沿两段 Linalg 追到不同的寻址。
outline: [2, 3]
---

# 分阶段求值、模型导入与表示对照

三个实验各自从一份原程序出发。可以分别阅读或运行。JAX 的输出没有作为 PyTorch 的输入，最后两段 MLIR 也由我们直接写出。它们共同研究一个问题，源程序的一项决定在后续材料里以什么形式保留下来？

[下载架构课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [上一组实验](../boundaries/README.md) · [教材](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/)

## 先用标准库检验两个容易漏过的错误

完整解压。在含 `examples` 的目录运行。以下各组都以 `representations` 为工作目录。保存结果时指定一个新目录。

```sh
cd examples/compiler-architecture/representations
python3 axes.py
python3 builder.py
```

[axes.py](./axes.py) 用精确分数枚举 256 份小矩阵。先看[两次中心化](./results/axes.txt)，再看最后一行 `same result 44 of 256`。把一份任意的失败样本改成两行总和相同，再观察这两种读法。

[builder.py](./builder.py) 演示 Python 重载。`Ref` 和 `Checked` 的区别在 Python 需要判断真假时才显现。检查一次默认判断取到的是构图对象还是将来的输入。

## 跟踪期间的两次分支记录

作者在独立的 Python 3.12 环境使用 JAX 与 jaxlib 0.7.2、NumPy 2.2.6。以下 pip 命令只在准备新环境时运行。框架实验使用其他环境。

```sh
python3 -m pip install jax==0.7.2 jaxlib==0.7.2 numpy==2.2.6
JAX_PLATFORMS=cpu python3 staging.py --save runs/jax
```

[脚本](./staging.py)用 `trace`、`lower`、`compile` 取得三种不同的对象。按[跟踪记录](./results/staging.txt)读出两个乘法的右操作数，到[固定版](./results/fixed.mlir)和[动态版](./results/dynamic.mlir)查 `main` 的参数数目。对照 `cond` 的分支表和[实际区域顺序](./results/cond.mlir)。跟踪列表里有两项，运行正负输入时分别得到 `[3,4]` 和 `[2,3]`，没有新加的列表项。不要让程序的正确性依赖跟踪发生的次数。

## 相同的图代码，不同的外部观察

使用[环境矩阵](../../environments/README.md)中的 `torch-cpu`，Python 3.12 与 PyTorch 2.7.1+cpu，NumPy 1.26.4。已有上一组的 PyTorch 环境即可。

```sh
python3 exports.py
```

[源码](./exports.py)只改一个模块的末尾或加法选项。按以下顺序在[记录](./results/exports.txt)中找差异。

- `pair` 对 `dict`，以及 `single` 对 `one`。最后断言不仅比较节点名，还比较了 `graph_module.code` 文本。
- `pair` 对 `twice`。找出能解释第一格从 4 变为 5 的关键字。
- `repeat`、`view`、`clone`。先看 `is`，再看写入后的读数。两项观察能区分三种结果。
- `write` 与 `functionalized`。第二次调用的第一格是 5。哪个对象保存了第一次调用留下的更新？
- 末尾是独立的带偏置线性层。把直接导出和默认分解中的两份图按读取权重的方式对齐。

## 把两个索引映射编译成机器指令

环境为 Linux x86-64、Python 3.10+、LLVM/MLIR 20.1.8 的 `mlir-opt`、`mlir-translate`、`llc` 和系统 `cc`。确保工具在 `PATH` 中。这里用普通 C ABI，不需要编译 MLIR C++ 工具。

```sh
python3 lower.py --save runs/maps
```

[驱动](./lower.py)从[两个 Linalg 运算](./bias.mlir)生成[循环](./results/loops.mlir)、[LLVM 方言](./results/llvm.mlir)、[LLVM IR](./results/bias.ll)、[汇编](./results/bias.s.txt)，再链接到本机共享库并真正调用。`row` 和 `column` 用相同输入矩阵，向量给的是两个已算好的负均值。此实验单独检验广播与加法，不在机器代码里求均值。

沿一处向量读取，看它在内层循环更新下标还是在换行时才更新。对照[输出](./results/lower.txt)，第一个数都是 $-1$，第二个数分别是 1 与 $-4$。寄存器名和代码排布可能随工具链变化，先找内外层，再判断读哪个元素。

进一步可以尝试让另一个读取者只得到输入输出类型和数值函数，不提供源程序。请他指出哪些问题能从函数算出来，哪些关于宿主对象的问题已经无法回答。
