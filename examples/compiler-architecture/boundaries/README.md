---
title: 一次请求的系统边界
description: 从 PyTorch 两段图的运行记录，到 TVM 独立装载和手写宿主，分清捕获、执行和测量。
outline: [2, 3]
---

# 一次请求的系统边界

给同一项矩阵计算加两个要求。开发时，要在乘法之后把一个数记进 Python 列表。部署时，允许去掉日志，但必须能在构建进程退出后拿到乘积与最终分数。本组实验有两套各自完整的程序。前者交给 PyTorch，后者直接写成 TVM Relax。二者之间没有自动翻译。

[下载实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [回到架构课](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/)

从解压后含 `examples` 的目录进入。下面每一节都从同一工作目录运行。第一节只需 Python 3.10+ 和默认的 IEEE 浮点环境。其他两节相互独立，没有对应版本也可以直接查看保存的记录。

```sh
cd examples/compiler-architecture/boundaries
python3 observe.py
```

## 先认清比较的对象

[observe.py](./observe.py) 只算两个很小的浮点式子，再做一次写后读取。对照[输出](./results/observe.txt)中的十六进制位型。

- `00000000` 和 `32800000` 相差 $2^{-26}$。先将乘积舍入，再从 1 中扣掉它，会得到前者。把精确乘积留到减法之后才舍入，得到后者。两条路径使用相同的输入。
- `80000000` 和 `00000000` 都是零，符号位不同。若接口要求逐位一致，普通的 `==` 会放过这个差异。
- 最后一行的 5 和 −91 来自一次写入之后对另一份结果的读取。写入之前，普通的数值检查同样看不出差异。

切换到 PyTorch 2.7.1+cpu 后运行 `python3 batch.py`。[程序](./batch.py)让每一行都算第一项中的相同表达式，改变一次交给 `mm` 多少行。[本次记录](./results/batch.txt)在四行时出现差异。若你的机器不同，先记下实际观察到的两组值、版本、线程和 CPU。这里没有规定阈值，也没有测定具体指令。

## 沿着一次回调读两张图

```sh
python3 capture.py
```

[程序](./capture.py)里的后端收到 FX 图后返回一个执行包装函数。`compile` 标出后端收到图，`enter` 与 `leave` 围住图的执行，`observe` 才是使用者要求的日志。这样可以只研究捕获和继续执行，不必猜测算子怎么融合。

打开[记录](./results/capture.txt)，跳到 `observe True fullgraph False fault False`。先圈出第一条请求中的两个 `compile`，再看下一条请求。编译事件都消失了，`observe` 仍从 3 变成 7。对着后面两段 `forward` 找到第一段的返回值和第二段的参数。它们解释了日志为什么能在这个位置读到乘积。

最后一组在进入第二区域后故意抛出异常。实验代码自己从头重试一次，得到 `[3.0, 3.0]`。区分这里主动写下的重试和框架原有的行为。试着只根据记录划出一段可以重新执行而不会重复日志的工作，并写出恢复所需的值。

## 把构建和执行放进不同进程

使用 [TVM v0.20.0](https://github.com/apache/tvm/tree/1c60502cfba5ca4ed948e07bf6c064426418187d)、LLVM 14、NumPy 和本地 C++ 链接工具。需要匹配版本的 Python 包及能生成 CPU 代码的 `libtvm.so`，还要有单独的 `libtvm_runtime.so`。环境详情见[版本表](../../environments/releases.json)。源码构建时可以像下面这样指定目录，前两个路径按本机改。

```sh
export PYTHONPATH=/path/to/tvm/python
export TVM_LIBRARY_PATH=/path/to/tvm/build
export TVM_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TVM_USE_RUNTIME_LIB
python3 build_tvm.py runs/tvm
TVM_USE_RUNTIME_LIB=1 python3 deploy.py runs/tvm
```

[构建程序](./build_tvm.py)把返回接口和执行方式独立组合，生成四个共享库。每份旁边的 `.txt` 是 VM 文本，`.ll` 是对应 LLVM 模块。只读记录时，按下面的顺序比较能把两个变化分开。

1. 对读 [one-bytecode](./results/one-bytecode.txt) 与 [pair-bytecode](./results/pair-bytecode.txt)。只多返回乘积，`%4` 最后一次出现的位置移到了哪里？
2. 固定双输出，换成 [pair-compiled](./results/pair-compiled.txt)。在[构建清单](./results/tvm-build.txt)找多出的函数，再到 [LLVM 文本](./results/pair-compiled.ll)中查 `call i32 @matmul(`。注意区分一次调用与被调用函数的定义。
3. 查看[装载程序](./deploy.py)首次打印的库名。它会拒绝使用完整编译库。用[运行记录](./results/tvm-deploy.txt)核对每份制品的两组偏置、一次错误输入，以及直接查找计算函数和调用 `main` 的结果。手写路径只接受这里事先核对好的输入，坏偏置只送给 `main`。

这次对照能辨明哪段程序安排调用，哪些事件经过了插桩点。脚本既没有预热计时，也没有统计分配器占用。若改了编译管线，先核对内部函数是否还存在。找不到某个名字可能只说明手写宿主依赖了不再导出的入口。

## 换一项交付要求

假定已有装载器能够执行 `main`，部署机只允许这一种入口，日志必须在加法开始前送到本地服务。画出你准备交给部署方的程序和运行库，说明怎样检验日志和加法之间的顺序。再假定日志服务会失败，列出调用方能观察到的不同结局。可以改变控制程序，也可以改变接口，但要指出哪一项原始记录已经不足以验证你的设计。
