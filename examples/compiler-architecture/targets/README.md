---
title: 异构分区、设备调用与异步调度
description: 复算一次共享传输，用相同的后处理生成 CPU 目标文件与 GPU 内核，再核对 cuBLAS 的实际参数和两份返回。
outline: [2, 3]
---

# 异构分区、设备调用与异步调度

[下载架构课实验包](https://jnfkdsn.github.io/blog/examples/labs/architecture.zip) · [第 23 章](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/targets/boundaries) · [独立实践](https://jnfkdsn.github.io/blog/book/courses/compiler-architecture/targets/practice)

同一份后处理可以留在 CPU，也可以接在一次设备乘法之后。先用一张纸列出两种方案各需多少次复制。再打开对应的程序，检查纸上的每一步到底由谁完成。

## 先重算一次放置

完整解压，在含 `examples` 的目录运行。前两项只要 Python 3.10+ 标准库。

```sh
cd examples/compiler-architecture/targets
python3 placement.py
python3 events.py
```

[placement.py](./placement.py) 的第一张表用 `X[2,3]`、`W[3,5]` 和 `b[5]`。一行依次是计算位置、上传集合、下载集合、移动字节和模型时间。请先定位 [31.4 变成 23.4](./results/placement.txt) 的两行。两行都返回乘积，少掉的 8 全来自原先需要单独上传的 60 字节权重。没有更换内核。

接着换成主机上的 H 被 P、Q 共读。修改下面的第一个 6，改变的是共享值的上传费用。第二个 6 是反向费用。这一行的生产者固定在主机，因此只改第二个数时，最优值不应变化。

```python
DATA = [("host","PQ",6,6), ("P",["host"],2,2), ("Q",["host"],2,2)]
```

同一张图有两个解法。`score` 直接计算一个放置的代价，`compare` 枚举所有放置，再用 `cut` 找到的方案独立计费。最后 625 组对照把 H 也改成可移动的生产者，改变两个方向的费用和产生 H 的计算代价。返回的最优放置可以不唯一，核对的是最优值和所选放置能否兑现它。

## 改变等待和资源顺序

[events.py](./events.py) 先问主机覆写与最后一次读取之间是否有一条已知的先后路径。`mapped` 分支的 `U` 仅代表映射准备完成，`K` 才覆盖设备读取。测试只检查给定依赖能不能保证安全，没有执行任何带竞争的程序。

后半段用 `U,K,D` 表示上传、计算和下载。两次请求共用一台计算引擎与一台复制引擎。可以直接试验某种次序。

```sh
python3 -c 'from events import schedule; print(schedule(("U0","U1","D1","D0"),("K0","K1")))'
```

对照[枚举所得的最早完成时间](./results/events.txt)，查自己选的下载顺序是否推迟了交付。若返回 `None`，表示资源次序与数据依赖合在一起形成了等待环。模型时间不能与下方设备记录拼接成一次性能测试。

## 从一个文件得到两份代码

使用[环境表](../../environments/README.md)中的 LLVM/MLIR 20.1.8，要求工具带 GPU 到 NVVM 的转换和 NVPTX 目标。`mlir-opt`、`mlir-translate`、`llc` 放在同一套工具路径上。这一步不需设备。

```sh
python3 lower.py runs/post
```

[输入](./post.mlir)写出两层并行循环。[脚本](./lower.py)将其分别变为本地目标文件和一份 PTX 文本。读取时可先找三处。

- [native.ll](./results/native.ll) 中搜索 `_mlir_ciface_post`。看三次结构读取怎样对应两块矩阵和一条偏置。
- [outline.mlir](./results/outline.mlir) 中对读 `gpu.launch_func` 与 `gpu.func`，确认参数顺序和网格。
- [post.ptx](./results/post.ptx) 中找 `%tid.x` 和第一个 `ld.global`。先确认越界线程会跳过读取，再检查有效线程使用的行距。

脚本抽取这一版打印器输出的单个设备模块。换工具版本后若入口或参数变化，须同时核实宿主约定。只编出设备模块还没有发起设备调用。

## 用真实库提供乘积

参考环境为 Linux x86-64、CUDA Toolkit 12.4、可见的计算能力 8.0 以上 NVIDIA 设备和兼容驱动。需要 cuBLAS、CUDA Runtime 及 Driver API 开发文件。在上一个目录继续。以下是 WSL 的链接路径，原生 Linux 若已能找到驱动库可删去指向 `/usr/lib/wsl/lib` 的两项。

```sh
export CUDA=/usr/local/cuda-12.4
c++ -std=c++17 -O2 -ffp-contract=off dispatch.cpp runs/post/native.o \
  -I"$CUDA/include" -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" \
  -L/usr/lib/wsl/lib -Wl,-rpath,/usr/lib/wsl/lib \
  -lcublas -lcudart -lcuda -o runs/post/dispatch
(cd runs/post && ./dispatch)
```

[宿主](./dispatch.cpp)从当前目录读取 `post.ptx`，把库与后处理安排在同一条流上。每一轮都重新生成输入，三重循环计算主机参照，另调编译出的 CPU 后处理。设备侧按列主序解释数据，先传 W 再传 X，库调用的三个尺寸依次为 5、2、3。接着启动两个块，每块八个线程。等两份结果都下载后核对十个乘积和十个输出。

[设备记录](./results/device.txt)来自 RTX 4060 Laptop GPU。确认设备名、实际库版本、首组两行数据与 17 轮核对结论。这里用小整数检查布局、接线和返回，未检验一般浮点输入的累加次序，也没有测量并发重叠。

另有[独立的 MiniTensor 工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip)，它从高层图生成连乘法也受顺序约束的两个内核。这里的实验不依赖它。
