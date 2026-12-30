---
title: MiniTensor · 从归一化扩展到残差 MLP
description: 为有序浮点模式增加倒平方根，恢复一段逐行计算，再把可选统计量和跨层残差交给原来的编译器。
outline: [2, 3]
---

# MiniTensor · 从归一化扩展到残差 MLP

[下载工程](https://jnfkdsn.github.io/blog/examples/labs/minitensor.zip) · [第四阶段的调度器](./OPTIMIZATION.md) · [跨调用的设备参数](./RESIDENCY.md) · [独立工程与研究](./practice/EVOLUTION.md)

第七阶段有两项可以分别运行的试验。本页给编译器一份此前不能表达的新程序，观察它能复用哪些分析与后端。[另一项](./RESIDENCY.md)保留原来的线性层，改变提交请求和替换参数的时机。这两项变化会分别考验语言和运行时。

## 一行只需要一个倒数

RMSNorm 为每行求均方根，用同一因子缩放整行，再按列乘一个可学习的权重。这里固定一个正的小量来处理全零行。下面是[真实构图函数](./evolution.py)的主体，`x` 为 $[M,N]$，`gamma` 为 $[N]$。

```python
ms = mt.reduce_sum(x*x, axis=1, keepdims=True) / x.shape[1]
scale = mt.rsqrt(ms + 1e-5)
return (x * scale) * gamma, scale
```

宽度取五。给一行 $[1,-3,2,4,-5]$，平方和是 55，均值是 11。每项都乘约 0.3015112。第二列的权重取 −2，输出约为 1.8090672。换到全零行，输出仍为零，单看这一行的输出很难知道计算是否取对了常量。若还交付 `scale`，就能看到约 316.22778。

完整解压后，在工程目录先用标准库运行。保持断言开启。

```sh
cd examples/compiler-architecture/minitensor
python3 evolution.py
python3 test_evolution.py
```

无 `--tool` 时后两项原生检查会跳过。要编译，按[第一阶段](./README.md#构建编译器并生成第一份制品)设置 LLVM/MLIR 20.1.8 和 `PATH`，用**当前源码**重新生成 `mt-opt`，再用新的输出目录。

```sh
cmake -S . -B runs/build -G Ninja -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release -DMT_PRACTICE=OFF
cmake --build runs/build -j2
python3 evolution.py --tool runs/build/mt-opt --build runs/norm
python3 test_evolution.py --tool runs/build/mt-opt
```

## 应当给语言增加多大的操作

可以直接定义一个带轴、权重、稳定常量、数值模式与返回选项的 `rms_norm`，让每个后端面对完整语义。也可以让前端给出上面的图。我们已有有序归约、广播和乘除法，真正缺失的是等形的 `mt.rsqrt`。选择第二条路，可以先使原 CPU 路线完整工作。代价是专用实现需要从图中重新认出整行计算。

### 用一个数固定新操作的含义

记 $r$ 为向最近的单精度数舍入，中点取偶。本工程明确规定

$$
t=r(\sqrt x),\qquad z=r(1/t).
$$

[参照实现](./reference/scalar.py)在平方根之后显式转回单精度，再用原有的除法规则。试一下 $x=6$。按两步得到 0.40824827551841736，把双精度运算的结果最后才转回单精度得到 0.40824830532073975。于是仅凭名字 `rsqrt` 不能授权调用任意倒平方根库。

正负零分别给出正负无穷，负的非零数给出 NaN，正无穷得到正零。`ordered_f32` 对 NaN 检查类别，对其余结果比较单精度位型。即使一个有限输入的平方溢出到正无穷，仍然按这些步骤执行。本页没有用缩放避免溢出，因为那会引入另一个算法。

### 沿着一条新指令查四个入口

1. [符号构图器](./mt/ir.py)只接受已登记的张量值，保持形状。Python 只在构图时接触 `x.shape[1]`，静态宽度进入图常量。
2. [方言声明](./include/mt/Ops.td)与[验证器](./lib/Ops.cpp)允许标量、向量和矩阵，结果仍需逐维等于输入。[工具入口](./tools/mt-opt.cpp)也要识别新操作。直接给八个元素声明一个元素的结果，会在生成循环之前被拒绝。
3. [文件解释器](./reference/scalar.py)独立校验序列化图并求值。这里没有给 PyTorch 导出入口增加同名映射。一个新的外部来源仍须证明自己的数值语义。
4. [通用降低](./lib/Lower.cpp)和下面的行实现共用 `reciprocalRoot`，发出 `math.sqrt` 与 `arith.divf`。驱动用 `--convert-math-to-llvm` 继续降低。在 `runs/norm/both/auto/kernel.s` 中，本次 x86-64 构建的 `sqrtss` 之后有独立的 `divss`。

## 从第 14 号值回到第 0 号输入

打开[双返回程序](./results/evolution/source.mlir)。`%v14` 是最终乘法，右侧 `%v13` 把列权重映射到轴 1。左侧 `%v12` 把原输入与 `%v11` 相乘。后者把 `%v10` 从 $[2,1]$ 展成 $[2,5]$。沿这条边向前依次看到倒平方根、加法、除法、沿列求和和平方。

[调度器](./lib/Schedule.cpp)里的 `matchNorm` 要查一件比形状更强的事。平方的两个操作数和缩放时用到的输入必须是**同一个 SSA 值**。若把平方写成 `x * gamma`，在宽度正确时仍能求出同样形状的一列数，但不能让专用循环悄悄计算平方。

这个区域实际能计算一族程序。除数和稳定常量来自原图里的两个标量，匹配器只检查映射方式，循环读取真实值。因此即使换成除以 7、加 0.25，仍能按源表达式执行。报告里用 `row_rsqrt` 描述它。只有除数、常量等条件也符合指定公式时，才把这份源程序解释成这里的 RMSNorm。

### 一条额外用途该留在什么地方

[计划](./results/evolution/schedule.json)对每个值分别记录内部使用次数和返回次数。平方、求和等内部值只被本区域消费时才可消去它们的数组。若总和还要交付，当前实现放弃整行匹配。若仅 `%v10` 要返回，专用循环有一个明确的额外写出口。重复返回同一个 `scale` 时仍在函数边界分别写到独立输出。

看[实际循环](./results/evolution/loops.mlir)。第一段沿列把 `mulf` 的结果逐次加到循环携带值。退出后完成除法、加常量、开根、取倒数。第二段再次读取该行的原始输入，依次乘缩放因子和列权重。它不需要保存平方数组，但必须保留原行，两个乘法也不能任意交换括号。

| $2\times5$ 输入 | 逐项 `off` | 行实现 `auto` |
|---|---:|---:|
| 只交付归一化结果 | 64 | 12 |
| 同时交付缩放因子 | 64 | 14 |

单位是编译器为临时数组申请的 `f32` 槽数，不含输入、最终输出、寄存器和分配器开销。自动计划的 12 格包括两个标量常量和十项结果暂存。要交付缩放因子就再加两格。[对照程序](./evolution.py)从未优化图或调度清单逐项求和。这不能推导缓存流量或运行时间。

当 $N=1$，构图器省略了不改变形状的广播。当前匹配器需要那条显式广播，所以回到普通运算。同样的拒绝也可以在改动归约轴、额外交付总和或增加内部使用时观察到。[邻近程序测试](./test_evolution.py)既查选择结果，也查原生值与解释值。

## 让同一份输入跨过两个全连接层

`block` 继续计算

```python
y, scale = rms(x, gamma)
h = mt.relu(mt.bias_add(y @ w, b))
return mt.bias_add(h @ v, d) + x, scale
```

第一层把宽度从 5 扩展到 7，第二层再从 7 恢复到 5。即使归一化内部两次读取都结束，末尾的残差加法仍需原始 `x`。若让归一化原地写进它，局部结果可以完全正确，残差却会加上错误版本。当前 CPU 路线保留只读输入，原生对照还会在返回后逐字节复查。

[四行的计划](./results/evolution/block.json)中能同时找到一段 `row_rsqrt` 和两次 `tile4`。列数 7 和 5 各有不同长度的尾部。两个批量分别静态编译，每个程序依次用原权重、替换后的第一层权重、原权重调用。[记录](./results/evolution/norm.txt)中四行的临时申请从 270 格降到 114 格。这里只检验静态程序和调用时绑定，没有把整个残差块加入第五阶段的动态服务。

## 新程序遇到旧目标与旧工具

`opt="auto"` 在 CPU 内部选调度。`target="auto"` 则是第六阶段的目标选择。后者的设备区域只接受线性层，不能执行这个归一化图。这里自动选目标会回到未调度的通用 CPU 路线，明确要求 `cuda` 会报告不支持。不能从“编译器能编译 RMSNorm”和“编译器能生成 PTX”推出它已经能生成 RMSNorm 的设备代码。

已有上一阶段编译器的读者，可以用[对照工具](./compare_tools.py)把两个可信的 `mt-opt` 放到**同一个当前驱动**里。没有旧文件时直接读[保留记录](./results/evolution/old.txt)。

```sh
python3 compare_tools.py /path/to/previous/mt-opt runs/build/mt-opt
```

旧线性层和逐行中心化的结果符合各自参照，两份自动调度计划也相同。旧工具在方言读取时就拒绝 `mt.rsqrt`。原生调用仍使用已有的 `mt_run_v1`，它约定了传参方式，没有许诺旧编译器能读懂以后的操作集合。这次比较也没有把旧进程原封不动地迁到新机器。

[接着看一次跨调用的设备更新](./RESIDENCY.md) · [独立选择一项新的架构改动](./practice/EVOLUTION.md)
