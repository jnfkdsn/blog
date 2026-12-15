---
order: 50
title: 用 Gluon 显式控制布局
---

# 用 Gluon 显式控制布局

自动布局把线程分布作为编译器决定。显式布局则允许作者直接提供分布方案，从而隔离“算法相同、布局不同”这一变量。Gluon 与 Triton 共用许多编译基础设施，适合验证布局推导和比较通信路径。

## 1. 显式布局在编译过程中的位置

普通 Triton 前端先生成没有线程布局的 TTIR，再由入口转换选择初始 TTGIR 布局。Gluon 的块值在前端就带有布局，作者可以指定“哪些逻辑元素由同一个线程持有”，随后交给公共 lowering 生成实际通信和指令。

固定 3.8.0 的后端按语言选择入口，核心注册为：

```python
if language == Language.TRITON:
    stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
    stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
elif language == Language.GLUON:
    stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
```

`GluonASTSource` 在创建函数前设置 warp 数等模块属性，让前端能检查布局。`gluon_to_ttgir` 随后处理自动编码、内联和规范化等工作，最后进入共用的 LLVM lowering。显式分布决定数据应由谁持有，后端仍负责怎样实现这种分布与通信。

### 1.1 复制 kernel 的完整数据链

下面的 kernel 允许读入和写出采用不同分布。每个 program 处理 128 个逻辑元素：

```python
@gluon.jit
def copy(x, y, n, IN: gl.constexpr, OUT: gl.constexpr):
    base = gl.program_id(0) * 128
    i = base + gl.arange(0, 128, layout=IN)
    v = gl.load(x + i, i < n, other=0)
    v = gl.convert_layout(v, OUT)
    j = base + gl.arange(0, 128, layout=OUT)
    gl.store(y + j, v, j < n)
```

模块导入为 `from triton.experimental import gluon` 和 `from triton.experimental.gluon import language as gl`。启动使用 `copy[(triton.cdiv(n,128),)](x,y,n,IN=A,OUT=B,num_warps=1)`，其中 A、B 是下面的布局对象。

`i` 的布局沿加法传给输入指针与 mask，load 的结果采用同一布局。转换后数值采用 OUT；重新创建的 `j` 给输出指针与 mask 建立 OUT 布局。因此每条 load/store 的地址、数值和谓词都能对应到相同逻辑元素。

## 2. 两种合法方案

对 128 元素、一个 warp，可以比较每线程四个连续元素与每线程按 32 间隔取得四个元素。两种方案覆盖相同逻辑范围，地址集合相同，线程局部访问宽度和跨 lane 分布不同。

若读写都采用相同方案，可能不需要布局转换；若读取使用第一种、写入强制第二种，则中间要建立新持有关系。用这组对照能够分清访存布局选择和布局转换成本。

### 2.1 给两份布局写出具体坐标

配套实验使用 128 元素、一个 warp：

```python
A = BlockedLayout([4], [32], [1], [0])
B = BlockedLayout([1], [32], [1], [0])
```

A 中 lane l 持有 `4*l+r`，r=0..3；B 中 lane l 持有 `l+32*r`。元素5在A中属于lane1/slot1，在B中属于lane5/slot0。元素37在A中属于lane9/slot1，在B中属于lane5/slot1。

因此B的lane5需要从A的多个lane收集值。实验显式写出 `gl.convert_layout(v, OUT)`，再用 OUT 布局创建输出下标：

```python
v = gl.load(x + i, i < n, other=0)
v = gl.convert_layout(v, OUT)
j = base + gl.arange(0, 128, layout=OUT)
gl.store(y + j, v, j < n)
```

重建 j 很重要：转换后每个线程持有的逻辑元素已经改变，store 地址必须跟随新的持有关系。本例若改为 `gl.store(y+i,v,i<n)`，前端会报告 `Layout mismatch in broadcast`，因为地址和 mask 仍为 A，值已成为 B。

对于首个 program，A 的 lane 1 四个槽是 4、5、6、7，B 的 lane 5 四个槽是 5、37、69、101。转换会把这些数值送到正确位置；当 `n=37` 时，B 的 lane 5 只有第一个槽允许写出。mask 也必须按 B 重新对应，才能屏蔽其余三个槽。

### 2.2 三组实验各自隔离什么

| IN/OUT | 保持的语义 | 主要比较 |
|---|---|---|
| A/A | 将X复制到Y | 每线程连续四元素访问 |
| B/B | 将X复制到Y | 每线程间隔32访问、相邻lane连续 |
| A/B | 将X复制到Y | 在A读取与B写出之间实现分布转换 |

三者的逻辑地址集合和输出相同。比较A/A与B/B观察访存映射，比较A/A与A/B观察额外转换路径。一次改动只改变待研究因素，才能将产物差异归因到布局。

## 3. 从 Gluon 操作到真实 TTGIR

`convert_layout` 的语义实现保持元素类型与逻辑形状，替换结果的布局，再创建 IR 操作。关键两步为：

```python
ret_ty = ttgl.distributed_type(ty.element_ty, ty.shape, layout)
ret_ty_ir = ret_ty.to_ir(self.builder)
```

```python
handle = self.builder.create_convert_layout(ret_ty_ir, value.handle)
return ttgl.tensor(handle, ret_ty)
```

这里没有执行复制；Python 正在编译 kernel，创建的是“同一组值改用另一份分布”的 IR。设备运行时的通信由后续 lowering 生成。

A/B 的实际 TTGIR 使用两份编码：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
```

读入与转换紧挨在一起：

```mlir
%9 = tt.load %6, %8, %cst : tensor<128x!tt.ptr<f32>, #blocked>
%10 = ttg.convert_layout %9 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
%11 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
```

其中 `%6` 是布局 A 的输入地址，`%8` 是 A 的读掩码；`%11` 开始构造布局 B 的输出下标。随后生成 B 的地址 `%15` 和掩码 `%17`：

```mlir
tt.store %15, %10, %17 : tensor<128x!tt.ptr<f32>, #blocked1>
```

数值 `%10`、指针 `%15`、谓词 `%17` 都采用 B。这个对应关系把 Python 的布局选择变成了后端可验证、可降低的契约。完整结果见 [kernel.mlir](../../../../../examples/triton/results/explicit_layouts/AB/kernel.mlir)。

### 3.1 通信实现与资源结果

三组方案在 sm_89 上生成的结果为：

| 方案 | TTGIR 中 convert_layout 条数 | 转换两端 | 编译器报告的 shared 字节 |
|---|---:|---|---:|
| A/A | 1 | 同一编码 | 0 |
| B/B | 1 | 同一编码 | 0 |
| A/B | 1 | 不同编码 | 512 |

同编码转换在这里仍可出现在 TTGIR，降低时直接复用局部值。A/B 需要交换数值，当前 lowering 使用 512 字节 shared 中转，恰好容纳 128 个 f32。虽然所有线程处于同一 warp，后端仍按自身实现策略选择 shared；具体来源映射与策略判断见[布局转换](./conversions.md)。

三种方案都在 RTX 4060 Laptop 上检查了 `n=1,37,128,129,257`，共十五组输出与尾部保护检查通过。数据覆盖单个有效元素、部分块、完整块和多个 program。这里比较的是数据对应与生成资源；实际运行速度需要另行计时。

## 4. 显式控制增加的责任

布局需要满足线程数、形状和操作约束。归约结果布局、broadcast 的 SliceLayout，以及矩阵指令的操作数布局必须能连接。作者使用 shared 与异步原语时，还要表达数据何时可以读取和覆盖。

换设备可能改变合适的线程组大小与矩阵接口。显式方案便于精调，也把更多目标知识放进程序；维护时需要重新验证这些假设。对照自动 Triton，可以用 Gluon 固定一份方案，再研究自动布局为什么选择另一份分布、节省了哪次通信或改善了哪些访问。

## 5. 观察与修改

[观察脚本](../../../../../examples/triton/explicit_layouts/observe.py)生成前端 IR、TTGIR、LLVM IR 与 PTX，同时保存布局不兼容的诊断。默认离线编译；`--check` 在匹配的 CUDA GPU 上核对数值。结果默认写入 `examples/triton/runs/explicit_layouts/`，选定参考见 [report.json](../../../../../examples/triton/results/explicit_layouts/report.json)。

```bash
python examples/triton/explicit_layouts/observe.py
python examples/triton/explicit_layouts/observe.py --check
```

1. 将 B 的 `size_per_thread` 改为 2（脚本参数 `--output-spt 2`）。先求元素 5、37 的 lane/slot，再运行脚本，观察 A/B 转换与 shared 使用量；有 GPU 时加 `--check` 核对输出。
2. 对 `n=37` 手算 A 的 lane 9 和 B 的 lane 5 各槽的下标、有效性。再看 `bad/error.txt`，说明沿用 A 的 store 地址与 mask 为什么不能接上 B 的数值。

固定版本源码：[GluonASTSource](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/experimental/gluon/_runtime.py#L13)、[convert_layout 语义实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/experimental/gluon/language/_semantic.py#L237)、[后端阶段注册](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L598)。
