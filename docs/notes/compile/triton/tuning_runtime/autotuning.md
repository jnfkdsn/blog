---
order: 40
title: 配置搜索、计时与结果缓存
---

# 配置搜索、计时与结果缓存

同一行归约可以交给 1、4 或 8 个 warp。warp 少时，每个线程处理更多值；warp 多时，局部工作减少，但跨 warp 合并和资源分配随之改变。静态分析可以确定这些结构，实际耗时还取决于行数、行长、访存和设备状态。

**自动调优将参数化程序变成一组候选，在同一任务上测量，再保存选择。** 配置集合决定能选什么，正确性要求决定哪些实现能参加比较，计时决定如何排名，缓存键决定何时复用旧选择。把这四项连起来，才能解释一次搜索为什么得到当前结果。

## 1. 候选空间由算法和编译参数共同定义

### 1.1 一个保持计算任务不变的候选集合

下面的行归约读取 M×N 张量。SX 表示列步长，行步长为 `N*SX`；每个 program 负责一行：

```python
@triton.jit
def row_sum(x,y,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,BLOCK)
    value=tl.load(x+row*N*SX+j*SX,j<N,other=0)
    tl.store(y+row,tl.sum(value.to(tl.float32),0))
```

BLOCK 取覆盖 N 的最小二次幂。三个候选都覆盖相同元素，分别使用 1、4、8 warp；`num_stages=1`。Config 中既能填写传给 DSL 的 constexpr，如 BM/BN，也能填写 warp、stage 等编译选项。

[实验脚本](../../../../../examples/triton/autotuning/observe.py)使用真实 `Autotuner` 对象，并在 `_bench` 周围记录候选与返回时间。常用的 `@triton.autotune` 装饰器最终也包装成这个对象。

### 1.2 搜索之前确定计算和数值约束

搜索器负责比较候选的执行时间。候选的输出是否覆盖所有元素、精度是否合格，要由算法约束和正确性测试保证。

实验先逐个编译运行三个候选，与同一 FP64 参考核对，再进入搜索。一个受控负例把 `N=65` 的 BLOCK 设为 64：程序合法编译，65 个 1 的结果却是 64。遗漏元素的实现可能很快，但应在搜索前被排除。

对矩阵乘，BM/BN/BK、split-K 和 persistent 也属于候选空间。搜索只能比较已经表达出来的实现。若算法只写了每个 program 完整归约 K，调优 warp 数和 stage 数会保留这项算法结构；引入 split-K 需要先提供部分结果与合并实现。

## 2. 从调用参数进入剪枝、计时与选择

### 2.1 `run` 先建立选择键

固定版本 [`Autotuner.run`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/runtime/autotuner.py#L215)取用户指定的参数，再附加张量 dtype：

```python
            key = [_args[key] for key in self.keys if key in _args]
            for _, arg in _args.items():
                if hasattr(arg, "dtype"):
                    key.append(str(arg.dtype))
            key = tuple(key)
```

本例 key 使用 M、N、SX，FP32 输入/输出时实际形成：

```text
(512, 4096, 1, "torch.float32", "torch.float32")
```

相同形状、步长和类型的新数值会复用这个选择。M 改变了 program 数，N 改变每行工作量，SX 改变地址间隔，这些变化都有可能改变候选排名。

### 2.2 缓存未命中时，逐个候选进入 `_bench`

未命中时先调用 `prune_configs`。上一节的 early prune/perf model 可以缩小集合；只剩一个配置时直接选它。多个配置则逐个进入 `_bench`：

```python
                        timings = {config: self._bench(*args, config=config, **kwargs) for config in pruned_configs}
```

`_bench` 将实参和 `config.all_kwargs()` 合并，在计时回调里执行 `self.fn.run`。这里会进入普通 JIT 编译/缓存/启动路径；预热完成后，测量针对已编译的候选反复执行。

其计时接口要求返回中位、较低和较高分位的结果：

```python
            return self.do_bench(kernel_call, quantiles=(0.5, 0.2, 0.8))
```

实验显式选择 CUDA Graph benchmark。主体输出采用覆盖写，因而每次运行从任意旧输出内容都能完成同一计算。比较过程中，输入、输出地址和计时方法保持一致。

### 2.3 选择完成后再执行一次正常调用

搜索结束后，`run` 保存最小计时对应的配置：

```python
                        self.cache[key] = builtins.min(timings, key=timings.get)
```

计时结果是列表时，Python 按字典序比较，先看第一项中位数，后两项用于前项相同时的比较。随后 `run` 用选中的配置再调用底层 kernel，返回这一次正常执行的结果。

因此首次调优调用包含“准备/编译候选、反复测量、选择、最终执行”。后续命中选择缓存时，直接执行已选配置。计算仍会读取本次输入并写出本次结果。

`_bench` 对资源超限、编译期断言和 PTX 汇编失败可记为无穷时间。数值错误没有统一的自动检查器；前面的参考核对需要由实验或上层框架完成。

## 3. 一次真实搜索和独立复测

### 3.1 Warp 数改变了哪部分实现

对 M=512、N=4096、SX=1，本机编译结果如下：

| Warp 数 | 寄存器/线程 | shared/CTA | PTX shuffle 数 | PTX CTA barrier 数 |
|---:|---:|---:|---:|---:|
| 1 | 78 | 0 | 5 | 0 |
| 4 | 40 | 16 B | 7 | 1 |
| 8 | 23 | 32 B | 8 | 1 |

每行归约在一个 warp 中可以通过局部计算与 shuffle 完成。4/8 warp 需要暂存各 warp 的部分和，再合并，因此多出 shared 和一次 CTA 屏障。每线程工作减少也让寄存器数下降。这两类变化构成需要测量的权衡。

可以对照 [1 warp PTX](../../../../../examples/triton/results/autotuning/warp1/kernel.ptx)和 [4 warp PTX](../../../../../examples/triton/results/autotuning/warp4/kernel.ptx)，找到 `st.shared`、`bar.sync` 和后续读取。静态指令条数描述代码结构，循环次数和执行成本还要结合程序分析。

### 3.2 搜索结果和多轮结果各说明什么

首次真实搜索得到：

| 候选 | 搜索返回的中位时间 | 选择 |
|---|---:|---|
| 1 warp | 12.47 μs | 选中 |
| 4 warp | 13.89 μs | 保留测量记录 |
| 8 warp | 15.78 μs | 保留测量记录 |

之后对同一输入做六轮交替顺序复测：

| 候选 | 六轮中位数 | 六轮范围 |
|---|---:|---:|
| 1 warp | 12.18 μs | 9.39–12.78 |
| 4 warp | 12.96 μs | 9.81–13.70 |
| 8 warp | 13.05 μs | 10.30–14.58 |

1 warp 在这两种汇总下都最短，但候选范围明显重叠。实际搜索给出当前测量下的选择；要评价改动的稳定收益，还需保存多轮数据和运行条件。

同一批实验把 M 改为 4 后，首次搜索选了 4 warp。行数减少，整卡可并行的 program 也减少，增加每个 program 的线程有了另一种权衡。这组短耗时也有波动，当前结果用于说明重新搜索确实发生，以及最优选择可能随任务变化。

## 4. 调优缓存与编译缓存

### 4.1 哪些变化触发重新比较

本例连续调用的实际记录为：

| 调用 | M×N、SX、输入类型 | 新测候选数 | 选择缓存条目数 |
|---|---|---:|---:|
| 首次 | 512×4096，1，FP32 | 3 | 1 |
| 只换数值和张量对象 | 同上 | 0 | 1 |
| 减少行数 | 4×4096，1，FP32 | 3 | 2 |
| 尾部形状 | 512×65，1，FP32 | 3 | 3 |
| 改列步长 | 512×65，2，FP32 | 3 | 4 |
| 改输入类型 | 512×65，2，FP16 | 3 | 5 |

SX 与 M 都是显式选择键。张量 dtype 由当前实现追加；张量的所有维度和 stride 并不会逐项自动加入这个键。

### 4.2 两种缓存保存不同结果

| 缓存 | 保存什么 | 一次命中省去什么 |
|---|---|---|
| 编译缓存 | 某份 kernel 特化与配置的编译产物 | 重复编译和相应工具链工作 |
| 调优选择缓存 | 某个任务键选中的 Config | 再次比较候选 |

例如从 key 中去掉 M，512 行与 4 行会共用旧配置。底层 JIT 仍可能因 M 的 constexpr 特化生成不同机器码；调优器则沿用同一个 warp 选择。两层缓存分别按自己的条件工作。

可选的 `cache_results=True` 还保存磁盘选择记录。固定 [`check_disk_cache`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/runtime/autotuner.py#L169)把编译器标识、目标后端标识、函数键、相关环境变量、任务键和候选配置组成磁盘键，再读写候选计时。该路径还处理无法序列化的配置 pre-hook；具体行为以对应版本为准。

## 5. 有状态 Kernel 怎样保持候选可比较

### 5.1 反复 benchmark 会修改状态

考虑这个 kernel，每次向 y 累加八个 1：

```python
@triton.jit
def accumulate(x,y,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.arange(0,BLOCK)
    v=tl.load(x+i,i<N,other=0)
    tl.atomic_add(y,tl.sum(v,0))
```

假设两个候选分别测三次，最后再正常执行一次。y 初始为零时，直接重复运行会累加七次，得到 56。用户请求的一次执行只应产生 8；调优引入的额外执行已经污染了状态。

实验为这项探针提供恰好执行三次的 CUDA event benchmark，专门观察状态。它也使用真实 `Autotuner.run/_bench`，只是重复次数固定，便于与源码对应。

### 5.2 `reset_to_zero` 与 `restore_value`

指定 `reset_to_zero=['y']` 后，候选每次计时调用前先把 y 清零；搜索结束后再清零，最后正常执行得到 8。

指定 `restore_value=['y']` 后，每次计时前复制原值，计时后恢复。若原值是 100，六次探测执行都恢复到 100，最后正常执行得到 108。

这些工作来自 `Autotuner` 初始化时构造的 pre/post hook。`_bench` 把 hook 包在候选调用前后；搜索完成后还有一次 `pre_hook(..., reset_only=True)` 清理计时留下的状态。

实际得到：

| 设置 | 初始 y | 首次调优调用后的 y | 同键再次正常调用后的 y |
|---|---:|---:|---:|
| 无状态处理 | 0 | 56 | 64 |
| reset_to_zero | 0 | 8 | 16 |
| restore_value | 100 | 108 | 116 |

第二次调用命中缓存，直接执行一次累加。这个结果对应用户 kernel 的正常语义：它在现有 y 上加 8。若上层要求每次都从零计算，调用方应每次准备初值，或把初始化明确写入正常执行协议。

### 5.3 状态恢复本身也有成本

reset 引入清零，restore 引入复制与恢复。它们发生在计时回调内部，具体 benchmark 如何包围回调会影响被计入的工作。本例状态探针用事件包住每次回调，所以这些操作在其时间范围内。

正式比较时要决定目标是纯 kernel 时间，还是完整合法调用的成本。只要一致地说明范围，就能把额外状态管理与计算收益一起分析。不同候选从不同旧值开始，则连比较的计算任务也发生了变化。

## 6. 观察与局部练习

从工作区根目录、课程 GPU Python 环境运行：

```bash
python blog/examples/triton/autotuning/observe.py
```

[报告](../../../../../examples/triton/results/autotuning/report.json)包含每次调用的新 benchmark 数、键、候选资源、实测时间、错误覆盖反例与状态探针；[说明](../../../../../examples/triton/autotuning/README.md)列出产物。

1. 先预测去掉 M 后，`fewer_rows` 是否重新测量、是否仍会计算新输入。再运行 `--omit-m --out .../runs/omit-m` 核对候选数和输出。
2. 给三项 warp 候选加入 2 warp。先检查其正确性与 PTX 归约路径，再比较六轮时间，说明它改变了哪类通信或局部工作。
3. 上层希望 `accumulate` 每次返回独立的八个 1 之和。修改正常调用前的初值准备，验证首次搜索和缓存命中都返回 8；保留候选计时期间的状态隔离。

## 7. 版本与测量范围

固定 Triton 3.8.0、RTX 4060 Laptop，主搜索使用 CUDA Graph 设备计时。为检查候选语义，搜索前已逐个编译和执行，报告中的搜索计时用于比较候选，未测冷启动编译总时延。六轮复测复用同一输入/输出。

状态探针使用固定三次 CUDA event 计时，关注真实 hook 的执行效果；磁盘缓存部分核对源码，未做跨进程性能测试。保存的最优配置对应当前候选集合、任务与设备，后续设备或工作负载改变时应重新评价。
