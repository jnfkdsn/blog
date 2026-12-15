---
order: 30
title: 缓存策略与访问局部性
---

# 缓存策略与访问局部性

访存指令已经确定地址、宽度和有效范围后，还有一个性能问题：**读取的数据经过哪些缓存，哪些数据值得多保留一段时间？**

缓存策略为硬件提供这类访问提示。连续访问改善一次请求对内存事务的利用，缓存复用则减少同一数据再次向更下层存储请求的次数。前者看地址排列，后者还要看访问顺序和时间间隔。因此选择策略之前，需要先找到数据在程序里怎样被重复使用。

本节把这一关系接到 Triton 的 load 属性和真实 PTX，再比较同一复制程序在两种工作集上的表现。

## 1. 数据复用、缓存容量与替换

### 1.1 一次请求经过哪些层次

以 NVIDIA GPU 的普通全局读取为例，SM 附近的 L1 缓存服务局部请求，L2 为多个 SM 提供共享的缓存层；需要的数据在缓存中没有命中时，请求继续到设备显存。一次重复读取能从哪一层取得数据，取决于之前留下了什么。

可以把两次访问之间的工作分为三个问题：

| 问题 | 对缓存复用的影响 |
|---|---|
| 第二次访问是否需要同一地址 | 确定是否存在复用机会 |
| 两次访问之间用了多少其他数据 | 影响原数据是否已被替换 |
| 两次访问由哪些 SM 执行 | 影响能否使用同一份 L1 内容；L2 提供更广的共享范围 |

工作集是相关时间区间内程序需要的数据。复用距离关注两次使用之间又访问了多少其他数据。二者一起解释为什么“某块数据很小”还不足以决定它是否命中缓存。

### 1.2 访问顺序能创造更好的复用

矩阵乘法的两个输出 tile，如果拥有相同的 M 范围、不同的 N 范围，会使用相同的 A tile 和不同的 B tile。让这些任务在时间上靠近，A 的再次读取更有机会命中缓存。若中间穿插大量其他工作，这份 A 可能已经被替换。

这里可以采取两类措施：调整 program 到输出块的映射，缩短相关数据的复用距离；或者给访问附加缓存保留、替换倾向。前一类改变访问序列，后一类影响缓存管理。同一优化问题经常需要两者配合，任务顺序在[工作分配](../scheduling/work_distribution.md)继续展开。

对于只扫描一次的大数组，当前读取的数据通常很快就不再需要。若同一个计算还依赖一份反复读取的热点表，流式输入与热点表会竞争缓存空间。此时才有理由提出“让流式输入较早被替换”的策略假设。

## 2. Triton 如何表达缓存策略

### 2.1 缓存层级与淘汰偏好

`tl.load` 的 `cache_modifier` 选择访存策略，`eviction_policy` 表达替换倾向。NVIDIA 的常见读取选项为：

| 选项 | 意图 | 需要考察的访问关系 |
|---|---|---|
| `.ca` | 允许在包括 L1、L2 的缓存层级保留数据 | 同一 SM 或其他 SM 是否很快再次使用 |
| `.cg` | 使用全局级缓存，绕过 L1 | 是否希望减少流式数据对 L1 的占用 |
| `.cs` | 流式访问，给予较早替换的倾向 | 数据是否主要只用一次 |
| `evict_last` | 给所访问数据较晚替换的倾向 | 这份数据后面是否还有短距离复用 |
| `evict_first` | 给所访问数据较早替换的倾向 | 保留它是否会挤占其他热点数据 |

缓存修饰符是性能提示，缓存一致性和线程同步由相应的内存语义处理。[PTX 缓存操作符与替换策略](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#cache-operators)

这些选项有不同的作用位置。cache modifier 主要选择访问策略，eviction policy 表达保留优先级；具体组合还需要目标指令支持。写操作也有自己的 `.wb/.cg/.cs/.wt` 选项，按 store 的契约解释。

### 2.2 从 DSL 字符串到 IR 属性

例如读取一个已有地址块时，可以写：

```python
value = tl.load(ptrs, mask=valid, other=-7.0, cache_modifier=".cg")
```

[语义层](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L922)将字符串转成枚举。关键分支是：

```python
if cache_modifier == ".ca":
    cache = ir.CACHE_MODIFIER.CA
elif cache_modifier == ".cg":
    cache = ir.CACHE_MODIFIER.CG
```

枚举随 load 写入 IR。配套实验直接从可编辑的 TTGIR 开始，`cg.mlir` 中的实际操作为：

```mlir
%v = tt.load %xp, %mask, %other cacheModifier = cg : tensor<128x!tt.ptr<f32>, #layout>
```

它与上一章的复制程序使用相同地址、布局、mask 和 -7 填充值，只多了属性。这样可以单独观察缓存策略的传递。

## 3. 属性怎样进入目标指令

### 3.1 普通 cache modifier

[`LoadOpConversion`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L291)生成 PTX 时，根据 load 属性追加修饰符：

```cpp
.o("ca", op.getCache() == triton::CacheModifier::CA)
.o("cg", op.getCache() == triton::CacheModifier::CG)
.o("cs", op.getCache() == triton::CacheModifier::CS)
.o("cv", op.getCache() == triton::CacheModifier::CV)
```

本组三个配置得到的真实指令分别是：

```ptx
@%p1 ld.global.ca.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ];
```

```ptx
@%p1 ld.global.cg.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ];
```

```ptx
@%p1 ld.global.cs.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ];
```

四个输出字、地址和谓词均保持，只改变缓存修饰符。可以先通过这份产物确认“实验确实改到了目标指令”，再讨论计时。

### 3.2 淘汰策略还可能生成策略值

第四个配置只设置 `evictionPolicy = evict_last`。固定版本的 NVIDIA lowering 还会为支持的目标生成一个 L2 策略值，核心条件在 [`createCachePolicy`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L51)：

```cpp
const bool hasL2EvictPolicy =
    opEvict == triton::EvictionPolicy::EVICT_FIRST ||
    opEvict == triton::EvictionPolicy::EVICT_LAST;
Value policyRet;

const bool hardwareSupport = computeCapability >= 80;

if (hasL2EvictPolicy && hardwareSupport) {
```

sm_89 满足此条件，实际 PTX 包含：

```ptx
createpolicy.fractional.L2::evict_last.b64 %rd2, 1.0;
```

load 附带 L1 替换提示，并通过额外操作数传入 L2 策略：

```ptx
@%p1 ld.global.L1::evict_last.L2::cache_hint.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ], %rd2;
```

因此这一配置除了改变 load 的标记，还引入了策略值的构造与传递。对短 kernel 做比较时，相关指令成本也在执行时间里。保留优先级是否值得，取决于后来究竟减少了多少次缺失。

## 4. 如何设计缓存实验

### 4.1 先写清复用假设

考虑一份 256 KiB 热点表，间隔两次查表之间还要扫描 8 MiB 数据。可以提出两种不同的修改：

- 将相关查询集中执行，缩短两次查表之间的扫描距离。
- 给热点读取设置保留倾向，给一次性扫描设置流式倾向。

前一种修改需要观察新的任务顺序；后一种修改要确认策略进入指令。若热点表本来就始终命中，额外提示可能带来很小收益；若并发工作集远超缓存容量，也要考虑更改算法分块和复用方式。

这份容量示例只用于形成假设。真正验证要指定设备、并发访问、数据大小，以及每轮是使用同一数据还是轮换新的缓冲区。

### 4.2 两种工作集的实际对照

配套实验保持上一章的复制算法，每个配置处理相同数据。RTX 4060 Laptop GPU 上分别测试 1 MiB 和 64 MiB 输入，输出等大；预热后重复使用同一对缓冲区。每种大小轮换配置顺序测八轮，每轮 30 次调用，原始记录见 [gpu.json](../../../../../examples/triton/results/cache_policy/gpu.json)。

| 读取策略 | 1 MiB 输入，中位数 | 64 MiB 输入，中位数 |
|---|---:|---:|
| `.ca` | 19.24 μs | 0.604 ms |
| `.cg` | 19.43 μs | 0.605 ms |
| `.cs` | 19.08 μs | 0.600 ms |
| `evict_last` | 19.71 μs | 0.598 ms |

八组数值对照全部通过。四个配置的耗时接近；小工作集的单轮波动较大，计时区间也可能包含主机连续提交尚未填满设备队列时的空隙。这份结果适合确认实验方法与指令变化，尚不足以给某个策略排序。

进一步解释缓存收益，需要检查 L1/L2 命中与下层流量，或设计更明确的热点复用输入。对这份顺序复制，只能确认当前条件下没有观察到明显的策略收益。

### 4.3 有效速率与实际存储流量

复制 N 个 FP32 的有用工作是读取 `4N` 字节、写入 `4N` 字节。用 `8N/耗时` 衡量完成复制工作的速率，可以比较同一任务的实现。

若读取命中 L2，相应数据没有再次经过设备显存；输出写回也受缓存行为影响。要报告显存带宽利用率，应使用相应层级的硬件流量与时间。实验中的逻辑数据量则适合回答“完成这份工作用了多久”。

## 5. 观察与任务

从 blog 根目录、固定 Triton 3.8.0 环境运行：

```bash
python examples/triton/cache_policy/observe.py
```

[观察脚本](../../../../../examples/triton/cache_policy/observe.py)复用上一章的原生编译入口，保存四份输入的 AxisInfo、LLVM/PTX 和配置记录。添加 `--gpu` 执行上述两种工作集的数值与计时对照，默认输出到 `examples/triton/runs/cache_policy/`。

1. 对照 `ca`、`cg`、`cs` 三份 PTX，确认访问宽度和 store 保持相同。再看 `last`，找出额外的策略值，说明它由哪条指令使用。
2. 为“反复查小表并扫描大数组”写出一个修改顺序的方案和一个修改缓存策略的方案。分别列出预期改变的指令或访问序列，以及需要观察的缓存层级；先选择一项做对照。

## 6. 目标约束与验证范围

源码固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`，四组有效配置均通过 sm_89 离线编译和真实设备数值检查。当前实验没有采集缓存硬件计数器，也没有构造每轮强制冷缓存。

试验中同时指定 `.ca` 与 `evict_last`，当前 ptxas 拒绝了该组合，诊断为 `Modifier '.evict_last' cannot be combined with modifier '.ca'`。因此第四组使用单独的淘汰策略。属性被前端接受之后，还要满足目标指令组合的要求。

`volatile`、原子内存序和缓存策略有各自的契约；跨线程数据交接的可见性与先后关系需要按[内存模型](./memory_model.md)处理。`.cv` 还涉及 system-memory 地址的特殊读取行为，使用时应查目标契约，避免套用普通设备数组的直觉。
