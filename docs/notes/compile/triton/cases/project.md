---
order: 40
title: 综合项目：布局与通信优化的完整评估
---

# 综合项目：布局与通信优化的完整评估

布局优化要同时考虑访存和线程间交换。输入沿行连续、输出沿列连续时，两端最合适的线程分工可能不同。编译器可以在中间交换数据，让两端分别使用连续访问；也可以统一分工，省去交换，让其中一端承担较差的访问方式。

这个项目研究这项选择。工程已经准备固定 TTGIR、两个对照方案、目标代码生成和数值/计时入口。你需要从真实产物解释成本，提出一个局部选择规则，在隔离源码中实现，再用新二进制检验它。结果可以是一项有适用范围的改进，也可以是对某种看似合理的策略作出有证据的否定。

前置是 [Coalesce](../analysis/coalescing.md)、[布局转换](../layouts/conversions.md)和[布局传播](../analysis/layout_propagation.md)。T1–T3提供局部 C++ 修改经验；完整项目把修改接到设备验证和评估。

## 1. 固定算法与实验边界

输入由若干互不重叠的 `32×32` FP32 tile 组成，每个 program 负责一个 tile。设 tile 编号为 `p`，行列为 `i,j`：

```text
Y[p,i,j] = X[p,j,i]，当 j < valid_cols
Y[p,i,j] = 0，      当 j >= valid_cols
```

输入和输出均按各自的行主序存储，基址16字节对齐；`valid_cols` 是运行时整数。逻辑输出始终有1024个元素，mask只控制读取，未读取的位置通过 `other=0` 写出。这里的转置发生在每个tile内部。

[完整输入](../../../../../examples/triton/layout_project/input.mlir)在 Coalesce 样章上增加了 program 偏移：

```mlir
%pid = tt.get_program_id x : i32
%tile_size = arith.constant 1024 : i32
%tile_offset = arith.muli %pid, %tile_size : i32
%src_tile = tt.addptr %src, %tile_offset : !tt.ptr<f32>, i32
%dst_tile = tt.addptr %dst, %tile_offset : !tt.ptr<f32>, i32
```

tile 内读取偏移为 `i+32*j`，写出偏移为 `32*i+j`。初始布局把相邻 lane 放在相邻的 `j` 上：写出地址连续，读取地址相隔32个 FP32 元素。Coalesce 根据两个指针块各自的地址事实重新选择分工。

输入采用 TTGIR，使实验从同一份布局输入开始。编译过程固定为：

```text
input.mlir
  → 指定 triton-opt 的布局 Pass
  → cleaned.mlir / kernel.ttgir
  → 安装包的 LLVM lowering 和目标工具链
  → cubin
  → 同一输入上的数值与时间对照
```

候选工具产生的 TTGIR 会直接进入后续 lowering，原布局 Pass 不会在这里重新执行。因此，修改 `CoalesceUtils.cpp` 后，新工具的布局决定确实会进入被测 kernel。

## 2. 先解释已经存在的取舍

观察脚本提供两种方案。`baseline` 执行 Coalesce 和 RemoveLayoutConversions；`without_coalesce` 跳过 Coalesce，再执行相同的布局清理。这是一项受控对照：算法和初始 IR 相同，改变是否重新安排访存布局。

实际编译结果如下。指令条数是 PTX 中每个线程程序的静态出现次数：

| 项目 | baseline | without_coalesce |
|---|---:|---:|
| 清理后的 `convert_layout` | 1 | 0 |
| 每 CTA shared | 4096 B | 0 B |
| global load | 2条 `v4.b32` | 8条 `b32` |
| global store | 2条 `v4.b32` | 8条 `b32` |
| shared store / load | 各8条 | 0 |
| `bar.sync` | 1 | 0 |

两种方案都让每个线程处理8个 FP32 元素。baseline 在读入后交换元素持有者：先使输入访问连续，再使输出访问连续。它付出 shared 写、同步和读，换取两端合适的分工与向量指令。

跳过 Coalesce 保留初始分工，因而没有布局转换和 shared 开销，但各 lane 的输入访问仍然跨行。每线程向量宽度和 warp 的地址分布要分别观察：即便看见相同数量的标量指令，相邻 lane 可以形成连续事务，也可以散落在多个地址区域。

基线的关键目标指令来自[实际 PTX](../../../../../examples/triton/results/layout_project/baseline/kernel.ptx)：

```asm
@%p1 ld.global.v4.b32 { %r3, %r5, %r7, %r9 }, [ %rd1 + 0 ];
@%p2 ld.global.v4.b32 { %r11, %r13, %r15, %r17 }, [ %rd2 + 0 ];
```

对照方案的前两条读取来自[另一份 PTX](../../../../../examples/triton/results/layout_project/without_coalesce/kernel.ptx)：

```asm
@%p1 ld.global.b32 { %r2 }, [ %rd1 + 0 ];
@%p1 ld.global.b32 { %r3 }, [ %rd2 + 0 ];
```

因此，项目首先需要解释的是一项成本交换：减少中间通信会怎样改变两端访问。仅依据 `convert_layout` 的条数作选择，会漏掉这部分代价。

## 3. 从成本走到可修改的源码判断

[CoalescePass::runOnOperation](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp#L77)为每条 tensor-pointer 访存取得地址分析，并调用 `buildCoalescedEncoding` 选布局。这个函数的主要决定依次是：

1. 用连续性选择最快变化的维度 `order`。
2. 根据地址对齐、连续组和元素位宽取得 `perThread`。
3. 协调同切片、同方向的访存，再按每线程元素数量与写入约束收紧宽度。
4. 构造新 blocked layout，让后续改写转换指针、mask、other 和数据。

最终构造见 [CoalesceUtils.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp#L90)：

```cpp
SmallVector<unsigned> sizePerThread(refTensorType.getRank(), 1);
sizePerThread[order[0]] = perThread;
return BlockedEncodingAttr::get(op->getContext(), refTensorType.getShape(),
                                sizePerThread, order, numWarps,
                                threadsPerWarp, cgaLayout);
```

第一项局部实验可以改变 `sizePerThread` 的选择，例如仅对满足特定条件的二维 FP32 访问收窄每线程连续元素数，同时保留其余地址事实与安全上界。这样可以检验更细的分工是否改善转换成本，还是只增加访存指令。这里提出的是待测假设，收益需要由产物和测量决定。

修改前写清三个条件：什么输入采用新选择，什么输入保持原选择，哪个性质保证地址与逻辑元素对应不变。然后沿 `convertDistributedOpEncoding` 核对新布局怎样传播到指针、mask和结果。只修改数据的布局而遗漏mask，会让有效性条件落到错误的元素上。

第一轮将范围限定为单 CTA、普通 tensor-pointer load/store、已覆盖的二维 FP32 输入。描述符、原子、其他位宽与架构沿原规则处理；后续扩大范围时逐项补测试。

## 4. 准备候选并观察真实变化

从工作区根目录运行基线：

```bash
artifacts/venvs/inductor-gpu/bin/python   blog/examples/triton/layout_project/observe.py
```

脚本把前后 IR、LLVM、PTX、工具命令和二进制哈希写到 `blog/examples/triton/runs/layout_project/`。先比较两份 `cleaned.mlir`，再对应目标指令与 shared 大小。

用[项目入口](../../../../../examples/triton/layout_project/README.md)中的准备命令建立新的源码副本，按[构建指南](../guides/source_build.md)构建独立 `triton-opt`。工程未提供候选判断，修改由你完成。将候选工具交给同一观察器：

```bash
artifacts/venvs/inductor-gpu/bin/python   blog/examples/triton/layout_project/observe.py   --candidate-opt artifacts/builds/triton-layout-project/bin/triton-opt   --out blog/examples/triton/runs/layout-project-candidate
```

输出增加 `candidate` 一项。先找候选与基线的第一处不同：若 `coalesced.mlir` 已变而 `cleaned.mlir` 相同，说明后续清理收敛到了相同形式；若 TTGIR 不同而 PTX 相同，则继续核对 LLVM和目标优化怎样消除了区别。这些结果决定是否值得进入性能测量。

## 5. 数值、边界和性能分别回答什么

加 `--check` 后，检查器在 sm_89 上验证 `1、7、4096` 个tile与 `valid_cols=0、1、17、32` 的组合。输入值随位置变化，能够区分转置错位；输出末尾保留64个哨兵元素，检查额外写入；同时核对输入未被改写。当前两种方案共24组精确比较通过。

这些输入覆盖全mask、单列、部分列与满列。新规则涉及其他 shape、stride 或元素类型时，要扩展输入与独立参考计算。IR 验证器检查类型和结构；地址越界、mask位置或浮点结果需要对应的语义测试。

`--bench` 会先执行数值检查，再测4096个tile、满列访问，预热20次，六轮交替顺序，每轮30次调用。当前 RTX 4060 Laptop 的中位数为 0.0900 ms 与 0.1431 ms。这一组中，额外的 shared 交换换来了更短的执行时间。[逐轮记录](../../../../../examples/triton/results/layout_project/report.json)保留了原始数据。

逻辑工作量为读16 MiB、写16 MiB，可以除以时间报告有效带宽。相同buffer反复运行会受到缓存影响，这个分子表示算法数据量；要评价HBM事务或缓存命中，需要再采集对应硬件计数器。

比较候选时保留基线和候选的每轮时间、寄存器、spill、shared及目标指令。先解释趋势再决定是否接受，尤其要看短输入、尾部和其他访问方向是否退化。

## 6. 任务与交付

1. 对照两份 `cleaned.mlir`，标出load与store的布局，解释唯一转换交换了哪些逻辑元素。根据PTX列出省去的开销和增加的开销。
2. 提出一个有明确适用条件的局部布局选择，在隔离源码中实现。通过 `--candidate-opt` 生成产物，记录第一处改变和回退输入。
3. 执行数值和交替计时；再加入一组同方向读写或另一种mask方向的输入，检查假设是否仍成立。将有收益、无收益和退化情况都保留。

最终记录包括：问题与基线、源码判断、合法性说明、前后IR、数值范围、资源和时间、适用与回退条件。若收益不足以支持一条通用规则，可以保留为可复现研究记录，并说明成本分析缺少哪项信息。

### 实验范围

这里实际执行了基线与跳过Coalesce的对照，候选源码规则仍待学习者实现。单项Pass实验从固定TTGIR开始；真实应用中的布局还受前端、其他Pass和目标约束影响。后续把候选接入完整pipeline时，需要重新确认它能触发，并且后续阶段保留了预期变化。
