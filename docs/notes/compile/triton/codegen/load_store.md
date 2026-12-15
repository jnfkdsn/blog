---
order: 20
title: 全局访存的向量化与指令选择
---

# 全局访存的向量化与指令选择

上一章已经把块值分解为每线程的几个局部值。现在还要回答：**这些值通过几条指令从内存取得？每条指令访问哪些地址，哪些线程真正执行它？**

一条 `tt.load` 提供指针块、可选的 mask 和无效位置的替代值 `other`。NVIDIA 的 Load/Store lowering 将它们拆成线程局部值，再依据地址连续性、对齐和 mask，把几个相邻元素组织成一次访问。布局规定值的位置，分析提供安全依据，lowering 生成具体指令。

向量化减少发出的访存指令及其地址、谓词操作数。收益还取决于整个 warp 访问哪些地址、缓存命中和硬件瓶颈。本节先推演宽度选择，再追踪谓词与数据打包，最后用真实 kernel 检查结果和耗时。

## 1. 向量访问的三个条件

以四个 FP32 为一组进行加载时，指令访问连续的 16 字节。要把四个标量访问合在一起，需要同时满足：

1. 四个值属于当前线程，地址在内存中连续。
2. 这一组的起始地址满足 16 字节对齐。
3. 四个元素能共用一个“执行或跳过”的谓词。

第三条来自 mask。例如 `[true,true,false,false]` 可以分成两个二元素组：第一组读取，第二组跳过。用一个四元素向量指令访问时，整个向量只有一个谓词，无法仅关闭后两个位置。PTX 要求地址按指令访问的总字节数自然对齐。[PTX 地址约定](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands)

Triton 3.8.0 的这条普通 NVIDIA 访存路径将单组宽度上限设为 128 位。最终的元素数可按下面的约束理解：

```text
地址与布局允许的连续元素数
        ↓ 与 128 / 元素位宽 取较小值
初始 vec
        ↓ 与 mask 的相同值分组大小取较小值
最终 vec
```

`vec` 的单位是**逻辑元素数**。后面组织 PTX 时，还会按寄存器字宽重新打包。

## 2. 从真实 TTGIR 推出访问宽度

### 2.1 复制输入与尾部填充值

实验中每个 CTA 处理 128 个 FP32，采用一个 warp、每线程连续四个元素的布局。输入 X 有 N 个有效元素；输出 Y 分配到完整 tile 的长度。有效位置复制 X，尾部位置写入 -7：

```text
Y[i] = X[i]，i < N
Y[i] = -7，N ≤ i < ceil(N/128)*128
```

因此 load 使用 mask，store 写满已分配的输出 tile。完整输入 [wide.mlir](../../../../../examples/triton/load_store/wide.mlir) 为：

```mlir
#layout = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func public @copy(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 4 : i32}) {
    %pid = tt.get_program_id x : i32
    %block = arith.constant 128 : i32
    %start = arith.muli %pid, %block : i32
    %startv = tt.splat %start : i32 -> tensor<128xi32, #layout>
    %range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #layout>
    %i = arith.addi %startv, %range : tensor<128xi32, #layout>
    %nv = tt.splat %n : i32 -> tensor<128xi32, #layout>
    %mask = arith.cmpi slt, %i, %nv : tensor<128xi32, #layout>
    %xb = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %xp = tt.addptr %xb, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %other = arith.constant dense<-7.0> : tensor<128xf32, #layout>
    %v = tt.load %xp, %mask, %other : tensor<128x!tt.ptr<f32>, #layout>
    %yb = tt.splat %y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %yp = tt.addptr %yb, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    tt.store %yp, %v : tensor<128x!tt.ptr<f32>, #layout>
    tt.return
  }
}
```

lane ℓ 的四个全局下标为 `128*pid + 4ℓ + r`，r 为 0..3。`%x` 的属性提供基地址的字节对齐；`%n` 的属性提供整数 N 可被 4 整除的事实。这些是调用必须满足的前提。

### 2.2 原始分析事实怎样结合布局

原生 AxisInfo 输出显示：

| 值 | contiguity | divisibility | constancy |
|---|---:|---:|---:|
| `%i` | 128 | 128 | 1 |
| `%xp` | 128 | 16 | 1 |
| `%mask` | 1 | 1 | 4 |

`%xp` 在逻辑维度上连续，但单线程只持有四个连续地址。地址 divisibility=16 字节，除以 FP32 的 4 字节，保证每组可按四元素对齐。[`getAlignment` 与 `getContiguity`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L1384) 将这些事实合在一起：

```text
指针分析连续组 = 128 个元素
起点对齐允许   = 16 / 4 = 4 个元素
布局连续组     = 4 个元素/线程
getContiguity  = min(128, 4, 4) = 4
```

这里的 `getContiguity` 是访存接口所需的综合结果，包含布局与对齐约束。源文件中的关键收紧是：

```cpp
auto uniqueContigPerThread = gpu::getContigPerThread(tensorTy);
assert(order[0] < uniqueContigPerThread.size() &&
       "Unexpected uniqueContigPerThread size");
unsigned contiguity = uniqueContigPerThread[order[0]];
LDBG("getContiguity uniqueContigPerThread = " << contiguity);
contiguity = std::min(align, contiguity);
```

接着 [`getVectorSize`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L96) 对照元素位宽：

```cpp
return std::min<unsigned>(128 / pointeeBitWidth, contiguity);
```

本例 `min(128/32,4)=4`。`getMaskAlignment` 查询 mask 在布局主维度上的 constancy，本例也为 4，最终仍采用四元素一组。

### 2.3 只改变一项事实

保持复制过程和 FP32 布局相同，四份输入只改变参数上的已知事实：

| 输入 | X 对齐 | N 的整除事实 | 地址允许的 vec | mask 分组 | 最终 load |
|---|---:|---:|---:|---:|---|
| `wide` | 16 字节 | 4 | 4 | 4 | 1 条 `v4.b32` |
| `mask2` | 16 字节 | 2 | 4 | 2 | 2 条 `v2.b32` |
| `mask1` | 16 字节 | 1 | 4 | 1 | 4 条 `b32` |
| `address1` | 4 字节 | 4 | 1 | 4 | 4 条 `b32` |

最后两组都产生标量加载，但原因不同。真实 lowering 诊断分别打印：

```text
mask1:    vec = 1 origin vec = 4 numElems = 4 mask is 1
address1: vec = 1 origin vec = 1 numElems = 4 mask is 4
```

`origin vec` 是 mask 收紧前的结果。第一组有足够的地址依据，却需要逐元素谓词；第二组 mask 可以共用，地址对齐依据却只允许标量。

改变的是编译器收到的承诺。比如运行时 N 恰好为 128，`mask1` 仍采用对任意合法 N 都成立的标量程序；它没有为这一次恰好对齐的值重新生成指令。

## 3. 从局部操作数到谓词加载

### 3.1 保留分析对象，取出目标值

[`LoadOpConversion::matchAndRewrite`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L127) 先保留原始 `ptr/mask/other` 供查询分析，再取得 adaptor 的 LLVM 值：

```cpp
Value llPtr = adaptor.getPtr();
Value llMask = adaptor.getMask();
Value llOther = adaptor.getOther();
```

上一章的拆包机制在这里继续使用。`ptrElems`、`maskElems` 和 `otherElems` 分别表示当前线程各槽位的地址、有效性与替代值。循环按 `vec` 走一组：

```cpp
for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
```

每组只需首地址，后续地址由向量指令隐含递增。组谓词取首元素的 mask：

```cpp
Value pred = mask ? maskElems[vecStart] : Value{};
```

这一选择依靠前面完成的 mask 分组证明：组内各位置的有效性相同。

### 3.2 N=126 时，一条 load 如何变成两组

在 `mask2` 版本中取 N=126。CTA 0 的 lane 31 持有下标 `[124,125,126,127]`：

| 分组 | 地址 | 谓词 | 结果 |
|---|---|---|---|
| 第一组 | X[124]、X[125] | true | 读取两个元素 |
| 第二组 | X[126]、X[127] | false | 两个 -7 |

真实 PTX 为：

```ptx
mov.u32 %r2, %r1;
mov.u32 %r3, %r1;
@%p1 ld.global.v2.b32 { %r2, %r3 }, [ %rd1 + 0 ];
mov.u32 %r4, %r1;
mov.u32 %r5, %r1;
@%p2 ld.global.v2.b32 { %r4, %r5 }, [ %rd2 + 0 ];
```

摘录去掉了调试位置行。`%r1` 保存 FP32 -7 的位模式；每组先用它初始化输出寄存器。谓词为真时 load 用实际输入覆盖这些值；谓词为假时保留初值，所以这两个越界位置不会被读取。

结果的四个槽位仍然存在，只是其中两个来自 `other`。后面的 store 处理完整的输出 tile：

```ptx
st.global.v4.b32 [ %rd3 + 0 ], { %r2, %r3, %r4, %r5 };
```

load 用两条 `v2`，store 用一条 `v4`，因为输出空间完整、store 没有尾部 mask。**各次访存根据自己的地址和谓词独立选择宽度。**

## 4. 元素数、PTX 字宽与输出写入

### 4.1 八个 FP16 为什么也是 v4.b32

再将数据改为 FP16，每线程连续八个元素、每 CTA 256 个元素，基地址仍按 16 字节对齐，N 为 8 的倍数。此时 `vec=8`，总数据仍为 128 位。

[`LoadStoreOpToLLVM.cpp`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L218) 根据总宽度组织 PTX 的字：

```cpp
const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
const size_t totalWidth = valueElemNBits * vec;
const size_t width = std::min(totalWidth, maxWordWidth);
const size_t nWords = std::max<size_t>(1, totalWidth / width);
const size_t wordNElems = width / valueElemNBits;
```

FP16 本例依次得到 `maxWordWidth=32`、`totalWidth=128`、`width=32`、`nWords=4`、`wordNElems=2`。所以实际指令仍是：

```ptx
@%p1 ld.global.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ];
```

`v4` 表示四个 32 位字，每个字容纳两个 FP16。lowering 将读取的字拆为八个逻辑元素，交给后续块计算。FP32 的 `vec=4` 和 FP16 的 `vec=8`，可以采用相同的 PTX 访问形状。

### 4.2 store 还要选择实际写入者

store 将局部元素打包成 PTX 输入字，宽度也受地址和 mask 约束。它还需要处理布局副本：多个线程可能持有同一逻辑位置，写回时选择其中的代表线程。

将 tile 缩为 16 个元素、采用 `sizePerThread=[1]` 和一个 warp，就得到 `i=lane%16` 的分配。lane 0 与 lane 16 都持有位置 0。原生 [replicated.mlir](../../../../../examples/triton/load_store/replicated.mlir) 的 lowering 在 store 上生成了额外谓词，只让前 16 个 lane 写出。

对应源码取得布局的自由位，再生成线程谓词：

```cpp
auto freeVarMasks = getFreeVariableMasks(ptr.getType());
if (op.getIgnoreCta())
  freeVarMasks[str_attr("block")] = 0;
Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                     loc, targetInfo);
uint32_t regMask = freeVarMasks[str_attr("reg")];
```

`regMask` 还用于跳过当前线程内重复表示的写入。若原 store 自带 mask，它会与 `threadPred` 合并。这样，布局中的冗余表示可以供线程计算使用，实际输出由选定的线程与槽位完成。

## 5. 指令变化与实际收益

### 5.1 warp 合并与线程内向量化

当 lane ℓ 读取 `base+ℓ` 时，一轮 warp 标量访问覆盖相邻的 128 字节。当 lane ℓ 读取 `base+4ℓ` 开始的四个 FP32 时，一轮 warp 向量访问覆盖 512 字节。比较相同数据量，需要把前一种方案的四轮标量访问计入。

还有一种情况：线程持有连续四个值，却分别发出四条标量 load。每条指令中相邻 lane 的地址间隔 16 字节，四轮合起来才覆盖完整数据。事务利用与缓存复用会影响这类访问的成本。

因此优化分析应连接三个层次：

- 每线程发出多少条指令，有多少地址和谓词计算。
- 一次 warp 指令访问哪些地址，覆盖哪些内存区间。
- 请求命中哪些缓存，最终有多少数据从设备显存取得。

第一层可以从生成代码直接检查；后两层需要结合访问模式和硬件计数器。

### 5.2 同一份数据的 GPU 对照

在 RTX 4060 Laptop GPU 上，四个 FP32 版本均复制 `16×1024×1024` 个元素，输入、输出各 64 MiB，使用相同的实际缓冲区。先完成数值检查与预热，再轮换执行顺序测八轮，每轮 30 次 kernel，CUDA events 计时。编译和分配在计时前完成。

| 版本 | 每线程 load | 八轮耗时中位数 | 有用数据速率 |
|---|---|---:|---:|
| wide | 1 × v4 | 0.622 ms | 215.7 GB/s |
| mask2 | 2 × v2 | 0.614 ms | 218.5 GB/s |
| mask1 | 4 × 标量，独立谓词 | 0.612 ms | 219.3 GB/s |
| address1 | 4 × 标量，共用谓词 | 0.597 ms | 224.8 GB/s |

原始每轮数据保存在 [gpu.json](../../../../../examples/triton/results/load_store/gpu.json)。本组测量中向量化减少了指令，耗时却处于接近的范围；单轮波动也明显。完整程序还包含大量 CTA 的调度、地址计算和存储，进一步解释瓶颈需要 profiler 数据。这里没有把细小的排名差异归因到某一条指令。

有用数据速率使用相同分子 `64 MiB 读取 + 64 MiB 写入`，比较完成相同复制工作所需的时间。它描述有效工作速率，硬件实际显存流量由缓存和事务行为决定。

## 6. 源码与局部修改

原生 [observe.py](../../../../../examples/triton/load_store/observe.py) 同时保存 AxisInfo、LLVM dialect lowering 和离线 LLVM/PTX。从 blog 根目录运行：

```bash
python examples/triton/load_store/observe.py
```

在匹配的 sm_89 GPU 环境中添加 `--gpu`，执行尾部数值检查与交替计时。输出在 `examples/triton/runs/load_store/`。输入、命令和哈希随 `report.json` 保存；参考产物已放在正文链接中。

源码阅读沿一条链进行：`ModuleAxisInfoAnalysis::getContiguity` 合并地址和布局依据，`getVectorSize` 设置元素上限，`LoadOpConversion` 用 mask 收紧，循环按 `vec` 组织 PTX，最后恢复逻辑元素。

两个局部修改共用入口 `observe.py --input 修改后的.mlir --output examples/triton/runs/load_store/variant`：

1. 复制 `mask1.mlir`，给 store 也传入 `%mask`。预测 load 与 store 各有几条指令；GPU 检查时让输出初值为 91，检查尾部仍保持 91。原脚本的设备检查针对“写满 tile、尾部为 -7”，需要相应修改期望值。
2. 复制 `wide.mlir`，将 X 对齐改为 8 字节，保留 N 为 4 的倍数。预测访问宽度，再与 `mask2` 比较谓词数量：两组都可能产生 `v2`，收窄原因和谓词复用是否相同？

真实 C++ 的局部宽度修改集中在 [T2](../guides/local_changes.md#t2-native)。修改必须保留地址和 mask 的安全约束，用相同输入同时检查应收窄与本来就只能标量访问的情况。

## 7. 版本与验证范围

固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`，原生工具和 Python 扩展对应这一版本；离线目标 sm_89。五组主例取得真实 AxisInfo、LLVM 和 PTX；GPU 对每组五种长度检查有效数据、`other` 和输出保护区，共 25 组通过。16 元素副本案例单独检查原生线程谓词。

正文讨论普通全局 load/store。原子操作、异步复制和描述符访问各有自己的完成与同步协议。性能数字对应这次设备与测量条件；未经硬件计数器测量的事务数和显存流量没有作为实测结论。
