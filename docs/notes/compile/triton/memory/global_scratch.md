---
order: 40
title: 跨块结果与临时全局存储
---

# 跨块结果与临时全局存储

Split-K 将一个输出拆成多份部分结果，后续 kernel 再把它们合起来。这些值要离开生产它的 program，存储必须覆盖生产、交接和消费的全过程。

**临时全局存储需要同时约定地址、写入方式和生命期。** 算法可以显式传入部分结果数组；编译器也可以为目标实现申请内部 scratch。两条路径最终都使用 global 地址，但它们由谁分配、各 program 使用哪一段、何时可复用，需要沿各自协议追踪。

## 1. 两阶段归约中的显式部分结果

### 1.1 把长行分给多个 program

对 128×4096 的 FP32 矩阵按行求和。每个 program 处理一行中的 1024 项，第一阶段启动 128×4 个 program，写出 `partial[row,part]`：

```python
@triton.jit
def partial_sum(x,p,ROWS:tl.constexpr,COLS:tl.constexpr,PARTS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);part=tl.program_id(1)
    j=part*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(x+row*COLS+j,j<COLS,other=0)
    total=tl.sum(v,0)
    tl.store(p+row*PARTS+part,total)
```

第二阶段每行一个 program，读取四个部分结果并相加。`partial` 有 512 个 FP32，占 2048 B；中间结果多出一次写和一次读，合计 4096 B 逻辑访问，还增加一次 kernel 启动。

这种分工把单行内部的串行/局部归约，换成更多独立 program 和一次全局交接。行数少、每行很长时更可能从并行度中获益；行数已经足够多时，要特别评估新增启动和部分数组的成本。

### 1.2 覆盖写决定初始化需求

每个 `(row,part)` 都由唯一 program 写一次，后一个 kernel 只在第一阶段结束后读取，所以宿主可以直接准备未初始化空间。尾部 program 对有效元素求和；完全空段写零。

若算法改为多个 program 原子累加到同一元素，该元素就需要正确初值。决定是否清零的是写协议，而临时数组本身只提供空间。

实验实际运行 128×4096、3×2051、1×1、2×0 四种形状。非整除长度由 mask 处理；零列采用一段空归约，结果为零。两阶段 kernel 的编译元数据均为 `global_scratch_size=0`：这里的 partial 由宿主显式分配并作为普通参数传入。

### 1.3 Kernel 边界建立交接

```text
宿主准备 partial 和 output
  ↓ 同一 stream
第一阶段：每段写一个 partial
  ↓ 第一阶段完成后
第二阶段：读 partial，写 output
  ↓ 最后一次使用完成
partial 可复用
```

同一有序 stream 保证第二个 kernel 的读取发生在第一个 kernel 的写入完成后。跨 stream 执行时，应先记录生产完成事件，再让消费者等待。Python 的调用返回只表示已提交工作，空间仍要覆盖设备上的实际使用。

## 2. 编译器内部怎样申请 scratch

### 2.1 请求出现在 IR 中

编译器内部实现也可能需要 global 临时区。例如固定版本的 [TMA descriptor lowering](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonNvidiaGPU/Transforms/TMALowering.cpp#L172)为设备端构造的 descriptor 创建 `GlobalScratchAllocOp`；流水中的 descriptor 还可能需要多个槽。使用该实现的 kernel 随后得到空间大小和对齐元数据。

先用一份小 IR 观察这条机制。[完整输入](../../../../../examples/triton/global_scratch/input.ttgir)中有两个请求：

```mlir
    %a = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 100 : i32} : !tt.ptr<i32>
    %b = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 80 : i32} : !tt.ptr<i32>
```

`nbytes` 是该申请的字节数，`alignment` 约束起始地址。返回值是可供后续访存使用的指针。这个操作声明所需区域，真正的设备空间由启动侧准备。

为观察实际地址，每个 CTA 向 a/b 的首个 i32 分别写 `linear_id+10` 和 `linear_id+100`，再读取求和。两次写之后有：

```mlir
    ttg.barrier global_read|global_write
```

它为 CTA 内线程建立全局写读交接。探针还使用 volatile load 保留实际读取，最终只把和写入对应输出。

### 2.2 分配 Pass 按请求顺序安排偏移

[`assignOffset`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/GlobalScratchMemoryAllocation.cpp#L24)的关键代码是：

```cpp
  memInfo.offset = roundUp(memInfo.offset, align);
  op->setAttr(offsetAttrName, builder.getI32IntegerAttr(memInfo.offset));
  memInfo.offset += nbytes;
  memInfo.largestAlignment = std::max(memInfo.largestAlignment, align);
```

第一次申请从 offset=0 开始，占 `[0,100)`；第二次先把 100 向上对齐到 128，占 `[128,208)`。最后把函数总量按最大对齐 64 取整，得到 256 B。

| 区间 | 用途 |
|---|---|
| `[0,100)` | a |
| `[100,128)` | 对齐空隙 |
| `[128,208)` | b |
| `[208,256)` | 总大小的尾部对齐 |

原生 Pass 的[实际输出](../../../../../examples/triton/results/global_scratch/allocated.mlir)为：

```mlir
    %0 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 100 : i32, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i32>
    %1 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 80 : i32, ttg.global_scratch_memory_offset = 128 : i32} : !tt.ptr<i32>
```

module 同时得到 `ttg.global_scratch_memory_size=256` 和 `alignment=64`。NVIDIA 转换到 LLVM 的入口在发现 scratch 申请时会执行这项分配，再转换各个操作。

### 2.3 函数调用也消耗一段区域

分配器先递归计算被调用函数的需求，再把每个调用视为调用者中的一个请求。

[第二份原生输入](../../../../../examples/triton/global_scratch/calls.mlir)中，helper 申请 100 B/64 对齐，总量为 128 B。caller 先申请 80 B，再顺序调用 helper 两次。[实际分配结果](../../../../../examples/triton/results/global_scratch/calls_allocated.mlir)是：

| 请求 | caller 中的 offset | 占用 |
|---|---:|---:|
| caller 自己的区域 | 0 | 80 B |
| 第一次 helper | 128 | 128 B |
| 第二次 helper | 256 | 128 B |
| caller 总量 | — | 384 B |

两次调用即使依次执行，也各自获得空间。这个实现按操作请求顺序累计，尚未利用生命期复用它们。它的优势是规则简单、调用关系容易组合；代价是部分生命周期互斥的区域仍计入总量。

## 3. 每个 CTA 怎样得到自己的地址

### 3.1 隐藏基址参数进入 LLVM 函数

原来的公开函数只有 out 参数。lowering 后的函数另有两个指针参数，分别用于 global scratch 和 profile scratch；本例使用前者，后者大小为零。

[`GlobalScratchAllocOpConversion`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/MemoryOpToLLVM.cpp#L72)读取分配好的 offset，调用 `getGlobalScratchPtr`，再用实际指针替换申请操作。这个转换把前面的静态空间规划变成地址计算。

### 3.2 网格坐标、CTA 区域和请求偏移

对 `num_ctas=1` 的三维网格，线性编号为：

$$
id=x+n_x(y+n_yz).
$$

若每 CTA 需求 S 字节、某请求偏移为 o，则：

$$
address=base+id\times S+o.
$$

[`getScratchPtrImpl`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/Utility.cpp#L1490)读取网格坐标，用 i64 形成线性编号，再把字节数乘进去。当前[实际 LLVM dialect](../../../../../examples/triton/results/global_scratch/lowered.mlir)的 a 地址包含：

```mlir
    %15 = llvm.mlir.constant(256 : i64) : i64
    %16 = llvm.mul %14, %15 : i64
    %17 = llvm.zext %0 : i32 to i64
    %18 = llvm.add %16, %17 : i64
    %19 = llvm.getelementptr %arg1[%18] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
```

`%14` 是线性 CTA 编号，`%0` 是 a 的零偏移，`%arg1` 是隐藏基址。GEP 的元素类型为 i8，因此偏移单位正好是字节。b 使用同一 CTA 起点再加 128。

例如网格 `(2,3,2)` 中 `(x,y,z)=(1,2,1)` 的 id=11，a 位于 `base+2816`，b 位于 `base+2944`。整个网格需要 `12×256=3072 B`。

这份 scratch 虽然放在 global 地址空间，默认地址协议却给各 CTA 不同的区域。算法要跨 CTA 共享 partial 时，需使用事先约定的共享索引和同步协议，前面显式数组正是这种安排。

## 4. 启动方分配空间并传入基址

### 4.1 编译元数据传到 allocator

后端将 module 的大小/对齐记录到 kernel 元数据。CUDA launcher 根据实际网格调用分配器：

```python
        def allocate_scratch(size, align, allocator):
            if size > 0:
                grid_size = gridX * gridY * gridZ
                alloc_size = grid_size * self.num_ctas * size
                alloc_fn = allocator.get()
                return alloc_fn(alloc_size, align, stream)
            return None
```

这段来自 [`driver.py`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/driver.py#L301)。单 CTA program 的总申请就是网格大小乘 S；多 CTA cluster 还计入 `num_ctas`。返回对象通过 `data_ptr()` 提供基址，通用 C 启动器把它放入隐藏参数。

固定版本默认 global allocator 会在确实需要空间时报告“未设置 allocator”。调用方可以用 `triton.set_allocator` 接入所用框架的分配器，接口为 `(size, alignment, stream) -> buffer`。实验先验证这个错误，再安装一个保留引用的 PyTorch 分配器。

### 4.2 直接检查分配和写入

实验分配带填充值的 byte tensor，选择满足 alignment 的子区间，并保留其宿主引用直到同步结束。实际捕获到：

| Launch grid | CTA 数 | 分配回调收到的 size | 对齐 |
|---|---:|---:|---:|
| `(1,1,1)` | 1 | 256 B | 64 B |
| `(3,1,1)` | 3 | 768 B | 64 B |
| `(2,3,2)` | 12 | 3072 B | 64 B |

设备执行后逐字节核对：每个 `id*S` 处是 `id+10`，每个 `id*S+128` 处是 `id+100`，其余字节仍为初始填充值；out 为 `2*id+110`，保护区保持。这样可以把 Pass 偏移、LLVM 地址式和实际设备写入对应起来。

## 5. 生命期、并发与复用

编译元数据和机器码可以被多次调用共享。每次有写入的临时空间必须根据执行关系安排：串行调用可在前次最后使用完成后复用；并发调用需要互不冲突的区域，或显式等待。

allocator 接收 stream，是为了让框架把空间生命期与异步使用关联起来。若只是返回临时对象，随后立刻把底层区域交给其他 stream 重用，就可能覆盖尚未执行的读写。正式运行时通常通过 stream 感知的分配器、保留对象或事件管理这些关系。

本例用最直观的方式保留所有分配，等待 GPU 完成后再检查和释放。两阶段归约的 partial 同样保持到第二阶段结束。调优重复运行有状态 kernel 时，还需要在每次候选测量前恢复相关初值；这部分会接到[自动调优](../tuning_runtime/autotuning.md)。

## 6. 观察与局部练习

从工作区根目录运行，`--check` 使用 GPU：

```bash
python blog/examples/triton/global_scratch/observe.py \
  --triton-opt artifacts/builds/triton-3.8.0-opt/bin/triton-opt --check
```

[报告](../../../../../examples/triton/results/global_scratch/report.json)保存元数据、分配回调和数值检查；[说明](../../../../../examples/triton/global_scratch/README.md)列出完整输入与产物。

1. 将两个请求的对齐都改为 256。先计算 a/b 偏移、每 CTA 总量以及 `(2,3,2)` 的总申请，再用 `--alignment 256 --out .../runs/scratch256` 核对。
2. 假设两次 helper 调用之间互不保留指向其内部 scratch 的值。如果要把它们复用同一区域，分配器还需要证明哪些生命期条件？当前 384 B 能减少到多少？
3. 将显式 partial 的覆盖写改成原子累加。说明初始化应在哪里执行，以及同一候选反复 benchmark 时需要恢复什么状态。

## 7. 验证范围

原生 Pass、LLVM/PTX 和 GPU 字节核对在 sm_89 上完成。函数调用例运行了分配 Pass；TMA 的 scratch 来源依据固定源码，未在本机执行 TMA。allocator 实验采用单一 stream 并显式保留引用，未测量异步分配器的复用性能。
