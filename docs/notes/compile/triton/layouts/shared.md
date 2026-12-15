---
order: 60
title: Shared 布局、Bank 与 Swizzle
---

# Shared 布局、Bank 与 Swizzle

分布式寄存器布局回答“哪个线程持有哪些元素”，shared 布局回答“这些元素存在哪个片上地址”。两者通过逻辑坐标相接：生产者找到自己持有的元素，把它写到 shared 中；消费者再按需要的逻辑位置读取，形成另一份线程分布。

Shared 布局要同时照顾这两端。连续写入容易形成向量指令，沿另一方向读取却可能集中访问少数 bank。Swizzle 调整的是元素的存储位置，目的是改善这些访问之间的配合。判断一种方案，需要把**线程持有关系、实际地址、bank 分布和指令宽度**连起来。

## 1. 分布式值与 shared 对象

考虑一个 `[32,32]` 的 FP32 块。生产者按行持有元素，消费者按列取得元素，中间使用 shared：

```text
生产者布局 P：线程位置 → 逻辑坐标
                  ↓ local_alloc / local_store
Shared 布局 S：存储偏移 ↔ 逻辑坐标
                  ↓ local_load
消费者布局 C：线程位置 → 逻辑坐标
```

P、S、C 描述同一个逻辑张量，但输入坐标不同。P/C 的输入是 warp、lane、局部槽，S 的输入是存储偏移。Lowering 用 S 的逆映射把逻辑坐标变成地址，因此得到：

```text
写地址 = S⁻¹(P(warp, lane, slot))
读地址 = S⁻¹(C(warp, lane, slot))
```

例如，为元素按 `32*i+j` 编号，逻辑 `(1,3)` 对应数值 35。下图中，生产者的 warp 0、lane 8、slot 3 把它写到元素偏移 39；消费者的 warp 3、lane 1、slot 0 从同一个偏移读到它。后面会推导这个 39。

![同一元素经过生产者布局、shared 地址和消费者布局](../images/shared-address-path.svg)

存储对象在 TTGIR 中使用 `!ttg.memdesc` 表示。它包含逻辑形状、元素类型、shared encoding、存储空间等信息；实际 shared 基地址和分配区间由后续分配与 lowering 落实。一个分布式 tensor 则是一组按布局持有的 SSA 值。

## 2. Bank 冲突来自一次访问的地址分布

对于这里使用的 NVIDIA GPU，shared memory 分成 32 个 bank，相邻 32 位字依次映射到相邻 bank。同一 warp 请求同一 bank 中的不同字时，需要分批服务；多个线程读取同一字可以广播。[CUDA 共享内存说明](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

先分析每个 lane 读取一个 FP32 的情形。元素偏移为 `offset` 时：

```text
byte_offset = 4 * offset
bank = (byte_offset // 4) % 32 = offset % 32
```

行主序 `[32,32]` 的偏移为 `32*i+j`。若 lane `l` 读 `(3,l)`，地址落到 32 个不同 bank；若 lane `l` 读 `(l,3)`，全部落到 bank 3，但地址分别是 3、35、67……，因此无法用同字广播解决。

### 2.1 Padding 与地址重排

把物理行跨度从 32 改为 33，列访问的 bank 就变成 `(i+j)%32`，需要的存储从 1024 个字增至 1056 个字。另一种办法保持行跨度 32，将物理列改为 `j XOR i`，也能把同列访问分散开。

对逻辑列 3 的前四行：

| 存储方案 | 元素偏移 | bank |
|---|---|---|
| 普通行主序 | 3、35、67、99 | 3、3、3、3 |
| 行跨度 33 | 3、36、69、102 | 3、4、5、6 |
| 列 XOR 行 | 3、34、65、96 | 3、2、1、0 |

XOR 保持每行元素总数，只是改变顺序。写入 `(1,3)` 时也要使用物理列 `3 XOR 1=2`，消费者才会在偏移 34 找到它。生产者与消费者共用 shared encoding，正是为了使用同一套对应关系。

## 3. Triton 的 SwizzledShared 编码

Triton 将列方向分成向量组，再让行号决定组的交换方式。下面是实际实验中的编码：

```mlir
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
```

`order=[1,0]` 指定第 1 维为快变列维，第 0 维为行维。对于这里的二维 `[32,32]` 块，其地址计算为：

```text
phase = (row // perPhase) % maxPhase
physical_col = ((col // vec) XOR phase) * vec + col % vec
element_offset = row * 32 + physical_col
```

三个参数分别控制不同层次：

- `vec`：每组连续元素数，组内顺序保持。
- `perPhase`：多少行使用同一相位。
- `maxPhase`：相位循环的范围。

取 `vec=4,perPhase=1,maxPhase=8`，第 1 行相位为 1，逻辑列 0–3 整组换到物理列 4–7，列 4–7 换到物理列 0–3。于是 `(1,3)` 的物理列为 7，偏移为 `32+7=39`，FP32 字节偏移为 156，bank 为 7。

### 3.1 保留向量组带来的取舍

列 3 在行 0–7 的 bank 为 `3,7,11,15,19,23,27,31`；行 8–15 重复这组 bank。一个 warp 的 32 个单字列访问使用八个 bank，每个 bank 收到四个不同字。完整 XOR 则可以使用全部 32 个 bank。

![同列访问在三种 shared 布局中的 bank 分布](../images/shared-bank-map.svg)

每个格子对应一个 lane，按从左到右、从上到下排列；格内数字是它访问的 bank。三图都读取逻辑 `(lane,3)`，只改变 shared 编码。

保留 `vec=4` 的收益发生在写入端：每线程持有的四个相邻元素仍能按相同顺序写入一个对齐的四元素组。完整 XOR 可能把这四个位置变为依赖行号的排列，当前 lowering 因而选择更窄的写指令。布局选择需要同时衡量消费端的 bank 分布和生产端的指令组织。

### 3.2 行相位与元素宽度

另一组实际编码使用 `vec=8,perPhase=2,maxPhase=4`。逻辑列 3 在行 0、2、4、6 分别对应物理列 3、11、19、27；每两行共享一个相位。这种参数组合保留八元素组，但对这里的 FP32 单字列访问，只使用四个 bank。

元素偏移与字节地址还差一层元素宽度。相同元素偏移用于 FP16 时：

```text
byte_offset = 2 * element_offset
bank = (byte_offset // 4) % 32
```

例如偏移 39 在 FP32 中属于 bank 7，在 FP16 中属于 bank 19。同一四字节字内的两个半精度元素还涉及同字访问关系。因此分析 FP16 时，先换算字节和字，再讨论 bank。

## 4. 真实程序中的写入与读出

下面的 Gluon kernel 固定生产者和消费者布局，仅把 shared 布局作为编译期参数。每个 program 处理 32×32 块，输出保持输入矩阵的逻辑顺序：

```python
@gluon.jit
def shared_copy(x, y, rows, cols, SHARED: gl.constexpr):
    PRODUCER: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    CONSUMER: gl.constexpr = BlockedLayout([1, 1], [32, 1], [1, 4], [0, 1])
    r = gl.program_id(0) * 32 + gl.arange(0, 32, layout=SliceLayout(1, PRODUCER))
    c = gl.program_id(1) * 32 + gl.arange(0, 32, layout=SliceLayout(0, PRODUCER))
    v = gl.load(x + r[:, None] * cols + c[None, :],
                (r[:, None] < rows) & (c[None, :] < cols), other=0)
    shared = gl.allocate_shared_memory(gl.float32, [32, 32], SHARED, v)
    w = shared.load(CONSUMER)
    rr = gl.program_id(0) * 32 + gl.arange(0, 32, layout=SliceLayout(1, CONSUMER))
    cc = gl.program_id(1) * 32 + gl.arange(0, 32, layout=SliceLayout(0, CONSUMER))
    gl.store(y + rr[:, None] * cols + cc[None, :], w,
             (rr[:, None] < rows) & (cc[None, :] < cols))
```

`PRODUCER` 中每线程基本持有四个连续列。lane 分成四行、八个列组，四个 warp 继续沿行展开；形状多出的行再由局部槽覆盖。`CONSUMER` 中一个 warp 的 lane 覆盖 32 行，不同 warp 分担列，额外列放进局部槽。

`allocate_shared_memory(...,v)` 创建 shared 对象并写入 v。`shared.load(CONSUMER)` 按消费者布局读取；两个操作共用同一个对象，因此使用同一 shared 地址映射。mask 外的输入用 0 填充，整个 shared 块都有定义，输出 mask 再保护矩阵边界。

### 4.1 IR 中三份布局各放在哪里

`vec=4` 的实际 TTGIR 包含：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
```

访存链上的关键三条操作是：

```mlir
%26 = tt.load %18, %25, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
%27 = ttg.local_alloc %26 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
%28 = ttg.local_load %27 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked1>
```

`%26` 类型携带生产者分布；`%27` 描述 shared 存储，布局是 `#shared`；`%28` 又成为分布式 SSA 值，布局换成消费者的 `#blocked1`。shared 编码没有取代两端的线程编码，它提供的是两端交换数据时共同使用的地址组织。

## 5. 源码怎样把三份布局接起来

### 5.1 构造 shared 地址映射

`swizzledSharedToLinearLayout` 读取 `order` 找到快变列维与行维。它先给列偏移的每一位建立普通基向量，再把行位混入列坐标：

```cpp
for (int col = 1; col < numCols; col *= 2) {
  bases2D.push_back({0, col});
}
for (int row = 1; row < numRows; row *= 2) {
  int vec = shared.getVec();
  int perPhase = shared.getPerPhase();
  int maxPhase = shared.getMaxPhase();
  bases2D.push_back({row, (vec * ((row / perPhase) % maxPhase)) % numCols});
}
LinearLayout ctaLayout =
    LinearLayout({{S("offset"), bases2D}}, {rowDimName, colDimName});
```

对 `[32,32]`、`vec=4,perPhase=1,maxPhase=8`，前五个 offset 位控制列 1、2、4、8、16；再往上是行位，其基向量为：

```text
offset bit 5 → (1,4)
offset bit 6 → (2,8)
offset bit 7 → (4,16)
offset bit 8 → (8,0)
offset bit 9 → (16,0)
```

因此物理偏移 39（32+4+2+1）映射为 `(1,4) XOR (0,4) XOR (0,2) XOR (0,1) = (1,3)`。这是 **offset→逻辑坐标** 的方向。需要写入 `(1,3)` 时，对映射求逆得到 39。原生观察脚本逐个验证了 1024 个元素的两个方向。

### 5.2 合成线程位置到 shared 偏移

`lowerLocalStore` 获取寄存器布局与 shared 布局，计算写入映射：

```cpp
auto regLayout = toLinearLayout(regTy);
auto sharedLayout = isPaddedEncoding(memDescTy.getEncoding())
                        ? paddedLinearLayout(memDescTy)
                        : toLinearLayout(memDescTy);
auto cvt = invertAndComposeBlockLocal(sharedLayout, regLayout);
```

这里 `regLayout` 是 P，`sharedLayout` 是 S，所以 `cvt` 表达 `S⁻¹∘P`。对图中的生产者 `(warp0,lane8,slot3)`，先找到逻辑 `(1,3)`，再求到 shared 偏移 39。

`LocalLoadOpConversion` 使用相同的组合方式，但 `regTy` 来自 load 的结果类型，因此换成 C。它为消费者 `(warp3,lane1,slot0)` 求得同一个偏移 39，再把读出的标量组织成结果的局部槽。

### 5.3 选择每条 shared 指令的宽度

取得 `cvt` 后，`lowerLdSt` 调用 `largestVectorisation`，寻找能从完整地址映射中分离出来的连续局部槽。FP32 默认从四元素宽度开始尝试，核心代码为：

```cpp
auto maxVecElems = maybeMaxVecElems.value_or(128 / bitwidth);
for (int v = maxVecElems; v >= 1; v /= 2) {
  tile = LinearLayout::identity1D(v, kReg, kOffset);
  auto maybePerm = regPermForDivide(cvt, tile, /*left=*/true);
  if (!maybePerm) {
    continue;
  }
  permutation = *maybePerm;
  if (!allowPerm && !permutation.isIdentity()) {
    continue;
  }
  auto newCvt = permutation.apply(cvt);
  auto maybeQuot = divideLeft(newCvt, tile);
  if (!maybeQuot) {
    continue;
  }
  return {v, permutation};
}
```

`identity1D(v,register,offset)` 要求这一组槽能按顺序对应连续地址。允许的局部槽置换也会纳入判断；找到合法分解后，后端用该宽度发出 shared 指令。

完整 XOR 中，第 0 行的四个值写到偏移 `0,1,2,3`，第 1 行却写到 `33,32,35,34`。这个变化依赖行号；当前分解没有把它化为所有线程共用的连续向量，所以退到标量写。`vec=4` 的第 1 行则写到 `36,37,38,39`，四个槽继续对应一个顺序、对齐的向量组。

可见向量宽度取决于**线程布局与 shared 地址映射的组合**。即使 `vec=1`，普通行主序仍能生成四元素写入，因为它的完整映射保留了连续局部槽。

## 6. 四组实际结果与成本

四组程序保持生产者、消费者、形状和数学结果不变，只改变 shared 编码：

| shared 参数 `(vec,perPhase,maxPhase)` | 单字同列访问使用 bank 数 | 每 bank 不同字数最大值 | 每线程 shared 写入 | shared 容量 |
|---|---:|---:|---|---:|
| `(1,1,1)` 普通排列 | 1 | 32 | 2 条四元素写 | 4096 B |
| `(1,1,32)` 完整 XOR | 32 | 1 | 8 条标量写 | 4096 B |
| `(4,1,8)` 四元素组 | 8 | 4 | 2 条四元素写 | 4096 B |
| `(8,2,4)` 八元素组 | 4 | 8 | 2 条四元素写 | 4096 B |

前两列根据原生地址映射和“一 lane 读一 FP32”的访问计算；后两列来自真实编译产物。消费者的首个局部槽正对应同列读取：warp 3 的 lane `i` 读取 `(i,3)`。

四元素组方案的 PTX 先写两组局部值，再经屏障读取。以下摘出 shared 访存与屏障指令，地址计算保留在完整 PTX 中：

```ptx
st.shared::cta.v4.b32 [ %r2 + 0 ], { %r3, %r4, %r5, %r6 };
st.shared::cta.v4.b32 [ %r7 + 0 ], { %r8, %r9, %r10, %r11 };
bar.sync 	0;
ld.shared.b32 	%r12, [%r51];
```

后面还有七条 shared 标量读，构成消费者每线程的八个局部值。完整 XOR 的相应写入开头是：

```ptx
st.shared::cta.b32 [ %r2 + 0 ], %r3;
st.shared::cta.b32 [ %r4 + 0 ], %r5;
```

屏障保证跨 warp 的写入在消费前就绪；插入依据留到[同步分析](../analysis/synchronization.md)。shared 布局本身提供地址关系，分配与依赖分析再解决占用范围和时间顺序。

这组对照揭示了实际取舍：完整 XOR 改善这里的列访问分布，同时增加写指令数；四元素组保留宽写，同时保留部分列冲突。整段程序还包含地址计算、global 访问与同步，最终收益由完整执行决定。

## 7. 观察与练习

[观察脚本](../../../../../examples/triton/shared_layout/observe.py)输出四种原生地址表、完整 TTGIR/LLVM/PTX 与 shared 指令摘录。默认离线运行；`--check` 在匹配的 CUDA GPU 上检查矩阵数值与输出保护区。从 blog 根目录运行：

```bash
python examples/triton/shared_layout/observe.py
python examples/triton/shared_layout/observe.py --check
```

默认结果写入 `examples/triton/runs/shared_layout/`，选定参考见 [report.json](../../../../../examples/triton/results/shared_layout/report.json)。`mapping.csv` 同时保存元素偏移、FP32字节偏移、FP32/FP16 bank；`kernel.mlir` 可直接阅读，`shared_instructions.txt` 用于对照上面的指令。

1. 将四元素组方案的 `perPhase` 改为 2。先预测 `(2,3)` 的元素偏移，以及 lane `i` 读取 `(i,3)` 时每个 bank 的字数。使用 `--per-phase 2` 运行，对照 `vec4/mapping.csv`、报告与 PTX；有 GPU 时加 `--check`。
2. 保持四元素组编码，假设元素改为 FP16。计算行 0–7、列 3 的字节地址和 bank，再对照 `mapping.csv` 的 `bank_f16`。说明其中是否存在两个线程读同一四字节字，哪些访问属于同 bank 的不同字。

## 8. 实现范围与源码

四组主例在 RTX 4060 Laptop 上各验证了 `1×1、17×29、32×32、65×37`，共十六组；相位修改后另有十六组验证。每组检查复制结果和尾部保护区。没有测量耗时或硬件 bank 冲突计数，表中的 bank 数据是基于具体访问的地址推导。

这里展开二维普通 `SwizzledSharedEncoding`。NVIDIA 矩阵专用 shared 编码、TMA swizzle 和其他目标有各自约束；向量与矩阵指令也要按实际事务分组分析。

- [Shared 属性定义与例图](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L11)：参数的具体含义。
- [Shared→LinearLayout](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L50)：offset 基向量与行相位。
- [Local store/load lowering](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/MemoryOpToLLVM.cpp#L51)：组合两份映射。
- [向量宽度选择](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LayoutUtils.cpp#L465)：连续局部槽的分解条件。
