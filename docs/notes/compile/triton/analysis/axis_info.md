---
order: 10
title: AxisInfo：从索引表达式推导地址事实
---

# AxisInfo：从索引表达式推导地址事实

一个 kernel 的输入地址和长度通常到运行时才确定，编译器却需要提前决定：哪些访问可以连续分配给线程？一个线程能否一次读四个元素？尾部的 mask 能否让这四个元素一起执行？这些决定依赖地址和值的规律。

**AxisInfo 沿 SSA 定义分析这些规律，为每个值记录连续性、分组起点的整除性、分组内的恒定性，以及能够确定的整数常量。** 例如，编译时不知道 `pid` 的值，仍然能证明 `128*pid` 是 128 的倍数；给它加上 `0..127`，就得到一段连续索引。Coalesce 使用这些事实选择布局，访存 lowering 再结合线程分工与 mask 生成指令。

[Linear Layout](../layouts/linear.md)解释“哪个硬件位置持有哪个逻辑元素”，AxisInfo 解释“这些逻辑元素的值有什么规律”。下面先建立分析状态的含义，再沿一份真实拷贝程序看事实怎样传播，最后改变对齐与 mask 条件，对照实际生成的 PTX。

## 1. 按轴记录的四项信息

### 1.1 连续性、整除性与恒定性

对于 tensor 的每一条轴，AxisInfo 都保存三个整数。下面使用 C、D、K 分别简称它们：

| 字段 | 要保证的性质 | 分组方式 |
|---|---|---|
| `contiguity`，C | 每组内的整数依次递增 1；指针值则依次指向相邻元素 | 从轴的索引 0 开始，每 C 个位置一组 |
| `divisibility`，D | 每个连续组的首元素都能被 D 整除 | 使用 C 划定的组；指针的 D 以字节为单位 |
| `constancy`，K | 每组内的值相同 | 从轴的索引 0 开始，每 K 个位置一组 |

这些分组长度与整除因子使用 2 的幂。对于一个具体序列：

```text
v = [8, 9, 10, 11, 16, 17, 18, 19]
     └─ 连续四个 ─┘  └─ 连续四个 ─┘
     起点 8          起点 16

C=4，D=8，K=1
```

C=4 保证 `[0..3]`、`[4..7]` 两组内部连续；组间可以跳变。D=8 检查起点 8、16，组内的 9、10、11 由连续关系描述。

对另一个序列：

```text
v = [8, 8, 8, 8, 12, 12, 12, 12]

C=1，D=4，K=4
```

这里每四个值相同，所以 K=4；每个位置都是一个长度为 1 的连续组，D 因而约束所有元素。8、12 的共同二次幂因子是 4。

![连续分组、组起点与恒定分组](../images/axis_info_groups.svg)

图中两种分组各自承担一项证明。分析可以只得到较弱的保证，例如实际连续八个却只证明连续四个。下游依据已经证明的长度作决定。[字段定义见 AxisInfo.h](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Analysis/AxisInfo.h#L40)

### 1.2 恒定性与编译期常量

设 `%base` 是运行时计算出的 `128*pid`。把它 splat 为一个长度 128 的 tensor，整个 tensor 都是同一个值，因此 K=128；这个值究竟是 0、128 还是 256，编译时可以不知道。

`constant_value` 则记录分析已经推导出的具体整数。例如 `arith.constant 128` 的该字段为 128；`128*pid` 的该字段为 `<none>`。

所以 K 描述同一次执行中多个位置之间的相等关系，`constant_value` 描述编译器是否知道那个整数是多少。这两类信息在乘法、比较和条件选择的传播中有不同用途。

### 1.3 轴与线程分工

AxisInfo 的向量长度对应 tensor 的 rank。对二维 `offset[i,j]=16*i+j`：

- 沿列 j 移动时，索引依次递增 1，可以形成长度 16 的连续组。
- 沿行 i 移动时，索引每次增加 16，连续性只能保证 1。

分析因此可以得到 `C=[1,16]`。这是逻辑坐标中的规律。随后布局决定哪些列由同一个线程持有，访存 lowering 才能计算该线程能够使用的访问宽度。

## 2. 一份拷贝程序的真实分析结果

### 2.1 输入条件与 IR

每个 program 处理 128 个 `f32`，计算：

```text
u = 128*program_id + j，j=0..127
若 u<N：Y[u] = X[u]
```

X、Y 的基址按 16 字节对齐，均能容纳 N 个元素；N 非负且为 16 的倍数，索引计算在 i32 范围内。初始布局用一个 32 线程的 warp，每线程的基本块大小为 1：

```mlir
#blocked = #ttg.blocked<{
  sizePerThread = [1], threadsPerWarp = [32],
  warpsPerCTA = [1], order = [0]
}>
```

完整[输入文件](../../../../../examples/triton/axis_info/copy.mlir)含模块属性。核心函数如下，其中 `%shift=0` 为后面的受控修改保留了入口：

```mlir
tt.func public @copy(
    %x: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %y: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %n: i32 {tt.divisibility = 16 : i32}) {
  %pid = tt.get_program_id x : i32
  %block = arith.constant 128 : i32
  %start = arith.muli %pid, %block : i32
  %starts = tt.splat %start : i32 -> tensor<128xi32, #blocked>
  %j = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #blocked>
  %u = arith.addi %starts, %j : tensor<128xi32, #blocked>
  %shift = arith.constant dense<0> : tensor<128xi32, #blocked>
  %offset = arith.addi %u, %shift : tensor<128xi32, #blocked>
  %xs = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
  %ys = tt.splat %y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
  %xp = tt.addptr %xs, %offset : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
  %yp = tt.addptr %ys, %offset : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
  %ns = tt.splat %n : i32 -> tensor<128xi32, #blocked>
  %mask = arith.cmpi slt, %u, %ns : tensor<128xi32, #blocked>
  %zero = arith.constant dense<0.0> : tensor<128xf32, #blocked>
  %value = tt.load %xp, %mask, %zero : tensor<128x!tt.ptr<f32>, #blocked>
  tt.store %yp, %value, %mask : tensor<128x!tt.ptr<f32>, #blocked>
  tt.return
}
```

参数上的 `tt.divisibility` 把输入契约交给分析：指针参数的 16 表示字节对齐，整数 N 的 16 表示数值是 16 的倍数。

### 2.2 逐值观察

Triton 自带的测试 Pass `--test-print-alignment` 会运行 `ModuleAxisInfoAnalysis`，为每个操作结果打印 AxisInfo。它输出分析状态，IR 的拷贝逻辑保持原样。

下面按原文件的变量名整理实际结果；各向量只有一个分量，因此省去方括号：

| SSA 值 | C | D | K | 解释 |
|---|---:|---:|---:|---|
| `%pid` | 1 | 1 | 1 | 一个未知整数 |
| `%start` | 1 | 128 | 1 | `128*pid` 一定是 128 的倍数 |
| `%starts` | 1 | 128 | 128 | 128 个位置保存同一个起点 |
| `%j` | 128 | 1073741824 | 1 | 连续范围 `0..127`，唯一组的起点为 0 |
| `%u` | 128 | 128 | 1 | 从 `128*pid` 开始的连续索引 |
| `%offset` | 128 | 128 | 1 | 加零后保留上述事实 |
| `%xs` | 1 | 16 | 128 | 同一个已对齐指针重复 128 次 |
| `%xp` | 128 | 16 | 1 | 相邻 f32 指针，组起点保证 16 字节对齐 |
| `%ns` | 1 | 16 | 128 | N 是 16 的倍数，所有位置使用同一个 N |
| `%mask` | 1 | 1 | 16 | 每 16 个位置具有相同的真假值 |
| `%value` | 1 | 1 | 1 | 从输入内存读出的数据内容未知 |

`%j` 的巨大 D 来自实现对零的处理：0 可以被任意二次幂整除，这里 `highestPowOf2Divisor` 用 `2^30` 表示 i32 零对应的有限上界。它描述数值 0 的整除性。与 `%start` 合并后，实际能保留的保证收紧为 128。

`%xp` 的连续性描述指针序列；加载结果 `%value` 的内容还要由 X 决定，因此两者的分析状态不同。完整[原生诊断](../../../../../examples/triton/results/axis_info/aligned/analysis.txt)与[逐值表](../../../../../examples/triton/results/axis_info/aligned/facts.txt)都已保存。

## 3. 事实怎样沿表达式传播

### 3.1 range 与 splat 建立不同的规律

[`MakeRangeOpAxisInfoVisitor`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L169)从范围起止值直接建立事实：

```cpp
return AxisInfo(/*contiguity=*/{end - start},
                /*divisibility=*/{highestPowOf2Divisor(start)},
                /*constancy=*/{1});
```

`0..127` 的长度是 128，所以 C=128；起点为 0，得到前述零的整除上界；相邻值不同，K=1。

[`SplatOpAxisInfoVisitor`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L553)则从一个标量复制出整块值：C 设为 1，D 继承输入，K 设为对应轴的长度。于是 `%start` 经过 splat，从 `(C=1,D=128,K=1)` 变成 `(1,128,128)`。

一边是连续序列，一边是整块相同的基址偏移。加法将这两种信息接起来。

### 3.2 加法用恒定性保持连续性

如果一段范围内左边始终相同，右边依次增加 1，相加结果也依次增加 1；交换左右两边同样成立。固定实现对加法和指针加法使用：

```cpp
return std::max(gcd(lhs.getConstancy(dim), rhs.getContiguity(dim)),
                gcd(lhs.getContiguity(dim), rhs.getConstancy(dim)));
```

这条规则位于 [`AddSubOpAxisInfoVisitor::getContiguity`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L242)。`gcd` 取得两个条件共同覆盖的分组长度；由于长度都是 2 的幂，它会取其中较小的那个。`max` 在左右两种对称情况中保留较强结果。

对 `%starts + %j`：

```text
左边：C=1，K=128
右边：C=128，K=1

结果 C = max(gcd(128,128), gcd(1,1)) = 128
```

若改成 `%j + %j`，两个输入的 K 都是 1：

```text
结果 C = max(gcd(1,128), gcd(128,1)) = 1
```

结果序列实际为 `[0,2,4,...]`，正好每次增加 2。连续性规则需要知道一边保持相同，才能证明另一边的单位递增被保留。

减法的方向会改变结论。`j-base` 仍递增 1，`base-j` 则递减 1。因此减法分支使用 `gcd(lhs.contiguity, rhs.constancy)`，只保留“左边连续、右边相同”这一路保证。

### 3.3 组变短时，整除性也要调整

D 总是对应当前 C 划出的组。加法或乘法改变了 C，D 的证明对象也可能变化。

看一个具体乘法：

```text
输入：[4,5,6,7]       C=4，D=4
乘二：[8,10,12,14]    C=1，D=2
```

输入只检查组起点 4；输出 C=1 后，每个元素都成为组起点。输出可以保证所有元素都是偶数，而 10、14 无法被 4 整除。若把输入 D=4 直接乘二得到 D=8，就会高估输出的整除性。

[`MulIOpAxisInfoVisitor`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L358)因此在连续序列乘以非 1 的值时，将该操作数用于整除性计算的保证收紧为 1，再与另一边的整除因子相乘。乘以编译期常量 1 的分支则保留原来的连续性。

对“常量块加连续块”，加法实现也会将结果分组长度纳入 D 的计算。对普通整数，在至少一个输入连续的这类分支中，核心约束是：

```text
D_result = gcd(D_lhs, D_rhs, C_result)
```

主例得到 `gcd(128, 2^30, 128)=128`。整体加 1 后，连续段仍长 128，D 则变成 1。

[补充输入](../../../../../examples/triton/axis_info/propagation.mlir)将块长缩成 8，实际打印了以下对照：

| 表达式，j=`0..7` | C | D | K |
|---|---:|---:|---:|
| `8*pid + j` | 8 | 8 | 1 |
| `8*pid + j + 1` | 8 | 1 | 1 |
| `j+j` | 1 | 2 | 1 |
| `2*j` | 1 | 2 | 1 |

平移改变组起点的整除保证；缩放改变组内步长。两种变化在分析状态中清楚地区分开来。

### 3.4 指针加法换算字节对齐

`tt.addptr` 的偏移以元素为单位。对 `f32` 指针 p：

```text
addptr(p, [0,1,2,3])
字节地址：[p, p+4, p+8, p+12]
```

AxisInfo 对这个指针序列仍记录 C=4，表示四个相邻元素；D 使用字节对齐。在 [`AddSubOpAxisInfoVisitor::getDivisibility`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L286) 中，偏移的整除因子先乘以元素字节数：

```cpp
rhsDivisibility = multiplyDivisor(rhs.getDivisibility(dim), elemSize);
```

再与基指针、结果连续组的保证共同取 gcd。主例中：

```text
基指针 D             = 16 字节
元素偏移 D           = 128 个元素
偏移的字节整除保证   = 128*4 = 512 字节
结果连续组对应的跨度 = 128*4 = 512 字节

指针结果 D = gcd(16,512,512) = 16 字节
```

若将 `%shift` 改成 1，元素偏移 D 变成 1，指针 D 就收紧为 `gcd(16,4,512)=4` 字节。地址仍然连续，起点保证发生了变化。

## 4. 广播与 mask 的按轴推导

### 4.1 二维索引中的两条轴

二维地址常由一列行号与一行列号广播相加得到。考虑：

```text
rows[i,j] = i
cols[i,j] = j
row_offsets[i,j] = 16*i
offsets[i,j] = 16*i+j
shape = [8,16]
```

`expand_dims` 增加一个长度为 1 的维度，`broadcast` 沿这个维度重复值。[实际分析结果](../../../../../examples/triton/results/axis_info/propagation/facts.txt)为：

| 值 | C | K | 原因 |
|---|---|---|---|
| `rows` | `[8,1]` | `[1,16]` | 沿行递增，沿列保持相同 |
| `cols` | `[1,16]` | `[8,1]` | 沿行保持相同，沿列递增 |
| `row_offsets` | `[1,1]` | `[1,16]` | 行方向步长变成 16，列方向仍相同 |
| `offsets` | `[1,16]` | `[1,1]` | 每行有 16 个连续偏移 |

例如列轴的加法使用 `row_offsets` 的 K=16 和 `cols` 的 C=16，得到输出 C=16。行轴上，一边以 16 为步长变化，另一边保持相同，因此输出的单位连续性只有 1。

这就是 Coalesce 判断优先访问方向所需的信息。它可以从 C 中发现列轴连续，再决定怎样将线程和线程局部元素铺到列方向。

### 4.2 比较怎样产生 mask 的恒定性

回到一维主例，比较操作是：

```mlir
%mask = arith.cmpi slt, %u, %ns : tensor<128xi32, #blocked>
```

`%u` 从 128 的倍数开始连续递增，N 为 16 的倍数。按 16 个位置一组划分时，N 的边界一定落在组与组之间，因此一组内要么全真，要么全假。例如 `pid=0,N=48` 时，前三组为真，后五组为假。

[`CmpOpAxisInfoVisitor`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L796)针对“连续索引小于整块相同的界限”使用这几项事实：

```text
K_mask = max(gcd(K_u,K_N), gcd(C_u,D_u,D_N))
       = max(gcd(1,128), gcd(128,128,16))
       = 16
```

其中第二项依赖比较方向及右侧整块恒定等前提。其他比较谓词有各自的分支。

若 N 可以取任意整数，D_N 只有 1，K_mask 也降为 1。例如 N=47 时，第 32 到 47 号位置这一组中，前十五个有效、最后一个无效。编译器必须保留组内不同位置的独立访问条件。

因此 mask 的恒定性直接关系到访存分组：多个连续地址若共享同一个真假条件，就能用一个谓词控制整组访问。

## 5. 分支、循环与数据流求解

### 5.1 每个 SSA 值关联一份状态

上述推导由数据流分析驱动完成。`AxisInfoAnalysis` 使用 MLIR 的稀疏前向数据流框架，为 SSA 值关联分析状态，并用不同 visitor 处理不同操作。

一次传播的过程是：

1. 函数参数从类型和 `tt.divisibility` 等输入契约取得初始保证；range、常量等操作根据自身定义产生事实。
2. 一个操作的输入状态准备好后，`visitors.apply` 找到它对应的传递规则，计算结果状态。
3. 结果与已经到达该位置的状态合并。状态发生变化时，求解器继续处理依赖它的操作。
4. 分支出口和循环回边反复汇合，直到相关状态稳定。

[`visitOperation`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L1232)中的两个关键动作分别是：

```cpp
AxisInfo curr = visitors.apply(op, operands);
```

```cpp
for (auto *result : results)
  propagateIfChanged(result, result->join(curr));
```

尚未收到输入事实的状态与已经分析过的“只有最低保证”分开处理。前者会等待输入；对于缺少适用规则的结果，分析按其 rank 建立保守状态，常见为各维 C=D=K=1。这样消费者仍能继续处理程序，只是获得的优化依据更少。

测试 Pass 调用的 `ModuleAxisInfoAnalysis` 还组织函数间的分析与信息汇合；这里的逐值表来自它的真实结果。[打印入口](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/test/include/Analysis/TestAxisInfo.h#L22)

### 5.2 合流需要重新检查组起点

假设函数参数 a 保证 C=2、D=4，例如可能是 `[0,1,4,5]`。另一条路径产生 `b=[16,17,18,19]`，它的 C=4、D=16。一个运行时标量条件选择整个 a 或整个 b：

```mlir
tt.func @merge(
    %a: tensor<4xi32> {tt.contiguity = 2 : i32, tt.divisibility = 4 : i32},
    %choose: i1) {
  %b = tt.make_range {start = 16 : i32, end = 20 : i32} : tensor<4xi32>
  %selected = arith.select %choose, %a, %b : tensor<4xi32>
  tt.return
}
```

两个分支都能保证的连续长度是 `gcd(2,4)=2`。按新的两元素组观察 b，组起点除了 16，还有 18：

```text
原分组：[16,17,18,19]      只检查 16
新分组：[16,17] [18,19]   需要同时检查 16 和 18
```

因此共同的 D 只能保证 2。直接取 `gcd(4,16)=4` 会漏掉新出现的组起点 18。

[`getDivisibilityFromContiguity`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L41)在两边 C 不同时，将原来的组长也加入约束：

```cpp
return gcd(lhs.getDivisibility(d), rhs.getDivisibility(d),
           lhs.getContiguity(d), rhs.getContiguity(d));
```

实际结果为 C=2、D=2、K=1。配套输入还用 `scf.if` 表达了同样的二选一，输出事实一致。`AxisInfo::join` 使用相同的整除性辅助函数，保证控制流汇合后字段之间仍一致。

上述条件是标量，整块选择同一分支。逐元素 `select` 还要考虑条件本身的 K：若一组位置中途换了分支，原有连续关系可能被切断。实现因此把条件的恒定分组长度一起纳入结果约束。

### 5.3 循环回边使保证收敛

考虑一个长度八的整数块，初值为 `16..23`，每次循环整体加 8：

```mlir
%init = tt.make_range {start = 16 : i32, end = 24 : i32} : tensor<8xi32>
%step = arith.constant dense<8> : tensor<8xi32>
%final = scf.for %iv = %zero to %count step %one
    iter_args(%v = %init) -> tensor<8xi32> {
  %next = arith.addi %v, %step : tensor<8xi32>
  scf.yield %next : tensor<8xi32>
}
```

第一次进入时，组起点 16 能被 16 整除。回边上的 `%next` 可能从 24 开始，只能继续保证被 8 整除。循环参数必须同时覆盖初值和后续迭代：

```text
初值：C=8，D=16，K=1
回边：C=8，D=8， K=1
汇合：C=8，D=8， K=1

再次加 8 并汇合，状态保持不变。
```

原生结果中 `%init` 的 D 为 16，`%next` 和 `%final` 的 D 都为 8。这里求解的是对所有可能迭代成立的性质，无需知道具体循环次数。[完整输入](../../../../../examples/triton/axis_info/propagation.mlir)与[分析结果](../../../../../examples/triton/results/axis_info/propagation/facts.txt)可逐值对照。

### 5.4 分析保存了哪些关系

固定版本对下面两个表达式得到不同的整除性：

```text
j = [0,1,2,3,4,5,6,7]：j+j 的 D=2
q = [1,2,3,4,5,6,7,8]：q+q 的 D=1
```

第二个实际也全是偶数，但当前加法规则在两个输入都连续时，只根据组起点的整除因子判断奇偶保证。两边起点都保证为偶数时返回 2，否则保留较弱的 1。它没有为这里增加“两个操作数是同一 SSA 值，所以和必为偶数”的相关性规则。

因此 D=1 表示当前分析没有证明更强的整除性。某次运行得到的数据可能满足更强规律，新的传递规则也可能提高精度；新增规则需要保证覆盖所有允许的输入。这是分析精度与实现复杂度之间的一项具体取舍。

## 6. 从分析事实到布局和访存指令

### 6.1 Coalesce 选择线程局部宽度

主例的指针事实为 C=128、D=16 字节。一个 f32 为四字节，所以对齐能支持的连续元素数为 `16/4=4`。固定版本的 [`getNumElementsPerThread`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L179)会结合这些信息：

```text
对齐与连续性给出的宽度 = min(D_bytes / 4, C) = 4
普通 f32 访存的宽度上限 = 128 bits / 32 bits = 4
每线程的工作量         = 128 elements / 32 threads = 4
```

本例读取和写入的方向、shape、对齐相同，Coalesce 最终得到 `sizePerThread=[4]`。实际输出中，访存改用下面的编码：

```mlir
#blocked1 = #ttg.blocked<{
  sizePerThread = [4], threadsPerWarp = [32],
  warpsPerCTA = [1], order = [0]
}>
```

初始分工让 lane ℓ 持有 `ℓ,ℓ+32,ℓ+64,ℓ+96`；新分工让它持有 `4*ℓ..4*ℓ+3`。同一个线程拿到四个连续地址，为向量访存准备了位置分布。完整前后 IR 见[原始输入](../../../../../examples/triton/results/axis_info/aligned/input.mlir)与[Coalesce 输出](../../../../../examples/triton/results/axis_info/aligned/after_coalesce.mlir)。同方向多访存的协调规则在 [Coalesce](./coalescing.md)中进一步展开。

### 6.2 lowering 合并地址、布局与 mask 的条件

访存 lowering 中的 `ModuleAxisInfoAnalysis::getContiguity` 会将三个量共同限制到可用长度：轴上的连续性、字节对齐换算出的元素数、当前布局中每线程的连续元素数。[源码](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L1385)

主例的三项分别是 128、4、4，得到 4。NVIDIA 的普通 load lowering 再施加目标宽度上限，有 mask 时继续收紧：

```cpp
vec = std::min<size_t>(vec, getMaskAlignment(mask));
```

[`getMaskAlignment`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp#L1446)读取布局优先轴上的 K。主例 K=16，足以保证当前四个元素的真假条件相同，最终宽度仍为 4。

### 6.3 三组受控对照

固定 128 个元素、一个 warp、f32 和 `sm_89`，每次只改变一个输入条件。三组都实际经过原生 AxisInfo、Coalesce、布局转换清理和离线目标代码生成：

| 配置 | 指针 C | 指针 D，字节 | mask K | 访存使用的 `sizePerThread` | 最终 load/store |
|---|---:|---:|---:|---:|---|
| 基线：shift=0，N 是 16 的倍数 | 128 | 16 | 16 | 4 | 各一条 `v4.b32` |
| 地址整体偏移一元素：shift=1 | 128 | 4 | 16 | 1 | 各四条 `b32` |
| 保持 shift=0，N 可取任意整数 | 128 | 16 | 1 | 4 | 各四条 `b32` |

第二组访问 `X[u+1]`、`Y[u+1]`，仍以 `u<N` 为有效条件，数组各准备至少 N+1 个元素。连续性和 mask 分组不变，起点偏移四字节使对齐保证收紧。第三组保留地址事实，Coalesce 仍安排每线程连续四元素；最终 lowering 根据更弱的 mask 保证拆开访问。

基线的真实 PTX 为：

```text
@%p1 ld.global.v4.b32 { %r2, %r3, %r4, %r5 }, [ %rd1 + 0 ];
@%p1 st.global.v4.b32 [ %rd2 + 0 ], { %r2, %r3, %r4, %r5 };
```

第三组的四个 load 分别带有谓词：

```text
@%p1 ld.global.b32 { %r2 }, [ %rd1 + 0 ];
@%p2 ld.global.b32 { %r3 }, [ %rd2 + 0 ];
@%p3 ld.global.b32 { %r4 }, [ %rd3 + 0 ];
@%p4 ld.global.b32 { %r5 }, [ %rd4 + 0 ];
```

这样同一个线程内部分元素有效、部分无效时，可以分别控制它们。第二组也产生四条标量 load，但原因来自地址对齐和所选布局。把分析字段与产物放在一起，才能定位是哪项约束影响了宽度。

参考结果：[基线](../../../../../examples/triton/results/axis_info/aligned/report.json)、[偏移一元素](../../../../../examples/triton/results/axis_info/shifted/report.json)、[任意 N](../../../../../examples/triton/results/axis_info/unconstrained/report.json)。指令数量描述当前生成程序；实际运行性能还会受到缓存、访存事务和设备状态等影响。

## 7. 输入提示与信息边界

有时输入满足的性质无法由当前表达式推出来。例如，上层已经保证某个索引表按四元素连续分组，或某个偏移是 16 的倍数。这类契约可以通过 `tt.contiguity`、`tt.divisibility`、`tt.constancy` 属性进入分析；DSL 提供 `tl.max_contiguous`、`tl.multiple_of` 等接口。

固定实现会在传递规则之后读取这些属性，覆盖相应字段。提示把调用方已保证的信息交给后续编译过程，调用方要维持这项前提。主例的 `%n` 属性就是一个完整例子：保证 N 是 16 的倍数，编译器才能用它推导 mask 的 K=16。

如果调用范围变成任意 N，就应使用第三组那样的契约重新编译。把 N=47 直接交给原来依赖“16 的倍数”编译的程序，会破坏宽访存使用的前提。正确性检查应围绕允许的输入域展开。[`multiple_of` 的官方契约](https://triton-lang.org/main/python-api/generated/triton.language.multiple_of.html)

AxisInfo 集中保存分组和值的规律。更一般的数值上下界、不同变量之间的符号等式、访问区域与别名关系，需要对应的其他分析提供。读到 D=1 或 C=1 时，可以进一步追查是输入缺少保证、某个操作打散了关系，还是当前分析域与传递规则没有表达出那项性质。

## 8. 原生观察与两个修改任务

### 8.1 查看每个 SSA 值的事实

使用[固定版本工具与 Python 环境](../guides/version_baseline.md)，从 blog 根目录运行：

```bash
python examples/triton/axis_info/observe.py --lower

python examples/triton/axis_info/observe.py \
  --input examples/triton/axis_info/propagation.mlir \
  --output examples/triton/runs/axis_propagation
```

第一条打印主例的分析状态、Coalesce 后的访存布局和 PTX；第二条观察算术、二维广播、分支与循环，保留实际原生诊断及按源代码变量名整理的表格。[观察脚本](../../../../../examples/triton/axis_info/observe.py)默认将结果写入 `runs/`；已保存的参考结果位于 `results/axis_info/`。

直接调用打印 Pass 也可以得到同一份分析信息：

```bash
../artifacts/builds/triton-3.8.0-opt/bin/triton-opt \
  examples/triton/axis_info/copy.mlir --test-print-alignment -o /dev/null
```

分析状态通过 remark 输出到标准错误流。测试 Pass 的名称沿用了 alignment，但打印的内容包含 C、D、K 和 `constant_value`。

### 8.2 改变起点与有效范围

两题都先预测指针 D、mask K、Coalesce 选择的每线程基本块大小，以及最终向量宽度，再运行并检查 `facts.txt`、`after_coalesce.mlir` 和 `kernel.ptx.txt`。

1. 保持 N 为 16 的倍数，把读写地址整体偏移两元素，即 `shift=2`。X、Y 各准备至少 N+2 个元素。
2. 恢复 `shift=0`，只保证 N 是 2 的倍数。比较这次与第一题的布局和访存指令：相同的最终宽度是否来自同一个约束？

```bash
python examples/triton/axis_info/observe.py --shift 2 --lower \
  --output examples/triton/runs/axis_shift2

python examples/triton/axis_info/observe.py --limit-multiple 2 --lower \
  --output examples/triton/runs/axis_limit2
```

## 9. 版本与验证范围

本文使用 Triton 3.8.0，源码固定到 `c01b6774b1865984607d89d89d3a10833de92037`。主例三组配置实际运行了原生分析、Coalesce、布局清理和 `sm_89` 离线代码生成；算术、二维索引、分支与循环也取得了真实分析输出。未执行 GPU 数值或性能测量。

字段与运算定义见 [AxisInfo.h](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Analysis/AxisInfo.h)，传递规则、合流和消费者查询见 [AxisInfo.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/AxisInfo.cpp)。主例覆盖的是常用索引、指针和 mask 这条链；除法、余数、位运算、reshape 及更多函数间传播规则可沿各自 visitor 继续查看。完整访存布局决策接续 [Coalesce](./coalescing.md)，目标指令的组织接续[全局访存 lowering](../codegen/load_store.md)。
