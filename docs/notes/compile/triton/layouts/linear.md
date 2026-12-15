---
order: 30
title: Linear Layout 的映射与组合
---

# Linear Layout 的映射与组合

Triton 编译器经常需要回答这样的具体问题：一个线程手里的值是张量的哪个元素？换一种布局后，哪个线程需要这个值？如果通过共享内存传递，两边分别读写哪个地址？

Blocked 用 `sizePerThread` 等参数描述分工，矩阵指令有自己的片段分布，共享内存又可能使用 swizzle。若每两种编码之间都单独实现转换，增加一种布局，就要处理它与许多已有布局的组合。**Linear Layout 提供共同的表示：把硬件位置到张量坐标的关系写成一组基向量，再通过映射运算求元素归属、来源和地址。** [Linear Layouts 论文](https://arxiv.org/abs/2505.23819)

这套表示的关键在于“坐标的二进制位”。寄存器槽、lane、warp 的每一位分别控制哪些张量坐标位；这些关系确定后，整个布局就确定了。下面从一份真实 Blocked 编码得到 Linear Layout，逐步解释基向量、组合、逆向对应，以及这些结果怎样进入布局转换的实现。

## 1. 从线程分工到统一映射

### 1.1 硬件位置与逻辑坐标

[Blocked 与 Slice](./blocked_slice.md)中的二维布局处理一个 `8×16` tile：

```mlir
#src = #ttg.blocked<{
  sizePerThread = [1, 2],
  threadsPerWarp = [4, 8],
  warpsPerCTA = [2, 1],
  order = [1, 0]
}>
```

它使用两个 warp，每个 warp 有 32 个 lane，每个线程持有两个元素。128 个位置恰好对应 tile 的 128 个元素。具体分工是：每线程先持有相邻两列；八个 lane 铺满 16 列，再用四组 lane 覆盖四行；第二个 warp 接着覆盖另外四行。

将线程局部的槽编号记为 `r`，lane 编号记为 `ℓ`，warp 编号记为 `w`，元素坐标就是：

```text
i = 4*w + ℓ//8
j = 2*(ℓ%8) + r

r = 0..1，ℓ = 0..31，w = 0..1
```

例如 warp 1、lane 10 的两个槽分别保存 `(5,4)`、`(5,5)`。这里的槽编号描述该线程持有的元素顺序。

Linear Layout 把这个关系写为函数：

```text
L(register, lane, warp, block) → (dim0, dim1)
           硬件位置                  张量坐标
```

`dim0`、`dim1` 就是行 i、列 j。`block` 表示 CTA cluster 内的 CTA 位置；本例只有一个 CTA，因此这一维恒为 0。实际要变化的输入只有 `register`、`lane` 和 `warp`。

**这个映射给出的是 tile 内的元素身份。** 访问全局张量时，还会结合 program 的 tile 起点、张量 stride 和基地址计算指针。例如行主序输入可能使用 `base + i*stride + j`；这一步使用布局给出的 i、j。

### 1.2 实际的 Linear 编码

将上面的 encoding 和 shape `[8,16]` 交给 Triton 3.8.0 的 `toLinearLayout`，可以得到下面这份表示。将得到的映射包装成 Linear encoding 后，原生类型打印器输出的布局部分是：

```mlir
#ttg.linear<{
  register = [[0, 1]],
  lane = [[0, 2], [0, 4], [0, 8], [1, 0], [2, 0]],
  warp = [[4, 0]],
  block = []
}>
```

Blocked 与这份 Linear encoding 描述同一组元素归属。编译器可以保留 IR 中的 Blocked encoding，分析和代码生成时再调用 `toLinearLayout` 取得映射对象。上面的打印展示了同一布局的两种表示。

每一组数字都对应一个输入位。例如 `lane` 有五个基向量，因为 0 到 31 需要五个二进制位。接下来要解释的就是：为什么它们恰好是这五个向量，以及怎样用它们算出 `(5,5)`。

## 2. 基向量与二进制索引

### 2.1 每一个输入位的作用

先把所有输入置零，再一次只打开一个输入位。把该位置交给上一节的坐标公式，就得到这个位的基向量：

| 只打开的输入位 | 输入值，其余输入为 0 | 输出基向量 `(i,j)` | 控制的逻辑坐标位 |
|---|---|---|---|
| register 第 0 位 | `register=1` | `(0,1)` | 列的最低位 |
| lane 第 0 位 | `lane=1` | `(0,2)` | 列的第 1 位 |
| lane 第 1 位 | `lane=2` | `(0,4)` | 列的第 2 位 |
| lane 第 2 位 | `lane=4` | `(0,8)` | 列的第 3 位 |
| lane 第 3 位 | `lane=8` | `(1,0)` | 行的最低位 |
| lane 第 4 位 | `lane=16` | `(2,0)` | 行的第 1 位 |
| warp 第 0 位 | `warp=1` | `(4,0)` | 行的第 2 位 |

因此 `lane=[[0,2],[0,4],...]` 的第一项表示 **lane 的最低位对坐标的贡献**。五项分别对应 `lane=1,2,4,8,16`，任意一个 lane 都能由这些位组合出来。

`register=[[0,1]]` 有一个基向量，所以槽号有一位，可以取 0、1。`block=[]` 没有输入位，对应大小为 1 的维度，其唯一坐标是 0。

![硬件坐标位怎样组成逻辑行列](../images/linear_layout_bits.svg)

图中每个输出位都能找到它来自哪个硬件位。例如列最低位来自寄存器槽号，因此一个线程相邻的两个槽就对应相邻两列；行的最高位来自 warp 号，因此两个 warp 分别负责上下两组行。

### 2.2 用 XOR 合成坐标

任意位置的输出，由输入中所有为 1 的位对应的基向量逐分量 XOR 得到。对于 `register=1, lane=10, warp=1`：

```text
register = 1
lane     = 01010₂ = 2 + 8
warp     = 1

L(1,10,1,0)
  = (0,1) XOR (0,4) XOR (1,0) XOR (4,0)
  = (5,5)
```

这份 Blocked 布局的各个基向量占用互不重叠的输出位，所以把这些贡献相加也恰好得到 `(5,5)`。Linear Layout 使用 XOR，是为了同时表达会混合坐标位的映射。两个输入位若影响同一个输出位，它们同时为 1 时，该输出位会抵消。后面的 swizzle 就会用到这种关系。

这就是“二元域上的线性映射”：每个分量只有 0、1，加法是 XOR，乘法是 AND。输入先拆成位，运算也按位进行。由此可以写出核心性质：

```text
L(x XOR y) = L(x) XOR L(y)
```

只要知道每个单独输入位的输出，就能计算任何输入。128 个位置的完整对应关系，在本例中由七个基向量描述。

### 2.3 位矩阵表达同一件事

把输入位按低位在前排列为：

```text
(r0, ℓ0, ℓ1, ℓ2, ℓ3, ℓ4, w0)
```

行坐标 i 有三位，列坐标 j 有四位。上一张表等价于下面的二元矩阵；每行指定一个输出位从哪些输入位取得贡献：

```text
         r0  ℓ0  ℓ1  ℓ2  ℓ3  ℓ4  w0
 i0      0   0   0   0   1   0   0
 i1      0   0   0   0   0   1   0
 i2      0   0   0   0   0   0   1
 j0      1   0   0   0   0   0   0
 j1      0   1   0   0   0   0   0
 j2      0   0   1   0   0   0   0
 j3      0   0   0   1   0   0   0
```

例如第一行得到 `i0=ℓ3`，第四行得到 `j0=r0`。**每一列就是一个基向量拆成二进制后的结果。** 基向量中的 `(0,4)`，相当于行坐标三位全零、列坐标的 `j2` 为 1。

Triton 的 `get_matrix_view()` 实际返回的就是这张矩阵。布局组合、反求位置可以转为小规模二元矩阵运算；存储与打印时，基向量又把多个输出位打包成整数，使二维布局更容易阅读。

## 3. 编译器怎样构造和应用映射

### 3.1 Blocked 的三层分布

[`BlockedEncodingAttr::toLinearLayout`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L976)先构造线程局部、warp 内和 CTA 内三层分布，再结合 shape：

```cpp
LinearLayout ctaLayout =
    identityStandardND(S("register"), getSizePerThread(), order) *
    identityStandardND(S("lane"), getThreadsPerWarp(), order) *
    identityStandardND(S("warp"), getWarpsPerCTA(), order);
return combineCtaCgaWithShape(ctaLayout, getCGALayout(), shape);
```

这里的 `*` 将三层分布拼起来。前一层已经覆盖的坐标位保留，后一层使用更高的位继续铺开：

1. **register 层**：`[1,2]` 先覆盖两列，得到列位 0。
2. **lane 层**：按 `order=[1,0]`，先把八个 lane 放到列方向。列位 0 已由 register 使用，因此三个 lane 位落到列位 1、2、3；剩余两个 lane 位落到行位 0、1。
3. **warp 层**：四行已被一个 warp 覆盖，第二个 warp 使用行位 2，得到基向量 `(4,0)`。

[`identityStandardND`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LayoutUtils.cpp#L177)负责按 `order` 分配一层内部的位；Linear Layout 的乘积负责将这些层合起来。这个乘积描述分层扩展，后面介绍的 `compose` 则处理“一个映射的输出再交给另一个映射”。

### 3.2 shape 决定扩展与副本

同一组 Blocked 参数还要配上 tensor 的 shape，才能确定完整映射。仍然保持 `[1,2] / [4,8] / [2,1] / [1,0]`，只改变 shape，原生转换得到：

| shape | register 基向量 | warp 基向量 | 实际分工 |
|---|---|---|---|
| `[8,16]` | `[[0,1]]` | `[[4,0]]` | 每线程两个元素，两个 warp 分别覆盖四行 |
| `[8,32]` | `[[0,1],[0,16]]` | `[[4,0]]` | 每线程再承担右半边两列，共四个元素 |
| `[4,16]` | `[[0,1]]` | `[[0,0]]` | 行数缩小，两组 warp 位置映射到同一批元素 |

第二行中的槽号现在有两位。对于 lane 10、warp 1，四个槽依次对应：

```text
register 0 → (5,4)
register 1 → (5,5)
register 2 → (5,20)
register 3 → (5,21)
```

第三行的零基向量意味着：改变 warp 号，逻辑坐标保持原样。warp 0 与 warp 1 的 lane 10、slot 1 都对应 `(1,5)`。布局在这两个硬件位置安排的是同一个逻辑元素的副本。

源码在 [`combineCtaCgaWithShape`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp#L1447) 中调用 `ensureLayoutNotSmallerThan` 扩展覆盖范围，再调用 `ensureLayoutNotLargerThan` 收缩到所需 shape。这样，Blocked 的基本分工与 tensor 的实际大小接成了完整的映射。

### 3.3 `apply` 逐位计算输出

映射建立后，[`LinearLayout::apply`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LinearLayout.cpp#L891)计算每个输出维度。下面是实际实现中的内层循环：

```cpp
int32_t outVal = 0;
for (auto &[inDim, val] : ins) {
  for (int i = 0; i < getInDimSizeLog2(inDim); i++) {
    if (val & (1 << i))
      outVal ^= getBasis(inDim, i, outDim);
  }
}
```

`inDim` 依次是 register、lane、warp 等输入维度，`val` 是该维的坐标。循环检查每一位；位为 1，就把相应基向量在当前输出维度上的分量 XOR 进去。计算行时选取各基向量的第一项，计算列时选取第二项，正好落实第 2.2 节的手算过程。

配套实验直接调用这个 C++ 实现。下面的 Python 代码创建第 1.2 节的同一份映射，再计算一个位置：

```python
from triton.tools import LinearLayout

L = LinearLayout.from_bases([
    ("register", [[0, 1]]),
    ("lane", [[0, 2], [0, 4], [0, 8], [1, 0], [2, 0]]),
    ("warp", [[4, 0]]),
    ("block", []),
], ["dim0", "dim1"], [8, 16])

print(L.apply({"register": 1, "lane": 10, "warp": 1, "block": 0}))
# {'dim0': 5, 'dim1': 5}
```

这里显式列出基向量，便于对照。完整[观察脚本](../../../../../examples/triton/linear_layout/observe.py)先通过原生 `toLinearLayout` 从 Blocked encoding 生成这些基向量，再调用映射运算。

## 4. 映射组合与 XOR Swizzle

### 4.1 将行位混入列位

有些布局需要把多个坐标位混合起来。例如一种 XOR swizzle 使用：

```text
T(i,j) = (i, j XOR i)
```

在 `8×16` 范围内，i 使用三位、j 使用四位。T 保持行坐标，把行的三位分别 XOR 到列的低三位。它的基向量为：

```text
输入 dim0 的基：[(1,1), (2,2), (4,4)]
输入 dim1 的基：[(0,1), (0,2), (0,4), (0,8)]
```

例如 `i=5, j=5`。行的第 0、2 位同时贡献 `(1,1)`、`(4,4)`；列的第 0、2 位贡献 `(0,1)`、`(0,4)`：

```text
T(5,5) = (1,1) XOR (4,4) XOR (0,1) XOR (0,4)
       = (5,0)
```

列坐标中的两个 1 各出现两次，被 XOR 抵消。这时若使用带进位的整数加法，就会得到错误的列坐标 10。swizzle 的位混合说明了 Linear Layout 为什么采用二元域。

### 4.2 组合只需变换基向量

现在先使用 L 把线程位置变成 `(i,j)`，再使用 T 改变坐标：

```text
硬件位置 p ──L──→ (i,j) ──T──→ (i,j XOR i)
```

Triton 的写法是：

```python
C = L.compose(T)     # C(p) = T(L(p))
```

因为 T 保持 XOR 关系，可以把 L 的每个基向量分别交给 T，再把结果作为 C 的基向量。原生执行得到：

```text
register: [(0,1)]
lane:     [(0,2), (0,4), (0,8), (1,1), (2,2)]
warp:     [(4,4)]
```

前三个 lane 基只改变列，保持原样；`(1,0)` 经 T 变成 `(1,1)`，`(2,0)` 变成 `(2,2)`，warp 的 `(4,0)` 变成 `(4,4)`。于是 `C(1,10,1,0)` 直接得到 `(5,0)`，与先算 L 再算 T 相同。

[`LinearLayout::compose`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LinearLayout.cpp#L908)正是这样实现的：逐个取当前映射的基向量，将各分量标上输出维度名，然后调用 `outer.apply(bases)`，保存为新基。输入输出维度名把两层接起来，当前映射的 `dim0/dim1` 必须能对应外层映射的输入。

这个过程只处理七个基向量，就完成了 128 个位置的整体组合。组合在编译器内部完成，后续生成代码可以直接使用合并后的坐标关系。

## 5. 布局转换怎样找到值的来源

### 5.1 源布局和目标布局

保持 `8×16` shape，将每线程的基本块从 `[1,2]` 改成 `[1,1]`：

```mlir
#dst = #ttg.blocked<{
  sizePerThread = [1, 1],
  threadsPerWarp = [4, 8],
  warpsPerCTA = [2, 1],
  order = [1, 0]
}>
```

目标基本分工只覆盖八列，剩下八列通过第二个寄存器槽承担。把源映射记为 S、目标映射记为 D：

```text
S(r,ℓ,w,0) = (4*w + ℓ//8, 2*(ℓ%8) + r)
D(r,ℓ,w,0) = (4*w + ℓ//8,   ℓ%8   + 8*r)
```

两种布局每线程都持有两个元素。S 的两个槽相邻，D 的两个槽相隔八列。真实 IR 用一条操作表达这次分工变化：

```mlir
%y = ttg.convert_layout %x
  : tensor<8x16xf32, #src> -> tensor<8x16xf32, #dst>
```

输入输出都表示相同的 `8×16` 张量，变化的是每个元素由哪个位置持有。完整[示例 IR](../../../../../examples/triton/linear_layout/convert.mlir)包含两个编码、模块属性和函数，已通过原生工具解析与验证。

![同一元素在源布局与目标布局中的位置](../images/linear_layout_conversion.svg)

图中只展开第 5 行。S 的 lane 10、slot 1 保存元素 `(5,5)`；D 的 lane 13、slot 0 需要这个元素。转换必须让目标位置取得源位置的值。

### 5.2 从目标位置反求源位置

对任意目标位置 p，先算 `D(p)` 得到它需要的元素，再反求 S 中持有该元素的位置：

```text
目标位置 p ──D──→ 逻辑元素 ──S 的逆──→ 源位置 q

S(q) = D(p)
```

在两个布局都一一对应时，这就是 `q = S⁻¹(D(p))`。Triton 的接口写成：

```python
conversion = D.invert_and_compose(S)
```

这里反求的是参数 S。接口的稳定判断方式是检查等式：`S(conversion(p)) == D(p)`。

先将 D 得到的行列代回 S，得到整张来源表的计算公式：

```text
source_register = target_lane % 2
source_lane     = 8*(target_lane//8) + (target_lane%8)//2
                  + 4*target_register
source_warp     = target_warp
```

以 `target_register=0, target_lane=13, target_warp=1` 为例：目标需要 `(5,5)`；公式得到源 slot 1、lane 10、warp 1。原生 `invert_and_compose` 与 `apply` 的输出正是：

```text
{'register': 1, 'lane': 10, 'warp': 1, 'block': 0}
```

第 5 行全部目标位置的来源如下，表中每项为“源 lane / 源 slot”，warp 均为 1：

| 目标 lane | 目标 slot 0 的来源 | 目标 slot 1 的来源 |
|---|---|---|
| 8 | 8 / 0 | 12 / 0 |
| 9 | 8 / 1 | 12 / 1 |
| 10 | 9 / 0 | 13 / 0 |
| 11 | 9 / 1 | 13 / 1 |
| 12 | 10 / 0 | 14 / 0 |
| 13 | 10 / 1 | 14 / 1 |
| 14 | 11 / 0 | 15 / 0 |
| 15 | 11 / 1 | 15 / 1 |

编译器保存的转换本身也是 Linear Layout。它的输入是目标硬件坐标，输出已经变成源硬件坐标：

```text
输入位             输出 (source_register, source_lane, source_warp, source_block)
register=1         (0,4,0,0)
lane=1             (1,0,0,0)
lane=2             (0,1,0,0)
lane=4             (0,2,0,0)
lane=8             (0,8,0,0)
lane=16            (0,16,0,0)
warp=1             (0,0,1,0)
```

例如第一行表示目标 slot 从 0 切到 1 时，来源 lane 的第 2 位切换；第二行表示目标 lane 的最低位决定来源 slot。它们与上面的整数公式表达相同关系。

### 5.3 从来源映射到通信范围

[`minimalCvtLayout`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Analysis/Utility.cpp#L1274)实际调用了上述运算：

```cpp
auto comp = dstLayout.invertAndCompose(srcLayout);
```

然后尝试从外到内去掉保持不变、可独立分离的硬件维度。对本例，block 和 warp 都原样保留，可以从待实现的转换中消去；剩下的关系涉及 lane 和 register。

这一步把来源关系变成代码生成的选择依据：

| 转换涉及的位置变化 | 需要处理的事情 | 主要成本 |
|---|---|---|
| 所有位置相同 | 直接沿用已有值 | 无数据交换 |
| 只有 register 改变 | 重排线程局部的值 | 局部值的组织与使用 |
| lane 改变，warp 保持 | 让同一 warp 的线程交换值 | shuffle 指令，或选用 shared 路径的成本 |
| warp 改变 | 在 CTA 内跨 warp 交接 | shared 读写与相应同步 |

实际 [`ConvertLayoutOpConversion::matchAndRewrite`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L36)先取得 `minimalCvtLayout`，再检查剩余维度。包含 warp/block 时进入 shared 搬运路径；包含 lane 时，进一步用 `cvtNeedsWarpShuffle` 等判断选择 warp 内交换或 shared；只有 register 时调用 `transferWithinThread`。

因此 Linear Layout 为 lowering 提供了“谁需要谁的值”这一事实，目标实现再决定怎样交换。不同布局带来的通信成本也由这份对应关系显现出来。

## 6. 重复元素与伪逆

### 6.1 覆盖全部元素和每个元素只有一个位置

前面 `[8,16]` 的映射是一一对应的，S 的逆能唯一找到每个元素的位置。第 3.2 节的 `[4,16]` 情况则有 128 个硬件位置、64 个逻辑元素：两个 warp 各保存一份相同 tile，warp 位的基向量为零。

这里需要区分两个性质：

- **满射（surjective）**：每个逻辑元素都能从某个硬件位置找到。
- **单射（injective）**：不同硬件位置对应不同逻辑元素。

这份 `[4,16]` 布局是满射，却存在副本，因此不是单射。原生接口返回：

```text
is_surjective() = True
is_injective()  = False
is_invertible() = False
```

寻找元素 `(1,5)` 时，warp 0、lane 10、slot 1 和 warp 1 的同一 lane/slot 都可作为来源。此时“逆向寻找”需要选一个副本。

### 6.2 伪逆选取合法来源

`pseudoinvert()` 为每个逻辑元素选择一个硬件位置，保证再次应用原布局后回到原元素：

```text
逻辑元素 x → 选一个持有者 p → 原布局(p) = x
```

对 `[4,16]` 的重复布局 R，实际结果为：

```python
R.pseudoinvert().apply({"dim0": 1, "dim1": 5})
# {'register': 1, 'lane': 10, 'warp': 0, 'block': 0}
```

任意一个副本都能满足元素对应；这里选了 warp 0。若从 warp 1 的位置出发，先映到逻辑元素、再用这个伪逆返回，就会落到 warp 0。这解释了伪逆保留什么：**它找回同一元素的一个持有者，原来选择的是哪个副本可能发生变化。**

### 6.3 相同副本分布优先保留本地来源

若源与目标都采用 R，warp 1 已经持有需要的值，转换可以直接使用本地副本。原生执行：

```python
R.invert_and_compose(R).apply(
    {"register": 1, "lane": 10, "warp": 1, "block": 0})
# {'register': 1, 'lane': 10, 'warp': 1, 'block': 0}
```

这个结果保留了 warp 1。原因在 [`invertAndCompose`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LinearLayout.cpp#L1038)的副本处理：它先比较两份布局中同名输入维度对输出的贡献。

```cpp
auto aSub = A.sublayout(dim, outDims);
auto bSub = B.sublayout(dim, outDims);
if (aSub.equalIgnoringOutDimSizes(bSub))
  identityDims.push_back(dim);
```

被识别出的相同维度保留恒等映射，剩余部分交给 `lstsq` 求解。对源 S、目标 D，它求的是二元矩阵方程 `S*C=D`：找到 C，使每个目标输入位产生正确的源坐标贡献。实现对拼接矩阵做二元行消元，存在自由变量时将其置零，再把保留的恒等维度加回来。

这也解释了两种实际结果的差别：单独求 R 的伪逆时，可以选 warp 0；将 R 转换到 R 时，同名 warp 维的分布一致，直接保留 warp 号，消除了本来可以避免的跨 warp 传递。

## 7. 从寄存器位置到共享内存地址

布局变换经常通过共享内存交接。生产者要把每个元素存到一个地址，消费者再从同一个地址取出它。只要两端都对应到相同逻辑元素，就能利用同一套映射运算计算地址。

### 7.1 定义 shared offset 的含义

先定义一个行主序映射 F，把共享内存的元素偏移 o 转为 `8×16` 坐标：

```text
F(o) = (o//16, o%16)
```

偏移的低四位控制列，高三位控制行，因此它的七个基向量依次是：

```text
offset: [(0,1),(0,2),(0,4),(0,8),(1,0),(2,0),(4,0)]
```

再接上第 4 节的 XOR swizzle：

```text
M = F.compose(T)
M(o) = (o//16, (o%16) XOR (o//16))
```

M 表示“共享内存偏移 o 存的是哪个逻辑元素”。反求给定 `(i,j)` 的偏移，得到 `o=16*i+(j XOR i)`。这是一个用于展示映射组合的具体 shared 排列；采用哪种 swizzle、能减少多少 bank 冲突，需要结合访问模式分析，见 [Shared 布局](./shared.md)。

### 7.2 生产者与消费者使用同一地址

生产者布局为 S，消费者布局为 D，则两边分别计算：

```python
store_offset = S.invert_and_compose(M)
load_offset  = D.invert_and_compose(M)
```

两个映射都以硬件位置为输入，以 shared offset 为输出：

```text
生产者位置 ──S──→ 逻辑元素 ──反求 M──→ shared offset
消费者位置 ──D──→ 逻辑元素 ──反求 M──→ shared offset
```

以元素 `(5,5)` 为例：

| 一端 | 持有或需要该元素的位置 | 算出的 shared 元素偏移 |
|---|---|---:|
| 生产者 S | warp 1、lane 10、slot 1 | `16*5 + (5 XOR 5) = 80` |
| 消费者 D | warp 1、lane 13、slot 0 | `16*5 + (5 XOR 5) = 80` |

对于 `f32`，该元素偏移对应 shared 基址后的 320 字节。两端线程不同，却读写同一位置，由此完成值的交接。

实际 shared 转换的实现中也能看到这条关系，例如 [`srcLayout.invertAndCompose(smem)`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp#L188)。完整 lowering 还要选择 shared 布局、分批搬运并安排同步；Linear Layout 负责将选定的布局接成可生成地址的映射。

统一表示由此贯穿了整个过程：Blocked 等编码产生硬件到逻辑坐标的映射；基向量计算与组合保留元素对应；逆向组合找出来源或存储地址；代码生成使用这些结果实施重排、交换和搬运。

## 8. 观察与练习

### 8.1 运行原生映射实验

使用 [Triton 3.8.0 环境](../guides/version_baseline.md)，从 blog 根目录执行：

```bash
python examples/triton/linear_layout/observe.py
```

[脚本](../../../../../examples/triton/linear_layout/observe.py)直接调用 `libtriton` 中的布局转换和代数运算，依次打印编码、基向量、位矩阵、shape 对照、组合结果、来源表和副本选择。结果写入 `examples/triton/runs/linear_layout/`。正文使用的[完整输出](../../../../../examples/triton/results/linear_layout/observations.txt)、[类型表示](../../../../../examples/triton/results/linear_layout/tensor_types.txt)和[全部 128 个位置的来源](../../../../../examples/triton/results/linear_layout/positions.json)已保存，可直接对照。

### 8.2 两个布局修改

先预测，再分别运行并对照基向量与来源。两条命令使用独立的输出目录：

1. 保持源布局的 shape 和各层大小，只把 `order` 改成 `[0,1]`。写出五个 lane 基向量，求 warp 1、lane 10、slot 1 对应的 `(i,j)`。解释行列分别使用了 lane 的哪几位。
2. 恢复源布局，将目标布局改为 `threadsPerWarp=[8,4]`、`warpsPerCTA=[1,2]`，其余参数保持正文设置。求目标 warp 0、lane 0、slot 1 的来源；检查整张映射是否仍保留 warp 号，据此判断通信范围怎样变化。

```bash
python examples/triton/linear_layout/observe.py \
  --source-order 0 1 --output examples/triton/runs/linear_order

python examples/triton/linear_layout/observe.py \
  --target-threads 8 4 --target-warps 1 2 \
  --output examples/triton/runs/linear_warp
```

观察输出中的 `Positions whose hardware coordinate changes`，再从 `positions.json` 找到具体发生变化的位置。解释以两端逻辑坐标相同为依据。

## 9. 实现边界与资料

- Linear Layout 处理二进制位上的线性关系，维度大小采用 2 的幂。运行时尾部的有效范围由 mask 等机制表达；带进位的任意整数地址函数还需要其他索引运算。
- `register` 是布局中的线程局部元素槽。最终物理寄存器编号和分配由后续目标工具链落实。
- 本文实际运行了原生 encoding 转换、映射代数以及示例 IR 的解析/验证，穷举核对了主例的 128 个位置。观察实验执行在编译器进程中；本文未测量 GPU 通信性能，也未把计算出的来源表当作最终指令序列。版本、配置与检查范围见[报告](../../../../../examples/triton/results/linear_layout/report.json)。

进一步查阅：[LinearLayout.h 的表示与接口契约](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Tools/LinearLayout.h)、[LinearLayout.cpp 的映射运算](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Tools/LinearLayout.cpp)、[Python 原生绑定](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/linear_layout.cc)。具体通信实现接续[布局转换与通信](./conversions.md)。
