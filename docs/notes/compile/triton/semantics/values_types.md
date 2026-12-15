---
order: 10
title: 块值、类型与广播
---

# 块值、类型与广播

Triton 用块值表达一个 program 内的一组计算。读懂块表达式，需要同时确定两件事：**输出位置对应哪些输入位置，以及这些位置上的算术采用什么类型。** 前者由形状和广播决定，后者由类型提升、显式转换和操作自身的规则决定。

例如，把 `[4,1]` 的行号与 `[1,8]` 的列号组合起来，可以得到 `[4,8]` 的地址偏移。编译器先检查形状，建立位置对应，再生成有类型的运算。后续线程布局负责把这些逻辑位置分给线程；当前这一层先规定要算出哪些值。

## 1. 编译时常量、设备标量与块值

下面三个对象都可能出现在一段 kernel 中，却承担不同工作：

| 对象 | 例子 | 编译器知道什么 | 执行时取得什么 |
|---|---|---|---|
| 编译时常量 | `BLOCK: tl.constexpr = 8` | 常量值，可以用于块形状、分支选择 | 常量已用于生成程序 |
| 设备标量 | 参数 `n: i32`，`tl.program_id(0)` | 类型以及可证明的属性 | 本次调用的长度、当前实例编号 |
| 块值 | `tl.arange(0,8)`，`tl.load(ptrs)` | 静态形状、元素类型、定义它的操作 | 各逻辑位置的值 |

一个块类型由形状和元素类型组成。例如 `tensor<8xf32>` 表示八个 FP32 逻辑位置。这个类型本身没有说明数据从哪里来：它可以来自一次加载，也可以来自常量、索引算术或前一个计算。

```python
j = tl.arange(0, 8)        # 八个整数索引
p = x + j                 # 八个指针，偏移单位是 x 的元素
v = tl.load(p)            # 八个从设备存储读出的值
s = tl.sum(v, axis=0)     # 沿唯一的轴合并，得到标量
```

`j` 的值可以由程序生成，`v` 则有明确的读取效果。块变量保存一个逻辑结果；实现时它的不同元素可能分布在不同线程的寄存器中。

### 1.1 静态块形状与动态有效长度

块长与有效长度可以分开。长度为 5 的输入用一个长度为 8 的块处理时，形状仍是 `[8]`，其中五个位置加载有效输入，三个位置由 mask 和填充值处理。后续调用把有效长度改为 6，也可以沿用这套块形状。

`tl.arange(0, BLOCK)` 要求端点在编译时确定，并对范围施加二次幂约束。实际编译两种错误输入得到：

```text
tl.arange(0, 6)
  → arange's range must be a power of 2

tl.arange(0, n)    # n 是运行时 i32 参数
  → arange's arguments must be of type tl.constexpr
```

这样的约束让编译器在生成程序时就能组织固定数量的位置、布局和局部值。实际张量的长度可以是任意合法值，由 mask 或循环覆盖。块形状与问题规模如何配合，在[算法边界](../design/algorithm_boundaries.md)继续展开。

## 2. 广播建立输出到输入的对应

逐元素二元运算要求两个输入能够对应到共同形状。广播按两个步骤检查：先在较短形状的左侧补 1，使维数相同；然后逐维比较，维度相等可以对应，其中一方为 1 时沿这一维复用该输入。

```python
row = tl.arange(0, 4)[:, None]   # [4,1]
col = tl.arange(0, 8)[None, :]   # [1,8]
offset = row * stride + col     # [4,8]
```

共同形状是 `[4,8]`。输出位置 `(i,j)` 读取 `row[i,0]` 和 `col[0,j]`，得到 `i*stride+j`。设 `stride=10`，结果为：

```text
[ 0,  1,  2,  3,  4,  5,  6,  7]
[10, 11, 12, 13, 14, 15, 16, 17]
[20, 21, 22, 23, 24, 25, 26, 27]
[30, 31, 32, 33, 34, 35, 36, 37]
```

`[:,None]` 与 `[None,:]` 明确了哪一维是行、哪一维是列。直接将 `[4]` 与 `[8]` 相加时，两个形状在同一维发生冲突，编译器报告：

```text
Cannot make_shape_compatible: incompatible dimensions at index 0: 4 and 8
```

同样，给 `[4,8]` 矩阵添加长度为 4 的逐行偏置，应先把偏置变为 `[4,1]`；长度为 8 的逐列偏置可以直接按 `[8]` 广播。轴的位置决定含义。

### 2.1 语义检查怎样生成广播操作

[`broadcast_impl_value`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L727)先处理标量与块、维数不一致的情况，再逐维建立共同形状：

```python
ret_shape = []
for i, left in enumerate(lhs_shape):
    right = rhs_shape[i]
    if left == 1:
        ret_shape.append(right)
    elif (right == 1) or (right == left):
        ret_shape.append(left)
    else:
        raise ValueError("Cannot make_shape_compatible: incompatible dimensions "
                         "at index " + str(i) + ": " + str(left) + " and " + str(right))
```

需要扩展的输入随后通过 builder 创建广播。上面 `row*stride+col` 的[实际 TTIR](../../../../../examples/triton/results/value_semantics/broadcast/kernel.ttir.txt)包含：

```mlir
%4 = tt.splat %arg1 : i32 -> tensor<4x1xi32>
%5 = arith.muli %1, %4 : tensor<4x1xi32>
%6 = tt.broadcast %5 : tensor<4x1xi32> -> tensor<4x8xi32>
%7 = tt.broadcast %3 : tensor<1x8xi32> -> tensor<4x8xi32>
%8 = arith.addi %6, %7 : tensor<4x8xi32>
```

这里 `%arg1` 是标量 stride，`%1` 是行号块，`%3` 是列号块。`tt.splat` 把一个标量对应到块中各位置；`tt.broadcast` 扩展已有块的长度为 1 的轴；`arith.addi` 最后逐位置相加。它们保留的是逻辑复用关系，后端可以在各线程计算索引或复用已有局部值，整个过程无需分配一份全局行号矩阵。

## 3. 类型选择决定在哪里舍入

形状能够对应后，算术还需要共同的元素类型。语义层确定计算类型，将输入转换到该类型，再建立运算。**输出存储的类型可以与计算类型不同。**

例如，`x` 是 INT32，`y` 是 FP16，输出指针是 FP32：

```python
i = tl.arange(0, 8)
v = tl.load(x + i) + tl.load(y + i)
tl.store(out + i, v)
```

实际生成的关键操作是：

```mlir
%7 = arith.sitofp %3 : tensor<8xi32> to tensor<8xf16>
%8 = arith.addf %7, %6 : tensor<8xf16>
```

写入前再出现：

```mlir
%11 = arith.extf %8 : tensor<8xf16> to tensor<8xf32>
tt.store %10, %11 : tensor<8x!tt.ptr<f32>>
```

整数先转 FP16，加法也使用 FP16；写出 FP32 时，只是把已经得到的 FP16 结果扩展为更宽类型。若整数转换或加法已经舍入，最后扩展无法恢复这些信息。要让加法使用 FP32，应在相加前显式转换操作数。

### 3.1 块与块的常见组合

固定 3.8.0 实现中，普通加减乘的几种常见组合如下。表中两边都是设备值，字面量的处理在下一节说明。

| 输入类型 | 计算类型 | 对应行为 |
|---|---|---|
| INT32、FP16 | FP16 | 整数先转半精度 |
| FP16、FP32 | FP32 | 半精度扩展后参与计算 |
| FP16、BF16 | FP16 | 使用同宽浮点的专门规则 |
| INT32、UINT32 | UINT32 | 使用同宽整数的符号规则 |

这些是语言的转换规则，不是在寻找“能够无损包含两个输入范围的类型”。例如负 INT32 参与 UINT32 运算时，后续按无符号值解释；FP16 和 BF16 混合运算也可能失去 BF16 的较大指数范围。

[`computation_type_impl`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L68)的 FP16 分支还明确区分除法与取余：

```python
if a_ty.is_fp16() or b_ty.is_fp16():
    if div_or_mod:
        return tl.float32
    else:
        return tl.float16
```

所以两个 FP16 块相加与相除，可以采用不同的计算类型。配套的 [FP16 除法产物](../../../../../examples/triton/results/value_semantics/f16_div/kernel.ttir.txt)先把输入扩展为 FP32，再执行浮点除法。

### 3.2 字面量参与算术

`v + 1` 中的 `1` 是编译时数值。语义层对字面量和 `constexpr` 使用单独的规则：当标量类别不高于块元素的类别时，通常由块类型主导转换，再应用对应运算的特殊处理。

于是 FP16 块加整数常量 1，实际 IR 使用 FP16 常量和 FP16 加法。这个规则让日常写法无需因一个宿主整数常量就扩大整块计算。

较高类别的字面量则可能推动提升，例如整数块与浮点字面量参与算术。精度、溢出或符号很重要时，用显式转换写出期望类型，再检查生成 IR 中的转换和算术操作。

## 4. 归约有自己的类型规则

归约的累加类型决定合并过程在哪里舍入，应该直接查看归约操作的类型。固定 Triton 3.8.0 的 `tl.sum` 在没有显式 dtype 时会提升部分窄整数，**FP16 输入默认仍以 FP16 求和**。

[`standard.py`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/standard.py#L272)先选择归约类型，指定了 dtype 就使用它；否则检查是否需要扩大整数。实际默认 FP16 例子生成：

```mlir
%4 = "tt.reduce"(%3) <{axis = 0 : i32}> ({
^bb0(%arg2: f16, %arg3: f16):
  %6 = arith.addf %arg2, %arg3 : f16
  tt.reduce.return %6 : f16
}) : (tensor<8xf16>) -> f16
%5 = arith.extf %4 : f16 to f32
```

归约 region 的两个参数、加法和返回值都是 `f16`。最后的 `extf` 来自 FP32 输出指针。

想以 FP32 合并，可以明确写：

```python
v = tl.load(x + tl.arange(0, 8)).to(tl.float32)
s = tl.sum(v, 0)
tl.store(out, s)
```

此时输入先转为 FP32，归约 region 也使用 FP32。给 `tl.sum` 显式传入 `dtype=tl.float32` 可以表达同样的累加类型要求。

使用八个 FP16 的 `10000`，RTX 4060 Laptop 上的实际结果为：

| 写法 | 合并类型 | 写到 FP32 输出的值 |
|---|---|---:|
| `tl.sum(v,0)` | FP16 | `inf` |
| `tl.sum(v,0,dtype=tl.float16)` | FP16 | `inf` |
| `tl.sum(v.to(tl.float32),0)` | FP32 | `80000` |

八个数的和超过 FP16 最大有限值。显式 FP32 累加避免了这次范围溢出；输出类型相同，合并过程不同，结果便不同。浮点合并顺序和误差累积在[浮点归约](./reduction_numerics.md)继续讨论。

## 5. 编译时与设备算术的边界

同一个 Python 运算符还可能在不同阶段执行。纯编译时整数 `-7 // 3` 遵循 Python 向下取整规则，得到 -3；设备有符号整数除法向零截断，输入 -7 时得到 -2。

配套程序把两种结果写到不同位置，实际 TTIR 分别包含：

```mlir
%c-3_i32 = arith.constant -3 : i32
```

以及：

```mlir
%2 = arith.divsi %0, %c3_i32 : i32
tt.store %1, %2 : !tt.ptr<i32>
```

前一个结果已经算好；后一个 `%0` 来自设备加载，要在执行时完成除法。设备对照得到 `[-3,-2]`。当一个变量从 `constexpr` 改成运行时值时，需要核对运算的阶段语义，而不仅看是否多生成了一个参数。

## 6. 形状变化与元素次序

广播建立复用关系，reshape 和转置则改变坐标对应。对于按序 reshape，长度 8 的块变成 `[2,4]`，新位置 `(1,2)` 对应旧下标 `1*4+2=6`。再转置为 `[4,2]`，这个值位于 `(2,1)`。

`expand_dims` 只插入长度为 1 的轴；`permute` 交换逻辑轴；reshape 在保持元素总数的前提下改变坐标分解。Triton 的 reshape 还提供允许重排的选项，使用时应按该选项的契约判断次序。这里采用默认保持次序的情况。

元素对应确定后，实际代价取决于布局。目标位置的值已经在本线程时可以重组局部值；来自其他线程时可能需要通信。形状语义与执行分布会在布局章节接起来。

## 7. 观察与局部任务

[观察脚本](../../../../../examples/triton/value_semantics/observe.py)编译十种有效程序和三种应被拒绝的程序，保存真实 TTIR、TTGIR、LLVM 与 PTX。从 blog 根目录执行：

```bash
python examples/triton/value_semantics/observe.py
```

先对照 `broadcast` 中的 `splat/expand_dims/broadcast`，再对照 `i32_f16` 中的输入转换、加法类型和输出转换。最后比较 `sum_default` 与 `sum_fp32` 的归约 region。默认结果保存在 `examples/triton/runs/value_semantics/`；匹配 SM89 设备时加 `--check` 可重现求和与除法的四组数值对照。

1. 把广播程序中的 `[4,1]` 和 `[1,8]` 改为 `[8,1]` 和 `[1,4]`，同步修改输出的行步长。写出位置 `(5,2)` 对应的 offset，再编译核对两个广播的形状。
2. 在 `add_values` 中，把两份输入都显式转为 FP32 后再相加。保持 INT32/FP16 输入与 FP32 输出签名，比较 `sitofp` 的目标类型和 `addf` 的类型。

## 8. 版本与验证范围

本篇固定 Triton 3.8.0 / `c01b6774b1865984607d89d89d3a10833de92037`。十组有效程序离线编译到 SM89，三组错误输入在语义检查时被拒绝；三种归约与一次设备/编译期整数除法完成 GPU 数值检查，见[记录](../../../../../examples/triton/results/value_semantics/report.json)。类型规则以该版本语义实现和实际产物为依据；不同运算的额外规则应分别检查。下一篇讨论[地址、掩码与边界访问](./addresses_masks.md)。
