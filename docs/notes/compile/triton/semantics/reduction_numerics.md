---
order: 40
title: 浮点归约与可重复性
---

# 浮点归约与可重复性

归约的实现需要同时解决两件事：把属于同一结果的元素合到一起，以及决定这些元素按什么顺序、用什么精度合并。线程布局影响前一件事，也会改变后一件事。两个 kernel 都计算 `sum(x)`，却可能因为局部配对不同而得到不同的浮点结果。

理解这层关系，才能判断一次归约优化是否适合应用：它减少了多少通信，改变了哪些舍入，又是否满足结果所需的精度。下面先解释舍入和分组，再用同一份真实 kernel 对照两种布局、两种累加类型。通信指令怎样生成，接在[并行归约的分层实现](../scheduling/reduction.md)继续展开。

## 1. 浮点加法怎样改变求和结果

### 1.1 每次加法都要舍入

FP32 用有限位数保存有效数字。数值变大时，相邻可表示数之间的间隔也变大。在 `1e8` 附近，FP32 的间隔是 8，所以按最近值舍入时：

```text
FP32(100000000 + 1) = 100000000
FP32(-100000000 + 1) = -100000000
```

这里的两个 1 都被舍掉了。把四个 FP32 输入 `[1e8, 1, -1e8, 1]` 分成两种求和树，会产生不同结果：

| 最早的配对 | 第一层 FP32 结果 | 最后相加 |
|---|---|---:|
| `(1e8 + 1)`、`(-1e8 + 1)` | `1e8`、`-1e8` | 0 |
| `(1e8 + -1e8)`、`(1 + 1)` | 0、2 | 2 |

每一步都可以正确执行 FP32 加法，整棵树仍然得到不同的答案。决定差异的是**哪些数先相遇**。NVIDIA 的[浮点说明](https://docs.nvidia.com/cuda/floating-point/index.html#operations-and-accuracy)也用这种逐步舍入解释运算顺序的影响。

### 1.2 并行实现怎样决定配对

Triton 的归约 lowering 先合并一个线程持有的值，再合并同一 warp 中的局部结果，剩余部分通过跨 warp 通信继续合并。这形成了三层可能的括号：

```text
输入元素的线程分布
    ↓
线程内的局部求和树
    ↓
warp 内交换与合并
    ↓
需要时合并不同 warp 的部分和
```

让每线程持有更多归约元素，通常能先在寄存器中缩减数据，减少后面的交换；同时，它也把更多配对提前到了线程内部。因此，布局选择既有通信成本，也有数值后果。

## 2. 同一输入，两种真实归约树

[配套 kernel](../../../../../examples/triton/reduction_numerics/observe.py)使用 Gluon 固定布局，让数值差异能够准确归因。输入块长 128，四个 warp，输入为 FP32，输出统一保存为 FP64。归约前的 `ACC` 决定实际累加精度：

```python
@gluon.jit
def sum_values(x, out, n, LAYOUT: gl.constexpr, ACC: gl.constexpr):
    i = gl.arange(0, 128, layout=LAYOUT)
    v = gl.load(x + i, i < n, other=0).to(ACC)
    s = gl.sum(v, 0)
    gl.store(out, s)
```

先固定 `ACC=gl.float32`，只改变 `LAYOUT`：

```python
BlockedLayout([1], [32], [4], [0])  # 每线程连续持有一个位置
BlockedLayout([4], [32], [4], [0])  # 每线程连续持有四个位置
```

测试输入的前四项是 `[1e8, 1, -1e8, 1]`，其余 124 项为 0。Triton 3.8.0 在 RTX 4060 Laptop、`sm_89` 上的[实测结果](../../../../../examples/triton/results/reduction_numerics/report.json)是：第一种布局得到 **2**，第二种得到 **0**。

### 2.1 每线程一个位置：先在 lane 之间抵消

第一种布局覆盖位置 `32 * warp + lane`。前四个非零输入分别位于 warp 0 的 lane 0、1、2、3；每个线程只有一个输入，直接进入 warp 归约。

实际生成的交换距离依次为 `16、8、4、2、1`，每次与 `lane xor distance` 的伙伴合并。前三轮只把这些值与 0 相加。距离到达 2 时：

| lane | 原来的非零值 | 距离 2 的伙伴值 | 局部结果 |
|---:|---:|---:|---:|
| 0 | `1e8` | `-1e8` | 0 |
| 1 | 1 | 1 | 2 |
| 2 | `-1e8` | `1e8` | 0 |
| 3 | 1 | 1 | 2 |

最后距离 1 的交换把 0 与 2 合并，warp 0 得到 2。其他三个 warp 的部分和为 0，跨 warp 合并后仍为 2。

### 2.2 每线程四个位置：先在线程内部丢失小增量

第二种布局中，lane `l` 持有 `4*l + r`，`r=0..3`。128 个元素已经由一个 warp 覆盖，其余 warp 对应副本；前四个输入全部落到 lane 0 的四个寄存器槽。

编译器首先把这四个值两两合并。生成的 [LLVM IR](../../../../../examples/triton/results/reduction_numerics/spt4_fp32/kernel.llir)中，四个加载值 `%25/%27/%29/%31` 的关系是：

```llvm
%32 = fadd float %25, %27, !dbg !18
%33 = fadd float %29, %31, !dbg !18
%34 = fadd float %32, %33, !dbg !18
```

也就是先算 `(x0+x1)` 和 `(x2+x3)`，再合并两个局部和。两个 1 已在这一步被舍掉，lane 0 的结果成为 0。后续线程间交换接收到的是这个 0，再怎样与其他零值合并，都无法恢复丢失的增量。

对应 [PTX](../../../../../examples/triton/results/reduction_numerics/spt4_fp32/kernel.ptx)也保留了这三次有依赖的加法：

```ptx
add.rn.f32 	%r13, %r1, %r3;
add.rn.f32 	%r14, %r4, %r5;
add.rn.f32 	%r15, %r13, %r14;
```

`rn` 表示最近值、偶数舍入。此时差异已经发生在线程的局部运算中，整个实验没有使用原子加法。

### 2.3 源码怎样形成这棵局部树

[ReduceOpToLLVM.cpp 的 `reduceWithinThreads`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp#L232)先从布局取得每线程沿归约轴持有的数量：

```cpp
unsigned axisPack = basesPerDim[axis];
if (axisPack == 1) {
  return {std::move(layout), std::move(accs)};
}
```

`axisPack=1` 时没有线程内合并。`axisPack=4` 时，四个寄存器值被收集到 `vals`，再交给局部树：

```cpp
auto acc =
    treeReduce(loc, rewriter, combineRegion, std::move(vals), arity);
```

`combineRegion` 就是 `tt.reduce` 中的加法 region；`arity` 决定一组先合并几个值。固定版本 NVIDIA 路径使用[默认的二叉树](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h#L113)。`treeReduce` 每轮将相邻的两个值合成一个，直到剩下一份结果：

```text
[x0, x1, x2, x3] → [x0+x1, x2+x3] → [(x0+x1)+(x2+x3)]
```

布局规定四个值属于谁，局部树规定四个值怎样合并；两项信息一起解释了实际输出。

## 3. 累加精度与输出精度

提高最终输出的类型，只能精确保存已经计算出的结果。要降低中间加法的舍入损失，需要在归约之前提升类型。

### 3.1 归约之后转 FP64

前面的 FP32 累加配置已经使用 FP64 输出指针。它的[真实 TTGIR](../../../../../examples/triton/results/reduction_numerics/spt4_fp32/clean.mlir)如下：

```mlir
%6 = "tt.reduce"(%5) <{axis = 0 : i32}> ({
^bb0(%arg3: f32, %arg4: f32):
  %8 = arith.addf %arg3, %arg4 : f32
  tt.reduce.return %8 : f32
}) : (tensor<128xf32, #blocked>) -> f32
%7 = arith.extf %6 : f32 to f64
tt.store %arg1, %7 : !tt.ptr<f64>
```

加法输入、加法结果与 `tt.reduce.return` 都是 `f32`。最后的 `extf` 把 FP32 的 0 精确转换成 FP64 的 0，无法找回两次舍入丢失的 1。

### 3.2 归约之前转 FP64

把 kernel 的 `ACC` 改为 `gl.float64`，转换移到归约之前。下面摘自[每线程一个位置的 FP64 配置](../../../../../examples/triton/results/reduction_numerics/spt1_fp64/clean.mlir)：

```mlir
%6 = arith.extf %5 : tensor<128xf32, #blocked> to tensor<128xf64, #blocked>
%7 = "tt.reduce"(%6) <{axis = 0 : i32}> ({
^bb0(%arg3: f64, %arg4: f64):
  %8 = arith.addf %arg3, %arg4 : f64
  tt.reduce.return %8 : f64
}) : (tensor<128xf64, #blocked>) -> f64
tt.store %arg1, %7 : !tt.ptr<f64>
```

现在每一层都使用 FP64 加法。FP64 能精确表示这里的整数及中间结果，两种布局都得到 2。

| 每线程连续元素数 | 累加类型 | 抵消输入的结果 | 编译器报告的 shared 字节数 |
|---:|---|---:|---:|
| 1 | FP32 | 2 | 16 |
| 1 | FP64 | 2 | 32 |
| 4 | FP32 | 0 | 0 |
| 4 | FP64 | 2 | 0 |

前两项需要保存四个 warp 的部分和，FP64 将每份部分和从 4 字节扩大到 8 字节。后两项的有效归约范围在一个 warp 内完成。这也展示了精度与资源的联系：更宽的值会影响寄存器、交换与临时存储，最终速度需要结合目标设备测量。

FP64 累加使用的是**已经读入的 FP32 数值**。如果某个小增量在写入输入张量时就已丢失，后续类型提升也无法恢复它。实验的参考值由实际 FP32 输入转换到主机后，用 `math.fsum` 计算。

## 4. 误差、可重复性与正确性要求

### 4.1 用误差尺度理解求和树

在有限、正常范围内的最近值舍入模型中，一次加法可写为：

$$
\operatorname{fl}(a+b)=(a+b)(1+\delta),\qquad |\delta|\le u.
$$

FP32 的单位舍入误差 `u=2^-24`。沿求和树的一条路径经过越多次舍入，可能累积的误差越多。若所有路径最多经过 `d` 次加法，且 `d*u<1`，可用以下保守界理解绝对误差：

$$
|\widehat{s}-s|\le\gamma_d\sum_i|x_i|,
\qquad \gamma_d=\frac{du}{1-du}.
$$

顺序累加的最长路径接近 `N-1`，平衡树接近 `ceil(log2(N))`。缩短路径有助于控制这个误差界，但正负抵消还要看输入尺度：前例的精确和只有 2，`sum(abs(x))` 却约为 `2e8`。因此相对误差可能很大；两棵同样浅的树，也会因配对不同得到 0 和 2。

再看实验中的 `[1e8, 1, …, 1]`，一共 127 个 1：精确和是 `100000127`，两种 FP32 配置都输出 `100000120`，绝对误差为 7。FP64 配置得到精确和。这个例子同时提醒我们区分中间误差和最终表示：FP32 本身就无法精确表示 `100000127`，最近的 FP32 是 `100000128`；当前树还产生了额外的舍入损失。

### 4.2 同一实现重复运行与不同实现比较

上面的每种配置、每组输入都重复运行了 20 次，结果位模式保持一致。每线程四个位置的 FP32 配置稳定得到 0：**重复性描述执行是否稳定，精度描述结果离参考值多远。**

固定树中的操作数依赖已经确定，线程调度先后不会随意交换它的加法括号。多个 program 通过浮点原子加更新同一位置时，更新串行化的次序则可能随执行变化。应用若要求固定结果，可以选择有确定汇总次序的分阶段归约，为此支付部分结果的存储和额外 kernel 启动成本。

跨编译器版本、布局或目标比较时，应同时保存输入、累加类型和实际归约结构。常用数值验收形式是：

```text
abs(actual - reference) <= atol + rtol * abs(reference)
```

`atol/rtol` 由应用的精度要求和数值范围决定。参考值接近 0 时，绝对误差尤其重要；NaN 与无穷值应先比较分类，再处理有限值误差。

## 5. 无效位置与特殊值

归约会合并整个逻辑块，因此 `mask` 屏蔽访存之后，填入块中的值还会参与计算。填充值需要符合合并操作：求和用 0，乘积用 1，最大值用负无穷，最小值用正无穷。

配套最大值 kernel 处理有效输入 `[-3,-2,-8]`，其余位置由 `other` 补齐：

| 有效长度 | `other=-inf` | `other=0` |
|---:|---:|---:|
| 3 | -2 | 0 |
| 0 | -inf | 0 |

第二列保持了最大值归约的单位元。第三列把无效位置变成了真实的零值候选，因此全负数输入的最大值被改变。

求和实验还检查了三类特殊输入：有限数与 `+inf` 合并得到 `+inf`；`+inf` 与 `-inf` 相加得到 NaN；输入中的 NaN 传播到求和结果。最大值的 NaN 传播有自己的操作语义，选用比较或归约实现时需要保留这项约定。

空块的求和可以自然返回 0，最大值可以返回 `-inf`。Softmax 还包含后续的减法和除法：整行填 `-inf` 会出现 `-inf-(-inf)`，随后得到 NaN。因而 Softmax 必须另行约定空行输出，或要求有效行至少包含一个有限元素。归约单位元解决的是合并，完整算法还需要自己的输入契约。

## 6. 观察与练习

[实验说明](../../../../../examples/triton/reduction_numerics/README.md)提供环境和运行入口。正文所用的四种求和配置、两种最大值配置及其 TTGIR、LLVM IR、PTX 保存在[结果目录说明](../../../../../examples/triton/reduction_numerics/README.md#结果文件)。

1. 在已有输入 `[large,1,-large,1,0,…]` 中，将 `large` 从 `1e8` 改成 `1048576`，先预测两种 FP32 配置的结果，再运行 `observe.py --check --large 1048576 --out runs/reduction-2p20`。解释改变结果的舍入间隔，并检查线程布局是否随之改变。
2. 比较 `spt4_fp32/clean.mlir` 与 `spt4_fp64/clean.mlir`，标出类型转换、归约 region 参数和返回值的类型。若调用者只把输出张量改为 FP64，哪一处加法仍会丢失两个 1？

数值实验采用 Triton 3.8.0、固定源码提交 `c01b6774`、RTX 4060 Laptop。这里给出正确性与资源观察；未测量不同精度的性能。浮点误差界采用有限正常值模型，溢出、下溢与特殊值按各自语义处理。
