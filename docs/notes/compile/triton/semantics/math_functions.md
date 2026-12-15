---
order: 60
title: 数学函数、Fast Math 与 FTZ
---

# 数学函数、Fast Math 与 FTZ

一个数学表达式落到 GPU 上，可能有多种实现：指数可以展开成近似指令，也可以采用设备数学库；乘法和加法可以分别执行，也可以收缩成 FMA；极小的次正规数可以保留，也可以按零处理。这些选择同时影响结果和执行成本。

理解它们需要沿三层关系追踪：**程序写了什么数学操作 → 编译器选择了什么实现与选项 → 目标指令实际怎样计算。** “Fast Math”常被用来概括放宽数值约束的实现选择，具体判断仍要落到函数契约和对应选项。

下面固定 FP32、Triton 3.8.0 和 `sm_89`，分别改变函数、乘加收缩以及 libdevice 的 FTZ 选项。实验使用同一个加载和写出外壳，让数值变化对应到明确的计算步骤。

## 1. 指数函数的两条编译路径

### 1.1 `tl.exp` 进入数学操作 lowering

`tl.exp(v)` 的[前端实现](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/math.py#L98)创建数学指数操作。配套 kernel 的[实际 TTIR](../../../../../examples/triton/results/math_functions/exp_fast/input.mlir)包含：

```mlir
%6 = math.exp %5 : tensor<128xf32>
```

NVIDIA 的 [ExpOpConversionApprox](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/ElementwiseOpToLLVM.cpp#L634)使用恒等式：

$$
\exp(x)=2^{x\log_2(e)}.
$$

对于 FP32 输入，它先乘 `log2(e)`，再创建以 2 为底的近似指数 intrinsic：

```cpp
if (getIntOrFloatOrPtrBitWidth(elemTy) != 32)
  return {};

const double log2e = 1.4426950408889634;
Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));

Type resultTy = operands[0][0].getType();
StringRef name = "llvm.nvvm.ex2.approx.f32";
```

实际 [PTX](../../../../../examples/triton/results/math_functions/exp_fast/kernel.ptx)的核心计算为：

```ptx
mul.rn.f32 	%r7, %r1, 0f3FB8AA3B;
ex2.approx.f32 	%r3, %r7;
```

`0f3FB8AA3B` 是 `log2(e)` 的 FP32 表示。输入先经历常数近似和一次乘法舍入，再交给近似指数指令；误差来自这条完整计算路径。

### 1.2 `libdevice.exp` 先保留设备函数名

改为 `libdevice.exp(v)`，前端根据输入类型选择设备函数名：FP32 对应 `__nv_expf`，FP64 对应 `__nv_exp`。[实际 TTIR](../../../../../examples/triton/results/math_functions/exp_library/input.mlir)写为：

```mlir
%6 = tt.extern_elementwise %5 {libname = "", libpath = "", pure = true, symbol = "__nv_expf"} : (tensor<128xf32>) -> tensor<128xf32>
```

`pure=true` 表示这个逐元素调用没有可观察的内存副作用。后端将 libdevice 的 LLVM 位码链接进模块，再优化函数体：

```python
if options.extern_libs and nvidia.has_extern_deps(llvm_mod):
    paths = [path for (name, path) in options.extern_libs]
    llvm.link_extern_libs(llvm_mod, paths)
```

这一步位于 [NVIDIA compiler.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/third_party/nvidia/backend/compiler.py#L458)。当前产物中，函数体已经进入 kernel 的 PTX，能看到范围处理、若干乘加、近似指数和缩放指令。使用设备库并不要求每个元素在运行时发起一次宿主函数调用。

### 1.3 按输入范围比较误差

[实验报告](../../../../../examples/triton/results/math_functions/report.json)使用主机 `math.exp` 对实际 FP32 输入求 FP64 参考值。选取两个位置的绝对误差：

| 输入 | `tl.exp` | `libdevice.exp` |
|---:|---:|---:|
| -1 | `9.15e-9` | `3.90e-8` |
| 80 | `1.59e28` | `1.00e27` |

`exp(80)` 约为 `5.54e34`，因此第二行还应结合相对误差评估。两个实现的误差随输入变化：这里设备库在 80 更接近参考值，在 -1 则相反。选择实现时需要覆盖应用实际使用的值域，而不是只比较某个随机输入。

Softmax 会先减去行最大值，将有限指数参数限制到不大于 0；指数溢出的风险由此转化为小概率的下溢与精度问题。函数实现选择需要放在这项算法变换之后一起判断。

## 2. `exp(x)-1` 与消减误差

### 2.1 小结果怎样在中间步骤丢失

当 `x` 接近 0 时，数学上 `exp(x)-1` 约等于 `x`。但 FP32 的 `exp(x)` 很接近 1，可能先被舍入成 1，随后减 1 得到 0。

令输入为 FP32 中最接近 `1e-8` 的值，实验对照如下：

| 计算路径 | GPU 结果 | 相对 FP64 参考的绝对误差 |
|---|---:|---:|
| `tl.exp(x)-1` | 0 | 约 `1e-8` |
| `libdevice.expm1(x)` | `9.999999939e-9` | 约 `5e-17` |

两条路径都使用 FP32 输出。差异在于 `expm1` 直接计算小结果，避免先形成接近 1 的值再相减。负的 `-1e-8` 也出现同样现象：前者得到 0，后者保留负的小结果。

### 2.2 算法选择怎样传给编译器

`libdevice.expm1` 在 TTIR 中保留 `__nv_expm1f` 的函数名，后端再链接对应实现。程序明确选择这个函数，就把数值意图传到了编译链。

一般的表达式改写也要考虑数值：将 `expm1(x)` 展开成 `exp(x)-1` 虽然符合实数代数，却会改变零附近的计算路径。编译器能否采用这种变换，要依据当前允许的精度与代数假设。函数名、运算类型和编译选项共同构成优化所需的数值信息。

## 3. 乘加收缩与显式 FMA

### 3.1 两次舍入与一次舍入

普通 FP32 乘法后接加法，可以经历两次舍入：

$$
y=\operatorname{round}(\operatorname{round}(ab)+c).
$$

FMA 把乘加作为一次组合计算，最后才舍入：

$$
y=\operatorname{round}(ab+c).
$$

取三个都能被 FP32 精确表示的数：

```text
a = 1 + 2^-23
b = 1 - 2^-23
c = -1
```

精确乘积为 `1-2^-46`。若先将乘积舍入到 FP32，得到 1，再加 -1 得到 0。FMA 保留乘加过程中的这个微小差值，最后输出 `-2^-46`，约 `-1.42108547e-14`。

### 3.2 同一表达式由选项控制收缩

`a*b+c` 的[TTIR](../../../../../examples/triton/results/math_functions/contract_on/input.mlir)先保留两项运算：

```mlir
%12 = arith.mulf %5, %8 : tensor<128xf32>
%13 = arith.addf %12, %11 : tensor<128xf32>
```

固定后端将 `enable_fp_fusion` 传给 LLVM 的目标代码生成；禁用时，还给 `ptxas` 传入 `--fmad=false`。实际两组产物为：

```ptx
// enable_fp_fusion=True
fma.rn.f32 	%r5, %r1, %r3, %r4;
```

```ptx
// enable_fp_fusion=False
mul.rn.f32 	%r9, %r1, %r3;
add.rn.f32 	%r5, %r9, %r4;
```

GPU 分别输出 `-2^-46` 和 0。省去一次中间舍入和一条依赖指令，是这个收缩的直接效果；如果应用要求按两项操作逐步舍入，就应保留相应计算边界。

### 3.3 显式 `tl.fma` 已经是一项组合运算

程序直接写 `tl.fma(a,b,c)` 时，TTIR 使用：

```mlir
%12 = math.fma %5, %8, %11 : tensor<128xf32>
```

即使 `enable_fp_fusion=False`，实验仍生成 `fma.rn.f32`，结果为 `-2^-46`。此时程序本身已经要求一次 FMA；选项关闭的是把独立乘法和加法收缩的机会，而这项显式操作继续按自己的语义执行。

同理，libdevice 实现内部也可能包含显式 FMA。判断某条指令为何出现，需要同时查看前端表达式和库函数实现。

## 4. FTZ 与次正规数

### 4.1 极小输入也可能产生正常范围的输出

FP32 最小正规正数是 `2^-126`，更靠近零的次正规数延伸到 `2^-149`。FTZ（flush-to-zero）使相应运算按零处理某些次正规输入或结果，具体行为由指令规定。

例如 `sqrt(2^-140)=2^-70`，输出处于 FP32 正规范围内。若平方根指令先把次正规输入当作 0，最终输出也成为 0，正常范围的正确结果就丢失了。因此 FTZ 的影响要同时检查输入和输出。

### 4.2 `enable_reflect_ftz` 作用于 libdevice 分支

固定 NVIDIA 后端在链接设备库之前设置 NVVM 的反射选项：

```python
if options.enable_reflect_ftz:
    nvidia.set_nvvm_reflect_ftz(llvm_mod)
```

libdevice 中查询该选项的实现据此选择路径。以 `libdevice.sqrt_rn` 为例，前端函数名是 `__nv_fsqrt_rn`，两组实际 PTX 分别为：

```ptx
// enable_reflect_ftz=True
sqrt.rn.ftz.f32 	%r3, %r1;
```

```ptx
// enable_reflect_ftz=False
sqrt.rn.f32 	%r3, %r1;
```

实际结果与指令区别对应：

| FP32 输入 | FTZ 开启 | FTZ 关闭 |
|---|---:|---:|
| `2^-149` | 0 | 约 `3.74339207e-23` |
| `2^-140` | 0 | `2^-70` |
| `2^-126` | `2^-63` | `2^-63` |
| 4 | 2 | 2 |

这给出了从选项、库实现到目标数值的完整关系。

### 4.3 结合具体指令解释选项

`enable_reflect_ftz` 不是对整个 kernel 的所有值统一做一次“清零”。它影响读取该反射值的设备库路径，其他 lowering 仍按各自规则生成指令。

前面的 `tl.exp` 配置同样开启该选项，实际使用的是 `ex2.approx.f32`；输入 -100 时仍得到非零的次正规结果约 `3.78e-44`。`libdevice.exp` 中则出现带 FTZ 的中间指令，再通过范围处理和缩放形成最终值。

因此读一个数值选项时，应追到具体消费者，并在目标代码中确认它改变了哪些操作。默认值、函数实现和目标支持共同决定最终行为。

## 5. 数值要求与实现成本

三类选择分别作用于不同层面：

| 选择 | 改变的计算 | 需要检查的输入 |
|---|---|---|
| 快速指数或设备库函数 | 近似、范围处理和缩放序列 | 零附近、大负数、接近溢出范围 |
| 普通乘加收缩或显式 FMA | 中间舍入次数与指令依赖 | 乘积和加数接近抵消 |
| libdevice FTZ | 次正规值处理 | 最小正规数上下及次正规输入 |

先固定应用的输入范围和精度要求，再比较实现成本。指令序列更短可能减轻依赖或计算开销，设备库可能通过额外步骤改善某些范围的精度；具体吞吐还与指令吞吐、并行度和其他瓶颈有关。

验证时参考值应从实际输入类型出发。输入张量写入 FP32 时已经发生的舍入，与 kernel 内的误差分开记录。对于溢出、NaN 和无穷，还要比较分类。实验中的 `exp(90)` 两条路径均输出正无穷，因为结果已超出 FP32 有限范围。

## 6. 观察与练习

[配套脚本](../../../../../examples/triton/math_functions/observe.py)生成九种配置及其 TTIR、LLVM IR、PTX。[实验说明](../../../../../examples/triton/math_functions/README.md)提供运行入口；[参考报告](../../../../../examples/triton/results/math_functions/report.json)保存实际数值、误差和编译选项。

1. 将 `exp(x)-1` 与 `expm1(x)` 的小输入从 `1e-8` 改为 `1e-4`。先预测前者是否还会完全变成 0，再运行 `observe.py --check --tiny 0.0001 --out runs/math-1e4`，比较两者的绝对误差。
2. 比较 `contract_off/input.mlir` 与 `explicit_fma/input.mlir`，再查看对应 PTX。解释为何两者都关闭 `enable_fp_fusion`，最终却只有一份保留 FMA。

九种配置在 RTX 4060 Laptop 上检查了所列输入与输出保护区。这里未进行吞吐测量，也未将有限测试集的误差当作函数的全域精度保证；精确契约继续以对应设备函数和目标文档为准。
