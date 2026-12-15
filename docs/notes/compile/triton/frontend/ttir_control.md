---
order: 30
title: TTIR 的归约、Region 与控制流
---

# TTIR 的归约、Region 与控制流

逐元素表达式沿 SSA 边传递块值；归约还要合并多个元素，循环要接续多轮状态，分支要选择一条执行路径。TTIR 用带 Region 的操作表达这些结构：Region 保存内部计算，外层操作规定这些计算何时执行、输入从哪里来、结果交给谁。

三者共用 MLIR 的结构，却有不同的执行协议：

| 外层操作 | Region 得到什么 | 终结操作交回什么 |
|---|---|---|
| `tt.reduce` | 两份待合并的候选状态 | 合并成的一份状态 |
| `scf.for` | 本轮下标和本轮入口状态 | 下一轮入口状态，或循环最终结果 |
| `scf.if` | 执行所选路径时可用的值 | 该分支的结果，成为 if 的结果 |

这些协议使编译器既能保留程序含义，又能在后续选择归约树、循环展开和条件执行方式。下面从实际前端产生的 TTIR 逐一看清值的传递。

## 1. 归约 Region 定义合并函数

归约由“哪些元素参与”和“两个候选怎样合并”组成。前者由输入形状与 axis 确定，后者写在 Region 中。例如把一个 `2×4` 块沿每行求和：

```python
@triton.jit
def row_sum(x, out, AXIS: tl.constexpr):
    i = tl.arange(0, 2)[:, None]
    j = tl.arange(0, 4)[None, :]
    v = tl.load(x + i * 4 + j)
    s = tl.sum(v, AXIS)
    o = tl.arange(0, 2 if AXIS == 1 else 4)
    tl.store(out + o, s)
```

以 `AXIS=1` 编译，实际 TTIR 的核心如下。`%10` 是 load 得到的 `tensor<2x4xf32>`，`%11` 是两行的结果：

```mlir
%11 = "tt.reduce"(%10) <{axis = 1 : i32}> ({
^bb0(%arg2: f32, %arg3: f32):
  %14 = arith.addf %arg2, %arg3 : f32
  tt.reduce.return %14 : f32
}) : (tensor<2x4xf32>) -> tensor<2xf32>
```

`%arg2` 和 `%arg3` 是两个标量候选；它们可以是原始元素，也可以是之前合并的局部和。二者相加产生 `%14`，`tt.reduce.return` 将这次合并结果交回 reduce。这个 Region 可被用于多个位置和多个合并层次，参数没有固定绑定到某个行号或列号。

取输入 `[[1,2,3,4],[5,6,7,8]]`，沿 axis=1 得到 `[10,26]`；改为 axis=0 得到 `[6,8,10,12]`。两个版本的合并体仍是同一个标量加法，参与集合和输出形状随 axis 改变。两份[实际产物](../../../../../examples/triton/results/ttir_control/rows/kernel.ttir.txt)和[列归约产物](../../../../../examples/triton/results/ttir_control/columns/kernel.ttir.txt)保留了完整地址计算。

对于形状 `[4,8]`、axis=1 的输入，输出形状为 `[4]`。每行各有一个归约结果。axis=0 则得到八个列结果。先从轴推输出形状，再读合并体，可以避免把 block 参数误认成固定的输入坐标。

### 1.1 合并函数怎样用在整块上

取八个输入 `[1,2,3,4,5,6,7,8]`。一种合法的树形可以先产生 `[3,7,11,15]`，再产生 `[10,26]`，最后产生 36。每一次方括号中的二元加法，都可调用同一个 region：把两个候选交给 `%a/%b`，取得 `%c`。

```text
层 0：1  2  3  4  5  6  7  8
层 1： 3     7    11    15
层 2：    10         26
层 3：          36
```

region 没有自己的“下一个下标”。外层 reduce 根据轴选择参与归约的集合，lowering 再根据布局选择局部合并和线程间交换。对于 `[2,4]` 沿 axis=1 归约，分别对两行运行这样的组合；两行的状态各自独立。

上面的整数大小可由 FP32 精确表示。一般浮点加法的舍入会随树形改变，具体误差在[数值篇](../semantics/reduction_numerics.md)展开。TTIR 现在保留合并协议，后续布局与 lowering 才选择线程内合并、线程间交换及相应次序。

## 2. 多值归约与 argmax

argmax 需要同时保留数值和下标。合并函数接收两对候选，比较数值，再选择相应下标；相等时还要明确 tie-breaking。这样归约中的一项状态可以由多个 SSA 值组成。

如果只归约最大值，最后再独立查找下标，重复最大值时可能产生不同结果。比较、下标选择和相等处理应属于同一个合并协议。后端实现也必须让这组状态一起通信。

### 2.1 数值和下标必须共同选择

设候选状态是 `(value,index)`，规则为值大者胜出，相等时下标小者胜出。二元合并可写成：

```text
take_left = left.value > right.value
         or (left.value == right.value and left.index < right.index)
result.value = select(take_left, left.value, right.value)
result.index = select(take_left, left.index, right.index)
```

输入 `[(7,0),(9,1),(9,2),(4,3)]` 先分别合并得到 `(9,1)` 与 `(9,2)`，最后选 `(9,1)`。对相同有限数值与这项 tie-breaking 规则，换一棵合并树也会选中同一候选。若允许 NaN，还需额外规定比较结果和优先关系，不能从普通大小比较自动推导。

多值归约的 region 因而接收两组状态，并返回一组状态。lowering 交换部分结果时，必须把 value 与 index 对应起来。把它们拆成两个互不相关的归约，会失去“这个下标属于这个最大值”的关系。

### 2.2 两组状态在真实 IR 中的排列

对四元素块调用 `value, index = tl.max(v, 0, return_indices=True)`，前端产生下面的实际归约。`%3` 是四个读值，`%0` 是下标 `[0,1,2,3]`：

```mlir
%4:2 = "tt.reduce"(%3, %0) <{axis = 0 : i32}> ({
^bb0(%arg3: f32, %arg4: i32, %arg5: f32, %arg6: i32):
  %5 = arith.cmpf oeq, %arg3, %arg5 : f32
  %6 = arith.cmpi slt, %arg4, %arg6 : i32
  %7 = arith.andi %5, %6 : i1
  %8 = arith.cmpf ogt, %arg3, %arg5 : f32
  %9 = arith.ori %8, %7 : i1
  %10 = arith.select %9, %arg3, %arg5 : f32
  %11 = arith.select %9, %arg4, %arg6 : i32
  tt.reduce.return %10, %11 : f32, i32
}) : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
```

前两个参数 `%arg3/%arg4` 是左候选的值和下标，后两个 `%arg5/%arg6` 是右候选。`%5–%7` 判断“值相等且左下标更小”；`%8` 判断“左值更大”；`%9` 合并这两个选择左候选的理由。最后两条 select 使用同一个条件，从同一候选同时取出值和下标。

`%4:2` 表示这条操作产生两个 SSA 结果，后面的 store 分别使用 `%4#0` 和 `%4#1`。结果数与状态分量数对应，和 Region 内的四个参数数目不同：合并时输入两组状态，返回一组状态。

这段计算来自 [`standard.py` 的 `_argmax_combine`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/standard.py#L147)。它本身也是 JIT 函数，前端将其比较和选择生成到归约 Region 中。完整[产物](../../../../../examples/triton/results/ttir_control/argmax/kernel.ttir.txt)在 GPU 上对重复最大值、全负值和全部相等三组输入进行了核对。

### 2.3 Region 的结构检查

对于有 n 个输入块的 reduce，合并体应接收 `2n` 个标量参数、返回 n 个标量结果。[`verifyRegionsImpl`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/IR/Ops.cpp#L570)取得输入的元素类型后，实际用下面的关系检查参数：

```cpp
const auto numArgs = 2 * operands.size();
```

逐参数检查的预期类型为：

```cpp
const auto &argElemTy = argElementTypes[i % operands.size()];
```

因此两个输入块 `f32/i32` 对应参数类型 `f32,i32,f32,i32`。检查器还要求 `tt.reduce.return` 返回两个相应类型的值。这保证了组合的结构能够接上。合并函数是否符合算法要求，则要检查比较、初值、结合方式等计算含义。

## 3. 循环携带值

分块矩阵乘沿 K 循环，每轮更新同一块累加器。在 SSA 中每次更新产生新值，`scf.for` 的 iter_args 把上轮结果交给下一轮：

```text
初值 acc0
  → 循环入口参数 acc
  → 本轮 dot 得到 next
  → scf.yield next
  → 下一轮 acc；最后一轮成为循环结果
```

这是 `scf.for` 的操作语义。`tt.reduce.return` 返回合并函数的结果，`scf.yield` 遵循外层控制流操作的协议，二者分别服务不同的组合过程。

零次循环时结果来自初值。因此把初始化搬入循环或改写第一次迭代，要考虑循环是否可能为空；最后写回也必须使用循环结果，而不是某一轮内部的临时值。

### 3.1 从 Python 更新到循环 SSA

下面的完整 kernel 将一个运行时循环的结果写出：

```python
@triton.jit
def carried(out, K):
    acc = tl.full((), 10, tl.int32)
    for k in range(K):
        acc = acc + k
    tl.store(out, acc)
```

其实际 TTIR 是：

```mlir
tt.func public @carried(%arg0: !tt.ptr<i32>, %arg1: i32) attributes {noinline = false} {
  %c10_i32 = arith.constant 10 : i32
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %0 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %c10_i32) -> (i32)  : i32 {
    %1 = arith.addi %arg3, %arg2 : i32
    scf.yield %1 : i32
  }
  tt.store %arg0, %0 : !tt.ptr<i32>
  tt.return
}
```

函数参数 `%arg1` 是运行时 K，循环参数 `%arg2` 是本轮 k，`%arg3` 是本轮入口 acc。初值 10 通过 `iter_args` 进入首轮；`%1` 是新算出的本轮结果；`%0` 是整个循环对外产生的结果，循环后的 store 使用它。Python 中多次赋给 `acc` 的行为由这些不同的 SSA 值接续起来。

### 3.2 跟踪三次循环的数据传递

设初值为 10，每轮加上 k，循环 k=0、1、2：

| 轮次 | 入口 acc | 本轮计算 | yield | 交给谁 |
|---|---:|---|---:|---|
| 0 | 10 | 10+0 | 10 | 第 1 轮入口 |
| 1 | 10 | 10+1 | 11 | 第 2 轮入口 |
| 2 | 11 | 11+2 | 13 | 循环外结果 |

`yield` 的接收者由外层操作定义。reduce 的终结操作交回一次合并的结果，for 的终结操作交回本轮携带值；单看终结操作的名字，无法推导下一步执行协议。

若循环中另有一条没有被 yield 的临时结果，它只能在其支配范围内使用。需要跨迭代保存时，要把它纳入携带状态；需要循环外使用时，要使用循环操作产生的结果。

### 3.3 前端怎样建立携带关系

[`CodeGenerator.visit_For`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/code_generator.py#L1204)先取得范围，再查找循环内更新、需要携带的变量：

```python
names, init_handles, init_tys = self._find_carries(node, liveins, ignore={node.target.id})
```

对 `acc` 得到初值句柄和类型后，`create_for_op(lb, ub, step, init_handles)` 建立循环。前端把符号表里的 `acc` 暂时绑定到循环入口 block 参数，访问 `acc + k` 时就会使用本轮状态。遍历完循环体，再从符号表取得更新后的值：

```python
yield_handles = flatten_values_to_ir(self.lscope[name] for name in names)
```

这些值被交给 `create_yield_op`。离开循环后，符号表中的 `acc` 改为 `for_op.get_result(i)`，所以后面的 `tl.store` 自动接到 `%0`。这一套“入口参数 → 本轮新值 → 操作结果”的更新，将 Python 变量赋值翻译成 SSA。

## 4. 编译时分支与运行时分支

`if USE_BIAS` 的条件若是 constexpr，前端可以只生成选中的分支。若条件来自运行时标量，则需要在 IR 中保留控制流。分支之后使用的值必须在每条到达路径上有定义，前端才能建立具有确定类型的合并结果。

`tl.where` 是逐元素选择，它根据布尔块为每个位置选值。`scf.if` 表达控制流执行条件。选择结果相同的两种表达，在计算成本、潜在访存效果和控制流条件上可能不同。

### 4.1 标量分支怎样产生结果

用运行时 `flag` 选择读取哪个指针：

```python
@triton.jit
def choose_runtime(a, b, out, flag):
    if flag:
        v = tl.load(a)
    else:
        v = tl.load(b)
    tl.store(out, v)
```

对应实际 IR 中，`%arg0/%arg1` 分别是 a/b，`%arg3` 是 flag：

```mlir
%c0_i32 = arith.constant 0 : i32
%0 = arith.cmpi ne, %arg3, %c0_i32 : i32
%1 = scf.if %0 -> (f32) {
  %2 = tt.load %arg0 : !tt.ptr<f32>
  scf.yield %2 : f32
} else {
  %2 = tt.load %arg1 : !tt.ptr<f32>
  scf.yield %2 : f32
}
tt.store %arg2, %1 : !tt.ptr<f32>
```

两条分支各自产生一个 f32，执行哪条分支，其 yield 的值就成为 `%1`。两个 Region 中恰好都叫 `%2` 的值属于各自的局部作用域；外部统一使用 if 结果 `%1`。在这份 TTIR 的执行语义中，只执行所选路径的 load。

### 4.2 常量条件在前端就选定

把函数参数改为 `USE_A: tl.constexpr`，`if USE_A` 的条件在编译时已知。[`visit_If`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/code_generator.py#L967)对这样的条件直接选择 AST 语句列表：

```python
active_block = node.body if cond else node.orelse
self.visit_compound_statement(active_block)
```

以 `USE_A=True` 编译得到：

```mlir
%0 = tt.load %arg0 : !tt.ptr<f32>
tt.store %arg2, %0 : !tt.ptr<f32>
tt.return
```

运行时 flag 需要到设备执行时选路；constexpr 则让前端只为选中的语句生成 IR。两种常量取值产生两份特化结果，见[true](../../../../../examples/triton/results/ttir_control/static_true/kernel.ttir.txt)和[false](../../../../../examples/triton/results/ttir_control/static_false/kernel.ttir.txt)。

### 4.3 逐元素选择与控制流的求值顺序

`tl.where(mask, a, b)` 的输入 a、b 在构造这个选择之前已经求值。例如把除法或 load 写进两个实参，前端仍要生成这些实参的计算。对访存范围的保护应落在 load/store 的 mask 上。

运行时标量 `if` 则可以生成条件执行的 region，只有被选择的路径执行。块布尔条件的逐元素选择和标量控制条件解决的是不同问题。判断优化能否将一者改成另一者，要检查被移动计算的副作用、有效输入范围和结果依赖。

## 5. 观察与局部修改

在 blog 根目录运行 `python examples/triton/ttir_control/observe.py`，生成七份 kernel 的 TTIR、TTGIR、LLVM IR 和 PTX。实际 kernel 全部保存在[同一个文件](../../../../../examples/triton/ttir_control/observe.py)，正文摘录来自其中的编译结果。输出默认放在 `examples/triton/runs/ttir_control/`；加 `--check` 在 SM89 上执行数值检查。

参考结果中，循环 K 为 0、1、3、7 时分别输出 10、10、13、31；归约和两种分支也有对应的[设备记录](../../../../../examples/triton/results/ttir_control/report.json)。

1. 复制观察脚本，把 `carried` 的更新改为 `acc = acc * 2 + k`。预测 K=0、1、3 的结果，再检查循环的初值、iter_args 和 yield 是否仍按相同方式传递。同步修改脚本中的预期结果，运行副本并用 `--output` 指定新目录。
2. 在副本中增加一个 `@triton.jit` 的二元合并函数，让最大值相等时选**较大下标**，并用 `tl.reduce((v, i), 0, 合并函数)` 替代 `tl.max`。预测 `[7,9,9,4]` 的下标，查看哪条比较改变、两个 select 是否仍共用一个条件；同步修改检查中的 tie-breaking 预期。

浮点合并次序的约束见[归约数值语义](../semantics/reduction_numerics.md)。

### 验证范围

产物来自固定 Triton 3.8.0，七个程序完成 SM89 离线编译和 13 组 GPU 数值检查，没有性能比较。argmax 的推演与检查使用有限数值；NaN 规则在数值篇另行讨论。Region 的类型检查确认参数与结果可连接，合并函数的算法性质还需要单独论证。
