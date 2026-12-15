---
order: 20
title: TTIR 的访存与可观察效果
---

# TTIR 的访存与可观察效果

SSA 记录值从哪里来，内存操作还通过地址指向可变状态。TTIR 必须同时保留这两种关系：一方面，计算依赖沿 SSA 边连接；另一方面，load、store 和原子操作可能通过同一存储位置互相影响。优化能否成立，取决于它能否保持这些可观察效果。

## 1. 掩码加载的结果

设指针块 `%p` 有八个位置，mask 的前三个位置为真。`tt.load` 在这三个地址读取数据，剩余结果采用 `other`。它的输出仍是一块八元素值，所以后续归约必须知道填充值的含义。

将 `select(mask, load(p), zero)` 改成 masked load 时，要先检查原 load 的访问范围。新程序抑制了部分访问，若原访问有特殊效果或相关约束，变换需要额外判断。反过来将 masked load 改成无掩码 load，会主动扩大访问范围，可能越界。

这种差异说明，“最终选择了相同的数值”只是证明的一部分；还要追踪哪些地址实际被访问。

## 2. 重复 load 与内存变化

考虑下面的执行顺序示意：

```text
a = load(p)
store(p, 7)
b = load(p)
return a, b
```

第二次加载观察写入后的状态，将它替换成 a 会改变结果。若两个 load 之间没有可能影响 p 的写入、访问属性允许消除，才有条件讨论公共子表达式消除。指针块使问题扩展为“两个访问集合是否可能相交”。

Triton 的块程序通常由作者保证不同 program 的输出划分合理。普通 store 指向同一地址时，编译器不能从 program 编号自动推导出一个期望的合并操作。需要累加共享输出时，程序必须表达原子或分阶段协议。

### 2.1 相同地址的实际 CSE 结果

下面是可直接运行 CSE 的 TTIR，函数返回两次读取的值：

```mlir
tt.func @repeated(%p: !tt.ptr<f32>) -> (f32,f32) {
  %a = tt.load %p : !tt.ptr<f32>
  %b = tt.load %p : !tt.ptr<f32>
  tt.return %a,%b : f32,f32
}
```

固定原生工具执行 `--cse` 后得到：

```mlir
tt.func @repeated(%arg0: !tt.ptr<f32>) -> (f32, f32) {
  %0 = tt.load %arg0 : !tt.ptr<f32>
  tt.return %0, %0 : f32, f32
}
```

第二次读取改成使用第一次得到的 SSA 值。若在两次读取间插入 `tt.store %p, 7`，实际结果保留两次 load：

```mlir
%0 = tt.load %arg0 : !tt.ptr<f32>
tt.store %arg0, %cst : !tt.ptr<f32>
%1 = tt.load %arg0 : !tt.ptr<f32>
tt.return %0, %1 : f32, f32
```

调用前内存是 3 时，两个返回值分别为 3 和 7。后一份 IR 的 `%1` 因而需要继续观察内存。完整的[输入](../../../../../examples/triton/ttir_effects/load_cse.mlir)和[结果](../../../../../examples/triton/results/ttir_effects/load_cse/after.mlir)还包含不同指针、volatile 和死值的对照。

## 3. 从访问集合到变换条件

设一条块 load 访问 `p+[0,1,2,3]`，随后 store 写 `p+2`。第二次读取同一块时，至少第三个位置可能变化。用集合写这项判断就是：前一条 load 的读取集合 R 与中间 store 的写入集合 W 相交。

```text
R = {p, p+1, p+2, p+3}
W = {p+2}
R ∩ W = {p+2}
```

若 store 改写 q，编译器还要知道 p 与 q 的关系。两个不同 SSA 指针仍可能指向同一块存储；只有已有的别名事实或地址推导能排除重叠时，才可以据此复用读出的值。信息不足时，保留读取是保持语义的选择。

这一过程分成两层：效果接口告诉分析“这里存在写入”，别名与地址信息进一步告诉它“可能写到哪里”。通用 Pass 读取这些事实，检查候选变换跨过的操作，再决定是否复用或移动。效果声明是决策的输入，具体 Pass 仍要实现自己的证明过程。

纯地址计算通常可以跨过 store，因为同一基址和偏移仍算出同一地址；从该地址读取的数据则随内存状态变化。这一区别将 SSA 的数据依赖与内存的状态依赖分开。

## 4. 效果接口怎样参与优化

操作定义中的内存效果接口向通用变换报告读、写等效果。一个纯算术操作的结果没有使用者，通常可以删除；store 即使没有 SSA 结果，仍然改变内存，应保留其效果。操作的类型、属性和接口共同构成优化使用的契约。

缓存策略、eviction policy 与 volatile 也会跟随访存操作。改写创建新 load 时，应保留需要保持的属性；只复制指针和结果类型可能遗漏重要语义。

### 4.1 LoadOp 怎样报告效果

[`LoadOp::getEffects`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/IR/Ops.cpp#L19)的实际实现很短：

```cpp
effects.emplace_back(MemoryEffects::Read::get(), &getPtrMutable(),
                     GlobalMemory::get());
if (getIsVolatile())
  effects.emplace_back(MemoryEffects::Write::get());
```

普通 load 报告对其指针关联的全局存储读取；volatile load 还向通用分析报告保守的 Write 效果，用来限制消除和重排。这是编译器效果模型中的约束，设备执行的操作仍是读取。StoreOp 的指针参数则在 ODS 声明中带有 `MemWrite<GlobalMemory>`。

这样，通用 Pass 即使没有专门编写每一种 Triton 访问的代码，也能询问它是否读写存储；具体的合并仍要结合可用值、位置和中间效果。五组原生 CSE 结果是：

| 输入 | 变换前 load 数 | 变换后 load 数 | 决定依据 |
|---|---:|---:|---|
| 同一指针连续读取 | 2 | 1 | 没有中间写入，后一次复用已有值 |
| 两次读取间写同一指针 | 2 | 2 | 内存状态被修改 |
| 两次读取间写另一个指针参数 | 2 | 2 | 参数名不同仍可能指向重叠存储 |
| 两次 volatile 读取 | 2 | 2 | 访问带有保守效果约束 |
| 未使用的普通读取，另有 store | 1 | 0 | 删除没有使用者的读值，保留写入效果 |

最后一组还删除了未使用的加法，store 保留。结果是否有 SSA 使用者，与操作是否需要保留，是两个共同参与判断的条件。

## 5. 一个真实的合并规则

[Combine.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/Transforms/Combine.cpp)中的 `CombineSelectMaskedLoadPattern` 寻找一种更窄的结构：select 的真分支来自已经带 mask 的 load，而且 load 的 mask 是 select 标量条件的 splat。此时 select 的假值可以成为 load 的 `other`。

其关键关系是：条件为真时，原来已经执行 load 并采用其结果；条件为假时，原 load 已经被 mask 抑制，输出采用 select 的假值。改写把这两个选择统一到 load 上。新操作继续携带 cache、evict 和 volatile 属性。

普通非 volatile load、两者之间没有写入的[正例](../../../../../examples/triton/ttir_effects/masked_select.mlir)为：

```mlir
tt.func @same_mask(%p: tensor<8x!tt.ptr<f32>>, %c: i1) -> tensor<8xf32> {
  %mask=tt.splat %c : i1 -> tensor<8xi1>
  %zero=arith.constant dense<0.0> : tensor<8xf32>
  %one=arith.constant dense<1.0> : tensor<8xf32>
  %v=tt.load %p, %mask, %zero : tensor<8x!tt.ptr<f32>>
  %r=arith.select %c, %v, %one : tensor<8xf32>
  tt.return %r : tensor<8xf32>
}
```

其中 `%c` 是一个标量条件，`tt.splat` 使整个块共用它。`--triton-combine` 的实际结果只保留一条 load，并将 other 改为 1：

```mlir
tt.func @same_mask(%arg0: tensor<8x!tt.ptr<f32>>, %arg1: i1) -> tensor<8xf32> {
  %cst = arith.constant dense<1.000000e+00> : tensor<8xf32>
  %0 = tt.splat %arg1 : i1 -> tensor<8xi1>
  %1 = tt.load %arg0, %0, %cst : tensor<8x!tt.ptr<f32>>
  tt.return %1 : tensor<8xf32>
}
```

源码中的条件相等检查提供这项证明所需的联系。若 select 条件和 load mask 来自不同值，即使某个测试输入碰巧得到相同布尔值，也不足以套用该规则。

### 5.1 按条件枚举前后行为

上述规则的输入输出可压缩成下面的示意：

```text
原来：v = masked_load(p, splat(c), old_other)
      r = select(c, v, new_other)
改后：r = masked_load(p, splat(c), new_other)
```

| c | 原 load 是否访问 | 原 r | 改后 load 是否访问 | 改后 r |
|---|---|---|---|---|
| true | 是 | 内存读值 | 是 | 内存读值 |
| false | 否 | new_other | 否 | new_other |

`old_other` 从未成为 r 的可观察结果，所以可以用 `new_other` 取代。这项规则省去 select 表达的结果选择，保留相同的访存条件。

### 5.2 源码如何取得这项证明

实际 pattern 以 `arith.select` 为根，沿真值 operand 找到定义它的 LoadOp，再沿 load 的 mask 找到 SplatOp，最后比较 splat 的源值与 select 条件：

```cpp
auto splatCond = splatOp.getSrc();
if (splatCond != condSelect)
  return failure();
```

这里比较 SSA Value 身份。它直接证明两处使用同一个条件，无需猜测两个运行时布尔值是否总相等。创建新 load 时继续携带原 load 的 cache、evict 和 volatile 属性。

在这个判断之前，规则已经依次检查 select 的真值由 LoadOp 定义、load 具有 mask、mask 由 SplatOp 定义。匹配成功后调用：

```cpp
rewriter.replaceOpWithNewOp<LoadOp>(
    op, loadOp.getPtr(), loadOp.getMask(), /*other=*/falseValue,
    loadOp.getCache(), loadOp.getEvict(), loadOp.getIsVolatile());
```

`op` 是 select，所以替换发生在结果选择处；原来的 load 是否消失，再由使用关系和效果判断。正例里原 load 已没有使用者且是普通读取，贪心改写的清理将其删除。

若原 load 的结果还有其他使用者，替换 select 后原 load 可能仍须保留。最终节省了哪些操作，要继续看使用关系与后续死代码整理。匹配成功和整个程序的访存数量是两个需要分别观察的结果。

### 5.3 一个拒绝匹配的情况

令 load 的条件为 c，select 的条件为 d。取 c=false、d=true 时，原程序返回 old_other。若误用 d 作为新 load 的 mask，则会执行原程序没有执行的访问；若沿用 c 却把 other 改为 new_other，则返回值也可能改变。仅修改一个条件就破坏了上表的对应关系。

## 6. 推演与检查

画出上述规则变换前后的两条路径：条件为真与为假。分别填写“是否访问内存”和“输出来自哪里”。然后构造一个 mask 与 select 条件不同的反例，说明错误合并会改变哪个位置。

从 blog 根目录运行 `python examples/triton/ttir_effects/observe.py`，脚本用固定 `triton-opt` 分别执行 CSE 与 Combine，输出前后 IR 和每个函数的操作数，保存到 `examples/triton/runs/ttir_effects/`。完整输入和[参考记录](../../../../../examples/triton/results/ttir_effects/report.json)均可直接打开。

1. 在 `same_mask` 中把原 load 的结果也作为第二个返回值，修改函数返回类型和 `tt.return`。预测改写后会保留几条 load、各自的 other 是什么，再运行 `observe.py --input 修改后的.mlir --output 自己的结果目录` 核对。
2. 在 `load_cse.mlir` 的 `dead_values` 中给未使用的 load 增加 `{isVolatile = true}`，用相同入口并添加 `--pass-name cse`。比较普通未使用读取与 volatile 读取的保留情况。

下一篇将这种逐操作关系放进[Region 与控制流](./ttir_control.md)。

### 验证范围

本篇对照固定 Triton 3.8.0 的实际规则和原生 Pass 结果；七个主函数均通过解析与变换验证，未做设备计时。Combine 正例的两次选择之间没有写入，访问为普通全局读取；若推广到跨写入移动、volatile 或并发协议，必须另外检查访问次数与时序，不能只复用数值真值表。缓存提示也不承担线程同步功能。
