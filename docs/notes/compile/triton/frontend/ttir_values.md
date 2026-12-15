---
order: 10
title: TTIR 的块值与类型
---

# TTIR 的块值与类型

Triton 前端要把 Python 写法变成可供 Pass 修改的程序。TTIR 是这一阶段的表示：它记录一个 program 的输入、地址计算、数据读取、块级计算和输出。读取 TTIR 时，最重要的工作是确定每个 SSA 值代表什么，再把这些值沿定义与使用连接起来。

这里沿用 MLIR 中的 Operation、Value、类型和 Region。新增的理解是：一个 Value 可以代表整块下标、整块指针或整块数值。编译器保留这层块结构，随后才决定元素在线程中的分布。

## 1. 一个 program 的输入与计算范围

先考虑读取并复制连续八个元素的 program。输入 `%x` 和 `%y` 是指向 FP32 元素的指针，`%n` 表示有效元素数，满足 `0≤n≤8`。下面是可解析的教学 TTIR，省去了位置与对齐等元信息：

```mlir
module {
  tt.func public @copy8(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32) {
    %j = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %nb = tt.splat %n : i32 -> tensor<8xi32>
    %mask = arith.cmpi slt, %j, %nb : tensor<8xi32>
    %xb = tt.splat %x : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %j : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %zero = arith.constant dense<0.0> : tensor<8xf32>
    %v = tt.load %xp, %mask, %zero : tensor<8x!tt.ptr<f32>>
    %yb = tt.splat %y : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %j : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %yp, %v, %mask : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
```

这里没有外层 grid 的遍历。宿主决定启动几个 program，函数体描述其中一个 program 做什么。多 program 的版本通常用 `tt.get_program_id` 参与基址计算，让各实例访问不同块；同一函数体由这些实例分别执行。

## 2. 一条 Value 怎样表示八个位置

设 n=5，输入的前五个元素为 `[10,20,30,40,50]`。逐条解释上述定义，可以得到：

| Value | 类型与逻辑内容 | 后续用途 |
|---|---|---|
| `%j` | 八个 i32：0 到 7 | 偏移和边界比较 |
| `%nb` | 八个 i32：全是 5 | 与各下标比较 |
| `%mask` | 八个 i1：前五个真、后三个假 | 控制实际读取与写入 |
| `%xb` | 八个指针：全部等于 x | 作为各位置的基址 |
| `%xp` | 八个指针：x+0 到 x+7 | 选择各位置的数据 |
| `%v` | 八个 f32：10、20、30、40、50、0、0、0 | 作为输出数据 |

类型中的 `tensor<8x...>` 给出逻辑形状。`%xp` 的元素是指针，`%v` 的元素才是读入的数据。SSA 的 use 连接的是整个块值；操作内部按照相同坐标处理各元素。

`tt.splat` 把一个标量扩展成块值，`tt.addptr` 给每个指针加偏移，`tt.load` 再产生实际读取效果。这三个动作分开后，Pass 可以只改写地址计算而保留读取，也可以根据 mask 调整无效位置的填充值。

指针偏移以元素为单位。若 x 的字节地址为 4096，FP32 大小为四字节，那么 `%xp` 的逻辑地址是 4096、4100、4104……。把元素类型改成 FP16 后，同一组整数偏移对应两字节的间距。计算有效地址时必须同时看偏移和被指向的类型。

## 3. 固定块形状与动态有效范围

n=5 时，`%v` 仍然是八个元素的块。前端已经用块形状建立了后续操作的类型；运行时 n 只决定哪些位置参与访存。

这让一个编译版本能处理多个有效长度。例如 n=3 和 n=7 都使用 `tensor<8xf32>`，改变的是 `%mask`。与此同时，算法必须为无效位置选择合适的值：求和可以用零，求最大值通常使用负无穷。复制程序的输出 mask 又保证填充位置不会写到用户数据之外。

形状、mask 和算法各承担一部分职责：形状规定参与块计算的位置，mask 规定哪些访问发生，算法规定填充值进入后续计算后应有什么效果。把这三者一起看，才可以判断尾块是否正确。

## 4. 多维块怎样建立元素对应

二维地址同样由块运算构造。设行索引是 `[0,1]`，列索引是 `[0,1,2,3]`，输入矩阵行步长为 6。Python 写法可以是：

```python
rows = tl.arange(0, 2)
cols = tl.arange(0, 4)
offsets = rows[:, None] * 6 + cols[None, :]
```

`rows[:,None]` 的形状变为 `[2,1]`，`cols[None,:]` 变为 `[1,4]`；广播后的偏移是：

```text
[[0, 1, 2, 3],
 [6, 7, 8, 9]]
```

TTIR 用 `tt.expand_dims` 表达增加维度，用 `tt.broadcast` 表达扩展到共同形状，再用 `arith.muli/addi` 完成块算术。增加维度保留原值的坐标关系；广播说明多个输出坐标引用同一个输入坐标。

这一表示让编译器知道：行方向的变化来自 stride，列方向的变化来自连续下标。后续地址分析和布局选择正是从这些操作关系中提取信息。若过早把它拆成没有形状联系的独立标量，编译器还需要重新恢复这些规律。

## 5. TTIR 的方言分工

TTIR 是一个编译阶段的程序，里面可以同时出现多个 MLIR 方言：

| 操作来源 | 保留的信息 |
|---|---|
| `tt.make_range/splat/expand_dims` | 块索引、广播和形状关系 |
| `tt.addptr/load/store` | 指针计算与访存效果 |
| `arith` | 算术、比较、类型转换 |
| `scf` | 分支、循环与显式传递的结果 |
| `tt.reduce` 等 | 块级算法和合并 region |

复用 Arith/SCF 能让现有的常量折叠、CSE 和控制流工具继续工作。Triton 专有操作保留块语义和目标相关 lowering 需要的关系。Pass 根据操作的语义、类型、效果和接口决定能做什么；仅凭方言前缀无法决定某条操作一定在哪一阶段消失。

## 6. 定义、验证与后续变换

[TritonOps.td](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/include/triton/Dialect/Triton/IR/TritonOps.td)声明操作的 operands、results、traits 和接口，[Ops.cpp](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/lib/Dialect/Triton/IR/Ops.cpp)补充验证、折叠与规范化。阅读 `AddPtrOp` 时，应把声明和上面的 `%xp` 对上：一份指针值、一份整数偏移，产生对应形状的指针结果。

验证器检查 IR 是否满足操作契约，例如类型与形状是否兼容。合法的 IR 仍可以有多种实现：八个元素怎样分给线程、是否向量加载、是否要线程间交换，都由后续信息和变换继续决定。

这也是 TTIR 对后续阶段的交付内容：完整的逻辑程序、明确的块类型、显式的数据依赖和副作用。TTGIR 在此基础上加入线程分布与片上存储表示，见[TTGIR 与分布式值](../layouts/ttgir.md)。

## 7. 阅读与推演

先在上面的完整程序里标出指针值、整数块、布尔块和数据块，再解释 load 与 store 各读取了哪些 SSA 定义。

1. n=3 时，哪些输入地址被访问，哪些输出位置被写入？`%v` 的哪些位置来自输入，哪些位置取 `other=0`？
2. 将二维示例的 stride 从 6 改成 8，写出新的偏移矩阵。哪一项形状改变了？
3. 在两次相同的地址计算之间插入一次 store，地址本身还能复用吗？从该地址读出的数据还能直接复用吗？

实际产物可对照 [row_sum 摘录](../../../../../examples/triton/results/compiler_tasks/ir_and_ptx.txt)。访存能否移动或合并，将在[下一篇](./ttir_memory.md)根据副作用继续解释。

正文的完整 [copy8.mlir](../../../../../examples/triton/ttir_effects/copy8.mlir)已通过固定版本原生工具解析与验证。可用 `triton-opt copy8.mlir --verify-each` 检查改写后的类型关系。例如将 mask 改成四元素块、仍给八元素指针使用，会被形状检查拒绝。原生验证检查 IR 契约；输入实际有多少可访问元素由调用方和 mask 共同保证。
