---
title: 将组合操作分解为矩阵乘加与按列加法
description: 沿 C++ 构造器检查两条 Linalg 操作的参数、类型与结果替换，并证明分解保持计算语义。
keywords: OpBuilder、Linalg、结构化分解、替换、多结果、replaceAllUsesWith、目的传递、下放、lowering
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 将组合操作分解为矩阵乘加与按列加法

现在有了一个合法的 `lesson.matmul_bias`。在它的使用者眼里，第 0 个结果是还没加偏置的 C，第 1 个结果才是 Z。要删除这条自定义操作，先要为这两个位置分别找出一个可用的 SSA 值。

## 用目的操作数传入矩阵乘加的初值 {#第一条操作为哪一次计算提供初值}

[`split` 的实现](../../../../../examples/mlir/tensor-compiler/structured/tensor-opt.cpp)把插入点放在旧操作之前，先生成需要的检查。接下来是矩阵乘加。

```cpp
Value c = b.create<linalg::MatmulOp>(
    loc, ValueRange{op.getA(), op.getB()}, ValueRange{op.getInit()}).getResult(0);
```

`b` 是在插入点创建新操作的 `OpBuilder`。这里两个 `ValueRange` 分别给出输入与目标。`op.getInit()` 就是 D。构造器从目标得到返回张量的类型，`getResult(0)` 取出这个张量。

对每个 $(i,j)$，在已检查的形状上，左行与右列各有 K 个位置。以 $D[i,j]$ 开始处理，假设完成前 $t$ 项后的值为

$$
D[i,j]+\sum_{r=0}^{t-1} A[i,r]B[r,j].
$$

处理 $t$ 时，左、右索引映射分别取 $(i,t)$ 和 $(t,j)$，目标仍为 $(i,j)$。标量乘加恰好补上第 $t$ 项。这个描述在 $t=0$ 时由目标保证，归纳到 $K$ 就是 C 的定义。K 为零时，初值已经是这一步的完整答案。

## 按列加法为什么只把偏置列为输入 {#第二条操作的输入里为什么只有偏置}

有了 C，按列加法可以写成下面的形式。省略映射的定义，`#col` 取 $(j)$，`#id` 取 $(i,j)$。

```mlir
%z = linalg.generic {
    indexing_maps = [#col, #id],
    iterator_types = ["parallel", "parallel"]
  } ins(%bias : tensor<?xi32>) outs(%c : tensor<?x?xi32>) {
  ^bb0(%in: i32, %old: i32):
    %s = arith.addi %old, %in : i32
    linalg.yield %s : i32
  } -> tensor<?x?xi32>
```

这就是[广播](./generic.md)中见过的两张映射。不同之处在于原来直接交出 `%in`，现在还读了 `%old`。在位置 $(i,j)$，它恰好是 $C[i,j]$。因此 C 已经通过 `outs` 参加计算，不必再在 `ins` 中重复一次。

C++ 里，先用两个维度表达式构造映射。`AffineMap::get(2, 0, {j}, …)` 表示有两个迭代维度、不另用符号，只有第二个维度出现在结果中。随后把映射、迭代器和一个建区函数交给构造器。

```cpp
auto addBias = b.create<linalg::GenericOp>(
    loc, TypeRange{c.getType()}, ValueRange{op.getBias()}, ValueRange{c},
    maps, ArrayRef<It>{It::parallel, It::parallel},
    [](OpBuilder &body, Location here, ValueRange args) {
      auto sum = body.create<arith::AddIOp>(here, args[1], args[0]);
      body.create<linalg::YieldOp>(here, sum.getResult());
    });
```

在构造 IR 时，这个函数为区域**写一次**加法和 `yield`。它收到的是两个代表标量的 SSA 值，顺序依次是偏置元素、C 的元素。等编好的程序运行，才会在迭代域内的各个位置执行这段计算。

为什么这一步可以逐格独立完成？由目标的恒等映射，任意输出位置恰好来自一个迭代点。输入映射把它送到合法的 $b[j]$。所以每一格都只被加一次偏置。即使前面因 $K=0$ 一次乘加都没做，只要 $M,N$ 非零，这一步依然要执行。

## 同型的两个结果不能交换

```cpp
op->replaceAllUsesWith(ValueRange{c, addBias.getResult(0)});
op.erase();
```

按位置替换后，原来的第 0 个结果的全部使用者都得到 `c`，第 1 个结果的使用者则得到加法的结果。两者的类型都和 D 相同，定义位置都在旧操作之前，所以原使用点也都能看见新值。`@both` 的 `return` 同时引用它们，`@last` 的 `return` 只引用后一项。打开[同一份 IR 的两个函数](../../../../../examples/mlir/tensor-compiler/structured/results/structured.mlir)，沿 `return` 的编号往前指就能验证。

若反过来填写这个列表，验证器仍能看到正确的类型和支配关系。只有 $b$ 中有非零项、对应列确实存在元素、调用者又查看了那里，才能发现交付错误。把第 31 章的[分量顺序](../conversion/route.md)换成两个完整张量，问题仍然成立。

## 后序遍历与局部替换的适用范围 {#这一遍遍历能处理到哪里}

这里使用后序遍历，只访问这一种已验证的操作。替换时可以删除当前操作，生成的两条计算中又都不含 `lesson.matmul_bias`，所以一次就能处理完这份输入。`checkShapes` 留下的断言属于调用语义的一部分。即使源程序最终丢弃两个结果，也不能先假定整条源操作可以无条件删除。

如果新构造的操作里还会出现另一种待展开的自定义操作，就不能仅凭“遍历结束”声称所有操作已经合格。那时可以回到[第 27 章的转换目标](../conversion/target.md)，声明交付条件并检查残留。这里保留通用操作与命名操作的组合，正是因为下一步还要用到它们的坐标和归约信息。
