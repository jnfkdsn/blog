---
order: 50
title: 从 Python AST 生成 TTIR
---

# 从 Python AST 生成 TTIR

Triton 前端接收一段 Python kernel 定义，生成一个具有类型、SSA 值和控制流的 MLIR 函数。前端处理的对象逐步变化：源代码先形成语法树，名字解析得到编译期对象或 IR 值，语言语义层检查操作是否合法，builder 再创建具体操作。

理解这条链，可以解释两个常见现象：Python 里的一次赋值可能对应多条 IR；同样写作 `+`，整数相加、浮点相加和指针偏移会生成不同操作。

## 1. 语法树、名字与 IR 对象

一个完整的前端输入如下。每个 program 处理一块，把有效位置的输入加一后写出：

```python
@triton.jit
def increment(x, y, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    p = x + offsets
    v = tl.load(p, offsets < n, other=0)
    result = v + 1
    tl.store(y + offsets, result, offsets < n)
```

设 x/y 是 FP32 指针，n 是运行时 i32，BLOCK 是值为 8 的 `tl.constexpr`。这个最小 kernel 的 grid 为一个 program；重复启动多个相同 program 会重复处理同一组地址。

`ASTSource` 把函数与这些特化信息交给 `ast_to_ttir`。它创建函数参数、初始化 CodeGenerator，再调用 `generator.visit(fn.parse())`。`fn.parse()` 得到的 Python 语法树记录调用、二元运算和赋值结构，具体设备操作随后由类型与语义检查确定。

例如 `p = x + offsets` 的真实 AST 中，`Assign` 的目标是名字 p，右侧是 `BinOp(left=Name('x'), op=Add(), right=Name('offsets'))`。左右操作数的类型需要通过前端名字环境取得。

CodeGenerator 维护名字环境。处理某一行时，它先递归访问右侧，拿到结果对象，再把左侧名字绑定到该对象。环境可以包含：

| 名字 | 前端取得的对象 | 可用信息 |
|---|---|---|
| BLOCK | 编译期常量对象 | 值为 8 |
| x | 包含 MLIR Value handle 的语言 tensor 对象 | 元素是 FP32 指针 |
| n | 包含参数 Value 的语言对象 | 类型为 i32，数值等待执行时传入 |
| offsets | 包含操作结果 Value 的块对象 | 形状为 `[8]`，元素为 i32 |

这里的语言 tensor 是前端用来携带类型和 IR handle 的 Python 对象。设备上的八个整数尚未计算出来；前端正在构造能够产生它们的程序。

## 2. 先生成索引块，再绑定名字

访问 `tl.arange(0,BLOCK)` 时，前端先找到 `tl.arange` 和两个参数。边界都是编译期值，因此语义层可以检查它们，确定结果形状为 `[8]`，调用 builder 创建 range 操作。

结果在三层中的对应关系如下：

```text
源代码表达式：tl.arange(0, BLOCK)
前端结果对象：tensor(handle=%j, type=block<i32,[8]>)
MLIR 操作：   %j = tt.make_range ... : tensor<8xi32>
名字绑定：    offsets → 上述结果对象
```

handle 是某个 MLIR Value 的引用。下一行读取 offsets 时，从名字环境取到相同对象，就能把 `%j` 作为新操作的 operand。前端因此逐步建立 use-def 图。

[code_generator.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/compiler/code_generator.py#L727)的 `visit_Assign` 先调用 `self.visit(node.value)`，最后通过 `assignTarget` 登记结果。其间的类型包装使字面量、元组和语言对象满足后续访问规则。关键顺序是先生成右侧，再更新左侧绑定。

`semantic.arange` 在核对常量范围和形状后，实际创建和返回：

```python
return self.tensor(self.builder.create_make_range(ret_ty_ir, start, end), ret_ty)
```

内部 builder 返回 MLIR Value，外层 tensor 同时保存这个 handle 和语言类型。实际前端产物中，这行对应：

```mlir
%0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
```

后续读到 Python 名字 `offsets` 时取到这个定义，建立新 use。前端处理名字，MLIR 操作保存值之间的连接，两层各有职责。

## 3. 一个加号如何成为指针算术

`visit_BinOp` 的核心代码为：

```python
lhs = self.visit(node.left)
rhs = self.visit(node.right)
method_name = self._method_name_for_bin_op.get(type(node.op))
if method_name is None:
    raise self._unsupported(node,
                            "AST binary operator '{}' is not (currently) implemented.".format(node.op.__name__))
return self._apply_binary_method(node, method_name, lhs, rhs)
```

对于 `x + offsets`，它得到一个指针对象和一个整数块对象，再把 `ast.Add` 对应到 `__add__`。语言对象将操作交给语义层；语义层完成类型和形状处理，最后决定创建什么 IR。

[semantic.py](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py)的 `add` 有三个主要分支：指针输入使用 `create_addptr`，浮点输入使用 `create_fadd`，整数输入使用 `create_add`。它先运行公共的二元类型检查与广播，然后再分派。

在当前程序中，标量 x 要和八个偏移逐位置组合，因此先扩展为八个指针。刚生成的真实 TTIR 是：

```mlir
%1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
%2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
```

p 随后绑定到 `%2` 对应的语言对象。类型检查决定运算含义，广播决定元素对应，builder 将两个决定落实为可分析的操作。

[`semantic.add`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/triton/language/semantic.py#L230)的指针分支最终调用 `create_addptr`。Python 与 C++ 的连接写在 [`ir.cc`](https://github.com/triton-lang/triton/blob/c01b6774b1865984607d89d89d3a10833de92037/python/src/ir.cc#L1384)：

```cpp
.def("create_addptr",
     [](TritonOpBuilder &self, Value &ptr, Value &offset) -> Value {
       return self.create<AddPtrOp>(ptr.getType(), ptr, offset);
     })
```

Python 传来的两个 handle 在绑定层成为 C++ Value，builder 在当前 block 创建 AddPtrOp，并返回它的结果。到这里，`x + offsets` 已经从 AST 的加号，变成明确的“指针加元素偏移”。

## 4. load 怎样检查并组装输入

调用 `tl.load` 前，前端先访问各个实参表达式：p 给出指针块；`offsets<n` 生成比较；整数 0 给出填充值。语义层随后确定：

1. 指针元素指向什么类型，从而确定读取结果类型。
2. mask 能否按指针块的形状广播，并转换为布尔条件。
3. other 能否转换为被加载的元素类型，并按同一形状广播。
4. cache、volatile 等选项是否属于当前访问形式允许的属性。

实际原始 TTIR 在 load 前生成了广播和类型转换：

```mlir
%3 = tt.splat %arg2 : i32 -> tensor<8xi32>
%4 = arith.cmpi slt, %0, %3 : tensor<8xi32>
%c0_i32 = arith.constant 0 : i32
%cst = arith.constant dense<0> : tensor<8xi32>
%5 = arith.sitofp %cst : tensor<8xi32> to tensor<8xf32>
%6 = tt.load %2, %4, %5 : tensor<8x!tt.ptr<f32>>
```

`%arg2` 是动态 n，splat 后与八个 offsets 对比。other 原来是整数 0，最终需要与 FP32 load 结果一致，因而出现 `%5` 的整数块到浮点块转换。它是否稍后能折叠成浮点常量，由后续整理阶段处理。

普通指针路径最终调用 `create_load` 或 `create_masked_load`。本例有 mask，语义层先由指针元素类型确定 `dst_ty`，再组装实际调用：

```python
ret = self.tensor(
    self.builder.create_masked_load(ptr.handle, mask.handle, other.handle if other else None, cache,
                                    eviction, is_volatile), dst_ty)
```

绑定层用这些 Value 创建 LoadOp，新操作插入当前 block，结果再包成语言 tensor 返回。因此 Python 的 v 绑定的是 `%6` 的前端对象，后续 `v + 1` 将它作为输入。

现在可以把第三行的完整过程连起来：解析调用 → 递归取得实参 → 统一形状与类型 → 创建 load → 绑定 v。报错也能据此定位：无法广播属于语义检查，读取无效地址则需要结合生成程序的 mask 和实际输入判断。

### 4.1 同一个加号的另一条类型路径

此时 `v + 1` 的 v 是浮点块，`semantic.add` 走浮点分支，产生 `arith.addf`。以相同源码、i32 输入/输出签名重新编译时，v 来自 i32 load，结果使用 `arith.addi`。地址计算仍使用 `tt.addptr`。

| Python 表达式 | 操作数类型 | 最终表达的主要操作 |
|---|---|---|
| `x + offsets` | 指针与整数偏移 | `tt.addptr` |
| `v + 1`，FP32 版本 | 浮点块与标量字面量 | 广播/类型统一后的 `arith.addf` |
| `v + 1`，i32 版本 | 整数块与标量字面量 | 广播后的 `arith.addi` |
| `x + 0.5` | 指针与浮点偏移 | 语义检查报错 |

最后一种没有可用的指针偏移语义。实际诊断指向 `p = x + 0.5`，报告 `invalid operands of type pointer<fp32> and triton.language.float32`。这发生在前端类型检查，尚未进入设备访存。

## 5. 分支与循环中的名字汇合

若写成 `if USE_BIAS:`，且 USE_BIAS 是 constexpr，前端已知条件，就只生成选中分支需要的计算。生成的函数可以完全没有这条运行时分支。

若条件来自运行时标量，前端需要在 IR 中保存选择。两侧分别生成程序，并把外部需要的结果交给分支操作。例如：

```python
if flag:
    y = x + 1
else:
    y = x - 1
z = y * 2
```

其 SSA 关系可以表示为：

```text
%y = if %flag {
    %a = add %x, 1
    yield %a
} else {
    %b = sub %x, 1
    yield %b
}
%z = mul %y, 2
```

分支内部的 y 绑定分别指向 `%a`、`%b`。离开分支后，外部环境把 y 绑定到分支结果 `%y`。因此后续乘法有一个明确的 operand，运行时从实际执行的分支取得它。

源码中的 `visit_then_else_blocks` 保存并恢复分支入口的环境，收集各分支定义，再组织汇合后的值。理解这里时，关注“同一个 Python 名字怎样在各路径上对应不同 SSA 定义”。

### 5.1 循环中的赋值怎样形成循环携带值

考虑 `acc=0; for k in range(K): acc=acc+f(k)`，K 是运行时范围。循环需要把第 k 轮计算结果带到下一轮，因此前端将 acc 组织为循环携带值：

```text
初值 0 → scf.for 的 iter_arg
每轮入口参数 %a → add(%a, f(%k)) → 本轮 %next
本轮 scf.yield %next → 下一轮入口参数
最后一次 yield → scf.for 的外部结果
```

前端访问循环体时，名字 acc 先绑定入口 block argument，赋值后改绑到新结果。循环退出后，acc 绑定循环操作的结果。每个 SSA 定义仍然只产生一次，而不同循环执行轮次使用对应的运行时值。

`visit_For` 还处理循环范围、静态展开和类型检查。这个名字更新过程与[TTIR 控制流](./ttir_control.md#_3-循环携带值)中实际的初值、block 参数、yield 和循环结果一一对应。

## 6. 从生成到优化

前端的产物已经表达合法计算，却可能保留广播、常量和可合并的操作。随后 canonicalize、Combine、CSE 等 Pass 才在这份 IR 上整理关系。于是“Python 一行对应几条 IR”会随观察时点改变。

本例的[原始前端产物](../../../../../examples/triton/results/ast_frontend/float/frontend.mlir)中，load 和 store 各自计算了一次 `offsets < n`。运行 NVIDIA 后端的 `make_ttir` 后，实际结果为：

```mlir
tt.func public @increment(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
  %cst = arith.constant dense<0.000000e+00> : tensor<8xf32>
  %cst_0 = arith.constant dense<1.000000e+00> : tensor<8xf32>
  %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
  %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %3 = tt.splat %arg2 : i32 -> tensor<8xi32>
  %4 = arith.cmpi slt, %0, %3 : tensor<8xi32>
  %5 = tt.load %2, %4, %cst : tensor<8x!tt.ptr<f32>>
  %6 = arith.addf %5, %cst_0 : tensor<8xf32>
  %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %8 = tt.addptr %7, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %8, %6, %4 : tensor<8x!tt.ptr<f32>>
  tt.return
}
```

两次比较合为 `%4`，load 和 store 复用同一个 mask；整数零块到浮点的转换折叠成 `%cst`；没有使用者的中间常量被移除。剩下的操作仍能逐项追溯到前端生成过程。

| 观察点 | 能回答的问题 |
|---|---|
| Python AST | 原文写了哪些表达式、赋值与控制结构 |
| `ASTSource.make_ir` 的结果 | 语义检查和 builder 为这些结构创建了什么 |
| `make_ttir` 的结果 | 基础 Pass 已经折叠或合并了什么 |

前端 builder 自身也可能直接生成折叠后的常量；`make_ir` 记录的是它实际产生的程序。优化后仍存在的一条操作，可能承接原文中的多个使用位置。

## 7. 观察与迁移

按 `visit_Assign → visit_BinOp → semantic.add` 追踪 p 的定义，再按 `visit_Call → semantic.load → builder` 追踪 v。正文已经给出各层交接内容，读源码时补齐实际对象名称与调用参数。

配套[观察脚本](../../../../../examples/triton/ast_frontend/observe.py)分别调用真实前端和 `make_ttir`。在 blog 根目录运行 `python examples/triton/ast_frontend/observe.py`，得到三份成功输入与一份预期错误；每个成功输入保存 AST、`frontend.mlir` 和 `optimized.mlir`，默认写入 `examples/triton/runs/ast_frontend/`。

1. 对照同一脚本中 FP32 与 i32 两种 signature 的结果，指出指针操作、读值类型和算术操作分别怎样变化。原始 i32 产物还会出现用于溢出检查的临时计算，查看整理后哪些保留。
2. `constant_n` 已将 n 设为 constexpr=3。先预测设备函数参数、比较右侧和访问范围，再打开产物核对；在副本中将 3 改为 5，用 `--output` 写到新目录，观察哪项改变。

### 验证范围

本篇保存固定 Triton 3.8.0 的真实 AST、前端 IR 和 TTIR 整理结果，三组程序通过解析与 Pass 验证；指针加浮点被前端拒绝。没有启动设备或测量性能。各类控制流的值传递与数值检查见相邻的 TTIR 控制流篇。
