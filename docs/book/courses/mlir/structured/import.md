---
title: 从 torch.mm 到命名操作与通用标量区域
description: 跟踪一次真实导出，比较矩阵乘法导入、通用化与专门化各自需要的证据。
keywords: torch.export、FX、torch-mlir、前端导入、torch.aten.mm、linalg.matmul、专门化、linalg-specialize-generic-ops
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

# 从 torch.mm 到命名操作与通用标量区域

一份模型代码里只有 `torch.mm(a, b)`。Linalg 的矩阵乘法却需要第三个张量作累加初值。导入时如果随手给它一个同形状的 `tensor.empty`，矩阵大小、类型、收缩轴全能对上，结果仍然没有保证。

这次从 PyTorch 出发，跟踪一个名字在编译过程中怎样消失，又怎样被恢复。实验只针对前向数值，使用两张静态的 CPU `float32` 矩阵，数很小，乘加都可以精确表示。

## 从导出图确认操作与实参

[程序](../../../../../examples/mlir/tensor-compiler/structured/import_mm.py)的核心只有三行。

```python
class Product(torch.nn.Module):
    def forward(self, a, b):
        return torch.mm(a, b)
```

用 PyTorch 2.7.1+cpu 执行 `torch.export.export(Product(), (a,b))`。[导出图](../../../../../examples/mlir/tensor-compiler/structured/results/export.txt)有两个占位符、一次 `torch.ops.aten.mm.default` 调用和一个输出节点。调用节点的两个入边依次来自 a、b。图的返回值指向这个调用的结果。左矩阵形状为 $2\times3$，右矩阵为 $3\times2$。

随书的 `emit` 只接收这种四节点的图。它检查实际的调用目标、实参次序、结果用途，以及节点元数据中的形状和类型。即使程序里有一条 `mm`，如果用户返回的是 `mm(a,b)+1`，只翻译乘法也会漏掉最后的加法。对于这个输入，导入器直接拒绝，免得一份不完整的程序顺利交付。

## 导入器必须补出的初值

从 $A[M,K]$ 和 $B[K,N]$ 读出 $M,N$，核对两个 $K$，就能建立形状为 $M\times N$ 的目标。要实现普通的矩阵乘法，需要让每次累加从加法单位元开始。[生成的函数](../../../../../examples/mlir/tensor-compiler/structured/inputs/mm.mlir)里有三步。

```mlir
%t = tensor.empty() : tensor<2x2xf32>
%s = linalg.fill ins(%zero : f32) outs(%t : tensor<2x2xf32>) -> tensor<2x2xf32>
%c = linalg.matmul ins(%a, %b : tensor<2x3xf32>, tensor<3x2xf32>)
                   outs(%s : tensor<2x2xf32>) -> tensor<2x2xf32>
```

`fill` 只需要目标的形状。`matmul` 要读取 `fill` 的结果。两处 `outs` 在同一份程序中恰好展示了上一节区分的两种用途。

## 把名字展开，编译器还能认回来吗

在[工程目录](../../../../../examples/mlir/tensor-compiler/structured/README.md)执行下面的命令。使用归档输入只需要 `mlir-opt`。

```sh
mlir-opt inputs/mm.mlir --linalg-generalize-named-ops > generic.mlir
mlir-opt generic.mlir --linalg-specialize-generic-ops
```

第一步得到[两条 `linalg.generic`](../../../../../examples/mlir/tensor-compiler/structured/results/mm-generic.mlir)。第一条的输入是标量零，它的索引映射是 `(i,j) -> ()`。空元组表示取这个标量不需要任何坐标。目标用 $(i,j)$，标量区域直接交出输入。第二条的三张映射与上一节相同，标量运算换成了 `mulf` 和 `addf`。

第二步在[这份输入](../../../../../examples/mlir/tensor-compiler/structured/results/mm-again.mlir)上重新得到 `fill` 和 `matmul`。[专门化代码](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Specialize.cpp#L175-L252)需要从各个迭代器在映射中的出现位置恢复矩阵维度，检查标量区域，还要确认各操作数的阶和维度排列能由目标命名操作表达。

这里有两条值得分开的结论。第一，换成通用写法时，坐标关系和标量计算都还在。第二，能否恢复某个名字，取决于这个版本实现了怎样的识别规则。在[改变乘法的对照](../../../../../examples/mlir/tensor-compiler/structured/results/changed.mlir)里，只剩加法的 `@dot` 就保持通用形式。反过来，保持通用形式也不能证明原计算在数学上绝不等价于某个命名操作。

三种 IR 都接上[同一位调用者](../../../../../examples/mlir/tensor-compiler/structured/inputs/mm-at.mlir)，实际编译后逐格读回。它们都得到[两行结果](../../../../../examples/mlir/tensor-compiler/structured/results/mm.txt) `[3, -16]` 和 `[7, 2]`，与导出程序相同。没有由此推出任意浮点归约都可以重排。

## 识别为收缩以后，为什么还会留下 generic

上节把乘法换成加法，连收缩都认不出来。现在保留整数乘加，只改变两个输入各自用哪条轴表示 k。把迭代域固定为两行、三列、每格四项。若把 $A[i,k]$ 换成 $A'[k,i]$，输入形状就从 `2×4` 变为 `4×2`。另一个输入也可以独立地交换两轴。这里说的转置只改变给定输入的坐标约定，程序里没有额外插入一次数据搬运。

把[四份通用操作](../../../../../examples/mlir/tensor-compiler/structured/inputs/products.mlir)先交给[收缩识别接口](../../../../../examples/mlir/tensor-compiler/structured/results/products.txt)，再分别检查[专门化的输出](../../../../../examples/mlir/tensor-compiler/structured/results/products.mlir)。

| 取 A 的坐标 | 取 B 的坐标 | 识别为收缩 | 专门化后的操作 |
|---|---|---|---|
| $(i,k)$ | $(k,j)$ | 是 | `linalg.matmul` |
| $(k,i)$ | $(k,j)$ | 是 | `linalg.matmul_transpose_a` |
| $(i,k)$ | $(j,k)$ | 是 | `linalg.matmul_transpose_b` |
| $(k,i)$ | $(j,k)$ | 是 | `linalg.generic` |

沿最后一行找 k。它仍然把两个输入的元素配成一对，仍然不出现在输出坐标里，标量区域也照常乘后累加。[专门化规则](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Specialize.cpp#L223-L252)却在两个输入都转置时直接放弃匹配。至此可以把两次判断分开了。前一次找到了计算结构，后一次还需要有对应的生成规则。

## 换成 torch-mlir 的前端

回到 `torch.mm`。本节开头的教学导入器从导出图直接生成 Linalg。若要理解一套支持许多算子的前端，可以沿固定提交中的两处分工对读。

- [FxImporter](https://github.com/llvm/torch-mlir/blob/528d3dcb9a2288743b62df9f4937b1689787e38a/python/torch_mlir/extras/fx_importer.py#L1595)负责把图节点和已导入的值联系起来，普通 Aten 调用可先得到 Torch 方言操作。在这层仍然可以说 `torch.aten.mm`。
- [`ConvertAtenMmOp`](https://github.com/llvm/torch-mlir/blob/528d3dcb9a2288743b62df9f4937b1689787e38a/lib/Conversion/TorchToLinalg/Linear.cpp#L74-L245)检查两个操作数的阶，处理元素类型。从左侧取行数、右侧取列数。在未假定严格符号形状时，它还构造收缩轴相等的断言。普通浮点路径创建零初值、生成矩阵乘法，最后用 `tensor.cast` 接回转换要求的结果类型。

这里对 torch-mlir 的判断来自源码，实际执行记录来自随书的小导入器。两者都要回答第三个张量从哪里来。下一章的源操作会由用户直接传入初值，照搬这里的清零步骤反而会改变程序。
