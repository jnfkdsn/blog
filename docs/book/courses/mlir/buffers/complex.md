---
title: 复数乘法的运算展开与类型表示
description: 从实部和虚部的公式检查标量运算，再核对复数作为值如何装入 LLVM 聚合类型。
keywords: complex.mul、complex.re、complex.im、convert-complex-to-standard、LLVM struct
updated: 2026-12-28
pageClass: compact-tables mlir-buffers
---

# 复数乘法的运算展开与类型表示

回看[矩阵乘加的最内层](./loops.md)，读出两个标量，做一次乘法。若每个标量换成复数，循环仍能选出同一对坐标。变化发生在乘法本身和操作数的表示上。

把这一次乘法单独取出来，只交出结果的实部。乘法有展开公式，每个复数又各含两个分量。消除复数乘法以后，IR 中完全可能还保留复数类型。

## 从返回值反查乘法

[`@real`](../../../../../examples/mlir/tensor-compiler/buffers/inputs/math.mlir) 接收四个实数 a、b、c、d，分别构造 $a+bi$ 和 $c+di$。按分配律和 $i^2=-1$，

$$
(a+bi)(c+di)=(ac-bd)+(bc+ad)i.
$$

[第一次展开](../../../../../examples/mlir/tensor-compiler/buffers/results/expanded.mlir)中，`%2` 到 `%5` 依次取出 a、b、c、d。`%6` 和 `%7` 算 ac 与 bd，`%8` 算差。另一边 `%9` 与 `%10` 算 bc 与 ad，`%11` 算和。最后还有两行。

```mlir
%12 = complex.create %8, %11 : complex<f64>
%13 = complex.re %12 : complex<f64>
```

取 $a,b,c,d=2,3,4,5$，两条路径分别得到 $8-15=-7$ 和 $12+10=22$。最后取实部，所以[实调返回 −7](../../../../../examples/mlir/tensor-compiler/buffers/results/numbers.txt)。只看这个返回值，即使虚部中的加法写成减法也发现不了。想检验完整乘法，观察接口得覆盖虚部。

## 当值变成两个字段

[`math.ll`](../../../../../examples/mlir/tensor-compiler/buffers/results/math.ll)里，复数对应 `{ double, double }`。`insertvalue` 在位置 0 放实部，在位置 1 放虚部。这是构造一个聚合值，不必先分配一块内存。两个分量的浮点运算仍在。最后的 `ret double %11` 直接返回实部的减法结果。注意 LLVM IR 的 `%11` 和前一份 MLIR 的 `%11` 所指不同。跨文件追值要沿操作数和返回关系追。

去掉不影响返回值的运算属于另外一项优化。这里记录的是无额外优化时的转换结果。对非有限数、带符号零或中间量溢出，实数代数公式也不能单独决定需要哪种特殊处理。当前实验固定了展开路径和一组小整数分量，不对其他复数运行库作等价承诺。

紧接着要表示的 MemRef 也会变成聚合值。不同之处在于，两个浮点字段就能保存一个复数，而访问一块矩阵还得通过字段找到它指向的外部对象。
