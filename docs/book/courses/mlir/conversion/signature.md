---
title: 函数签名转换与参数位置映射
description: 五个形参转换后仍是五个，从每项的宽度恢复旧参数在新入口块里的位置。
keywords: SignatureConversion、convertSignatureArgs、getInputMapping、入口块、函数签名、1:N
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import ArgMap from './ArgMap.vue'
</script>

# 函数签名转换与参数位置映射

`@inspect` 转换前有五个参数，转换后恰好也有五个。如果用下标一一配对，旧的第三个形参会读到二元组的第一项。

```mlir
func.func private @inspect(i1, !my.range<-4, 7>, tuple<>, tuple<i32, i32>, index)
```

把原来各项依次记作 `c, v, unit, p, k`。目标是 `c, v, p₀, p₁, k`。这里有一次收缩和一次扩展，它们抵消了总数上的变化。

<ArgMap />

## 用转换宽度的前缀和定位新参数 {#从宽度推导位置}

设第 $j$ 个旧参数转换后的类型列表为 $T_j$，宽度为 $w_j=|T_j|$。按原顺序拼接列表时，前 $j$ 项已经占了 $s_j=\sum_{k<j}w_k$ 个位置。于是非空的第 $j$ 项对应半开区间 $[s_j,s_j+w_j)$。下一项从同一个右端点继续。这保证各项无重叠、不留空隙，也保住了每一项内部的次序。

本例宽度依次为 1、1、0、2、1。数学上可以把第三项记成空区间 $[2,2)$。在[程序输出](../../../../../examples/mlir/scalar-compiler/conversion/results/signature.txt)中，`getInputMapping(2)` 没有记录，打印 `dropped`。第四项的 `inputNo` 是 2，`size` 是 2。

```cpp
TypeConverter::SignatureConversion sig(inputs.size());
if (failed(types.convertSignatureArgs(inputs, sig)))
  return failure();
auto newInputs = sig.getConvertedTypes();
auto pair = sig.getInputMapping(3);
```

这是 `convertSignatureArgs` 逐项追加时的算法。`SignatureConversion` 本身还允许调用者显式指定映射，甚至用已有的值代替旧参数。不能假定框架里所有签名转换都采用这个前缀和公式。

## 函数类型和入口块各需要什么

仅有外部声明时，可以根据新类型列表造出新的函数类型。若有函数体，旧入口块里还存在五个 `BlockArgument` 对象。计算第一分量的指令原来只持有一个句柄 `%p`，现在要从它找到两项，再选第一项。光写一个新函数头，提供不了这种查找。

函数结果也要逐项转换并拼接。与入口不同，返回列表本身没有一个可以让函数体引用的“出口块参数”。每条 `return` 都得提供相应的值，调用处还得把新的结果按旧分组分给使用者。第 31 章会沿着一对返回值追完这一步。

## 参数附带的属性也会移动吗

给[同一个声明](../../../../../examples/mlir/scalar-compiler/conversion/inputs/attributes.mlir)的空元组和二元组分别标记 `my.note = "unit"` 和 `my.note = "pair"`。这里标记只用来追踪位置。单独运行函数转换，得到的[签名](../../../../../examples/mlir/scalar-compiler/conversion/results/misplaced-attrs.mlir)通过了验证，两个标记却落在了二元组的第一和第二分量。第一个分量显然不来自空元组。

原因在 [20.1.8 的 setFunctionType](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Interfaces/FunctionInterfaces.cpp#L324-L355)。参数总数相同时，这一步直接保留了按旧位置排列的属性。类型和 SSA 值已经有了映射，属性要如何拆分、重建或移除还得根据每项属性的含义决定。实验特意留下这份错误对应，不把它当成支持携带任意属性的函数转换。

先看更小的情况。下一章所有被转换的值宽度都是 1，完全没有位置移动。即便如此，单改函数定义也已经不够。
