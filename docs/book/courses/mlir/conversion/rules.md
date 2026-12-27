---
title: TypeConverter 的规则顺序与转换失败
description: 让恒等规则覆盖一次专用规则，再区分拒绝、继续查找和成功删除一个类型。
keywords: TypeConverter、addConversion、convertType、std::nullopt、恒等映射、类型转换器、一对零、1:0
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# TypeConverter 的规则顺序与转换失败

类型转换器接收一个旧类型，交回有序的目标类型列表。例如范围类型要一个整数，二元组要两个整数，没有数据的单元值可能一个也不需要。一次查询还有可能答不上来。

[LowerTypes](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp) 把这些选择写在同一个构造函数里。

```cpp
addConversion([](Type t) { return t; });
addConversion([](my::RangeType t) -> Type {
  return IntegerType::get(t.getContext(), 32);
});
addConversion([](TupleType t, SmallVectorImpl<Type> &out) -> LogicalResult {
  if (t.size() == 0) return success();
  if (t.size() != 2 || !t.getType(0).isSignlessInteger(32) ||
      !t.getType(1).isSignlessInteger(32)) return failure();
  llvm::append_range(out, t.getTypes());
  return success();
});
```

## 从最后注册的一条开始找

传入 `!my.range<-4,7>` 时，元组规则要求 `TupleType`，类型不匹配，框架跳过它。第二条认得这个类型，交出 `i32`，查询就结束了。只有查 `index` 这样的普通类型时，才一直退到第一条恒等规则。

现在把完全一样的恒等规则又加到**最后**。它最先得到机会，能处理所有类型，一律交回原类型。于是 `isLegal` 会认为连范围类型也可以原样留下。用 `--course-signatures` 查询[两个函数声明](../../../../../examples/mlir/scalar-compiler/conversion/inputs/signatures.mlir)，`identity-last legal=1` 就来自这份刻意遮住专用规则的副本。把一组规则拼进已有编译器时，注册先后会改变目标所接受的语言。

## 遇到不支持的元组

传入 `tuple<i32,i64>`。这一次类型匹配，回调亲自检查第二项，返回 `failure()`。这就**结束**了本次查询。若想让另一条规则接手，可以把返回类型写成 `std::optional<LogicalResult>`，在尚未往 `out` 放结果时返回 `std::nullopt`。在这组规则里，后面接手的就将是恒等映射。若目标确实容不下这种元组，这种回退反倒会掩盖缺口。

再传 `tuple<>`，得到的是成功，输出列表为空。调用者应把它占的位置删去，并对原来使用它的地方逐一作出安排。若只用返回单个 `Type` 的便捷接口，无法用一个类型表达这种成功。需要区分空、单个、多个和失败时，使用接收结果向量的 `convertType`。

## 恒等规则管到哪一层

本工程没有替所有容器递归地重写内部类型。查询一个未专门处理的复合类型，恒等规则会交回整个对象。函数签名之所以能变，是函数转换显式逐项查询了输入和结果。若向方言增加一种装范围值的容器，就要重新考虑它的规则以及拆装操作。

可以对读 20.1.8 的 [addConversion 接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/DialectConversion.h#L141-L160)与[回调包装](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Transforms/DialectConversion.h#L365-L405)。前者规定搜索次序，后者展示了类型不匹配时如何让出机会。
