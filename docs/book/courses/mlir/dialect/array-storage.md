---
title: 数组类型参数的拷贝与分配器寿命
description: 修改调用者的形状数组，跟踪旧类型、重新查找和字节数查询。
keywords: ArrayRefParameter、TypeStorageAllocator、copyInto、TileType、数组所有权
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

<script setup>
import TileStore from './TileStore.vue'
</script>

# 数组类型参数的拷贝与分配器寿命

考虑一种表示连续 f32 小块的类型 `!my.tile<[2, 3]>`。在 C++ 中，我们希望下面的程序成立。

```cpp
SmallVector<int64_t> shape{2, 3};
auto a = my::TileType::get(&ctx, shape);
shape[1] = 5;
auto b = my::TileType::get(&ctx, shape);
auto c = my::TileType::get(&ctx, {2, 3});
```

`a` 仍然表示六个元素，`b` 表示十个，`c` 应当和 `a` 相等。[实际探针](../../../../../examples/mlir/scalar-compiler/dialect/Probe.cpp)还通过类型接口查询了有效数据字节数。两个小块分别有 24 和 40 字节，未计对齐、头部或其他开销。

<TileStore />

## 复制了视图，还是复制了元素

`ArrayRef<int64_t>` 可以理解成一个首地址和一个长度。传给 `get` 时，借用调用者的数组完成这一次查找很合适。若命中已有条目，根本不必为临时数组再留一份永久副本。

问题出在没有命中的情况。假设存储对象也只留下这个首地址和长度。上面程序的第三行会直接改掉旧类型的内容。表按 `[2,3]` 的哈希安置它，读出来却变成 `[2,5]`。即使没有任何修改，调用者离开函数后局部数组的寿命也可能结束。第四行能不能恰好看到期望的数字，已经不值得讨论了。

[类型定义](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.td)使用 `ArrayRefParameter<"int64_t">`。在生成的 `TileTypeStorage::construct` 中有一条关键语句。

```cpp
shape = allocator.copyInto(shape);
```

分配器为元素提供存储，复制内容，再把指向新存储的视图交给类型对象。数组的比较按元素进行，构造完成后也不依赖调用者原来把数组放在哪里。这个复制只覆盖数组元素本身。如果元素又是一个借用的字符串视图，还得继续检查字符串的寿命。[属性和类型参数文档](https://mlir.llvm.org/docs/DefiningDialects/AttributesAndTypes/#parameters)讨论了自定义分配逻辑。

## 查询字节数以前还有一道证明

这里特意只允许非空、各维严格为正的静态形状。要返回一个有符号 64 位字节数，不能先算完连乘再检查是否溢出。[TileType::verify](../../../../../examples/mlir/scalar-compiler/dialect/MyOps.cpp)从 $b=4$ 开始，对每个维度 $d$ 先检查

$$
0<d\le \left\lfloor\frac{2^{63}-1}{b}\right\rfloor,
$$

通过以后才做 $b\gets bd$。因此每一步都得到正的可表示数，下一步除法也有定义。后面的 `getPayloadBytes` 可以直接乘，前提是拿到的确实是按这份约定合法构造的类型。对不可信参数应走带检查的构造路径，不能指望普通 `get` 在所有构建模式下替调用者兜底。
