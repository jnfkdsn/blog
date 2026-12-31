---
title: 一个 SSA 结果怎样替换成一组值
description: 为 pack 和两个投影实现一对多转换，辨认参数分组与分量下标。
keywords: 1:N、OneToNOpAdaptor、replaceOpWithMultiple、tuple、分量、my.pack、一对多转换
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 一个 SSA 结果怎样替换成一组值

把两个数捆成一个值传给函数，取回来以后再分别使用。若后端允许一次返回多个整数，中间未必需要真的创建一个聚合对象。

```mlir
%p = my.pack %x, %y : tuple<i32, i32>
%a = my.first %p : tuple<i32, i32>
%b = my.second %p : tuple<i32, i32>
```

源 IR 只有一个 `%p`。我们选定的表示是有次序的两个 SSA 值 `[%x,%y]`。于是取第一项的指令可以直接用 `%x`，取第二项用 `%y`。让两项都活着，就能检查两个使用者有没有各自找到所需的值。

## 旧结果与替换值为什么需要两层列表 {#两层列表各数什么}

给 `pack` 的替换应写成 `[[x,y]]`。外层长度是旧结果数，这里只有 1。内层长度是**这个旧结果**在新表示下需要的值数，这里是 2。

若另一个操作原本就有两个标量结果，替换写成 `[[x],[y]]`。两种写法压平后都得到 `[x,y]`。可第一个程序的第二分量属于旧结果 0，第二个程序的第二分量属于旧结果 1。驱动器要按旧结果去找使用者，无法靠压平以后的列表恢复这种区别。

[Split 模式](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp)用 `OneToNOpAdaptor` 接收操作数。省去故意制造错误的开关后，核心是

```cpp
Value left = a.getFirst().front(), right = a.getSecond().front();
SmallVector<Value> pair{left, right};
rw.replaceOpWithMultiple(op, {ValueRange(pair)});
```

这里取两次 `front()` 各有依据。`my.pack` 的**输入**是两个独立的 `i32`，各自转换后都只有一项。`pack` 的**结果**才展开为两项。若把输入类型也改成可展开的元组，这段代码会漏掉数据。

## 投影从一组里选出一个

换到 `my.first` 和 `my.second`，情形正好相反。操作只有一个输入，适配器上 `getInput()` 返回这个输入所对应的整组。两个投影共用一个参数化模式。

```cpp
ValueRange values = a.getInput();
if (values.size() != 2) return failure();
rw.replaceOp(op, values[slot]);
```

`slot` 分别取 0 和 1。单个投影的结果又是一个整数，普通 `replaceOp` 足够。取第一项不会把整组的对应关系删掉，第二个读者还可以选择另一项。

若生产者和两个投影紧挨着，一条局部消除规则也能得到相同的结果。真正需要表示转换的地方，是根本看不见 `pack` 的位置。例如投影的输入来自一次调用，定义操作只写了被调函数名。
