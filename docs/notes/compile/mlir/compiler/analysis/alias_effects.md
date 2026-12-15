---
order: 2
title: 别名、效果与内存依赖
updated: 2026-11-24
---

# 别名、效果与内存依赖

整数 SSA 值在使用期间保持同一个数值。MemRef 则引用可变存储：两次 load 即使使用相同描述符，也可能因中间写入而得到不同结果。

本章围绕一次具体优化展开：能否删除第二次 load，改用第一次读出的值？我们先追踪内存实际怎样改变，再把所需证据拆成地址关系与读写行为，最后说明通用分析能证明到什么程度。

## 1. 两次读取之间的写入

考虑这个完整函数：

```text
func.func @load_store(%p: memref<1xi32>, %q: memref<1xi32>, %v: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %a = memref.load %p[%c0] : memref<1xi32>
  memref.store %v, %q[%c0] : memref<1xi32>
  %b = memref.load %p[%c0] : memref<1xi32>
  %r = arith.addi %a, %b : i32
  return %r : i32
}
```

调用方可以传入两个不同数组，也可以把同一个数组同时传给 `%p` 和 `%q`。函数签名没有自动赋予两个参数“不重叠”的保证。

设 p 指向的元素初始为 3，`v=9`：

| 执行步骤 | p、q 指向同一元素 | p、q 指向不同分配 |
|---|---|---|
| 第一次 load | a=3 | a=3 |
| store 到 q | p 的元素也变成 9 | 只改变 q，p 仍是 3 |
| 第二次 load | b=9 | b=3 |
| 返回 a+b | 12 | 6 |

若无条件用 `%a` 替代 `%b`，函数会在两种情况下都返回 6，破坏第一种调用。这是一个具体的数据依赖错误；IR 的类型、支配和 verifier 都可能仍然正常。

## 2. 别名查询与可证明的地址关系

编译器需要先回答：两个值可能指向同一存储吗？这类问题称为 alias analysis，别名分析。

对于缺少额外约定的 p/q，分析通常返回 `MayAlias`，表示仍需考虑存储重叠的情况。优化应保留这类调用下可能影响结果的依赖。

如果把函数换成内部独立分配两个 buffer：

```text
%a = memref.alloc() : memref<4xi32>
%b = memref.alloc() : memref<4xi32>
```

这两个仍在存活的独立分配提供了更强的证据，查询可以得到 `NoAlias`。若查询同一个 SSA 值与自身，则能得到 `MustAlias`。常见结果分类还包括 `PartialAlias`，用来表达已知的部分重叠；但一个实现不一定会精确产生全部分类。

固定版本的默认分析，对观察程序中的三组输入实际返回：

```text
arguments p/q: MayAlias
allocations a/b: NoAlias
same value a/a: MustAlias
```

`NoAlias` 可以排除当前查询的两个来源重叠。优化随后还需检查其他操作的读写、释放和同步要求。

## 3. 操作效果与内存位置

知道 p/q 的关系还不够，还要知道两次 load 之间的操作做了什么。纯整数加法不会改变 p；store 会写目标；一个没有效果信息的自定义操作则可能读写外部状态。

效果接口把这些行为暴露给消费者。对 `memref.store %v, %a[...]`，可以取得“对 a 的写效果”，再和关心的位置 b 做别名判断：

```text
store 写 a
   ↓
a 与 b 不别名
   ↓
这次写入不修改 b 所描述的存储
```

`AliasAnalysis::getModRef(op, location)` 将两类信息组合起来。观察程序对独立分配 a/b 的实际结果是：

```text
store(a) vs a: Mod
store(a) vs b: NoModRef
```

`Mod` 表示可能修改，`Ref` 表示可能读取，`ModRef` 表示两者都可能，`NoModRef` 表示该查询未发现读写影响。这些是 buffer 层面的事实，精确索引和生命周期需要进一步分析。

本版本 LocalAliasAnalysis 的 ModRef 查询会跳过 Allocate/Free 效果。移动 load 时，因此还要检查是否跨过 dealloc 等生命周期操作，确保新位置的存储仍有效。

## 4. 内存依赖与操作重排

现在可以把主例的两个方向都说清楚。第一次 load 必须在 store 前面，才能读到旧值；第二次 load 必须在 store 后面，才能读到新值。如果已知 p/q 重叠，两个约束都要保持。

用 R 表示读、W 表示写：

| 原顺序 | 重排可能改变什么 | 常用名称 |
|---|---|---|
| W → R | 后面的读取本应看见前面的写入 | 真依赖 / RAW |
| R → W | 前面的读取本应看见写入前的内容 | 反依赖 / WAR |
| W → W | 最终留下的写入值 | 输出依赖 / WAW |
| R → R | 普通内存读取通常不相互改变内容 | 单凭这两次普通读没有写入依赖 |

读写关系还需结合访问位置、控制流与操作语义。Volatile、原子、设备同步等可观察行为需要相应的专门检查。

在 AI 编译器里，fusion、循环交换和并行化都会改变访问顺序。例如两个 tile 看上去独立，若输出窗口重叠，就可能引入 WAW；若第二个 tile 读取第一个刚写出的内容，就有 RAW。后续优化章节将把这里的一维例子推广到索引集合与迭代域。

## 5. 视图与查询精度

[MemRef 视图](../../dialects/memref/views)已经说明：同一分配可以产生两个不重叠窗口。下面的 left 覆盖元素 0、1，right 覆盖元素 2、3：

```text
%left = memref.subview %a[0] [2] [1]
  : memref<4xi32> to memref<2xi32, strided<[1]>>
%right = memref.subview %a[2] [2] [1]
  : memref<4xi32> to memref<2xi32, strided<[1], offset: 2>>
```

按坐标计算，两个窗口的元素集合没有交集。但本章固定版本的通用 LocalAliasAnalysis 会沿 ViewLike 接口追溯到源 `%a`，随后按同一 underlying value 处理；实际查询输出是：

```text
views left/right: MustAlias
```

该实现追踪到了两个 subview 的共同存储来源。要比较 `left[0]` 和 `right[0]` 的地址，还需结合各自的 offset、size、stride 和索引；确认地址关系后才能判断读取是否可复用。

选择分析接口时，应先确认优化需要的是存储来源、访问范围还是精确地址关系，再使用对应的依赖分析或补充必要条件。

## 6. 未知操作与可扩展协议

两次 load 之间的自定义操作可能写入 buffer、写文件或启动设备任务，即使没有 SSA 结果也需要查询其效果。

安全的信息流应该是：操作准确声明效果，分析根据效果与别名关系得出保守结论，变换只在所需条件成立时实施。缺少接口时，许多通用消费者会保守放弃优化；错误地声明“无效果”，则会使消费者得到错误依据。

对于带 Region 的操作，还要表达内部效果如何计入父操作。给父操作一个空效果列表、却在 body 中写外部内存，会让跨区域变换失去正确依据。[接口章](../ir_definition/traits_interfaces)中的效果消费者和[区域章](../ir_definition/regions_assembly)中的递归效果约定，可以在这里看到实际用途。

缺失效果信息会让优化保守，错误信息则可能改变程序结果。因此效果模型属于操作语义，扩展方言时需要与实际行为保持一致。

## 7. 证明能力与具体 Pass 的选择

LLVM 20.1.8 的通用 CSE 在同一 Block 内查找相同只读操作，并检查中间是否存在阻止合并的效果。若希望进一步利用这里的别名证明，需要确认相应分析已接入该变换。

因此可以出现“语义上允许合并，但当前 Pass 没有合并”。这时要区分三个层次：事实是否成立，分析是否表达了这个事实，变换是否消费了它。后一篇[优化合法性](./legality)会把实际输出与这些边界放在一起观察。

## 阅读自查

1. p/q 为 `MayAlias` 时，为什么不能“按通常不同数组”来删除第二次 load？
2. `NoModRef` 为什么不足以许可把读取跨过释放？
3. 两个 view 来自同一个 allocation，怎样进一步判断两个具体元素访问是否重叠？

## 实现依据与实践

配套[分析实验](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/12-analysis)打印本章查询结果。实现按 LLVM 20.1.8 的 [AliasAnalysis.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Analysis/AliasAnalysis.h)、[LocalAliasAnalysis.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/AliasAnalysis/LocalAliasAnalysis.cpp) 和 [CSE.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/CSE.cpp) 解读。
