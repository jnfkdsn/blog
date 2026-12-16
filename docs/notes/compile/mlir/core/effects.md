---
pageClass: compact-tables
order: 7
title: 内存、效果与优化边界
updated: 2026-12-14
---

# 内存、效果与优化边界

前置：SSA、类型、arith 与 SCF if/for。本章解释值语义、存储、别名、内存效果与推测执行，建立判断改写是否可能正确的基础。Tensor/MemRef 的完整操作参考、bufferization 算法与释放流程列入后续覆盖范围。

## 1. SSA 引用与存储内容

完整模块中，两次 load 使用同一个 `%buffer`，中间有一次写入：

<!-- mlir-example: effects-mutable-buffer -->
```text
module {
  func.func @read_write_read(%buffer: memref<1xi32>) -> (i32, i32) {
    %i = arith.constant 0 : index
    %seven = arith.constant 7 : i32
    %before = memref.load %buffer[%i] : memref<1xi32>
    memref.store %seven, %buffer[%i] : memref<1xi32>
    %after = memref.load %buffer[%i] : memref<1xi32>
    return %before, %after : i32, i32
  }
}
```

假设调用前该元素为 3，且存储有效，两次 load 分别得到 3 和 7。`%buffer` 作为 SSA Value 始终由同一个 BlockArgument 定义；通过它引用的内存可以变化。`%before` 的标量结果仍是先前读出的值，不会因后续 store 自动变成 7。

合并这两次 load 之前，需要检查中间的写入是否可能改变所读位置。若可能改变，就不能直接假定两次读取结果相同。

## 2. Tensor 更新产生新值

与可变存储不同，普通 tensor 操作用值语义描述计算。下例的 `tensor.insert` 返回新 tensor Value，旧 `%t` 的抽象内容保持不变：

<!-- mlir-example: effects-tensor-value -->
```text
module {
  func.func @updated_copy(%t: tensor<4xi32>, %v: i32)
      -> (tensor<4xi32>, tensor<4xi32>) {
    %i = arith.constant 0 : index
    %updated = tensor.insert %v into %t[%i] : tensor<4xi32>
    return %t, %updated : tensor<4xi32>, tensor<4xi32>
  }
}
```

假设 `%t` 原来是 `[2,3,5,7]`，`%v` 是 9。调用者应当拿到原来的四个数和更新后的 `[9,3,5,7]`。直接覆盖同一份存储再返回两次，就会丢掉原来的 2。**能否覆盖旧值，和为新结果准备空间时要不要复制旧内容，是两个问题。**

在[两种更新](../../../../../examples/mlir/bufferization/storage.mlir)中，`@one` 做上面的单格更新，`@all` 用 `linalg.fill` 把新结果的四格全部填成 9。两者都返回旧值和新值。用 LLVM 20.1.8 的 One-Shot Bufferize 查看[转换结果](../../../../../examples/mlir/bufferization/results/storage.mlir)。两者都出现了 `memref.alloc`。`@one` 还出现了 `memref.copy`，把原来四个数复制过来再改第 0 格，后三格便有了正确内容。`@all` 会把新存储的每格都写好，不需要那次复制。

这个版本为局部更新复制了四格，语义上只有后三格的旧内容是新结果必需的。换成允许覆盖原值的程序，还要核对可写性、其他使用者与别名，才能决定是否复用原存储。

## 3. MemRef 是带结构信息的存储视图

MemRef 同时描述元素类型、rank/shape、layout、stride 和 memory space 等信息。多个 memref Value 可以指向同一片存储，也可以描述相互重叠的区域；判断访问是否冲突时，需要继续比较它们引用的存储和范围。

`memref.subview` 通常为已有存储建立子视图，形状、offset 和 stride 决定如何定位元素。转换视图类型时需要满足相应布局约束。Lowering 常用包含基址、对齐地址、offset、sizes、strides 的描述符传递这些信息；描述符的具体形式由目标转换约定决定。

存储还具有生命周期：动态分配的 buffer 可能需要释放，自动分配有所属作用域，函数参数通常由调用方提供。通过 memref 访问数据时，底层存储必须仍然有效，索引和对齐也必须满足操作要求；这些条件涉及目标程序的运行过程。

## 4. 内存效果补足纯 SSA 数据流

如果只画 Value 的 use-def 图，`store` 没有结果，看起来像“什么都没产生”。但它改变可观察存储，所以需要额外描述操作效果。

| 效果 | 典型含义 | 例子 |
|---|---|---|
| Read | 读取资源的状态 | `memref.load` |
| Write | 修改资源的状态 | `memref.store` |
| Allocate | 创建资源/存储 | `memref.alloc` |
| Free | 结束存储生命周期 | `memref.dealloc` |

回到第一节，假设编译器准备把第二次 load 替换成 `%before`。它需要证明两次得到相同的值。这里中间的 store 把同一个 `%buffer[%i]` 改写为 7，旧值可能是 3，直接复用 `%before` 会错。可是从这次写入到第二次读取之间，没有别的操作。对这里的普通、无并发访问的缓冲区，可以直接把 `%seven` 交给 `%after` 的使用者。这叫存储到加载的转发。写入本身仍然要保留，调用者也可能观察到缓冲区的新内容。

通用变换通过操作接口查询读写效果，再结合别名分析判断写入位置与读取位置是否可能重叠。能够排除冲突时，可以复用已有读取；信息不足时则保留读取。**操作提供事实，变换结合这些事实与执行位置作出决定。**

`MemoryEffectsOpInterface` 允许操作声明或查询这些效果，并可关联 Value 或抽象 Resource。效果模型不只用于普通堆内存，也可表达其他可变资源；复杂模型还可区分阶段和作用范围，后续实现章节再展开。

缺少效果信息的操作需要保守处理。对于 `scf.for` 等带 Region 的操作，还要考虑循环体内的读写：即使循环没有返回值，循环体仍可能写入内存。

## 5. 提前执行的条件

把条件分支里的计算移动到分支前，会让原本不执行它的路径也执行它。这种变换涉及 speculation（推测执行），不仅是内存读写。

完整模块先检查除数，只有非零时才执行除法：

<!-- mlir-example: effects-guarded-division -->
```text
module {
  func.func @safe_div(%x: i32, %divisor: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %ok = arith.cmpi ne, %divisor, %zero : i32
    %r = scf.if %ok -> (i32) {
      %q = arith.divui %x, %divisor : i32
      scf.yield %q : i32
    } else {
      scf.yield %zero : i32
    }
    return %r : i32
  }
}
```

`divui` 在除数为零时行为未定义。原程序在这条路径直接返回 0，跳过除法。若先算 `%q` 再用 `arith.select` 选 0，除法已经执行，程序就引入了除零。要保护除法，条件分支需要控制它是否执行。

循环也有类似问题：把一个不终止的操作移到原本跳过它的路径，会改变程序的终止行为。MLIR 用 `ConditionallySpeculatable` 等接口表达推测执行的条件；`Pure` 则组合了无内存效果与可推测执行等约定。

## 6. 不同变换需要不同证明

| 想做的变换 | 至少要进一步判断 |
|---|---|
| 删除无结果操作 | 是否有必须保留的效果、控制流意义、终止行为 |
| 合并两个计算 | 运算语义/静态信息是否相同、支配是否成立、读到的状态是否相同 |
| 把计算提出循环 | operand 是否可用、是否循环不变、是否引入原本不会发生的执行 |
| 交换两个内存操作 | 是否别名、读写依赖与同步语义是否允许 |
| 把 tensor 更新改为原地存储写 | 后续旧值读取是否受影响、别名和所有权是否允许 |

实际变换会把这些问题落实为操作语义、接口查询和分析检查，满足全部所需条件后再改写 IR。

## 7. Verifier 的保证边界

把 constant 1 改成 constant 2，IR 仍满足结构和类型要求，计算结果却随之改变。提前执行 guarded division 也可能保留这些结构约束。因此，一次正确改写同时需要保持程序行为和 IR 的结构、类型与支配关系。

检查改写时，parser/verifier 负责 IR 契约，语义推导与数值测试检查行为，性能实验比较目标设备上的代价。含未定义行为的操作需要先明确有效输入范围，再在该范围内比较结果。

## 理解检查

- 两个不同 memref Value 是否一定不重叠？
- `%buffer` 是 SSA，为什么 store 仍能改变第二次 load 的结果？
- `tensor.insert` 为什么允许产生新 Value，而实现可能复用存储？
- 为什么“没有内存效果”不足以证明除法可以移出分支？

<details>
<summary>核对要点</summary>

memref 的别名与子视图决定访问范围，SSA 决定引用指向哪个定义。存储复用需要保护旧值读取；操作移动需要检查新增执行路径上的行为。

</details>

依据：[Side Effects & Speculation](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Rationale/SideEffectsAndSpeculation.md)、[SideEffectInterfaces.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/SideEffectInterfaces.td)、[Bufferization](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Bufferization.md)、[TensorOps.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)、[MemRefOps.td](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td)。效果/推测执行的讨论按此版本 SSACFG 模型展开。

继续阅读：[贯通阅读一段 IR](../tutorials/reading_ir)。
