---
title: 从 PDLL 到 PDL 和匹配解释器
description: 沿同一个零值条件追踪语言前端、模式 IR、解释器分支与原生函数绑定。
keywords: PDLL、PDL、PDLInterp、PDLPatternModule、apply_native_constraint、record_match、FrozenRewritePatternSet
updated: 2026-12-27
pageClass: compact-tables mlir-dialect
---

# 从 PDLL 到 PDL 和匹配解释器

我们已经有一段被优化的 IR。现在把描述优化的规则也写成另一段 IR。这样就能在真正应用规则之前，把“怎样找出一次匹配”交给一套独立的转换来处理。

[patterns.pdll](../../../../../examples/mlir/scalar-compiler/dialect/patterns.pdll) 是人手写的模式语言。把下面的 `x`、`z` 想成尚待匹配器填入的两个位置。

```text
Constraint IsZero(v: Value);
Pattern RemoveRightZero {
  let x: Value;
  let z: Value;
  IsZero(z);
  let root = op<my.add>(x, z);
  replace root with x;
}
```

## 约束写在根之前，运行时先看什么

`mlir-pdll` 读入这份描述，输出 [PDL 方言的程序](../../../../../examples/mlir/scalar-compiler/dialect/results/rule.mlir)。找出两个 `operand`、一个 `operation "my.add"` 和包在 `rewrite` 内的 `replace`。这里的 `!pdl.value` 指向待匹配程序中的一个值。它可以代表那个 i32 右操作数，却没有在编译规则时执行一次 i32 加法。

`apply_native_constraint "IsZero"` 仍然写在操作模式之前。此时说的是这些条件要共同成立。真正从某条候选操作开始试探时，连操作数是否存在都还不知道，不可能一开始就把第二个操作数交给原生函数。

```sh
mlir-opt results/rule.mlir --convert-pdl-to-pdl-interp
```

打开[解释器方言的输出](../../../../../examples/mlir/scalar-compiler/dialect/results/interpreter.mlir)。现在可以按控制流块顺序走一遍。

1. `@matcher` 取得一个候选操作，检查名字是否为 `my.add`，再检查操作数个数是否为二。
2. 取出第零和第一个操作数。第二个值现在有了具体来源，`apply_constraint "IsZero"` 才能对它求值。
3. 失败分支通向这份单规则程序的 `finalize`。成功分支执行 `record_match`，记下要调用的改写函数以及它需要的左值和根操作。
4. 在 `@rewriters` 里才能找到真正的 `replace`。记录了匹配，并不等于已经修改了被匹配的程序。

以 `%consumer` 为例，它通过了操作名和个数检查。等右侧常量 1 交给 `IsZero`，这次尝试才走向失败出口。

## 哪一部分随工具编译

[驱动中的模式 Pass](../../../../../examples/mlir/scalar-compiler/dialect/Patterns.cpp)读入 PDL 模块，构造 `PDLPatternModule`，并且注册一个名为 `IsZero` 的原生约束函数。`Constraint IsZero(v: Value)` 只是声明它接收什么。在 C++ 绑定处才能看到熟悉的 `matchPattern(v, m_Zero())`。换了一种模式语言，这个定义仍然必须由人提供。

当前驱动读的是 `rule.mlir`，没有要求读者把上面展示的解释器文本交给它。MLIR 20.1.8 的 [FrozenRewritePatternSet](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Rewrite/FrozenRewritePatternSet.cpp)在冻结模式集时会把 PDL 变为解释器方言并生成字节码。单独运行转换是为了能停在中间观察。只要使用已有约束，可以重新生成并装入另一份 PDL 规则。若要增加新的原生判断，则还要让承载它的工具提供相应实现。

[PDLL 语言说明](https://mlir.llvm.org/docs/PDLL/)和 [PDL 方言](https://mlir.llvm.org/docs/Dialects/PDLOps/)分别对应这里的前端和模式表示。两者都没有改变被优化程序中 `my.add` 的含义。
