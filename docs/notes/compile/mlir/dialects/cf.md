---
order: 4
title: CF 与沿边传值
updated: 2026-12-15
pageClass: compact-tables mlir-intro
prev: false
next: false
---

# CF 与沿边传值

把[条件赋值](../../../../book/courses/mlir/representation/values-ssa.md)的真侧换成直接返回，会少掉一条到达汇合处的边。再把一条边接回前面已经走过的块，就可以得到循环。控制流方言（Control Flow，CF）里，判断这些程序怎样执行，主要靠读块末尾的几行。

| 终结操作 | 下一步 | 传出的值交给谁 |
|---|---|---|
| `cf.br` | 无条件去一个块 | 目标块的参数 |
| `cf.cond_br` | 按 `i1` 条件选一个后继 | 所选边的目标块参数 |
| `func.return` | 当前函数结束 | 调用者 |

前两条来自 CF，最后一条来自 Func。它们在这里都不产生供同一个块后续操作使用的 SSA 结果。分支引用后继块，后继仍归函数体的区域所有。

## 两侧都继续

<!-- mlir-example: cf-merge -->
```text
module {
  func.func @choose(
      %cond: i1, %a: i32, %b: i32) -> i32 {
    cf.cond_br %cond, ^left, ^right
  ^left:
    cf.br ^join(%a : i32)
  ^right:
    cf.br ^join(%b : i32)
  ^join(%r: i32):
    return %r : i32
  }
}
```

这里的两个中间块只做了一件事，各把一个已经可用的值交到 `^join`。可以把两条边直接接到入口上。保留 `^join`，把它之前的三块缩成一个入口块即可。

```text
cf.cond_br %cond,
  ^join(%a : i32), ^join(%b : i32)
```

这一步成立的理由值得留意。`%a` 和 `%b` 都来自入口。如果其中一项来自左侧的一次调用，就得先解决怎样保留那次调用的执行条件。

<span id="early-return"></span>

## 只有一侧继续

```text
if c { return x }
return outside(x)
```

把 `return x` 写进真侧以后，这个块已经没有后继了。接下来需要翻译的 `outside(x)` 只能放在假侧可以到达的地方。

<!-- mlir-example: early-cf -->
```text
module {
  func.func private @outside(i32) -> i32
  func.func @early_cf(
      %cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^stop, ^work
  ^stop:
    return %x : i32
  ^work:
    %y = func.call @outside(%x)
      : (i32) -> i32
    return %y : i32
  }
}
```

这里省掉了汇合块。两条返回分别满足函数签名。若条件为真，`^work` 连一次也进不去，这正是[比较区域和 select](../../../../book/courses/mlir/representation/region-results.md)时需要保留的行为。

## 一条边回到循环头

现在改为把输入加四次 1。把下一轮的计数和累加值当成目标块需要的两个参数，就可以用两条不同的边说明第一轮和以后的各轮从哪里取得它们。

<!-- mlir-example: cf-loop -->
```text
module {
  func.func @increment_four(
      %initial: i32) -> i32 {
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index
    %one = arith.constant 1 : i32
    cf.br ^header(
      %lb, %initial : index, i32)
  ^header(%i: index, %acc: i32):
    %more = arith.cmpi slt, %i, %ub : index
    cf.cond_br %more, ^body, ^exit
  ^body:
    %next = arith.addi %acc, %one : i32
    %next_i = arith.addi %i, %step : index
    cf.br ^header(
      %next_i, %next : index, i32)
  ^exit:
    return %acc : i32
  }
}
```

这里用 `index` 表示循环计数。`%i` 从 0 开始，每次前进 1，只要小于 4 就进入循环体。给 `%initial` 传 10，进入循环头的次数会比进入循环体的次数多一次。

| 进入 `^header` | `%i` | `%acc` | 接下来 |
|---|---:|---:|---|
| 第一次 | 0 | 10 | 计算 11，沿回边走 |
| 第二次 | 1 | 11 | 计算 12，沿回边走 |
| 第三次 | 2 | 12 | 计算 13，沿回边走 |
| 第四次 | 3 | 13 | 计算 14，沿回边走 |
| 第五次 | 4 | 14 | 条件为假，退出 |

出口使用 `%acc`，因为每条到达出口的路径都经过循环头。如果把上界改成 0，第一次检查就会退出。此时 `%acc` 已经从入口接收了 10，`%next` 却从未算出来。这也是[结构化循环](../../../../book/courses/mlir/representation/loop-carried-values.md)需要初值的一个原因。

## 哪些边能接上

函数体入口块从调用处接收参数，不能同时做本区域内分支的目标。上例专门建了 `^header` 来接回边。分支两端还得在同一个区域，不能从函数入口直接跳进 `scf.if` 的内部。

即使连对了块，还要检查实参。下面的程序让 `i32` 实参去填 `i64` 的位置。验证器拒绝这条边。若确实要扩大位宽，需要前端明确采用哪一种[整数转换](./arith.md)。

<!-- mlir-invalid: cf-argument-type | type mismatch -->
```text
module {
  func.func @bad_branch(%x: i32) -> i64 {
    cf.br ^target(%x : i32)
  ^target(%arg: i64):
    return %arg : i64
  }
}
```

前面三份程序只用边就能分别表达汇合、提前结束与重复执行。代价也看得见。在最后一份程序里，想知道步长是多少，需要先认出回边，再追溯 `%next_i` 的定义。保留 `scf.for` 时，步长则是循环操作直接给出的信息。

[分支定义与约束](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td)　[回到 SSA 与块参数](../../../../book/courses/mlir/representation/values-ssa.md)　[区域怎样产生结果](../../../../book/courses/mlir/representation/region-results.md)
