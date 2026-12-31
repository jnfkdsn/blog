---
title: 合流处的范围证明与保守编译
description: 同一棵树编出两版代码，改变上界或拿掉一条路径上的限幅，定位比较留下的原因。
keywords: DataFlowSolver、范围推理、基线、条件消除、未知调用、汇合
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import BoundProof from './BoundProof.vue'
</script>

# 合流处的范围证明与保守编译

两条管线从[同一个模块](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-high.mlir)出发。`base` 直接降低。`fast` 先运行 `--course-solve --course-replace --canonicalize`，才进入相同的转换。这里的名字只标识开关，没有预先断言第二版运行更快。

要比较两版，先在第一次限幅之后停下。此处得到的整数在 $[0,99]$ 内。接下来还有一个由外部参数控制的 `scf.if`。

```mlir
%2 = scf.if %arg0 -> (i32) {
  %5 = func.call @outside(%1) : (i32) -> i32
  %6 = my.clamp %5 bounds(0, 7) : i32
  scf.yield %6 : i32
} else {
  scf.yield %1 : i32
}
%3 = arith.cmpi slt, %2, %c100_i32 : i32
```

## 属于所有执行的结论

沿真边，分析器看不到 `outside` 的实现。它的返回一度是 `any`。接下来的限幅本身保证结果不超过 7，于是真边出口得到 `below`。沿假边，`%1` 的上界是 99，出口也是 `below`。两条可达边汇合，`below ⊔ below = below`。至此才有资格把 `%3` 换成真。

[输出](../../../../../examples/mlir/scalar-compiler/conversion/results/decide-fast.mlir) 只剩第一个 `scf.if` 和最后一次无条件的 `outside(%2)`。记录 404 的分支消失，第一处条件不能跟着删，毕竟它还决定一次外部调用是否发生。

<BoundProof />

## 上界改变或返回值未知，为什么必须保留比较 {#两种失去证明的方式}

把第一段的两个 99 都换成 100，第二段不动。[border](../../../../../examples/mlir/scalar-compiler/conversion/results/border-high.mlir) 的真边仍然有 7 这个上界，假边却能交出 100。`below ⊔ any = any`。这里不光是求解器算不出来，输入 `(false,120)` 确实会让末尾比较为假。

把上界恢复成 99，再删掉真边的第二段限幅，只留下 `t = outside(t)`。[unknown](../../../../../examples/mlir/scalar-compiler/conversion/results/unknown-high.mlir) 的假边可靠，真边则直接交出未知返回，合流也是 `any`。本次链接的实现会原样返回，所以在这份运行库下比较实际上恒真。但只拿到 `(i32) -> i32` 的声明，另一个实现完全可能返回 120。

这两次诊断同为 `lhs=any rhs=any keep`。`rhs=any` 也不表示忘了常量是多少。求解器的格只问是否严格小于 100，常量 100 不满足。消费规则另从比较右侧确认阈值就是 100。

## 不确定时仍要有正确的产物

[检查程序](../../../../../examples/mlir/scalar-compiler/conversion/check.py)要求两个变体都保留比较通向的记录 404 路径，再把两版都编成本机函数。第一种变体最怕错误删掉一次会发生的调用，第二种则检验在缺少依据时工具是否愿意停下来。只跑眼前这份运行库，第二种错误的提前替换可能一直暴露不出来。
