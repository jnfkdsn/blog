---
title: 块签名与分支实参的逐边转换
description: 沿每条边核对传给块参数的值，再独立为 cf.cond_br 扩展一种转换模式。
keywords: cf.br、cf.cond_br、块参数、后继操作数、convertRegionTypes、控制流边、独立实现、条件跳转
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import EdgeRoute from './EdgeRoute.vue'
</script>

# 块签名与分支实参的逐边转换

看 `@relay` 的函数体。它有两条通向 `^end` 的边。每次执行只选一条，编译时却必须让两条都能正确传值。

```mlir
// !R 仍代指 !my.range<-4, 7>
func.func private @relay(%c: i1, %v: !R) -> !R {
  cf.cond_br %c, ^yes, ^no
^yes:
  cf.br ^end(%v : !R)
^no:
  %x = arith.constant 2 : i32
  %s = my.limit %x bounds(#my.bounds<-4, 7>) : !R
  cf.br ^end(%s : !R)
^end(%r: !R):
  return %r : !R
}
```

## 同一个块参数的两种来源

函数转换调用 `convertRegionTypes`。入口使用上节推得的签名映射，普通块也要按自己的参数列表转换。`^end` 的新参数类型是 `i32`。旧 `%r` 的使用点在处理 `return` 时可以取得新参数。

转向两条入边。真边没有做运算，传的是入口的新形参。假边没有这个来源，它传的是本地 `my.limit` 展开后定义的新值。不能因为两者类型一样，或者第一条边已经转换，就在 `^end` 里把 `%r` 换成某个固定来源。输入 `(false,7)` 就能把这种错误暴露出来。

<EdgeRoute />

## 跳转模式负责提供实参

`--course-disable=branch` 只关闭工程里的 `Jump`。即便框架有能力转换目标块的参数，仍然在 `cf.br` 上失败。块签名规定接收什么，`cf.br` 则是有自己操作数的独立操作。

```cpp
SmallVector<Value> flat;
for (ValueRange part : a.getOperands())
  llvm::append_range(flat, part);
rw.replaceOpWithNewOp<cf::BranchOp>(op, op.getDest(), flat);
```

每个旧实参对应一组新值。这里每组只有一个，拼接后正好交给新块。`op.getDest()` 保留了原来的控制流去向。第 31 章同一段代码会在一条边上传递三项。

## 条件跳转还有另一层分组

本例的 `cf.cond_br` 只有 `i1` 条件，两个目的块都没带参数。它已经合格，无需模式。假如把真边改为直接跳到 `^end(%v)`，这条条件跳转自己就携带了要转换的值，当前工具不再足够。

此时要把条件、真边实参、假边实参分开。各边独立展开，再分别和自己的后继签名对齐，重建操作时也要更新分段。把三组一起压平，哪怕目标还知道总数，也未必知道在哪里把它们切开。这和函数签名里两个变化碰巧抵消的教训一致。

## 条件跳转的独立实现练习

现在可以试着只扩展一种转换模式。下载[实验包](../../../../../examples/labs/index.md#mlir)，按[手册](../../../../../examples/mlir/scalar-compiler/conversion/README.md)构建后，进入 `examples/mlir/scalar-compiler/conversion`。先确认[输入](../../../../../examples/mlir/scalar-compiler/conversion/inputs/branch-args.mlir)本身合法，再要求完整转换。

```sh
opt=../runs/conversion/course-opt
"$opt" inputs/branch-args.mlir
"$opt" inputs/branch-args.mlir --course-convert
```

第二条命令会报告 `failed to legalize operation 'cf.cond_br'`。这一次真边只有一个范围值，假边还有一个普通整数标签，两边的范围也不同。读完两个目标块，在纸上分别写下走真边和假边时函数应该返回什么。

请在个人副本里让这份输入完成转换。范围只限于每个旧实参对应一个新值的情况。保留原来的条件跳转和两个后继块，沿用已有的类型规则与合法性要求。能否判断第一处不相容发生在什么位置？需要创建或修改哪些操作，由你决定。

验证时把转换结果交给 `--course-check-output`，再参照 [check.py](../../../../../examples/mlir/scalar-compiler/conversion/check.py) 中 `boundaries` 的调用方式执行 `@send`。自己找一个能区分这两条边的整数，分别从两个方向进入。再在转换后的 IR 中只改一条边的传参，构造一次类型检查通过、函数却给了错误结果的故障。不要让期望值依赖你刚写的转换。

完成后回看[第 31 章](./route.md)。如果一条边上的一个实参需要展开成两个值，刚才的实现依赖了哪条已经不成立的假设？这里不要求继续实现这种情况。
