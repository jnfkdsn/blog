---
title: 源物化与目标物化的方向
description: 给同一个值安排一位旧读者和一个新调用，判断哪里要恢复范围、哪里要读出整数。
keywords: materialization、addSourceMaterialization、addTargetMaterialization、源物化、目标物化、混合表示
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

<script setup>
import Material from './Material.vue'
</script>

# 源物化与目标物化的方向

[`@both`](../../../../../examples/mlir/scalar-compiler/conversion/inputs/mixed.mlir) 把同一个范围值读两次，一次直接读，一次经过恒等函数 `@keep` 再读，最后把两个整数相加。输入 12，两次都应读到 7。

```mlir
// !R 表示 !my.range<-4, 7>
%p = my.limit %x bounds(#my.bounds<-4, 7>) : !R
%a = my.as_int %p : !R
%b = func.call @keep(%p) : (!R) -> !R
%v = my.as_int %b : !R
%s = arith.addi %a, %v : i32
```

`@keep` 的签名总要改成 `(i32) -> i32`。现在分别允许一种旧操作留下。驱动器需要把一种表示真正做成另一种表示的值，这一步叫**物化**。名字里的源和目标指要造出来的表示。

<Material />

## 保留读取，造出源表示

`--course-hold=user` 允许两条旧 `my.as_int` 留下。第一条还要范围值，新 `my.limit` 展开式交出的却是整数。于是调用 `addSourceMaterialization` 注册的回调，拿到目标为 `!R` 的请求和一个 `i32` 输入。这里有意用老语言中的 `my.limit` 把它再包起来。

这个选择乍看会多做一次限幅。设 $C$ 是上下界相同的限幅函数。对任何整数 $x$，$C(x)$ 已在区间内，再作用一次得到 $C(C(x))=C(x)$。因此第一次衔接是正确的。第二次发生在 `@keep` 的返回处，依据换成了对被调函数的认识，它只是把收到的合法表示传回来。若它违反了约定，多加一次限幅甚至可能掩盖错误。

在[实物输出](../../../../../examples/mlir/scalar-compiler/conversion/results/keep-user.mlir)中找 `%1`。它一边直接传给新调用，一边通过恢复范围交给旧读者。若把所有用途统一换成恢复后的值，新调用就接错了类型。

## 保留生产者，造出目标表示

`--course-hold=def` 留下原 `my.limit`。此时新的直接读取和调用都需要整数，`addTargetMaterialization` 注册的回调从 `!R` 创建 `my.as_int`。看[另一份输出](../../../../../examples/mlir/scalar-compiler/conversion/results/keep-def.mlir)，这次只有一条 `my.as_int`。它定义的 `%1` 既作为实参又参与最后的加法，调用返回值已经是整数。

这个例子里一次物化可供两个用途共享，定义也支配两个使用点。别把这次数目当成对任意控制流的保证。两条互不支配的分支各自需要一个值时，能否移到共同支配点还取决于那里的输入和计算是否允许提前执行。

两份输出都能再单独运行一次普通转换。把它们分别编译成本机函数，整个程序仍应计算 $2C(x)$。为什么本轮要求展开 `my.limit`，输出里却又能看见新造的 `my.limit`？答案藏在物化发生的时间。
