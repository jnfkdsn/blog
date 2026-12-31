---
title: 量化转换、存储重解释与整数接口
description: 对比去除函数签名中的量化类型和展开转换操作，找出决定码值的那条指令。
keywords: quant.qcast、quant.dcast、quant.scast、strip-func-quant-types、lower-quant-ops、fptoui、量化
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# 量化转换、存储重解释与整数接口

一个调用者只同意传递普通 `i8`。把所有量化类型从函数签名里删掉以后，生成的程序还会用浮点数吗？

[实验的三个小函数](../../../../../examples/mlir/domains/grid.mlir)各自只做一次转换。先沿着一份 $0.75$ 走一遍。

| 操作 | 输入 | 结果 | 这里做了什么 |
|---|---|---|---|
| `quant.qcast` | `f32` 的 0.75 | `!grid` 的码 131 | 选择一个格点 |
| `quant.scast` | 这个 `!grid` 值 | `i8` 的位串 `10000011` | 暴露存储表示 |
| `quant.dcast` | 原来的 `!grid` 值 | `f32` 的 0.75 | 按参数还原 |

`scast` 也能把匹配的存储位串解释为量化值。这里要把码 131 传给只接收整数的外部函数，可以做一次 `scast`。若把 131 当作实数 131 再送入 `qcast`，就已换成另一个计算问题。

## 去掉函数签名中的量化类型

先只运行 `--strip-func-quant-types`。[结果](../../../../../examples/mlir/domains/results/stripped.mlir)里，`decode` 从 `i8` 开始，先做 `scast` 恢复带参数的类型，再做 `dcast` 得到浮点值。`encode` 朝相反方向操作。单独的 `bits` 甚至在体内连续做了两次相反的 `scast`。

原来带量化类型的那一端现在只交换字节，调用者却必须另行知道这些字节使用哪一组参数。如果两边对零点的理解不同，普通 `i8` 签名检测不到分歧。这是把信息从签名移走后留给调用协议的责任。

## 追到真正改变数值的指令

接着运行 `--lower-quant-ops --canonicalize`。[生成结果](../../../../../examples/mlir/domains/results/grid-arith.mlir)里，三条路径已经分开。`bits` 直接返回输入。`decode` 用 `arith.uitofp` 把无符号码变成浮点数，再减 128、乘 0.25。`encode` 的主要计算则为

```mlir
%0 = arith.divf %x, %quarter : f32
%1 = arith.addf %0, %offset : f32
%2 = arith.fptoui %1 : f32 to i8
```

上节的参数向量有一个容易误读的地方。零点 128 在 `tensor<3xi8>` 的文本中印成了 `-128`，两者的低八位都是 `10000000`。这里的 `i8` 不带符号解释。真正决定该值变成 $128.0$ 的是 `uitofp`。若换成 `sitofp`，第一个零点就会错 256。

## 全部格点都往返成功，还缺什么证据

[本机调用](../../../../../examples/mlir/domains/results/codes.txt)枚举所有 256 个码，均满足 $E(D(q))=q$。尺度为二的负幂，计算刚好落回整数坐标。这些输入无法区分向零截断和取最近值。

再试 $0.1875$。得到的码坐标是 128.75。取最近值应为 129，实测结果却是 128。这条路径将 `fptoui` 降到 [LLVM 的向零截断转换](https://llvm.org/docs/LangRef.html#fptoui-to-instruction)。试 $-0.125$ 时，截断的是加过零点后的 **127.5**，返回码 127，解码为 $-0.25$。若先截断 $-0.5$ 再加零点，就会算成 128。

[操作说明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/Quant/IR/QuantOps.td#L106-L145)允许转换的舍入行为影响结果。还要留意[这版展开](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Quant/Transforms/LowerQuantOps.cpp#L242-L344)的顺序。它先转整数，再按需要限制存储范围。这份完整八位范围的输出没有额外限幅。若截断结果已经超出目标整数能表示的范围，LLVM 这一步可能产生 poison，不能把它当成一种饱和值来实测。本例只在转换有定义的区间调用。

至此有了整数接口，也有了可执行的编解码，但两边都在做浮点运算。下面从一次明确规定舍入和饱和的加法出发，另行构造一份只做整数算术的实现。
