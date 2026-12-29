---
title: 在 SCF 循环里维护在线 Attention 状态
description: 将空状态、块边界和两层归约落实到 scf.for 与 scf.if，检查何时能够覆盖上一块的分数。
keywords: Attention、SCF、循环不变量、iter_args、空块、块内归约、在线 Softmax
updated: 2026-12-29
pageClass: compact-tables mlir-kernels
---

<script setup>
import StreamTrace from './StreamTrace.vue'
</script>

# 在 SCF 循环里维护在线 Attention 状态

[`stream` 的函数体](../../../../../examples/mlir/kernels/attention.mlir)有一个形状为 `1×width` 的临时数组。它只装当前块的分数。假设已经读完一百个块，这时候覆盖数组里的第一个位置，程序靠什么记住前面那一百个块？

## 沿块边界检查三条循环携带值

固定查询 $i$。在块起点 $b$，记 $A_b$ 为有效且编号小于 $b$ 的键集合。进入这次迭代时，三个参数必须是[上一节定义的摘要](./online.md) $H(A_b)$。空状态编码为 $(-\infty,0,(0,0))$。下面保留源程序的主要名字，省去部分类型和计算。

```mlir
%last:3 = scf.for %base = %z to %n step %width
    iter_args(%m = %lo, %d = %zero, %u = %empty)
    -> (f32, f32, vector<2xf32>) {
  // end = min(base + width, n)
  // scores 填充当前块，返回块最大值 peak
  %active = arith.cmpf ogt, %peak, %lo : f32
  %next:3 = scf.if %active -> (f32, f32, vector<2xf32>) {
    // 归入当前块的贡献
    scf.yield %top, %sum#0, %sum#1 : f32, f32, vector<2xf32>
  } else {
    scf.yield %m, %d, %u : f32, f32, vector<2xf32>
  }
  scf.yield %next#0, %next#1, %next#2 : f32, f32, vector<2xf32>
}
```

块覆盖 $[b,e)$，$e=\min(b+T,N)$，$T$ 为正块宽。`scores` 对通过边界和掩码的键算缩放点积，对其余键填负无穷。这里只接收有限且绝对值不超过 32 的查询、键和值，四项点积不会溢出。于是块最大值大于负无穷，恰好等价于块里至少有一个有效位置。

<StreamTrace />

全遮蔽的块仍可能包含真实的键位置。它走 `else`，原封不动交回三个参数。尾块长度不足 $T$ 时，`scores` 只写临时数组前 $e-b$ 格，下一段也只读这么多。尾部未覆盖的旧数值不属于本轮迭代域。把缓冲区容量误作有效长度，就会把上一个块的一部分又读一遍。

## 新块为什么只出现一个缩放因子

代码先得到 `%top = max(%m, %peak)`，把旧的 $d,u$ 分别乘上 $\exp(m-\text{top})$，得到 `%oldD` 和 `%oldU`。内层循环以这两个值为起点。

```mlir
%sum:2 = scf.for %j = %base to %end step %one
    iter_args(%r = %oldD, %s = %oldU) -> (f32, vector<2xf32>) {
  // ...
  %shift = arith.subf %score, %top : f32
  %e = math.exp %shift : f32
  // 把 e 加给 r，把 e 乘 V[j] 加给 s
  scf.yield %plus, %add : f32, vector<2xf32>
}
```

公式里还有一个 $\beta$。如果先相对 `peak` 计算新块的局部和，就得再乘 $\exp(\text{peak}-\text{top})$。这里每个新权重从一开始就相对 `top` 计算，两步已合成一个指数。旧量先换到这个基准，新量再逐项加入，刚好产生 $H(A_e)$。于是下一轮只需这三个结果。`%tile` 中的分数完成了最后一次使用。

## 空行怎样通过 SCF 的两次判断

第一次遇到非空块时，旧 $m$ 为负无穷，`top` 有限。差为负无穷，指数为零，旧贡献自然为零。遇到空块时，整个重标度都在未进入的 `then` 分支里。把减法提前到 `if` 之外再选结果，在首块为空时就会实际求一次未定义的实数差，浮点结果是 NaN。即便这个 NaN 最后未被选中，也要另查环境是否观察异常。

没有任何块时，`scf.for` 直接交出初值。所有块都空也得到相同状态。末尾用 `%last#1` 判断分母是否为正，只在正数分支做向量除法。一个非空块里若出现新的最大值，至少有一项权重为 1。若最大值保持不变，旧分母乘的是 1。因而在本实验的数值范围里，已经非空的前缀不会重新成为空状态。

## 到 LLVM 和机器上还会跳过除法吗

在 [O2 后的 LLVM IR](../../../../../examples/mlir/kernels/results/attention.ll) 中查找 `_mlir_ciface_stream`，读到写回之前的两行。

```llvm
%78 = fdiv <2 x float> %.lcssa13.i, %77
%79 = select i1 %75, <2 x float> %78, <2 x float> zeroinitializer
```

`%75` 判断分母是否大于零。此处除法已经移到选择之前，空行会形成 $0/0$，`select` 却选用另一个操作数，写回零向量。[LLVM 默认浮点环境](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/llvm/docs/LangRef.rst#L3754-L3759)假定不触发浮点陷阱，也不观察状态标志，因此允许这样提前计算。

再看[同一入口的汇编](../../../../../examples/mlir/kernels/results/attention.txt)。在 `.LBB5_18`，`ucomiss` 将分母与零比较，`xorps` 先清零结果寄存器。分母等于零时，`jbe .LBB5_20` 又绕过了 `divps`。三层都按约定交出零。若要回答空行在这台机器上是否走过那条除法指令，就得继续追到最后这个分支。
