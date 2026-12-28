---
title: 迭代器类型与并行执行的合法性
description: 用按列求和区分共享读取与冲突写入，比较只改一个迭代器声明后的两种循环。
keywords: iterator_types、parallel、reduction、迭代器类型、并行循环、数据竞争、归约轴、循环依赖、scf.parallel、scf.reduce、convert-linalg-to-parallel-loops
updated: 2026-12-28
pageClass: compact-tables mlir-structured
---

<script setup>
import IteratorAxes from './IteratorAxes.vue'
</script>

# 迭代器类型与并行执行的合法性

在[按列求和](./reduction.md)的程序里改一行。两张索引映射不动，标量加法也不动。

```diff
- iterator_types = ["reduction", "parallel"]
+ iterator_types = ["parallel",  "parallel"]
```

MLIR 20.1.8 接受了改动。再把两份程序都转换成普通循环，连生成的文字都一样。沿着那两重循环算，第 1 列依旧得到 28。可是第二份程序已经给出了一个错误的保证。要看出错在哪里，得把允许同时执行的两次加法放到一起看。

## 哪些迭代点可以同时更新目标

把 `@sum` 的一次更新写成 $Y[j]\gets Y[j]+X[i,j]$。这里假定 X 与 Y 分开存放，每张表内不同坐标指向不同位置，标量区域没有别的副作用。先固定 $i=0$，把列 0 和列 1 的计算并排放置。

| 迭代点 | 读取 | 写回 |
|---|---|---|
| $(0,0)$ | $X[0,0],\,Y[0]$ | $Y[0]$ |
| $(0,1)$ | $X[0,1],\,Y[1]$ | $Y[1]$ |

没有哪一次写入会影响另一次计算。只要列号不同，这个论证就成立。现在固定 $j=1$，改为同时处理两行。两个输入元素依然不同，两次计算却都要读写 $Y[1]$。

<IteratorAxes />

若两次更新都从 20 开始算，一边算出 27，另一边算出 21。直接写回就有丢失一项贡献的危险。这个推演说明了冲突的位置。它不能用来预测一段有数据竞争的程序最终会返回哪个数。

用 $R(p),W(p)$ 表示迭代点 $p$ 读、写的存储位置。在这里的普通读写模型下，检查准备同时执行的每一对不同迭代点 $p,q$，一个充分条件是

$$
\begin{aligned}
W(p)\cap W(q)&=\varnothing,\\
W(p)\cap R(q)&=\varnothing,\\
W(q)\cap R(p)&=\varnothing.
\end{aligned}
$$

注意没有要求两边的读取互不相交。回看广播 `@stamp`，两行都要读向量第 1 项，各自写入矩阵上的不同格子，所以这两行可以同时计算。再回看 `@sum`，同时改变行号而保持列号不变，三条条件都失败。

由此也能看出，只看映射里有没有少写一条轴还不够。同一张 $(i,j)\mapsto j$，用在广播的输入上允许重复读取，用在这里的目标上却把多项贡献汇到了一处。还需要看操作数的用途和区域里究竟做了什么。

## 一行声明怎样改变生成的循环

[Linalg 的迭代器约定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Dialects/Linalg/_index.md#L256-L275)容许前端把已经知道的依赖性质明确写下来。`parallel` 允许变换把这一维的不同迭代并行执行。`reduction` 表示沿这一维要按归约语义合并贡献。标签本身既不创建线程，也不为加法加锁。

看[两份操作的检查记录](../../../../../examples/mlir/tensor-compiler/structured/results/iterators.txt)。范围均为 `2 3`，目标的映射均为 `(d0, d1) -> (d1)`。区别只在 `iterators` 一行。用相同的设置把张量换成缓冲区，再分别生成循环。

- `--convert-linalg-to-loops` 给两者生成[同样的两重 scf.for](../../../../../examples/mlir/tensor-compiler/structured/results/sum-serial.mlir)。外层做完第 0 行，才开始第 1 行。
- `--convert-linalg-to-parallel-loops` 会用到这条声明。下面保留两份结果中的循环层次与访存，变量换成前面的名字。

[按原声明生成的循环](../../../../../examples/mlir/tensor-compiler/structured/results/sum-parallel.mlir)每次只让三列并行。处理第 1 行时，第 0 行对同一列的更新已经完成。

```text
scf.for i ∈ {0,1}
  scf.parallel j ∈ {0,1,2}
    x = load X[i,j]
    s = load Y[j]
    store s + x, Y[j]
```

[误标后的循环](../../../../../examples/mlir/tensor-compiler/structured/results/sum-misdeclared.mlir)把六个点都放进了同一个 `scf.parallel`。

```text
scf.parallel (i,j) ∈ {0,1} × {0,1,2}
  x = load X[i,j]
  s = load Y[j]
  store s + x, Y[j]
```

打开完整 IR，两个 `scf.parallel` 的循环体末尾都有一条 `scf.reduce`。它会不会合并这两次更新？看它的参数就能判断。这条终结操作既没有接收待归约的值，也没有提供合并区域，循环本身也没有返回结果。这里的加法通过普通的 `memref.load` 和 `memref.store` 完成。若两次更新同时读写同一格，就没有任何机制保证两项贡献都会保留。

[SCF 对并行循环的规定](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L793-L805)要求迭代可以按任意次序并行执行，发生数据竞争时行为未定义。实验只生成并检查这两份 IR。即使某个实现碰巧按行顺序执行，成功的数值对照也无法证明前端给出的并行性声明成立。

可以沿源码核实循环层次是怎样选出来的。[转换入口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Transforms/Loops.cpp#L216-L233)把迭代器列表交给循环生成器。[生成器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Linalg/Utils/Utils.cpp#L392-L438)在本例中遇到非并行轴便先建一层普通循环，递归处理余下的轴。遇到并行轴时，把从这里开始连续的并行轴合成一条 `scf.parallel`。原程序先走前一条分支，错误声明一开始就走后一条。

## 归约轴也能分给不同的执行者吗

可以让两个执行者各算一份局部和，分别写到独立位置。第 1 列的两份局部和就是 7 和 1。最后再用 $20+(7+1)=28$ 合并。初值 20 只加入一次，等到两份局部和都可用才读取它们。这种实现改变了中间结果的存放位置，也给出了合并的时机。小整数加法允许这里的重新分组。换成浮点数还要核对舍入与重排约定。

在[矩阵乘加](./matmul.md)里，两个并行轴共同指定一格结果，另一条轴才承担归约。顺着目标映射找出哪些点写同一格，便能分清哪两层可以直接分工，哪一层需要额外的合并步骤。
