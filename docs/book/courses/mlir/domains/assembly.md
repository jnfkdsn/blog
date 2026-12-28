---
title: 稀疏输出的装配、显式零与运行库
description: 追到 tensor.insert 之后，用两种执行路径核对输出记录、有效数组长度与存储开销。
keywords: 稀疏装配、tensor.insert、sparse_tensor.load、hasInserts、sparsifier、稀疏运行库、显式零
updated: 2026-12-29
pageClass: compact-tables mlir-domains
---

# 稀疏输出的装配、显式零与运行库

加法走过的候选坐标是 $0,1,2,4,5$。其中坐标 2 上，$3+(-3)=0$。现在申请一块恰好能放四个数的缓冲区，能装下本次加法的稀疏输出吗？

## 从一条插入读到一份结果

在[加法主循环](../../../../../examples/mlir/domains/results/merge-loops.mlir)里找到两个游标同时命中的分支。它先加载两个值，执行 `arith.addi`，接着用 `tensor.insert` 插入结果。条件判断的是坐标是否相遇。加法与插入之间没有过滤零值的测试。

稠密张量的插入可以借已有位置更新。这里的输出从一个空的压缩结构开始。插入一个新坐标，最终必须让读取者既能找到该坐标，又能取到对应的值。可以想象在两个数组尾部分别追加坐标和值，最后写入这段记录的终点。双路合并恰好按递增顺序交出坐标，适合这样装配。具体怎样分配和增长空间留给后续实现。

在 `while` 及尾段里跟踪被传递的张量就能看见，前一段构造的部分结果继续供后一段使用。最后的 `sparse_tensor.load ... hasInserts` 表示底层可能经历过插入，需要[完成格式维护](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorOps.td#L848-L870)，交出可供后续读取的张量。它和读取单个槽的 `memref.load` 有不同的职责。

[实际打印](../../../../../examples/mlir/domains/results/merge.txt)保留了抵消得到的零。

| 结果 | `pos` | `crd` | `values` |
|---|---|---|---|
| 加法 | 0，5 | 0，1，2，4，5 | 2，5，**0**，10，7 |
| 乘法 | 0，2 | 2，4 | −9，24 |

数学支撑指值不为零的坐标集合。加法的支撑大小是 4，存储条数却是 5。四个槽装不下这个实现交出的数组。若接口只观察逐点整数值，可以考虑过滤零。若允许下游直接观察记录数或按存储结构做掩码，就要重新判断能否删除。这个区别和[张量代数中的支撑分析](../../tensor-algebra/support/pattern.md)正好接上。

## 谁完成底层存储管理

在同一份输入上切换 `--sparsifier` 的 `enable-runtime-library`。[管线在这里分开](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SparseTensor/Transforms/SparsificationAndBufferizationPass.cpp#L183-L199)。

一条路径把稀疏对象交给专用运行库。对矩阵乘向量那份程序，在最终 LLVM 方言里可找到 `newSparseTensor`，以及取得位置、坐标和值数组的调用。另一条路径直接生成操作底层表示的代码，不再通过这个创建入口。两者仍然需要执行环境，实验都用 `mlir-runner`，并加载提供打印等功能的辅助库。

[矩阵](../../../../../examples/mlir/domains/results/csr.txt)与[两条向量](../../../../../examples/mlir/domains/results/merge.txt)都记录了两次实际执行。对这些输入，两次打印的数组和结果分别相同。单跑上节的 `--sparsification` 只能拿到中间循环，在那个阶段还看不到最终实现怎样维护存储。

## 三个数未必比十五个数省空间

回到 $3\times5$ 矩阵。按这次主机的 64 位索引、32 位浮点值计，只计算有效数组。CSR 有 4 个位置、3 个列号、3 个数，共 $4\times8+3\times8+3\times4=68$ 字节。CSC 需要 6 个位置，合计 84 字节。稠密数组只有 60 字节。这里尚未计算对象头、空余容量以及从稠密输入装配的临时空间。

一般地，按同样宽度保存 $m\times n$ 的矩阵，CSR 的有效数组占 $8(m+1)+12p$ 字节，$p$ 是**实际存储条数**。只有小于 $4mn$ 才在这项比较中省空间。换成更窄的索引要重新检查坐标范围和最后一个位置能否表示。至于能否省时间，还涉及不规则加载、各行工作量、格式转换和结果复用次数。这一组小输入用来检验代码和数组之间的关系，没有计时。
