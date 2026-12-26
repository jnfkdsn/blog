---
title: 外提后的分析维护与 LLVM LICM
description: 区分拆预头和只移动指令对 CFG、支配、循环信息和数据依赖的影响。用同一个 LLVM 循环识别外提的乘积与留下的地址变化。
keywords: 分析失效、支配树、LoopInfo、LCSSA、MemorySSA、LLVM LICM、预头
---

# 外提后的分析维护与 LLVM LICM

如果下一次优化仍沿着改写前的支配树走，会看到一张很有迷惑性的图。循环头 H 还在，循环体也一个块没少。但那个现在负责初值、并且定义了 `small` 的 Pre 根本不在树里。

## 拆预头改变支配关系，移动指令改变定义位置

先看[双回边的循环](./natural.md)。改写前，D、E 各自可以把初值送往 H，从 A 到 H 没有其他必经块。改写后第一次到 H 必经 Pre。

| 事实 | 原图 | 加入 Pre 后 |
|---|---|---|
| H 的直接支配者 | A | Pre |
| H 的外部前驱 | D、E | Pre |
| H 的回边来源 | L、R | L、R |
| 初值在哪合并 | H | Pre |

这次改了边，需要修复每个 φ，更新前驱、后继、支配关系和循环入口。Pre 在这个循环之外，若 H 原本属于外层循环，还要确定 Pre 在外层中的归属。[教学实现](../../../../../examples/program-analysis/placement/hoist.py)在改边后重新求图和循环信息。规模小时，重算也能用作增量维护算法的核对依据。

然后把 `x.1` 和 `small.1` 移到已经建好的 Pre。没有再改一条边。块级支配关系仍成立，**定义所在的位置**却变了。若有一张按块索引的表达式表，B 中的旧条目就过期了。`small.1` 从预头一直活到循环体，原先只在 B 内的活跃范围也已失效。移动一条读取还需要更新相应的内存访问记录。保存一份分析的理由应该是它所描述的事实没变，或者改动已被正确反映。

验证器重新检查定义、类型和支配，行为对照另行检查失败与事件。两项验证都不能替代对外提条件的证明。

## 在 LLVM IR 中跟踪两个乘积

[另一个可运行实验](../../../../../examples/program-analysis/placement/kernel.ll) 不再使用教学语言。`sample` 从数组每隔三个元素取一个，给每项加同一个偏置，再累加。只有 `n>0` 才进入预头。假定要读取的元素都有效、按要求对齐，索引和地址在可访问范围内。循环内有两条乘法。

```llvm
%bias   = mul i32 %x, %y
%offset = mul i64 %i, 3
%addr   = getelementptr i32, i32* %p, i64 %offset
```

[脚本](../../../../../examples/program-analysis/placement/llvm.sh)使用 LLVM 14.0.0。执行 `opt-14 -S -verify-each -passes='loop-mssa(licm)'`，在[结果](../../../../../examples/program-analysis/placement/results/lift.ll)里找到 `pre`。`%bias` 的两个输入都是参数，乘法已经移到这里。普通 LLVM 整数 `mul` 没有加 `nsw` 或 `nuw`，超出位宽时保留低位。不能把教学语言的立即溢出失败套在这条指令上，也不能把带标志时可能产生的 poison 当成同一种失败。可查 [LLVM 14 的 mul 语义](https://releases.llvm.org/14.0.0/docs/LangRef.html#mul-instruction)。

这里用带 MemorySSA 的循环处理方式调用 LICM，单看偏置移动不能推断某个别名查询发生过。图里还有一个值得留意的 `exit` 块，`%sum` 用单输入 φ 把最后的 `%b` 送到循环外，再在 `end` 与零次路径合并。这种让循环内定义通过出口 φ 交给外部的形式称为循环闭合 SSA（LCSSA）。[LLVM 的循环术语](https://llvm.org/docs/LoopTerminology.html)还区分了预头、单回边和专用出口。前面的双回边示例只构造了预头。

`%offset` 留在循环里。它每次读的 `%i` 都不同，不能拿第一轮的偏移量代替以后所有轮次。可它也没有任意变化，每轮恰好多三个元素。下一章就从这个“每次差多少”开始。
