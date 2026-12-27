---
title: 合流前后取最小值为什么会损失精度
description: 把四种传递规则用在六个程序上，区分局部匹配、传播能力和成对关系的损失。
keywords: 精度、分配律、路径关联、非关系域、MOP、最小值、MinSIOp
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import PairMinimum from './PairMinimum.vue'
</script>

# 合流前后取最小值为什么会损失精度

[《程序分析与优化》里的最小值](../../program-analysis/join/minimum.md)有个值得带到实现里的问题。对已经合并的值做计算，和在各条路径内算完再合并，何时会得到不同的分析结果？

先把它与一个更简单的问题分开。假如 `arith.minsi` 后面的比较没有被删，原因也可能只是代码只认识右侧的常量。

## 只替换一条传递规则

[六个函数](../../../../../examples/mlir/scalar-compiler/analysis/inputs/minimum.mlir)都检查最小值是否严格小于 100。固定其他分析和最后消费结论的代码，关闭前置规范化，以免常量被提前换到另一边。在 `analysis` 目录运行下面的命令。

```sh
for mode in ignore right either facts
do
  ../runs/analysis/course-opt inputs/minimum.mlir \
    --course-min="$mode" --course-solve --course-replace -o /dev/null
done
```

`ignore` 对最小值只给全集。`right` 检查右边的直接定义是否为合适的常量，`either` 两边都查。`facts` 读两个格，按上节的表做计算。[逐项记录](../../../../../examples/mlir/scalar-compiler/analysis/results/rules.txt)中的 `proved` 整理如下，点号表示保留比较。

| 函数 | ignore | right | either | facts |
| --- | :---: | :---: | :---: | :---: |
| `right99` | · | ✓ | ✓ | ✓ |
| `left99` | · | · | ✓ | ✓ |
| `left100` | · | · | · | · |
| `through_join` | · | · | · | ✓ |
| `correlated` | · | · | · | · |
| `before_join` | · | · | ✓ | ✓ |

`left99` 只是交换了操作数。`left100` 则把边界从 99 改成了 100，令另一项也等于 100 就足以拒绝替换。`through_join` 的右侧是块参数，由两条边分别传入 7 和 99。参数没有定义它的常量操作，却有一个合流后的 $B$。这是读取格首次比左右都找常量更强的地方。

## 两个都没通过的程序，只有一个真有反例

`correlated` 的两个前驱只可能传入 $(99,100)$ 和 $(100,99)$。任取其一，最小值必定是 99。这里找不到像 `left100` 那样的实际反例。先看一条路径。把 99 记成 $B$，把 100 记成 $\top$，单是这一步就允许了 $(99,99)$。它仍满足上界。两条路径合在一起时，又多考虑了哪个足以妨碍证明的输入？

<PairMinimum />

记两条边分别送来 $p=(B,\top)$ 和 $q=(\top,B)$，记取最小值的传递为 $F$。如果先合并两个参数，按分量做合流，就有

$$
F(p\sqcup q)=F(\top,\top)=\top .
$$

如果在前驱里先算最小值，再把这一个数送入合流点，得到

$$
F(p)\sqcup F(q)=B\sqcup B=B .
$$

两式不相等。上节证明的单调性仍然成立。$p$ 和 $q$ 都不高于 $p\sqcup q$，所以第二式的结果一定不高于第一式。要保证两者在这里总是相等，还需要 $F$ 对这种合流满足分配律。

## 选择在何处保留关系

即使给每一个参数分别保存精确的候选集 $\{99,100\}$，把两个集合自由配对，仍会多出 $(100,100)$。升级单个数的范围精度不足以恢复“至少有一个是 99”。可以把两种路径分开维护到使用点，可以直接记录两数间的这个关系，也可以像 `before_join` 一样在关系消失以前先做计算。

最后一种选择改变了代码的位置。这里每次只走一边，两个操作数在各自前驱里都已可用，`minsi` 也没有外部效果。搬到两个分支后静态多出一处运算。若前驱还有别的出口，或者要移动的是一次调用，就得重新检查第 25 章的执行条件。实验比较的是手写的两份等价输入，`--course-solve` 没有自动复制和移动运算。
