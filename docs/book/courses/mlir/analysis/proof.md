---
title: 用稳定的上界证明有符号比较恒真
description: 从 my.scope 的两条返回路径构造证明，用迟到的回边检验何时可以改写。
keywords: 取值上界、固定点、静态分析、StaticBounds、arith.cmpi、比较折叠
updated: 2026-12-27
pageClass: compact-tables mlir-analysis
---

<script setup>
import LateProof from './LateProof.vue'
</script>

# 用稳定的上界证明有符号比较恒真

[第 19 章的最后一组程序](../dialect/region-edges.md)有两条外观一样的比较。

```mlir
%k = arith.constant 100 : i32
%cmp = arith.cmpi slt, %r, %k : i32
%bit = arith.extui %cmp : i1 to i32
return %bit : i32
```

读 `%r` 的定义，两次都只看到一个 `my.scope`。它可以进入区域，也可以跳过区域。直接向这个操作索要一个固定的上界，[原来的局部改写](../dialect/model-lab.md)两次都没有命中。现在要做的是，就算直接定义没有给出承诺，也能根据**所有能交出这个值的路径**证明其中一条比较为真。

## 一次合流，两个结论

对[原始输入](../../../../../examples/mlir/scalar-compiler/dialect/inputs/join.mlir)中的任意普通 `i32` 实参，记有符号限幅为

$$
C_h(x)=\min(\max(x,-4),h).
$$

两个函数进入区域时都对收到的参数做 $C_7$，跳过区域时都原样返回参数。区别只在送给 `my.scope` 的初值。

| 函数 | 初值 | 进入区域 | 跳过 | 合流后 |
| --- | --- | --- | --- | --- |
| `@join` | $x$ | $C_7(x)$ | $x$ | $\top$ |
| `@limited` | $p=C_{20}(x)$ | $C_7(p)$ | $p$ | $B$ |

`@join` 取 `x = 120`，跳过区域就能给出 120，进入却最多得到 7。`@limited` 即使跳过也至多得到 20。表里没有保存 7 和 20 两个上界的较大者。我们只问它们是否都在 $B=\{z\mid z <_s 100\}$ 内。两者都在，就有足够信息把第二个函数的比较换成真。

```sh
opt=../runs/analysis/course-opt
"$opt" ../dialect/inputs/join.mlir --course-solve --course-trace --course-replace
```

在 [`scope.txt`](../../../../../examples/mlir/scalar-compiler/analysis/results/scope.txt) 找两行 `final`，到 [`scope.mlir`](../../../../../examples/mlir/scalar-compiler/analysis/results/scope.mlir) 找唯一的 `arith.constant true`。改写只替换比较，因此 `my.scope`、两处限幅以及将真扩展成整数的 `extui` 还在。看见一整段计算还留着并不意味着分析没有生效。

## 对一条执行作归纳

这份证明可以移到 [`@blocks`、`@regions`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/paths.mlir) 和 [`@known_body`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/calls.mlir)。关键是每一次实际发生的传值都在分析考虑的范围内。把 $B$、$\top$、$\bot$ 分别解释成上述集合、所有 `i32` 和空集。沿任意有定义的执行前缀，主张每个已经产生的具体值都属于其**最终**格所代表的集合。

1. 入口未知整数属于全集。常量依据有符号值分类。`StaticBounds` 给出的上界严格小于 100 时，操作每一个可能的正常结果都在 $B$ 中。缺少相应模型时，用全集仍然覆盖它。
2. 如果这一步把值带到块参数、区域入口、返回位置或调用结果，第 24 章的对应关系必须包含这次传递。合流后的集合包含每个来源。即使多考虑了一条实际走不到的边，原来的值也仍在集合里。
3. 若是普通计算，需要逐项证明传递函数覆盖输入集合产生的所有结果。不支持的运算回到全集。下一节将对最小值做一次完整推导。

每次过回边同样只多一次传值，所以证明覆盖任意有限次迭代。即使执行一直继续，到达某次比较也只经过了有限步。这里假定接口如实报告语义，控制流分析覆盖了实际的边，依赖登记完整，传递在我们的标量片段上可靠。一个空队列本身证明不了这些条件。

## 为什么必须等到传播结束

在 [`@late`](../../../../../examples/mlir/scalar-compiler/analysis/inputs/loops.mlir) 里，第一次到达循环头传入 20。如果 `%again` 为真，就再回到头部一次，传 120 和停止标志。退出块返回**最后一次**比较的结果。

<LateProof />

[求解记录](../../../../../examples/mlir/scalar-compiler/analysis/results/loops.txt)的 `late` 行第一次访问比较就读到了 `below`。观察者先后收到 `below` 和 `any` 两次通知。若在第一次读到 `below` 时立刻改写，后来即使把格更新成了 `any`，原来的比较也不存在了。[实调结果](../../../../../examples/mlir/scalar-compiler/analysis/results/execution.txt)中 `late(1,0)` 必须返回 0。拿只跑一次头部的输入去测，正好看不出这个错误。

上面的归纳用到一个容易忽略的条件，**每条边的最终贡献都已包含在目的格里**。中途的一次访问不满足这个条件。在 [`collect`](../../../../../examples/mlir/scalar-compiler/analysis/Flow.cpp) 中，先让 `initializeAndRun` 成功返回，再遍历原 IR 读取状态，收集可以替换的比较。读不到状态，或只有 `Empty`，都没有拿到所要求的正面证据。最后由另一个步骤统一改写。观察日志只用来回看过程，没有权力触发替换。
