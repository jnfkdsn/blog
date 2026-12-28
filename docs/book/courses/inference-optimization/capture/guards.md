---
description: 用六次实测区分取行内容、步长与模块属性，解释版本命中、守卫失效、重新捕获和回退。
keywords: 守卫、guards、重编译、recompiles、步长、缓存命中、recompile_limit、回退、特化
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Variants from './Variants.vue'
</script>

# 守卫怎样选择已有的编译版本

把第二轮取行表 `[2,3]` 换成第一轮的 `[0,3]`，编译器继续执行第一张图。把取行表的值恢复为 `[2,3]`，只把两个数在存储中隔开一点，编译器却交付了第二张图。

这两次改动里，前一次会让请求 C 收到错误预测。为什么偏偏是后一次引起了重新编译？

## 一份守卫究竟检查了什么

[本次首个缓存条目](../../../../../examples/inference-optimization/results/capture/qwen.json)的检查包括下面三项。为便于阅读，隐藏了完整的派发键集合和模块路径。

```text
TENSOR_MATCH   take: int64, cuda:0, size=[2], stride=[1], requires_grad=False
FALSE_MATCH    self.scaled == False
EQUALS_MATCH   self.norm.variance_epsilon == 1e-06
```

`take` 的值是图内 `index_select` 的操作数，运行图时再读。`scaled` 已在跟踪 Python 分支时用过，它决定第一份程序里有没有末尾那次乘法。`variance_epsilon` 已经写进图内的加法。

守卫保护的是捕获时依赖的事实以及实现选择保留的限制。应用另有自己的输入约定，例如每条请求该取哪一行。即使输入通过守卫，下标也可能越界，合法下标甚至可能指向错误的预测位置。反过来，守卫可以比数学操作的要求更严格。`index_select` 完全能接受下面这份步长为 2 的下标。

```python
take = torch.tensor([2, 2, 3, 3], device="cuda")[::2]
# 两个有效元素在底层的一维偏移 0 和 2
```

## 六次调用如何选择三份代码

下图使用[实际执行顺序](../../../../../examples/inference-optimization/capture/qwen.py)。每次只展示足以区分这三份代码的条件，其余检查在实验中也要通过。第三次是故意使用旧下标的对照，第四次恢复正确下标并改用上面的视图。

<Variants />

第四次调用出现了下面的[重新编译原因](../../../../../examples/inference-optimization/results/capture/lines.txt)。

```text
0/0: tensor 'take' stride mismatch at index 0. expected 1, actual 2
```

第五次保留 C、A 的正确输入，恢复连续下标，同时打开缩放。此时日志列出两条失败原因。

```text
0/1: tensor 'take' stride mismatch at index 0. expected 2, actual 1
0/0: self.scaled == False
```

`0/1` 指这一帧的另一份编译记录。上一个版本不接受步长 1，更早的版本接受这个步长，却要求 `scaled` 为假。没有一份可用，所以新交付的第三张图包含 `y * 0.5`。第六次回到 A、B 和原开关，版本 1 仍然可以执行。

## 怎样理解版本的适用范围

把一次调用能观察到的输入、模块属性和运行环境合起来记为 $e$。第 $i$ 份程序有守卫 $G_i$，它的适用范围为

$$
D_i=\{e\mid G_i(e)=\mathrm{true}\}.
$$

某一项检查失败只排除了一个候选。只有 $e$ 不在已有适用范围的并集里，才需要考虑建立新版本或回退。两个 $D_i$ 还可能重叠。后来建立的程序若接受任意大于等于 2 的行数，也能接收原先专门为 4 行建立的输入。究竟用了哪份，得看后端返回对象的执行记录。

这个模型还解释了前面的“错误命中”。给第二轮传错下标，会让 C 的完整词表分布与原轮相差约 0.999944 的总变差距离，A 的距离为零。直接按这份错误输入执行普通函数与执行第一张图，得到的分数仍逐元素相等。**编译保持了传入程序的行为，却无从修复调用者传错的数据。**

## 守卫失效以后也可能没有新图

为观察这一点，[另一个 CPU 实验](../../../../../examples/inference-optimization/capture/symbolic.py)固定隐藏维和取行表的长度，关闭动态形状，允许断图，把本次测试的 `recompile_limit` 设为 2。函数只取两行并分别求和。

| 输入行数 | 4 | 6 | 8 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| 新交付的版本 | 1 | 2 | 无 | 无 | 无 |
| 本次执行的后端对象 | 1 | 2 | 无 | 1 | 无 |

首次遇到 8 行时日志明确报告达到限制，函数仍然算出了正确的两个和。回到 4 行仍能使用已有版本。这里能判断回退，是因为知道这段函数原本包含可捕获的张量操作，既有明确的限制日志，又记录了返回对象的实际调用。单看“没有新图”会把回退与命中混为一谈。

这是刻意缩小限制后的结果。真实模型常有多个代码对象、模块实例和嵌套调用，具体的计数和处理见 [PyTorch 2.9 的重编译说明](https://docs.pytorch.org/docs/2.9/compile/programming_model.recompilation.html)。对推理服务更重要的问题是哪些变化真的需要新版本。行数可以变化到什么程度，第 6 章会把范围从几个离散点扩展到符号约束。
