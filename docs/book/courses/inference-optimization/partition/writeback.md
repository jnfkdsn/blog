---
description: 追踪 Qwen3 首层从函数式更新到原位调用和视图读取的全过程，用换页与丢失写入检验行为。
keywords: 函数化、auto_functionalized_v2、reinplace、KV Cache、Inductor、Qwen3
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import PoolAlias from './PoolAlias.vue'
</script>

# 函数式图中的 KV 写回，怎样变成对原页池的调用

如果一张图明确画着 `copy_(pool, updated)`，最后却找不到整池复制，编译器有没有漏掉更新？

残差的两种实现可以交付不同的新张量。页池除了数值，还带有调用者已知的存储身份。[第 7 章](../capture/mutation.md)里，写入前建立的别名在调用后也要看见更新。直接把局部变量改绑到新张量，无法改变调用者原来拿着的视图。

## 同一次编译里的三份程序

[update.py](../../../../../examples/inference-optimization/partition/update.py) 先用 Qwen3-1.7B 取得两轮首层真实的查询和待写键值，再编译 `attention`。图内的 `lesson.put` 修改第一个参数，没有张量返回值。`lesson.read_pages` 读取转置视图，返回四行注意力结果。这里读操作使用[可检查的稠密实现](../../../../../examples/inference-optimization/capture/effects.py)，外层编译器遵循自定义操作接口，不进入其中重新编写注意力算法。

在[记录](../../../../../examples/inference-optimization/results/partition/update.json)的 `parts[0]` 里，`captured` 先建视图、再写、再读。`lowered` 里出现了下面的结构，变量按用途改名，省略了操作命名空间和辅助参数。

```python
pack = auto_functionalized_v2(put, ..., _all_bases=[pool])
updated = pack[1]
table = permute(updated, [0, 2, 1, 3, 4])
answer = read_pages(q, table, loc, valid)
copy_(pool, updated)
return (answer,)
```

函数化把改变存储的效果暂时表达成新的值。`pack[1]` 对应被更新的底层张量。它有两条用途，一条经新视图服务当前查询，一条把更新交还原来的存储。这里 `copy_` 表达的是边界上必须满足的结果。与[导出程序的额外状态输出](../capture/mutation.md)相比，这是另一个编译入口的记录。

## 什么时候可以直接写原地址

若某个调用在更新后仍需读取旧版本，直接写入就可能破坏它。例如先约定计算“替换前后两份向量的差”，若旧向量只是一份别名，原位覆盖后再相减会得到零。实现可以先完成旧读，或保存必要的旧值。只有其他用途都能接受新状态，才可以把更新目标和原存储合在一起。

本次计算中读操作需要新版本，调用者也希望原地收到它。PyTorch 2.9 的[后处理顺序](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/fx_passes/post_grad.py#L268-L283)先有恢复原地更新的处理，再展开自动函数化操作。[相关实现](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/fx_passes/reinplace.py#L577-L686)会区分哪些底层张量还需克隆。

具体到这份图，还要通过两个方向的检查。[图输入的原位更新判据](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/fx_passes/reinplace.py#L492-L517)先找写回原参数的 `copy_`。若接口没承诺修改输入，即使图里没有任何旧值读者，返回后调用者仍可能需要原数据。接着在[可能重叠的旧视图上检查用途](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_inductor/fx_passes/reinplace.py#L438-L471)，重点是更新到写回之间有没有必须观察旧内容的读取。此处 `permute` 读取的是 `pack[1]` 表示的新版本，没有这样的旧读者。两项依据合起来，才解释了为什么能把修改提前到 `put` 本身。

最终 `wrappers` 中确实只剩这两次外部调用。

```python
put(pool, page, slot, rows)
answer = read_pages(q, reinterpret_tensor(pool, shape, stride, 0), loc, valid)
```

原池形状是 $[3,2,16,8,128]$，第二维区分 K、V。读取视图变为 $[3,16,2,8,128]$，步长是 $(32768,1024,16384,128,1)$。因此它用 $(p,s,d,h,c)$ 访问的元素偏移为

$$
32768p+1024s+16384d+128h+c.
$$

这恰好是原池 $(p,d,s,h,c)$ 的偏移。交换位置和 K/V 两个轴只改变了地址解释。包装函数中没有独立的整池复制。两个外部调用内部仍会提交工作，第一轮采到 17 个内核。对两行包装代码做计数，无法得到这一数字。

<PoolAlias />

## 重新编号物理页，再故意丢掉第一轮的写入

第二组试验把旧页 $0,1,2$ 分别放到 $1,2,0$。初始内容、写入页号和读取索引同时移动。每次返回后按旧顺序对齐全部页，连同未使用位置的 NaN 一起核对。预先保存的转置视图也同普通执行逐项比较。两种布局都通过，两轮均复用同一份编译程序。

再把未使用位置初值设成零，让第一轮在副本上运行，随后丢弃副本。当前注意力仍然用到了正确的新值。第二轮固定同一份 Q、K、V，分别接收正确历史和旧历史。C 的三行完全相等，A 的 2048 个分量里有 1367 个改变，最大绝对差 1.13671875。换页后结果相同，缺失位置从 $(2,15)$ 移到了 $(0,15)$。

这个故障由调用者丢弃状态引起。它同时说明，判断包装程序省去复制是否合法，要检验既有别名、持久状态和未来读取。只用第一轮的输出做回归测试，即使刻意制造了这个错误也会通过。
