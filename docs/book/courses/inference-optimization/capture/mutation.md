---
description: 读懂 ExportedProgram 的 BUFFER_MUTATION、视图重建和 module 包装中的原位回写。
keywords: 函数式化、torch.export、BUFFER_MUTATION、auto_functionalized、回写、视图
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Commit from './Commit.vue'
</script>

# 函数式化怎样把缓存更新变成图输出

如果把页池当作一个输入值，整个前向就可以写成

$$
(P',y)=F(P,\text{page},\text{slot},R).
$$

$P$ 是写入前的页池，$P'$ 是写入后的页池，$y$ 是本次要返回的读数。在这个记法里，$P$ 从未被改动。给定第 $t$ 次生成的 $P'$，把它传给第 $t+1$ 次就能继续计算。这种把原位修改改写成值的传递的过程叫作**函数式化**。

原程序却允许调用者保留指向页池的引用。若在函数返回后用那个引用再读一次，会读到哪个 $P$？这个问题决定了函数式图外面还缺哪一步。

## 导出签名怎样区分用户输入和模块状态

在[四个位置的程序](./effect.md)中，`self.pool` 是用 `register_buffer` 注册的持久缓冲。调用者只传 `page, slot, rows`。把模型和样例交给 `torch.export.export(Cell(put), args, strict=True)`，检查 [`graph_module.code` 与 `graph_signature`](../../../../../examples/inference-optimization/results/capture/effects.json)。

```text
b_pool: BUFFER target='pool' persistent=True
page: USER_INPUT
slot: USER_INPUT
rows: USER_INPUT

clone: USER_OUTPUT
```

导出的底层函数多了一个输入 `b_pool`。模块原来通过属性取得的张量现在通过参数传入，签名还保留它属于模块中哪个字段的信息。图中先有一串 `aten.select`，再有 `lesson.put.default(b_pool, …)`，最后从那串视图选出第一个 V 并复制。返回元组只有 `clone`，写入还直接作用于缓冲。

## 函数式图为什么要在写入后重新建立视图

对这个导出程序执行 `pure = ep.run_decompositions({})`。空表没有指定额外的算子分解规则，这一次处理仍然会做函数式化。以下是这次输出的骨架。连续的 `select` 合写成下标。

```python
pair = torch.ops.higher_order.auto_functionalized(
    torch.ops.lesson.put.default, pool=b_pool, page=page, slot=slot, rows=rows)
updated = pair[1]
answer = updated[0, 1, :, 0, 0][0].clone()
return updated, answer
```

`put` 明明没有返回张量，为什么从第 1 项取新状态？在这版 [`auto_functionalized_dense`](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/_higher_order_ops/auto_functionalize.py#L764-L799) 中，包装操作保留原算子的返回位置，再附上会被修改的参数所对应的结果。对这里的 `put`，前一项是 `None`，后一项才是写后的页池。

原来那串 `select` 也移动了。如果仍从 `b_pool` 建立视图，紧接着再读位置 0，就只能得到 4。函数式图从 `updated` 重新派生视图，显式保留读到 11 的依赖关系。此时对返回值做追踪，已经能从 `answer` 一路追到产生更新的节点。

输出签名多了一条记录，而且它排在用户结果前面。

```text
getitem_1: BUFFER_MUTATION target='pool'
clone: USER_OUTPUT
```

## 底层图的返回元组怎样还原成模块调用

实际执行 `updated, answer = pure.graph_module(old, *args)`，`old` 的 V 仍为 $[4,5,6,7]$，`updated` 的 V 是 $[11,5,31,7]$。只核对 `answer` 得到 11，无法判断调用方如何处理第一项。

<Commit />

若接口约定**所有人都接收最新状态**，传递 `updated` 已足够。这适合由调用方统一管理新旧版本的系统。若要保留原程序的语义，已经持有 `pool` 视图的人同样有权观察这次更新。仅把 Python 局部变量指向 `updated`，改变不了旧视图的存储。

[配套程序](../../../../../examples/inference-optimization/capture/effects.py)还执行了一次 `caller = pure.module()`，提前保存 `watch = caller.pool`，再调用 `caller(*args)`。检查生成的包装函数，能找到下面两行。第一行把结果写回原有存储，第二行只把用户结果按照原来的结构交出去。

```python
torch.ops.aten.copy_.default(pool, getitem_1)
return pytree.tree_unflatten((clone,), self._out_spec)
```

执行结束，`watch` 也读到了 31。图内靠新旧值区分版本，图外靠写回保留原有的观察方式。

这个 [`torch.export` 实验](https://docs.pytorch.org/docs/2.9/export.html)展示了一种实际可查的表示和执行方式。它没有规定所有后端都要经过同样的图，更不能据此按整池字节数给每次解码计一笔复制费用。若旧值已无消费者，后端还可以研究哪些存储能原位复用。证明这种复用合法，恰好需要知道旧值最后在哪里被读到。
