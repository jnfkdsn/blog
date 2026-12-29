---
description: 从 auto_functionalized 的第二项追到生成代码中的缓冲区、偏移和步长，检查别名与旧值寿命。
keywords: vLLM、auto_functionalized、别名、原地更新
updated: 2026-12-29
pageClass: compact-tables
---

# 融合算子原地写回 QKV 时，哪些值还能读

[替换后的首段](../../../../../examples/vllm/results/compile/after.txt)有一处容易读错。原来的 `split` 消失了一次，紧接着又出现了。它的输入是一个 `getitem(..., 1)`。若把这个 1 当作 K 分支的下标，后面就会变成“从一个长 1024 的键中重新切出 4096 个元素”。

## 先选更新后的联合张量，再选其中一段

[C++ 注册的算子](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/torch_bindings.cpp#L430-L435)把 `qkv` 声明为要写的参数。它通过改写传入的张量来产生结果。为在图中明确表达这种变化，[替换规则](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L154-L181)把它放进 `auto_functionalized`，效果可以用下列值的关系描述。

```python
old = mm(x, weight)
ordinary_return, updated = wrapped_fused_op(qkv=old, **options)
query, key, value = updated.split([2048, 1024, 1024], dim=-1)
```

第一个位置留给原调用的常规返回值。第二个位置给出修改以后的联合张量，包含新的 Q、新的 K 和原样保留的 V。这个表示可以在不猜测写入时机的情况下，明确告诉后续节点应该读哪一版数据。它没有要求这两版一定各占一份设备存储。

## 一次分配，三个视图

[FixFunctionalizationPass](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/passes/utility/fix_functionalization.py#L169-L186)为这个算子记录了 `{1: "qkv"}`，使图可以回到直接修改实参的调用方式。在[生成的首段](../../../../../examples/vllm/results/compile/generated.txt)中，`extern_kernels.mm` 把联合投影写进 `buf3`，接下来的外部算子在原处更新它。三份输出在基址相同的存储上重新解释形状。

| 视图 | 形状 | 起始偏移，单位为元素 | 行步长 |
| --- | --- | ---: | ---: |
| Q | $[T,16,128]$ | 0 | 4096 |
| K | $[T,8,128]$ | 2048 | 4096 |
| V | $[T,8,128]$ | 3072 | 4096 |

首段把 K、V、Q 依次交回调用方，表中按内存位置排列。比如第 1 行的 K 头 2、坐标 3，先越过一行的 4096 个元素和当前行 Q 的 2048 个元素，再加上头内外的偏移 $2\times128+3$，地址偏移合计 6403 个元素。若消费者以为每一行 K 后面紧接下一行 K，用 1024 作行步长，就会读错。改写改变了消费者面对的布局。原来单独输出的 K 在[未融合程序](../../../../../examples/vllm/results/compile/generated.txt)中行步长只有 1024。

## 哪一种额外使用会妨碍原地更新

假定在同一个模型里增加两项诊断。第一项读取原来 V 的平方和，第二项读取**刚从投影切出的原始 Q**，也就是归一化之前的值。把二者都移到融合调用之后，会发生不同的事情。

V 的列与被写的 Q、K 不相交，第一项仍能读到原值。第二项若只提前保存 `old[:, :2048]` 这个视图，它和原张量仍指向同一段地址。等调用结束再读取时，里面已经是旋转后的查询。若要保留原义，可以先完成这项读取，单独复制仍然需要的旧值，或放弃这次覆盖。前提是其他依赖允许这样的次序。

这也是为什么看到一个形状匹配的子图，还要回查每个节点的其他使用者。[本次输入图](../../../../../examples/vllm/results/compile/before.txt)中联合投影只有切分这一个直接用户，两份待归一化的视图也各自只供所在分支消费。以上反例是在分析改写条件，并没有让本版引擎运行带额外消费者的模型。

这些偏移会直接出现在[线程束读写 Q、K 的地址计算](./kernel.md)中。
