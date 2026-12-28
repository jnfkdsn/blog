---
description: 对照两个写入声明，追踪 FX 死代码消除怎样影响当前视图和后续查询。
keywords: 死代码消除、FX、mutates_args、别名、opcheck
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import Effects from './Effects.vue'
</script>

# 为什么没有返回值的 KV 写入不能被消除

对于纯计算，如果一个节点的结果既没有返回，也没有被任何仍然需要的节点读取，去掉它就能少做一次计算。把这个判断用在 `put` 上，甚至不需要检查后面的节点。它的返回类型就是 `None`。

问题出在“结果”这个词。返回值只能描述计算结果的一部分。

## 图中少了一条显式的数据依赖

把页池缩小到一页四个位置，每个位置只有一个头、一个分量。K 初始为 `[0,1,2,3]`，V 初始为 `[4,5,6,7]`。这次把 $(10,11)$ 和 $(30,31)$ 写入位置 0 和 2。下面的 `before` 指向所有 V，名字表示建立视图的时间。

```python
before = self.pool[0, 1, :, 0, 0]
self.op(self.pool, page, slot, rows)
return before[0].clone()
```

对照[捕获到的程序](../../../../../examples/inference-optimization/results/capture/effects.json)，可以画出沿着**返回值**追踪的数据流。

```text
pool ──→ before ──→ 取位置 0 ──→ clone ──→ 返回
  └────→ put(pool, page, slot, rows)      无返回值
```

沿上面的线往回找，找不到 `put`。但若把依赖写成存储读写，`put` 写 `pool` 的 V[0]，`before[0].clone()` 读同一个位置。调换顺序会把 11 改成 4。V[2] 这次没有参与返回值，外部持有的视图在调用后仍应读到 31。一个约束来自本次调用内部，另一个跨过了函数出口。

## 只改注册声明，实际赋值保持不变

[CPU 程序](../../../../../examples/inference-optimization/capture/effects.py)注册了两份实现。`put` 如实填写 `mutates_args={"pool"}`，`wrong` 故意填空。推导出的算子模式如下。

```text
lesson::put(Tensor(a0!) pool, Tensor page, Tensor slot, Tensor rows) -> ()
lesson::wrong(Tensor pool, Tensor page, Tensor slot, Tensor rows) -> ()
```

`a0` 标识别名集合，`!` 表示允许写入。两份实现直接运行都得到 11 和 31。把捕获图原样交回执行，两份程序仍然都对。图还按原顺序执行每条指令，写入声明上的差异没有机会表现出来。

现在给[第 4 章的观察后端](./capture.md)加一次死代码消除（DCE）。

```python
gm.graph.eliminate_dead_code()
gm.graph.lint()
gm.recompile()
return super().backend(gm, examples)
```

第一步修改 FX 图，第二步检查图结构，第三步让 `GraphModule.forward` 反映修改。若仍执行旧的 Python 函数，就根本没有测到这个变换。

<Effects />

在 PyTorch 2.9.0 的 FX 中，[`Node.is_impure`](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/fx/node.py#L754-L781) 对这两个算子检查目标模式的 `is_mutable`。如实登记的节点即使没有使用者也会保留。另一个节点被删掉，两个读数都退回旧值。变换后 `lint` 仍可通过，因为剩下的节点都有定义，引用关系也合法。

这是一次主动调用的 [FX 变换](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/fx/graph.py#L1856-L1916)，不能据此断言某个默认后端每次都会做同样的删除。FX 对任意 Python 调用的副作用判断有局限。登记为可写能帮助这里的删除判断，也没有精确到可以证明两次不同页写入互不相干。

## 检查接口和检查算法各能发现什么

`torch.library.opcheck` 可以在给定样本上分别检查算子是否按声明修改参数、抽象实现是否与真实返回的元数据一致。这次只运行了这两项。

| 实现 | `test_faketensor` | `test_schema` |
|---|---|---|
| `put` | 通过 | 通过 |
| `wrong` | 通过 | 报告未声明可写的 `pool` 被修改 |

两个算子都返回 `None`，都不改变元数据。抽象实现检查没有理由替修改声明报错。反过来，把位置 0 和 2 的目的地址交换，写入仍落在允许修改的 `pool` 里。即使这两项都通过，也还要用正确的地址和内容核对更新。

## 只请求一个输出时，谁保证更新也会执行

[TensorFlow 系统论文第 3.1–3.2 节](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi)提供了另一种观察这个问题的方式。在论文的模型里，变量拥有存储，引用 `r` 让不同操作可以访问它。`AssignAdd(r, x)` 改写内容，`Read(r)` 取得当时的值。每次执行可以只请求一部分输出，由运行时找出这次需要执行的子图。

设变量初值为 4，先加 7 再读，期望得到 11。画一条从 `r` 到加法的边，再画一条从 `r` 到读取的边。现在从读取向前追溯，会经过引用，却到不了加法。同一个引用说明两者访问谁，还没有说明读的是哪一次写入。要求读到更新值，就得保留从更新完成到读开始的先后关系，例如加一条控制依赖。若只保证两项操作都执行，却允许读取先完成，仍可能得到 4。

这与刚才的 FX 试验有不同的出发点。一个要从整张图里选出这次必须做的工作，一个想从已有程序中删掉多余操作。两者都需要知道，哪些效果会被选中的读取观察到，以及调用结束以后有哪些状态仍会被使用。

以上程序依靠操作次序与共享存储表达依赖。还有一种做法能让这次写入出现在普通的返回值关系里。为此需要把**写后的整份逻辑状态**也当作计算结果。
