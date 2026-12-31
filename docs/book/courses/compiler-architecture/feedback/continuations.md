---
title: PyTorch 断图后的续执行与版本重选
description: 在一次 torch.compile 调用中改变宿主回调的返回值，沿守卫、FX 图和事件区分分段重编译与帧恢复。
keywords: PyTorch、Dynamo、断图、续执行、continuation、守卫失配、重编译、图分段
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import Resume from './Resume.vue'
</script>

# PyTorch 断图后的续执行与版本重选

<span id="断图后的续执行与版本重选"></span>

一条推理请求已经写出了一项外部记录。随后一个守卫失败，编译器又被调用。这个系统一定为前面的代码保存了完整的去优化信息吗？

回到[第 2 章的断图实验](../boundaries/capture.md)。这次让图外的宿主动作返回一个选择，专门观察程序已经在运行、后半部分却还没开始的时候，系统怎样换代码。

## 让宿主决定这一轮用哪个后处理

[完整程序](../../../../../examples/compiler-architecture/feedback/resume.py)中的 `x` 是一个整数标量张量。`choose` 读取它收到的数，顺序写进外部列表，再按当前请求返回字符串 A 或 B。

```python
@torch.compiler.disable
def choose(z):
    receipts.append(z.item())
    events.append(f"emit({receipts[-1]:g})")
    return route[0]

def score(x):
    k = 2 * x + 1
    rule = choose(k)
    return k + 10 if rule == "A" else k * 3 + 10
```

用 PyTorch 2.7.1 CPU、`dynamic=False`、`fullgraph=False`，给 `torch.compile` 安装一个记录型后端。每次收到新图就编号，每次实际调用交回的图函数也留下编号。这个后端直接执行 FX 图，足以看到分段与复用，没有生成专用设备内核。

先用 A 连续调用两次。前一段 G1 计算 $k$。宿主写出 $k$ 并返回 A，后一段 G2 计算 $k+10$。第二次输入从 0 变成 1，两份图都能再用。外部列表已经有了 1 和 3。

## 后处理目标改变时，哪段图需要重新编译 {#第三次请求在哪里停下}

把下一次目标改为 B。读[实际顺序](../../../../../examples/compiler-architecture/feedback/results/resume.txt)时要注意 `compile` 和 `call` 的区别。

```text
2 B   call G1 | emit(5) | compile G3 | call G3   => 25
3 B   call G1 | emit(7) | call G3                => 31
4 A   call G1 | emit(9) | call G2                => 19
```

<Resume />

[重编译诊断](../../../../../examples/compiler-architecture/feedback/results/guards.txt)把这次失败指向 `torch_dynamo_resume_in_score_at_18`，其中出现 `___stack0 == 'A'`。这是当前实现给续执行代码及其临时输入起的名字。结合这次调用传入的 B，以及 G3 中新出现的乘 3，可以把这个检查对应到回调的返回值。只凭一个内部槽号推不出它的来源。

再看 G3 的函数签名。它接收的是已经计算好的 `k`，先乘 3，再加 10。没有再次调用 G1，也没有再次执行 `choose`。第五次回到 A 又调用了 G2，足见某次没有选中它，并不意味着它已被删除。

## 请求已经开始，后续图的版本选定了吗 {#同一个时刻有两种-已经开始}

对于调用者，第三次 `score` 已经开始，外面也已经看到了 5。对于要执行的后半段程序，选择版本的时刻仍在入口。断图时编译器已经安排好让图外代码运行，再把需要的活跃值交给后续代码。这里 $k$ 和回调给出的选择足以决定余下的计算。

这与[第 28 章的两层帧](./engine.md)有实质差别。在那里，已进入的优化代码把调用者和被调用者合并了，继续位置和一些局部量已不再显式存在。它需要从优化表示恢复另一种执行方式所要求的状态。这里后半段还没运行，已有的分段接口足以接手。

可以把这几章遇到的失配放回各自的控制流中。

| 失配位置 | 尚待完成的工作 | 承接它的机制 |
|---|---|---|
| 张量制品入口 | 整份计划 | [在可用版本中重选](../versions/coverage.md) |
| 宿主回调之后，G2 之前 | 已有 $k$ 的后处理 | 续执行入口选择 G3 |
| 编译后的间接调用点 | 这个目标的一次调用 | [在本函数内走通用边](./promotion.md) |
| 内联后的专用循环内部 | 本次调用的剩余部分及其返回 | [恢复两层帧](./rebuild.md) |

若已有一部分设备任务提交，还要另查[第 26 章的完成关系](../targets/lifetime.md)。一个控制位置能说明宿主接下来执行什么，却不会使在途的写入自动消失。

设计新的编译接口时，可以先把一次执行中已经交给外界的东西圈出来，再指出谁拥有继续所需的值。两点都说清楚，才有依据决定一次未命中应当由哪一层接手。
