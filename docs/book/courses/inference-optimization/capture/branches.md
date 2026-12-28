---
description: 比较捕获标量、逐元素选择和结构化条件，说明整图要求为什么会在不同位置失败。
keywords: fullgraph、capture_scalar_outputs、数据依赖控制流、torch.where、torch.cond、高阶算子、停止条件
updated: 2026-12-28
pageClass: compact-tables
---

# 数据相关分支怎样进入一张图

假设这次要求停止判断只能向后端交付一张顶层图。给 `torch.compile` 设置 `fullgraph=True`，保留上一节的 Python `if`，会发生什么？

## 取出整数与决定分支是两步

[同一份程序](../../../../../examples/inference-optimization/capture/branch.py)分别开关标量捕获。为避免配置随环境变化，两次都显式设置。下面是本次运行的结果。

| 标量捕获 | 遇到的障碍 | 这次交付给后端的图 |
|---|---|---:|
| 关闭 | `item()` 无法被当前配置捕获 | 0 |
| 打开 | 无法在捕获时确定 `Eq(u0, 11)` 的真假 | 0 |

第二次已经前进了一步。允许标量进入图时，编译器可以用符号 `u0` 表示将来取得的整数，记录 `u0 == 11` 也是可行的。可 Python `if` 要求解释器此刻就选定一段字节码。分数张量的形状和步长不能告诉它今天的最大分量在哪个位置。

把第二次的整图要求放宽，在[收到的第一段 FX](../../../../../examples/inference-optimization/results/capture/branch-cpu.json)里能直接看见这条边界已经后移。

```python
token = scores.argmax(-1)
new = count + 1
item = token.item()
eq = item == 11
return (eq, token, new)
```

上节交出的是 `(token, new)`，这次连比较结果也交了出来。接下来仍需根据它选择路径。能用一个值做图内运算，和能用它指挥跟踪器跳转，是两个不同的问题。

## 两个结果都能算时，用张量选择

停止判断需要的第三个返回值可以写成

```python
limit = torch.where(token == 11, torch.zeros_like(new), new + 1)
```

`where` 接受条件张量和两个候选值。Python 在调用函数前要先算出参数，所以这份图中有 `zeros_like`、加法和最后的选择。两个候选只做很短的计算，形状、类型一致，也没有写入外部状态，算出两份再选一份是可行的。条件和计数若各有一行对应一条请求，还能分别为每条请求作选择。

若两个参数换成“向 A 的缓存追加一个词元”和“释放 A 的缓存”，结果选择就太晚了。两个函数可能都已经执行了写入。即便两边都是读操作，若一个分支要访问仅在条件成立时才存在的下标，提前求值也可能越界。

## 希望保留两条路径时，把分支作为图的一部分

下面是[结构化条件算子](https://docs.pytorch.org/docs/2.9/generated/torch.cond.html)的写法。

```python
def stop(new):
    return torch.zeros_like(new)

def more(new):
    return new + 1

limit = torch.cond(token == 11, stop, more, (new,))
```

这里把函数本身交给 `cond`。捕获阶段需要理解两条路径，执行语义只要求根据这个标量条件取得被选分支的结果。此次顶层 FX 里可以看见

```python
yes = self.cond_true_0
no = self.cond_false_0
cond = torch.ops.higher_order.cond(eq, yes, no, (new,))
limit = cond[0]
```

这也是一种高阶算子，它的参数包括两段程序。展开 `cond_true_0` 和 `cond_false_0` 可以分别读到停止与继续计算。一次后端交付包含一张顶层图和两个分支图。统计图的数量时，至少要说明数的是顶层交付次数还是连嵌套图也一起数。

在这里，两个分支接收同样的输入，返回形状和类型一致的新张量，都不改输入或外部状态。PyTorch 2.9 的 `cond` 仍是原型功能，不能直接把含分配、释放和 Python 容器更新的调度器塞进这两个函数。另一个限制来自语义。一个标量谓词只能为这次调用选择一条路径。一个批次里有的请求停止、有的继续时，全批一次二选一无法表达每行不同的决定。

## 推理服务应该把哪部分留在图外

如果设备只需产生下一轮的候选编号和停止掩码，可以把选择、计数更新放在张量程序里，由主机在真正需要调度时读出结果。若下一步是向客户端提交最后一段文字或把页还给另一条请求，执行器仍需在正确的时刻取得决定，并满足[最后一次读取的约束](../entry/path.md)。

[`fullgraph=True`](https://docs.pytorch.org/docs/2.9/compile/programming_model.fullgraph_true.html)检验当前入口能否在给定条件下完整捕获。是否发生数据回传、哪个线程决定走哪一支，要看交付后的执行程序。这在 `cond` 上尤其容易判断错。
