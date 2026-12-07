---
excludeFromSidebar: true
search: false
prev: false
next: false
order: 2
title: Pre-grad 与高层算子改写
updated: 2026-11-28
---

# Pre-grad 与高层算子改写

> **旧版归档 · 2026-11-28**：保留原讲解和实验依据。现行章节安排见[专题首页](../index.md)，范围与待补机制见[覆盖规划](../coverage.md)。

Dynamo 捕获一段模型后，图里还能看到“卷积的输出接到了 BatchNorm”这样的关系。再往后，求导、函数式化和算子分解都可能改变这段图的形状。Inductor 把一部分改写安排在这些工作之前，这个阶段叫 **pre-grad**。它接收一张 FX 图，利用还能辨认的算子关系重写计算，再把 FX 图交给 AOT。

## 1. 在 FX 图上替换一段计算

一个 FX 节点记录调用目标和参数，使用这个结果的其他节点出现在它的 `users` 里。图改写可以先找到 BatchNorm，沿第一个输入回到卷积，再查看卷积结果还流向哪里。判断成立时，在图里插入能算出同一结果的新调用，把原来使用 BatchNorm 输出的地方接到新调用上。到这一步，编译器改变的是**以后要执行的计算**。

固定版本的 `run_pre_grad_passes` 先记录入口图，再调用 `pre_grad_passes`。后者按配置运行一组变换，其中有专门处理 Conv–BN 的规则。开启 `pre_grad_graphs` 日志看到的是进入这些变换之前的图。要确认某条规则是否改变了程序，可以直接比较应用这条规则前后的节点。[入口与记录位置](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/compile_fx.py#L2836) · [Pass 的组织与调用](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/pre_grad.py#L336)

## 2. 把对特征图的归一化移到卷积参数上

以普通 Conv2d 的一个输出通道为例。卷积在每个空间位置产生 `z = W·x + b`。BatchNorm 使用已保存的均值和方差时，同一通道所有位置使用同一个系数 `s = γ / sqrt(var + ε)`。把这两个式子代到一起：

```text
y = s · (z − mean) + β
  = (s · W) · x + [s · (b − mean) + β]
```

因此用 `W′ = s · W`、`b′ = s · (b − mean) + β` 做一次卷积，就能直接得到归一化后的特征图。比如一个通道的 `s = 2`、`mean = 3`、`β = 1`，原卷积某个位置得到 7，原来的 BN 输出和改写后的卷积在这个位置都应得到 9。

这项改写省去了在整张卷积结果上单独做 BN 的工作，新增的缩放作用在卷积参数上。空间尺寸或 batch 越大，同一组参数会用于越多位置。这里研究的 `efficient_conv_bn_eval` 路径会用当前参数算出新的权重和偏置，再调用卷积。若参数也是运行时输入，这部分计算仍要执行。浮点运算顺序也发生了改变，结果用容差比较。[参数变换实现](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/efficient_conv_bn_eval.py#L24)

## 3. 为什么规则还要检查消费者

`bn.eval()` 且启用运行统计时，均值和方差可以从模块读取。若 BN 使用当前 batch 的统计量，求均值和方差就要先得到这批卷积结果，前面把 `s` 提到卷积之前的推导失去了前提。

还有一个容易漏掉的条件。把模型从 `return bn(z)` 改成 `return bn(z), z`，调用者既要归一化后的特征图，也要原始卷积结果。若只保留参数已缩放的卷积，第二个输出就丢了。这个版本的模块匹配规则会依次检查 BN 模式、生产者类型和 `len(conv_node.users)`，多消费者时保留原图。规则另受 `efficient_conv_bn_eval_fx_passes` 开关和 freezing 路径影响。[模块匹配与消费者判断](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/fx_passes/efficient_conv_bn_eval.py#L369) · [开关默认值](../../../../../../.sources/pytorch/5c4886908584029761b579af026dcfb627c84070/torch/_inductor/config.py#L337)

## 4. 实验：让同一条规则遇到两种图

在课程的 PyTorch 2.14.1 环境运行下面的 CPU 示例。`symbolic_trace` 保留 Conv 和 BN 的模块节点，随后直接调用 Inductor 已注册的这条 Pass，这样能看到究竟是哪次改写改变了图。

```python
import torch
from torch import nn
from torch.fx import symbolic_trace
from torch._inductor import config
from torch._inductor.fx_passes import efficient_conv_bn_eval  # 导入时注册模式
from torch._inductor.fx_passes.pre_grad import efficient_conv_bn_eval_pass

class Block(nn.Module):
    def __init__(self, keep_conv):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.keep_conv = keep_conv

    def forward(self, x):
        z = self.conv(x)
        y = self.bn(z)
        return (y, z) if self.keep_conv else y

x = torch.randn(2, 3, 8, 8)
with config.patch(efficient_conv_bn_eval_fx_passes=True, freezing=False), torch.no_grad():
    for keep in (False, True):
        model = Block(keep).eval()
        model.bn.running_mean.fill_(1.5)
        model.bn.weight.fill_(2.0)
        gm = symbolic_trace(model)
        efficient_conv_bn_eval_pass.apply(gm.graph)
        gm.graph.lint()
        gm.recompile()
        print(keep, gm.code)
        torch.testing.assert_close(gm(x), model(x), atol=1e-5, rtol=1e-4)
```

第一张图调用 `efficient_conv_bn_eval`，第二张图分别调用 `self.conv` 和 `self.bn`，并返回两个值。再把第一张图的 BN 单独切到 `train()`，预测哪些节点会留下。沿源码找出这次最先起作用的条件。

在完整编译流程中，pre-grad 把改写后的图交给 [AOT 与联合图划分](./aot_joint.md)。接下来的问题是，如果模型还要训练，前向要把哪些值留给反向？
