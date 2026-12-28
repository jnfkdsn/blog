---
description: 在一份 TensorRT 引擎里建立两段重叠的行数范围，观察建造、选择配置、推导形状与绑定地址的实际顺序。
keywords: TensorRT、动态形状、optimization profile、执行上下文、IPluginV3
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import ShapeProfiles from './ShapeProfiles.vue'
</script>

# TensorRT 动态形状、优化配置与执行上下文

同一组输入有七行。一个实现为四行调优，另一个为八行调优，两者都能接收七行。执行器可以选其中一个直接计算七行。这里的“四”和“八”与前面章节中要求实际补到相应行数的 CUDA Graph 桶有不同的含义。

## 动态维、合法区间和调优点

[建造程序](../../../../../examples/inference-optimization/deploy/engine_plan.py)在 TensorRT 10.13.3.9 里直接用网络定义接口重建同一投影。两个输入都是 FP32。行数先写作 `-1`，给两个动态维取相同的名字 `rows`。常量权重、矩阵乘法和加法都使用原生层，关闭 TF32。

构建时为网络添加两套优化配置（optimization profile）。每一套都为两个输入给出完整形状。下表省略不变的列数。

| 配置 | MIN | OPT | MAX |
|---|---:|---:|---:|
| 0 | 2 | 4 | 8 |
| 1 | 6 | 8 | 12 |

MIN 和 MAX 限定配置承诺的范围，OPT 指定建造器重点调优的形状。建造器要在给定的工作空间等约束下为层选择实现。有些实现只适用于固定形状，放宽范围会改变可选集合。定义两套配置给了建造器分别选择的机会，也给调用者留下了交集里的选择。详见 [TensorRT 动态形状](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-dynamic-shapes.html)。

<ShapeProfiles />

两个配置里的 $n=7$ 都是合法点。两个输入分别满足各自的区间，也仍需满足同名维度相等、各层计算合法等网络约束。切换配置不会替请求增添三行，也不会替它删除一行。

## 同一份引擎可以有不同的运行状态

建造器把网络编成序列化的 plan。运行时反序列化得到 engine，知道可以执行哪些计算。**执行上下文**保存某次使用引擎所需的可变信息，包括选中的配置、具体形状和输入输出地址。查询引擎时，输出形状仍是 `[-1,1024]`。本次加载文件后创建一个上下文，依次试两套配置。

```python
ctx.set_optimization_profile_async(i, stream.cuda_stream)
ctx.set_input_shape("x", (n, 2048))
ctx.set_input_shape("b", (n, 1024))
assert ctx.infer_shapes() == []
shape = ctx.get_tensor_shape("y")
y = x.new_empty(tuple(shape))
for name, t in (("x", x), ("b", b), ("y", y)):
    ctx.set_tensor_address(name, t.data_ptr())
ctx.execute_async_v3(stream.cuda_stream)
```

这里略去了返回值检查，完整程序逐项检查。配置切换和执行排在同一条 CUDA 流上。换配置后重新设置输入形状。`infer_shapes()` 的空列表说明形状推断所需的信息已经提供。本例输出行数只依赖输入形状，可以立即分配。若输出长度取决于数据，例如只返回超过阈值的候选，就需要另一套容量或输出分配策略。

异步提交返回时设备可能还在读写，地址和上下文必须保持可用。要重叠执行两批，通常为各条在途路径准备独立上下文并核对版本对配置共享的限制，同时安排工作区与输出寿命。[第 17 章的完成事件](../inflight/fences.md)在这里仍有用。

## 两条路径都能运行七行，能否断定该选哪一条

[实际运行记录](../../../../../examples/inference-optimization/results/deploy/trt/context.json)中，两套配置给出的都是 `[7,1024]`，与同输入 FP32 参照的最大分数差均约为 $3.81\times10^{-6}$，最高分编号相同。给配置 1 传 13 行，给配置 0 传 1 行，`set_input_shape` 都返回假，程序没有继续提交。

本次[建造](../../../../../examples/inference-optimization/results/deploy/trt/plan.json)耗时 4.32 s，反序列化约 12.55 ms，创建上下文约 4.16 ms。两套配置先后各运行了一次七行输入。程序在设置配置、形状和地址之后同步，再开始计时，因此这两次没有覆盖完整的配置切换。即使第二次稍快，也可能受库已经就绪或计时抖动影响。若七行是高频形状，应分别测连续使用同一配置和从相邻批次切过来的代价，按实际转移频率选择。这里两个引擎实验的构建和加载计时边界也不同，不能拿它与上一节做速度排名。

## 自定义算子进入 plan 后仍然有外部依赖

如果把逐行偏置换成依赖请求词典的专用候选筛选，网络里可能没有现成层。可以把筛选留给外部调用者，或者实现 [IPluginV3 插件](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/plugins-cpp.html)。后一条路径把更多工作纳入引擎，也需要给建造器和运行时更多信息。

例如筛选结果固定为每行 $k$ 个编号。建造时插件要能表达输出形状、数据类型与支持的格式组合，并说明工作空间需求。运行时收到具体描述、地址和流，在允许的资源内完成计算。请求词典若逐批改变，应明确作为运行时输入或有寿命约束的资源，不能把某次捕获的裸地址当作可分发的权重。

反序列化时还要找到匹配插件名、版本和命名空间的创建器，恢复构建时保存的字段。部署清单因此要包含相容实现或相应的打包、注册安排。这次投影只测了原生层。能加载这份 plan 没有检验插件缺失、版本替换或并发使用的行为。
