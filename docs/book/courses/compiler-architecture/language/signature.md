---
title: torch.export 的图签名与参数绑定
description: 从只接收 x 的模块，恢复一份需要权重、偏置和输入的扁平图。
keywords: torch.export、ExportedProgram、graph_signature、参数提升、缓冲区、call_spec
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Bind from './Bind.vue'
</script>

# torch.export 的图签名与参数绑定

拿到一份导出模型，打算把它交给自己的编译器。原来调用模型的同事只写 `model(x)`。打开导出图，函数第一行却是

```python
def forward(self, p_weight, b_bias, x):
```

权重和偏置什么时候成了用户要提供的实参？要回答这个问题，需要区分两个接口。使用模型的人面对一个带状态的对象，编译图的人希望知道计算读了哪些值。模型导入器要把**一次公开调用**翻译成**一次图调用**，并保留走回去的路。

## 同一块乘积，三种数据来源

这是本章在 PyTorch 2.7.1 CPU 上导出的模块主体。权重注册为 `Parameter`，关闭了梯度。偏置通过 `register_buffer` 注册为持久缓冲区。两者都随模块保存。`x` 是这次调用才传进来的输入。

```python
def forward(self, x):
    c = torch.mm(x, self.weight)
    y = torch.relu(c + self.bias)
    return c, y
```

导出时令权重为 $3\times2$，偏置长度为 2。每次送入一个 $2\times3$ 矩阵。以下量在这一批数据上恰好都可以精确表示。

$$
X=\begin{bmatrix}1&-2&3\\4&0&-1\end{bmatrix},\quad
W=\begin{bmatrix}2&0\\1&5\\1&-2\end{bmatrix},\quad
b=[1,2].
$$

`torch.export.export(model, (x,), strict=True)` 返回一个 `ExportedProgram`，下文记作 `ep`。查看 `ep.graph_module.code`，去掉释放局部引用的语句，计算部分只剩

```python
mm = torch.ops.aten.mm.default(x, p_weight)
add = torch.ops.aten.add.Tensor(mm, b_bias)
relu = torch.ops.aten.relu.default(add)
return (mm, relu)
```

模块里的两次属性读取在图里已经变成读形参。把原来藏在对象中的数据变成函数的显式参数，通常称为**提升**。现在给同一图函数换一份状态很方便。代价是需要有人记住每个形参从哪里取值。

## 沿签名恢复第一次调用

先读 `ep.call_spec.in_spec`。这次记录的是一个二元结构，第一项是只含一个张量叶子的实参元组，第二项是空的关键字字典。于是可以从一次 `model(x)` 收到一片用户数据。接着按 `ep.graph_signature.input_specs` 的顺序准备图实参。

| 图形参 | 种类 | 从哪里取得 |
|---|---|---|
| `p_weight` | `PARAMETER` | `ep.state_dict["weight"]` |
| `b_bias` | `BUFFER` | `ep.state_dict["bias"]` |
| `x` | `USER_INPUT` | 展平后第 0 个用户张量 |

`p_weight` 是这份图中的名字，`weight` 才是记录在签名 `target` 中的状态键。名字里恰好有前缀 `p_`，把它去掉来猜状态键就不可靠了。换成顺序容器内部的线性层，键可能是 `0.weight`。若有非持久缓冲区、常量或嵌套实参，也得按对应的签名和存放位置处理。

<Bind />

手算 $C_{0,1}$ 得 $1\times0+(-2)\times5+3\times(-2)=-16$。第二列偏置是 2，加完仍为负，因此 `relu` 在这个位置交付 0。两个结果都是 $2\times2$。从原始形参到返回位置的每一步，都可以在[导出记录](../../../../../examples/compiler-architecture/representations/results/exports.txt)中核对。

## 绑定决定代码的使用寿命

图把权重列为形参，后端仍可以选择把某一版权重编进去。例如设备的专用指令要求权重先排好次序，构建时就能预先处理。这个决定会改变外层责任。若用户后来换了权重，只要入口还声称使用当前状态，旧的内嵌常量就不能继续使用。第 1 章的[参数版本问题](../boundaries/binding.md)由此落在一份具体的签名上。

读 [PyTorch 的导出接口](https://docs.pytorch.org/docs/2.7/export.html)时也可以亲自选择观察点。调 `ep.module()(x)`，得到重新装配过状态和调用协议的模块行为。看 `ep.graph_module`，遇到的是内部扁平入口。比较两次执行时若只给后一种入口传一个 `x`，连第一次运算都还没有开始。
