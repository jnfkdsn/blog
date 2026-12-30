---
description: 推导请求位置、视觉特征行和批内目标行的对应关系，用实际编码输出检验切片。
keywords: vLLM、分块预填充、视觉特征、EncoderRunner、输入嵌入
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import MediaSlice from './MediaSlice.vue'
</script>

# 分块预填充怎样取出图片的后半段特征

第一批输入结束在位置 575，第二批从 576 开始。现在有一张已经算好的 `[64,1024]` 视觉特征表。语言模型第二批的第 0 行，恰好应该取表中第 32 行。

这两个行号很容易混淆。若第二批仍从表首取 32 行，输入和输出形状、占位数量、请求进度都正确，模型却会看到两次图片的上半部分。

## 用两个区间求同一个交集

令图片在请求中占据 $[a,b)$，本轮请求段覆盖 $[p,p+n)$。两段重叠的起点和终点为

$$
\begin{aligned}
u&=\max(a,p),\\
v&=\min(b,p+n).
\end{aligned}
$$

若 $u\geq v$，不取特征。否则，把这一段分别写成源和目的坐标。本例占位行与视觉行一一对应。

- 在图片输出表中，从 $u-a$ 读到 $v-a$ 之前。
- 在本条请求的当前段中，从 $u-p$ 写到 $v-p$ 之前。
- 若这条请求在整批中从第 $s$ 行开始，两个写入端点还要加上 $s$。

<MediaSlice />

代入第二批的 $a=544,\ p=576$，源范围是 $[32,64)$，目标是 $[0,32)$。在整批行号与请求内行号之间来回换算的方法，与[池化取末行](./cursor.md)完全相通。区别在于这里还要跟踪图片自己的起点。

## 设备上怎样把两类输入拼起来

[模型状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_states/default.py#L156)先执行本轮被调度的视觉输入。执行端可以[按模态合批](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/mm/encoder_runner.py#L185)，返回前再恢复原有的媒体次序。后面的代码才会从结果表里取这一轮需要的部分。

[收集函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/mm/encoder_runner.py#L242)查看每条请求已经计算的长度和本轮行数，找到相交的媒体。它返回有序的特征切片和一张覆盖真实输入行的布尔掩码。形成 `inputs_embeds` 时，普通位置保留词嵌入，掩码为真的位置按顺序填入多模态向量。图执行额外填充的行不应参与这一步。

若模型在一个占位区间中还插入了不需要替换的标记，区间长度和特征数会不同。此时必须依照占位描述里的有效位置选择特征，不能照抄上面的一对一减法。

## 检查切片，不能只数掩码

[采集程序](../../../../../examples/vllm/extensions/vision.py)在编码器返回时独立保留完整特征。每次合并后先按请求位置计算预期掩码，再取出实际进入语言模型的向量，与完整表的相应行逐元素比较。首次执行的两段摘要分别以 `f74e8d6e` 和 `82a0ef9c` 开头。后来换一个后缀，从 576 处恢复，[记录](../../../../../examples/vllm/results/extensions/vision.json)里只剩下第二个摘要。

两段摘要的用途是方便离线识别切片。真正能发现“重复取前半段”这个错误的，是在运行时拿**另一条索引推导**和编码器的原始输出作比较。
