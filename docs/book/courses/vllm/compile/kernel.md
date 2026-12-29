---
description: 从生成代码定位 CUDA 实现，推导一个 warp 的数据交换、启动网格和可消除的中间读写。
keywords: vLLM、fusedQKNormRopeKernel、warp、Inductor
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import WarpPair from './WarpPair.vue'
</script>

# QK Norm 与 RoPE 融合内核如何分配 CUDA 线程

打开[首段生成代码](../../../../../examples/vllm/results/compile/generated.txt)。词嵌入与第一层输入归一化交给一个 Triton 内核，联合投影调用 `extern_kernels.mm`，接着出现

```python
torch.ops._C.fused_qk_norm_rope.default(
    buf3, 16, 8, 8, 128, 1e-6, arg5_1, arg6_1, arg9_1, True, arg7_1, -1)
```

这是 Inductor 编排的外部调用。要找线程在算什么，顺着[名字绑定](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/torch_bindings.cpp#L922-L928)读到 CUDA 实现。末尾的 `-1` 让[启动逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/fused_qknorm_rope_kernel.cu#L886-L916)自行决定一个 warp 做几个头。这里的参数与先前 `reshape` 推导维数的 `-1` 没有联系。

## 从一行 4096 个数到 24 个 warp

本机是 SM 8.9，自动选择使用基础路径，一个 warp 处理一个位置上的一个头。V 不参加，因而一行共 $16+8=24$ 份工作。[启动配置](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/fused_qknorm_rope_kernel.cu#L638-L672)为每个线程块安排 256 个线程，恰好 8 个 warp。$T$ 行需要 $\lceil24T/8\rceil=3T$ 个块。首批按 64 行重放，这个内核就启动 192 个块，哪怕只有 33 行最终有用。

对全局 warp 编号 $w$，行是 $\lfloor w/24\rfloor$，余数 $h=w\bmod24$ 在前 16 个位置表示 Q，接着 8 个表示 K。落在 K 区时 $h$ 已经包含前面 16 个头的偏移。每个线程负责连续四个数。[地址推导](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/fused_qknorm_rope_kernel.cu#L147-L198)可以写成 $4096t+128h+4\ell$，其中 $\ell$ 为线程在 warp 内的编号。

<WarpPair />

## 平方和需要整个 warp，旋转只需要一个伙伴

每个线程先把四个输入转换到浮点寄存器，累加局部平方和。[warp 归约](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/fused_qknorm_rope_kernel.cu#L205-L238)让所有线程拿到同一个头的平方和。结合逆平方根和权重，每个线程便能得到自己四个坐标的归一化结果。

现在考虑 lane 2。它负责坐标 8–11，而 NeoX 旋转需要 72–75。这四个数正好由 lane 18 持有。头宽和旋转范围都是 128，间隔为 $64/4=16$ 个线程。[交换代码](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/csrc/fused_qknorm_rope_kernel.cu#L274-L306)用 `__shfl_sync` 从另一半取数。前半线程把对方的值取负，再与自己的值分别乘正弦和余弦相加。后半线程用正号。两边用的是同一对角度参数。

这条路径在浮点寄存器里接着旋转。原来写出 BF16 归一化结果的舍入位置消失了。即便归约顺序完全一样，旋转输入的低位也可能不同。

## 计算省掉的字节，再看实际调用

未融合程序的 `triton_red_fused_1` 已经在一次启动中处理了 Q、K 的归一化。随后 `rotary_embedding_out` 从两块中间缓冲取数。仅考虑这次中间张量的写与读，每行有 $2048+1024=3072$ 个元素。每个 BF16 元素两字节，访问两次。每层 64 行对应

$$
\begin{aligned}
 & 64\times3072\times2\times2\\
 &=786432\ \text{字节}\\
 &=768\ \text{KiB}.
\end{aligned}
$$

28 层累计是 21 MiB。这些是按程序统计的访问，缓存可能已经吸收部分流量。融合仍需读取原始投影、权重和角度表，写回结果。下一步注意力调用收到的 Q、K 行步长也变了。不能把 21 MiB 除以显存带宽直接当作加速量。

在[单独跟踪的首批](../../../../../examples/vllm/results/compile/timeline.json)中，GPU 活动条目从 368 降为 340，差 28，符合每层由两次启动合为一次的预期。条目中还包含复制，不能把总数叫作模型内核数。两份记录的 `cudaGraphLaunch` 却同为 29 次。被替换的工作位于每个区间内部，重放入口保持原样。[下一篇把这些变化带回分数、缓存和耗时](./cross.md)。
