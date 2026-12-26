---
description: 把模型的查询和历史装入旧版 SM90a 内核，沿入口断言追到模板，恢复折叠后每行的因果边界。
keywords: FlashMLA、MLA、SM90a、头分组、分页、因果掩码
updated: 2026-12-27
pageClass: compact-tables
---

# FlashMLA 稠密解码的缓存布局与查询头重排

[上章](./absorb.md)把每个头的内容查询变到了潜向量空间。于是有了一种特殊的注意力。所有头拿自己的 576 维查询去读**同一张表**。每行前 512 个数既要和查询做内积，又要被当成值使用。最后 64 个数参与打分就完成了任务。

这正是早期 FlashMLA 稠密解码擅长的形状。沿 [`ba89a34` 的 Python 接口](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/flash_mla/flash_mla_interface.py#L53-L112)往下读，可以看见模型怎样利用这种共享。后来的 [`98cea92`](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md) 改掉了支持范围和缓存格式，本文的调用和形状只属于前一个版本。

## 模型需要先准备好哪些行

以一条请求、两个新增位置、64 个查询头、一个共享 KV 头为例。把已经吸收键投影的查询、旋转后的位置分量和缓存交给算子。

```text
q             [1, 2, 64, 576]      每头的内容查询 512，位置查询 64
k_cache       [物理页数, 64, 1, 576]
block_table   [1, 页表容量]         逻辑页 → 物理页
cache_seqlens [1]                  包括这两个新位置的有效长度
```

`q` 与 `k_cache` 可用同类型的 BF16，半精度 FP16 分支还受编译开关控制。页表和长度用 int32。调用前，写缓存的程序要把两个新位置的潜向量和旋转后的位置键放到正确的物理行。这个接口没有另一个“待追加的 K、V”输入，不能期待它根据查询推回历史。

设有效长度 129，页表为 `[3, 0, 5]`。位置 127 查逻辑页 1，读物理页 0 的第 63 行。位置 128 则读物理页 5 的第 0 行。以无页间空隙的 BF16 为例，每页是 $64\times576\times2=73{,}728$ 字节。位置 128 的首字节距离池首 $5\times73{,}728$ 字节，偏移 1,024 字节才到该行的位置键。最后一页还有 63 行物理空间，都不属于这个前缀。

下面是按旧接口写出的调用顺序。`alpha` 取模型给定的比例，特别要避开接口按 576 维算出的默认值。

```python
meta, unused = get_mla_metadata()
latent, lse = flash_mla_with_kvcache(
    q, k_cache, block_table, cache_seqlens, 512,
    meta, unused, softmax_scale=alpha, causal=True)
```

`latent` 的形状是 `[1,2,64,512]`，还要分别乘各头的值恢复矩阵。`lse` 的顺序是 `[1,64,2]`。若要和逐行参考对照，别把这里的头轴和序列轴看反。

## 将查询头折到行轴，保留每一行的时间

一次单词元解码只有一行查询。若把每个头都分给一个独立的矩阵乘法，每次 $QK^\top$ 的左边只有一行，右边还要被许多头读取。只要这些头共享键，就可以把左边摞高。

设查询头数 $H_q$，KV 头数 $H_k$，每组 $g=H_q/H_k$。源码[先拆出组，再交换轴](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/dense_decode.cpp#L67-L83)。

```text
[B, s, Hk, g, D] → [B, s, g, Hk, D] → [B, s·g, Hk, D]
```

对单个 KV 头，新增行 $i$ 的组内头 $a$ 对应折叠行 $u=ig+a$。64 个头共享一个 KV 头时，两步追加正好形成两块各 64 行的矩阵。一个块可以让一页历史同时服务于 64 行。若 $g=16$，一块甚至可能包含四个时间位置。

折叠改变了行号，不能改变因果关系。原来的第 $i$ 行只能看见前 $L-s+i+1$ 项。内核用[整数除法恢复所属位置](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L947-L957)，因此第 $u$ 行的右边界为

$$
j < L-s+1+\left\lfloor u/g\right\rfloor .
$$

对刚才的 129 项，行 0 和 63 最远都能看到位置 127，从行 64 起才能看到 128。若直接对折叠矩阵画一个普通下三角，属于同一时间的两个头会获得不同历史。源码还利用了边界的单调性。先按块中最后一行缩短归约的页范围，再对边界页里的每一行应用各自的限制。缩短后的范围甚至可能为空。届时还有没有实际搬运，要看[内核怎样启动流水](./reduce.md#对某些查询-分到的最后一页可能全不可见)。

## 支持的宽度要一路查到启动点

这一版有两处容易读错的地方。可以沿着一个假想输入做静态检查。

1. [C++ 入口](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/dense_decode.cpp#L23-L67)先要求 SM90a，页长 64，KV 头数整除查询头数。它允许 QK 宽 576 或 512。值宽检查的表达式写的是 512，紧随其后的报错文字却写成了 576。
2. [实际分派](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/dense_decode.cpp#L172-L184)按 BF16 或 FP16 实例化同一类稠密内核。即使入口接受 512 维的 QK，也得接着看[启动前的断言](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L1275-L1281)。
3. [`Config`](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/config.h)把键宽固定为 576，值宽为 512。这里的 [`FLASH_ASSERT`](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/utils.h)失败会终止进程。用 QK 宽 512 的输入试探，不能靠 Python 捕获普通异常来回退。

[离线检查](../../../../../examples/inference-kernels/history/plan.py)的 `dense_gate` 将两层形状判断分开，输入 `qk=512` 会停在 `kernel Config`。它只覆盖本章讨论的条件，真实调用还要查设备、步长、数据类型、编译选项和内存有效性。本机 SM89 没有运行这条 SM90a 前向。下一节会单独取出不含矩阵指令的那部分代码，检查它到底把哪些页交给了哪些块。
