---
description: 推导物理偏移和连续段，辨别直接读写、打包和目标端重排的代价及兼容条件。
keywords: 内存布局、物理块、连续段、NIXL、vLLM
updated: 2026-12-31
pageClass: compact-tables ep-values
---

<script setup>
import PageStride from "./PageStride.vue"
</script>

# 页长相同，为什么还要重排键和值

挑出第一层的头 0、1，把两端页长都设成 8。只看一个满页。D 需要的不是稀疏的几行，源页里这两个头也都完整。那么一次复制多少字节合适？

## 一次连续读写必须同时满足两端的步长

把同一个头的 128 个 FP32 分量看成一个向量，长度 512 字节。先忽略页基址。P 的本地排列由外向内为 **键或值、头、位置、分量**，有四个本地头。令 $k=0$ 表示键，$k=1$ 表示值，$h$ 是本地头号，$t$ 是页内位置。向量偏移为

$$
x=(4k+h)8+t
$$

D 只保留两个头，把位置放在最外面。按 **位置、键或值、头、分量** 排列时，向量偏移为

$$
y=(2t+k)2+h
$$

源端头 0 的键在前两个位置的偏移是 0、1，目标端却是 0、4。连续读取这两个向量，再从目的偏移 0 开始连续写入，第二个向量会覆盖位置 0 的头 1。

<PageStride />

基址要从两份独立的页表取得。逻辑页 0 可以在 P 的物理块 3、D 的物理块 8，页表解决了起点。用上式乘以 512 得到页内字节偏移，才能找到下一个向量。量化格式另有比例或填充区时，还得把这些数组分别纳入。

## 从连续段推到三种实现选择

[程序](../../../../../examples/distributed-inference/transfer/tiles.py)让两端的物理块都按逻辑页逆序分配。它在同一交集内部，按源端次序遍历向量，仅当两个偏移都增加 1 且层不变时延长当前段。各层单独分配，跨片不合并。页长都为 8 时，全模型有 64 片。

- 保持上面的目的排列，没有两个相邻的源向量能在各自片内合并，得到 12,096 段。
- D 也按键值、头、位置排列，目标有两个头。前三个满页中，每层每对头的两个键头可合成 16 个向量，两个值头也能合成一段。最后一页每头只有三个有效位置，不能越过填充，键值各两段。合计 $28\times4\times(3\times2+4)=1120$ 段。

这是指定遍历方法的分段数。一个批量传输接口可以提交很多段，网卡如何拆包还会再变。若每段都有可观的描述和处理成本，直接提交许多小段、源端先打包、目标端先接收再置换，可能先后成为合理方案。后两种要为临时数组和额外读写留空间。源端若直接发出整页再由 D 筛选，还可能把本应给其他目标的头也发一遍。

## vLLM 的 NIXL 连接器检查哪些分块和布局条件

vLLM 0.36.0 的 [NIXL 推送检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/distributed/kv_transfer/kv_connector/v1/nixl/validation.py#L62-L75)比较一对值。即使逻辑页都容纳 16 个位置，16 个位置一个物理块与 8 个位置两个物理块仍过不了这项检查。

再看同一文件的[布局分支](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/distributed/kv_transfer/kv_connector/v1/nixl/validation.py#L206-L241)。多头布局不同时，特定条件下允许远端 `LBHNC` 到本地 `LBNHC` 的额外置换，需要显式启用，还有限制。这里的字母描述该实现的轴顺序，不能把上面的手算布局直接代入这个开关。

还可以直接审查前页的配置。假定 D 向 P 拉取。P 有两个流水级，[接收工作者](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L2108-L2112)会调用[远端流水检查](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/distributed/kv_transfer/kv_connector/v1/nixl/validation.py#L78-L107)。这里要求消费端的流水并行度为 1，D 有四级，光改页长就不够。

即使另设两端都无流水并行、每页只有一个物理块，拉取时仍要检查[块大小之比](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/distributed/kv_transfer/kv_connector/utils.py#L896-L902)。本地 6 不能被远端 8 整除，仍不满足这一条件。

于是前页的 112 片给出了一份数学上完整的传输清单，也给出了一套该版本无法照单执行的配置。要让它落地，可以重新规划并行度和页长，或者在传输接口之外明确实现一次格式转换与重新分发。
