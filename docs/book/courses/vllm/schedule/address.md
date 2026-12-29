---
description: 用同批的两条请求查到各自的物理页，核对 GPU 回读的 slot mapping，再由层规格推到页池容量。
keywords: PagedAttention、block table、slot mapping、KVCacheSpec、AttentionSpec、物理块、逻辑块
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Address from './Address.vue'
</script>

# 从逻辑位置到 KV 写入槽，块表怎样参与寻址

把一条请求的全部历史存成连续数组，位置 $i$ 的键和值可以直接按 $i$ 取。困难在追加。给每个请求都留足最大上下文会浪费空间，只按当前长度分配，下一次延长时又可能要搬走整段历史。分页把连续的要求缩小到块内，跨块时再查一次表。

[PagedAttention 论文](https://arxiv.org/abs/2309.06180)第 4 节用一张块表连接两种编号。在调度器里，**逻辑块号**表示这段历史在请求中的次序，**物理页号**表示这一块被分到缓存池的哪一页。源码对二者都可能使用 block 一词。下文用“页”称呼实际分配的单位。这里谈的是引擎在缓存张量内的划分，与操作系统的虚拟内存页无关。

## 相同的逻辑位置怎样落到不同的物理页

[这份记录](../../../../../examples/vllm/results/schedule/share.txt)里，X 已经算完 33 项提示，接下来要处理第一个输出。新来的 Y 有 35 项提示，与 X 的前 32 项完全相同。两者可以共用前两页。位置 32 起，提示内容就不同了。分歧恰好在整页边界，两个请求各自新写一页。这里不需要复制一张只写了一半的共享页。

第二轮的两张块表如下。每页容纳 16 个位置。

| 逻辑块号 | 覆盖的逻辑位置 | X 的物理页 | Y 的物理页 |
|---|---|---:|---:|
| 0 | 0–15 | 1 | 1 |
| 1 | 16–31 | 2 | 2 |
| 2 | 32–47 | 3 | 4 |

X 的位置 33 是刚选出的 279，Y 的位置 33 是提示里已有的 1002。它们的块内偏移都是 1。仅凭位置无法找到对应的历史，还须先选对请求的块表。

<Address />

## 注意力读取块表，新增 K/V 使用写入槽

把这张表记为 $T_r$，下标 $r$ 标明请求。页长为 $b$，位置 $i$ 唯一地写成 $i=jb+k$，其中 $0\le k<b$。因此这一位置对应的槽号为

$$
s(r,i)=b\,T_r[j]+k.
$$

这套公式用于单卡、单组、每页正好容纳 $b$ 个连续位置的情形。第一个乘法把页号换算成该页起始槽，再加上块内偏移。在 X 中得到 $3\times16+1=49$，在 Y 中得到 $4\times16+1=65$。

沿 [`prepare_attn`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1752-L1772) 可以看到两份相关的产物。

- [批内块表](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/block_table.py#L304-L344)按这次执行的请求顺序收集。注意力要读取整段可见历史，旧位置虽然没有出现在本轮输入中，仍然能通过表项找到。表中记录页号。某条查询能看到哪些位置，还取决于有效长度和因果边界。
- [写入槽数组](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/block_table.py#L388-L427)按本次输入行排列。GPU 程序从请求状态找到对应的表，读取位置、算出逻辑块和偏移，最后得到槽号。X 输入位置 33，Y 输入位置 32、33、34。因此应得到 `[49,64,65,66]`。`inputs.slots` 回读值与此一致。

这里的槽是位置编号。要从它走到某一层某个头的字节地址，还需要缓存张量的布局和步幅。单独一个槽号也不能标识拥有它的请求。等 X 结束、页 3 的引用降为零，槽 49 就可以交给别的请求。

## 一张块表为何能在多层使用

vLLM 以[层的缓存规格](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/kv_cache_interface.py#L593-L614)描述需要保存的状态。本例各层的全注意力共用一组逻辑位置，位置 33 在每一层使用相同的页号和偏移，各层写入各自的 K/V。共用编号不意味着共用数值。

[按内容大小](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/kv_cache_interface.py#L647-L652)计算，每个 KV 头在一个位置有 128 个键分量和 128 个值分量，BF16 每项 2 字节。每层有 8 个 KV 头，每页 16 项，单层占 $16\times8\times256\times2$ 字节，即 64 KiB。28 层共 1.75 MiB。遇到特殊打包、量化或[页大小补齐](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/kv_cache_interface.py#L242-L253)，应按生效的规格重新计算。

本专题把[前一专题的 96 MiB](../entry/blocks.md)缩到 32 MiB。总共装下 18 页，编号 0 留给空块，还能分配 17 页。启动时可见的 288 是 $18\times16$ 的总量。现在若 X、Y 都在执行，六个逻辑块只占四页，池中还有 13 页。接下来要解释的是，Y 结束后这四页中的哪些能立即分给别人。
