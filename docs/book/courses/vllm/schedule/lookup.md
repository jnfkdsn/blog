---
description: 把前缀存在、请求允许读取和下一项预测所需的隐藏行合并，推导查找上界和 32、33 项提示的不同结果。
keywords: get_computed_blocks、find_longest_cache_hit、prefix_cache_hit_limit、命中上限、整页对齐
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Limit from './Limit.vue'
</script>

# 整页命中为何仍要重算最后一块

缓存里已有提示的前 32 项，正好两页。原样重放 32 项，只命中 16 项。把提示延长一项，前 32 项反而全部命中。这个台阶来自两项独立约束，先来看第一项。

## 预测需要最后一个隐藏向量

假设要在 $n$ 项输入之后生成一个词元。词表投影需要位置 $n-1$ 的最终隐藏向量。缓存中的键和值足以让新位置读取历史，常规注意力缓存没有为每个旧位置另存最终隐藏向量或完整词表分数。用本课这条执行路径，至少要把最后一个位置再送入模型。

因此即使已经有覆盖 $n$ 项的页，最多也只能跳过前 $n-1$ 项。这个约束来自调用者所需的输出。假如系统另外保存了可直接复用的末行输出，就要重新分析这一上限。

[`Request.get_max_cache_hit_length`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/request.py#L361-L385) 还接收两种限制。请求自己的读取上限为 $c$，例如计分需要更早的隐藏行。调用方也可以另给上限 $d$。未指定的一项不参加取小。若已允许本地查找，先得到

$$
u=\min(n-1,c,d).
$$

## 从读取上限退回到整页

此处每页 16 项，查找和分配都按同样的粒度进行。在 $u=31$ 时，第二页覆盖位置 16 到 31，若跳过这一整页，就连必须重算的位置 31 一起跳过了。所以只能取第一页。为了只取第二页的前 15 项，还得能表示页内的有效边界，并处理下一行写回时的共享关系。

[`KVCacheManager`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_manager.py#L340-L358) 先检查是否允许查找，再把上限交给[单组协调器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_coordinator.py#L583-L602)。在全注意力的[整页查找循环](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L932-L950)中，最多检查 $\lfloor u/b\rfloor$ 个键，按逻辑顺序从第一块查起，缺一块即停止。

设 $h$ 是从头连续存在的可用前缀长度。关闭本地复用时直接返回零。开启时，本例能取到的长度为

$$
H=b\left\lfloor\frac{\min(h,u)}{b}\right\rfloor .
$$

<Limit />

[Z 和 Exact 两次调用](../../../../../examples/vllm/results/schedule/share.txt)正好位于台阶两侧。先执行的 Z 有 33 项，命中页 1、2，设备仅收到位置 32。接着的 Exact 有 32 项，只命中页 1，收到位置 16 到 31。提示缩短一项，反而多算了 15 行。

## 为什么相同内容出现在两张物理页上

Exact 处理第二块时，保存旧结果的页 2 仍然存在。引擎为这次重新计算分到页 3，整个块填满以后，页 3 也带上了相同的键。在第五轮的 `settled.pool.keys` 中可以读到 `{"1":1,"2":2,"3":2}`。左边是页号，右边是本次运行中给内容键分配的标签。

[索引实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py#L58-L100)允许同一个键对应多张物理页。查找只需选出一张。移除其中一张时，只要还有别的副本，索引仍能指向有效内容。因而，数出缓存索引里有多少个键，既得不到实际占用了多少页，也得不到还能接纳多少请求。

## 查到缓存页和取得页引用是两个步骤

`get_computed_blocks` 给出命中的页和长度。第三个返回量与稀疏保留的共享边界有关，这个单组例子中为零。到这里还没有摘除空闲页、增加请求引用，也还没有把剩余的 $n-H$ 行交给模型。

若切换到支持更细粒度命中的配置，[同一查找函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/single_type_kv_cache_manager.py#L923-L938)还有另一条路径。混合模型还需要各组共同接受一个恢复位置。整页公式应当从组规格和查找条件推出来。仅知道引擎名字，无法确定命中一定按 16 取整。
