---
description: 从进程重启时可知的信息推导两层查找键，解释相同图为何可能重新编译。
keywords: vLLM、AOT、缓存失效、traced_files
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Identities from './Identities.vue'
</script>

# 编译缓存怎样识别模型、源码与配置

第一次启动时，沿前向走一遍，就能记录模型调用过哪些模块。但若第二次启动仍得把这些函数逐个跟踪一遍，保存整套编译结果的价值会打折扣。一个看似自然的方案遇到了先后顺序的困难。查缓存需要知道哪些源码参与了编译，而这些文件恰好是跟踪以后才知道的。

## 跟踪之前先找一份候选

vLLM 把能提前保存、以后装载的编译结果称为 AOT 产物。这个实验第一次启动时仍在本机构建。新进程可以先用已经掌握的信息定位文件。

- [环境与配置](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/caching.py#L586-L597)生成两组摘要。本次使用合并保存的 AOT 路径，还纳入 Inductor 的有关因素。
- [模型入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L260-L268)提供 vLLM 版本、函数限定名和定义的起始行号。两份不同的函数体完全可能具有同样的三项信息。
- [装载入口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L550-L598)用组合后的键选择目录，再按 rank 与数据并行序号选择文件。本例为 `torch_aot_compile/<键>/rank_0_0/model`。

文件中保留跟踪时内联的来源信息。于是可以把发现依赖的时机移回第一次编译。[装载时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/decorators.py#L270-L322)取出来源，用当前导入的模块找到本机文件，重算对应内容并比较。在这个阶段还会重新填充 `traced_files`。定位成功只说明存在一份候选。

## 后端目录里还有哪个键

到了 [VllmBackend](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/backends.py#L1011-L1085)，已经能取得经过跟踪的文件。默认情况下，环境、配置、源码和编译器因素共同决定后端目录名，取摘要的前十位。本次基线在 `0c93b6bb3d/rank_0_0/backbone` 下留下 `cache_key_factors.json` 和 `computation_graph.py`。这条路径便于解释**为什么构建不同**。上面那条路径解决的是**如何找到可恢复的整套程序**。

<Identities />

[八次构建的索引](../../../../../examples/vllm/results/compile/index.json)还保留了实验自己计算的分段图文件摘要。给提示规格增加 33 行，生成的分段图文件逐字节相同，两个目录名却都改变了。`code_hash` 和 `compiler_hash` 没变，`config_hash` 变了。有些看起来只在运行时用的配置，已经参与缓存管理。重新编译未必意味着模型数学结构发生变化。

## 缓存看不见的改动

把上节的 `on` 和 `heads` 并排看。模型与正式配置相同，两个目录键也分别相同。实验进程在 Pass 入口临时改了两个参数，生成的[调用](../../../../../examples/vllm/results/compile/generated.txt)已经不同。这个改动没有作为配置或已跟踪模型源文件发生变化。

若两次构建共用目录，第二次很可能在运行改写前就拿到第一次的产物。此时看不到新的匹配记录，也不能判断改写无效。真正测试编译器改动时，应先确认实际导入的实现，分开存放对照与实验的产物，查看新构建的图和设备调用，最后再测重启。这里只复用自己生成且可信的编译文件。读者工程提供的是[索引的提取程序](../../../../../examples/vllm/compile/report.py)以及文本证据，不分发可装载缓存。

至此找到了整套模型的产物。接下来打开其中的[子模块索引](./sharing.md)，看每段的程序存在哪里。
