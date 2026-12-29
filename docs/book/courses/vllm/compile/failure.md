---
description: 将主动的 NONE 分派与编译、装载、捕获和执行期的故障区分开，定位真正失败的阶段。
keywords: vLLM、编译失败、回退、重新捕获
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import FailureMap from './FailureMap.vue'
</script>

# 没有可用的图时，何时直接执行、重新捕获或报错

同样一批 33 行，一次没有重放也拿到了答案，另一次连第一个请求都没提交就退出了。要辨认这两份记录，最有用的线索是**失败时系统已经准备好了什么**。

<FailureMap />

## 有程序，但这一批没有匹配的图

[small 的三项记录](../../../../../examples/vllm/results/compile/small.json)可以连起来读。初始化时编译入口调用 29 次，捕获计数 $29\times6+3=177$。服务的首批为 `NONE, 33`，重放次数为零。第二批为 `FULL, 1`，重放一次。

提示规格最大只有 32 行，运行器[查完候选正常返回](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L571-L602)了 NONE 描述。[分段包装器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L245-L265)发现模式不符便直接调用包在里面的程序，而 33 行仍在编译好的 1 到 192 范围内。无需在请求路径上临时录一张 33 行的设备图。

已有程序却不能沿用原图还有另一种情形。弹性专家并行扩容可能重新分配工作区。此时规格仍可匹配，地址却已过期。[release_graphs](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L431-L446)清除旧的图对象，重置已捕获状态，同时保留需要录制的描述，供后续重新捕获。只给尺寸表补一项不能修复旧地址。本例按源码解释，并未运行弹性扩容。

## 必须重建程序的情况

若源码校验发现[旧产物失效](./reload.md)，换一套输入缓冲无法使旧程序获得新语义。通常装载方可以放弃这份产物，重新走编译路径。新的编译本身还得成功。

[错误配置实验](../../../../../examples/vllm/compile/compiler.py)给 Inductor 传入一个刻意不存在的选项 `vllm_book_no_such_option`。从[异常调用链](../../../../../examples/vllm/results/compile/bad.json)中抽出关键位置，可以看到

```text
_initialize_kv_caches
  determine_available_memory → profile_run → _dummy_run
    execute_model → forward → aot_compile
      call_module → compile_all_ranges
        standalone_compile → compile_fx → __getattr__
```

最终的[异常](../../../../../examples/vllm/results/compile/failure.txt)指出配置项不存在。为什么最外层却是缓存初始化和显存测算？这些步骤需要用构造输入跑一次模型。模型第一次被调用就进入编译，错误于是沿这条路径传回。此时连可供本次调用的程序都没准备好，运行器没有机会给真实请求选择 NONE。对照实验去掉错误项、用独立目录重新启动才成功。

## 重放路径上不能依赖异常来保证正确性

进入 [run_fullgraph](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L603-L617)时，运行器已经做完选择。它要求模式为 FULL 且存在对应记录。调度阶段没有合适候选，是预料到的情况。已承诺使用 FULL 却查不到对应图，则破坏了运行器内部的约定。

若执行已经开始，还要考虑更新可能只完成一部分。直接把同一批重跑一遍，可能重复写入带状态的算子，或再次消费采样随机数。需要先查明哪些结果已经可见、能否恢复输入与状态，再决定是否允许重试。第 19 章的[核心故障](../overlap/failure.md)还有更大的影响范围。

最难排查的一类执行根本没有报错。下一节给地址和形状都正确的页放入一份错误内容，[观察一次成功返回能漏掉什么](./successor.md)。
