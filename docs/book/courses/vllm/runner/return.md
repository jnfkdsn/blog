---
description: 沿设备候选、主机裁剪、核心确认和前端返回解释混批结果的归属，区分停止词元、长度上限和停止串。
keywords: ModelRunnerOutput、AsyncOutput、req_ids、check_stop、stop_token_ids、finish_reason
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import ReturnRows from './ReturnRows.vue'
</script>

# 采样结果怎样按请求回传，停止条件在哪里生效

第三轮调度时，核心按 B、Long、C 安排工作。模型却按 B、C、Long 产生结果。本轮 B 和 Long 各生成 198，C 生成 882。如果直接把两个列表按相同下标配对，两个用户会收到彼此的结果。更隐蔽的是，即使两个用户碰巧都收到 198，随编号返回的概率也可能已经错配。

## 从模型前向到采样，隐藏状态与哪份批次表配对

模型计算和抽取词元分属两次调用。模型运行器在 [execute_model 末尾](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2318-L2330)把隐藏状态与本次 `input_batch` 一同保存在 `ExecuteModelState` 中。[sample_tokens](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2350-L2368)取出它们，再清掉 `GPUModelRunner` 上的这份临时引用。这与第 10 章的持久请求槽分工不同。即使能从槽中查到 B、C、Long 还在运行，也不能据此还原哪一个曾占用本次隐藏状态的第 0 行。

## 按执行次序裁剪候选，再按请求号回查

[ModelRunnerOutput](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2433-L2457)在准备输出拷贝时就带上本次 `input_batch.req_ids`。它指明结果各行的内部请求号。`sampled_token_ids` 此时还可以为空，稍后由 [AsyncOutput.get_output](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/async_utils.py#L201-L225)等到拷贝结果可以读，按每条请求的有效项数截断列表。第一轮 Long 的候选 198 因而留下空列表，B 的 26081 得到保留。

名字里的 Async 表示输出可以延后取得。这里即使关闭异步调度，模型运行器内部仍然可以使用异步拷贝。看到这个对象，不能据此断言调度器已经提交下一批。

<ReturnRows />

[调度器拿到结果后](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2706-L2741)，从这份结果的 `req_ids` 反建内部号到批内行的映射。它可以按调度决定自身的次序遍历，用内部请求号回查。这里既不使用第 10 章的持久槽编号，也不用前端显示的短名字。图中为便于阅读省去了内部后缀。

核对[第三轮返回](../../../../../examples/vllm/results/runner/raw.txt)，B 给 198 的原始对数概率约为 $-0.452$，Long 给同一编号约为 $-2.622$。若只比较编号集合，即使把两份分数对调也仍会通过。更可靠的检查单位是一次调用中的请求身份、生成位置、词元编号和这一步的分数。

## 设备提出候选以后，谁决定请求结束

在本课的普通生成路径，核心[把新编号追加到请求上](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L3276-L3308)，再执行 [check_stop](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/utils.py#L98-L129)。这段代码先看 EOS 与指定的停止编号，再看模型长度和请求输出上限等条件。若一次返回多个候选，还要注意只提交到停止位置为止。

实验中的 B 最多生成三项，第三轮前端报告 `finish_reason="length"`。另一次 Stop 允许五项，显式指定 `stop_token_ids=[12095,26081]`。这次第一步贪心选中 12095，前端立刻报告 `finish_reason="stop"`，并给出 `stop_reason=12095`。记录里仍有这个编号。这里关闭了文本解码，也忽略了自动 EOS，显式指定的停止编号仍然生效。

若条件是一段可能跨越两个词元的字符串，还需要[第 4 章的增量解码和文本缓冲](../entry/stop.md)。只检查某一行 logits，无法判断字符串何时首次完整出现。

## 生成已结束时，末项还会不会进入 KV

有效生成会改变已知序列，最终停止则决定还需不需要为它计算下一行。B 在第三轮收到的末项 198 没有作为第四轮输入。Long 的 198 却要在第四轮写入自己的 KV 页。两者对调用者都是已交付的词元，对模型运行器却有不同的后续工作。

只要每次都等上一批确认后再安排，按这一批的请求表回查就容易理解。要是用户已经取消、原槽已经另有用途，迟到结果里仍可能带着一个曾经有效的内部号。下一专题会继续检查何时还能接受这种结果。
