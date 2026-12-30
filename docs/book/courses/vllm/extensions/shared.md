---
description: 以部分前缀命中、不同长度的两条同适配器请求与一条在途解码，追踪换序、提前结束和完整分数。
keywords: vLLM、LoRA、迭代调度、请求身份、混批
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import SharedRows from './SharedRows.vue'
</script>

# 两条请求共用同一个 LoRA，输出行怎样归还

上一节把每行请求映射到了设备上的权重槽。能不能用同一张表把输出分配回去？下面两轮都给出完全相同的适配器序列 `[11, 22, 22]`，第二、三行的主人却对调了。

## 一个真实混批里有三种进度

[三个请求](../../../../../examples/vllm/extensions/sharing.py)在同一个同步引擎中分两次进入。先用适配器 22 提交一个短前缀，留下两个完整的 16 行块。再让 C 使用 11 处理 10 行提示，生成一项。此时提交 A 和 B。

- A 使用 22。提示长 45，与预热请求的前 32 项相同，第 33 项开始不同。本轮还要处理 13 行。
- B 也使用 22。它有另一段 7 项的提示，没有可复用前缀。
- C 继续使用 11。它把上一轮生成的 271 送回模型，已经进入解码。

这一步要处理 21 个输入位置，却只返回三行词表分数。[执行器按本轮工作量组织输入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L1478-L1488)，顺序为 C、B、A。下一轮三条请求都只计算一行，顺序变成 C、A、B。B 只申请了两项输出，到这里就结束了。

<SharedRows />

## 适配器编号无法反解请求编号

第一轮混批预测时，设备依次产生 334、501、72852。若用 `22` 作为字典的唯一键，存入第三个值就会覆盖第二个。再加上生成轮次也不够，A 和 B 此时都在预测各自的第一项。记录提示长度碰巧能区分本例，却无法处理两篇同长度的不同文档。

程序保存[加入引擎时返回的内部请求编号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L311-L332)。每次调用 [`make_lora_inputs`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/lora_utils.py#L103-L118) 时，按本轮的 `req_ids` 找回对应的 A、B、C，再为每个实例分别推进预测轮次。同一时刻并行保留两种关系。

- 从输入行找到适配器，决定给哪几行加同一个低秩增量。这个映射允许多对一。
- 从输出行找到请求实例和本次预测在它的序列中的位置，决定把哪个词元交还给谁。这个映射要能精确区分 A 和 B。

本实验每次前向每条在场请求都产生一个有效预测，因而出现一次就能把它的计数加一。若一段提示尚未算完，或一次验收多个草稿，计数要跟随实际提交的预测结果改变。

## 把两条使用 22 的行交换，会在哪里发现

先清空前缀，分别把三条请求从头独算，再按刚才的次序进行混批。对每行完整词表分数，一次用自己的同轮独算作参照，再故意换成另一条使用 22 的请求。表中为相对二范数误差。

| 输出行 | 自己的参照 | 同适配器、另一请求的参照 |
|---|---:|---:|
| B 的第一项 | 0.01361 | 1.18214 |
| A 的第一项 | 0 | 1.56844 |
| A 的第二项 | 0.01224 | 1.69633 |
| B 的第二项 | 0.01313 | 1.03135 |

[记录](../../../../../examples/vllm/results/extensions/shared.json)里的 `head` 只能看出两个 22。`owners` 和 `rounds` 才能确定要查哪份独算，`winners` 可以对照实际接口交付的编号。B 结束后，A 还有第三项，已经没有 B 的同轮参照，记录把这一项留空。

## 从批内下标回到调用者

`owners` 是实验为方便阅读加的名字。引擎中，[Model Runner](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2433-L2454)把本批 `req_ids` 放进结果对象，另行发起采样结果的拷贝。[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2706-L2711)枚举这份列表，建出内部请求编号到行下标的映射，再[依编号取出对应行](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2738-L2741)。它可以按自己的顺序遍历请求。

A 第一次跟 B 同批，序列是 C、B、A，下标 2 对应 72852。下一轮变为 C、A、B，下标 1 才对应 A 的 37166。沿用旧下标会取到 B 的 1616。最后由[输出处理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L429-L448)找回[调用者提供的请求编号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L496-L499)。适配器在计算时决定该用哪些参数，返回阶段始终依据这一批的请求身份分配结果。

这里使用即时执行，权重本身无需换出。将来若两个进程共同计算一批请求，局部槽号可以不同，但要相加的两行仍须属于同一请求的同一位置。否则即使两侧的适配器编号完全一样，求出来的和也没有原来的含义。
