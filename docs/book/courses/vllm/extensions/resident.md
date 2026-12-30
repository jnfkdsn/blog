---
description: 追踪三份适配器在两个权重槽之间的替换，分开判断调度准入、参数驻留与历史复用。
keywords: vLLM、LoRA、LRU、前缀缓存、KV Cache
updated: 2026-12-30
pageClass: compact-tables
---

# 适配器换出 GPU 以后，原来的前缀还能用吗

适配器 22 在设备上消失了。下一次请求它时，引擎又找到了 32 行现成的前缀。对照[设备记录](../../../../../examples/vllm/results/extensions/lora.json)，这两件事发生在相邻两次请求中。

## 两个上限约束两种资源

[读者工程](../../../../../examples/vllm/extensions/adapters.py)将 `max_cpu_loras` 设为 3，`max_loras` 设为 2。第一项限制管理器在主机侧保留的适配器数。第二项限制设备可以同时激活多少份不同的增量，也参与调度准入。基础权重另有自己的位置。

一次请求带着 [LoRARequest](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/lora/request.py#L17) 进入引擎，其中有名称、全局唯一的正整数编号和权重位置。首次需要某份增量时，[Worker 管理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/lora/worker_manager.py#L321)读取并校验权重，注册到主机侧，再激活到设备。已有主机副本时可以直接再次激活。GPU 槽满时，[槽位管理](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/lora/model_manager.py#L1524)会在可淘汰项中移出最近最少使用的一份。

沿同一条 33 行提示，依次独立生成两项。下表按每次第一步完成适配器激活后的状态填写。

| 本次使用 | GPU 槽 0 | GPU 槽 1 | 主机已注册 | 前缀命中 |
|---|---:|---:|---|---:|
| 基础 | — | — | 无 | 0 |
| 11 | 11 | — | 11 | 0 |
| 22 | 11 | 22 | 11、22 | 0 |
| 再用 11 | 11 | 22 | 11、22 | 32 |
| 33 | 11 | 33 | 11、22、33 | 0 |
| 回到 22 | 22 | 33 | 11、22、33 | 32 |

再用 11 时，它成了最近使用的一份。随后 33 替换掉 22，最后 22 又从主机回到 GPU 的另一个槽。表里的 32 表示此前两页各 16 行的计算仍然可用。恢复后还得用正确的适配器执行第 33 行，才能得到下一项的分数。

## 缓存需要识别模型版本

投影增量会改变后继层的历史。若仅凭提示匹配，基础模型生成的历史就可能被错误地交给适配器 11。固定版本在[前缀块的附加信息](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/kv_cache_utils.py#L642)中放入适配器名称和路径。权重槽号会在不同请求间变化，不适合用来表示这段历史是哪份参数算出来的。

另一个方向也值得注意。名称和路径相同并不能证明磁盘上的字节永远不变。管理器查找适配器时使用的整数编号并不出现在这里的 LoRA 附加项中。若设计热更新，应该给不同权重版本可区分的身份，或者在切换时妥善处理旧请求并使不兼容的历史失效。上表只做了不同适配器间的切换，没有原地改写文件。

## 四条请求为什么先跑了三条

再看记录的 `limit`。同时提交 11、22、33 和一条基础请求，合计 132 行，低于 256 行预算，请求数也未超过 4。实际第一轮只接收了 11、22 和基础请求，共 99 行。33 在前面三条完成两步以后才开始。

[调度器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1147)先从整个运行队列 `running` 收集不同的正编号，包括仍在运行队列中而本轮未分到行的请求。每当[又有请求获准进入](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L1778)，再补入它的编号。当两份名额都已使用，引入第三份需要等待，继续用 11 或 22 的请求却不再消耗一个名额。基础请求也可以通过。若只从剩余词元数和 KV 页数推断谁应该运行，就会误以为还有 157 行预算却故意闲置了设备。
