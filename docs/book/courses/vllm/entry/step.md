---
description: 从调度决定追到 execute_model、独立采样与 update_from_output，解释为什么 Runner 返回 None 仍然能交付词元。
keywords: SchedulerOutput、ModelRunnerOutput、EngineCoreOutputs、OutputProcessor、sample_tokens
updated: 2026-12-29
pageClass: compact-tables
---

# EngineCore.step 如何执行一批工作并返回结果

在[刚才那次运行](../../../../../examples/vllm/results/entry/single/front.txt)中，模型运行器的 `execute_model` 第一次返回了 `None`。紧随其后的记录却是核心交出了 6602。若在这个函数的返回处设断点等着看词元，就会错过真正产生结果的地方。

## 从 LLMEngine.step 进入 EngineCore.step

先从最外面看。[逐步调用的程序](../../../../../examples/vllm/entry/capture.py)把高层接口内部的循环展开了。下面只取提示 A，`engine` 已经是 `LLMEngine`。`render` 把准备好的提示编号交给本引擎的 Renderer。

```python
params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
handle = engine.add_request("A", render(engine, "A"), params)
while engine.has_unfinished_requests():
    for response in engine.step():
        print(response.request_id, response.outputs[0].text, response.finished)
```

这段循环只提交了一次。每次取结果都要遍历列表，因为一次调用可能得到多条请求的进展，也可能暂时没有可交付的内容。这里的 `handle` 标识刚提交的这一次请求。稍后会看到它和返回的名字 `A` 有怎样的关系。

[`LLMEngine.step`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/llm_engine.py#L351-L396) 首先向客户端调用 `get_output()`。在这里，客户端是连接前端与引擎核心的 Python 对象。本次特意选择 [`InprocClient`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core_client.py#L437-L451)。它在当前进程内调用核心的 `step_fn`，取得按客户端区分的返回，再取给自己的那一份。

这一轮 `step_fn` 绑定到 [`EngineCore.step`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/core.py#L699-L731)。下面保留普通同步生成的主要控制流，省略没有待办工作时的早退、统计与异常处理。`core` 表示当前引擎核心。

```python
decision = core.scheduler.schedule(core._should_throttle_prefills())
future = core.model_executor.execute_model(decision, non_block=True)
grammar = core.scheduler.get_grammar_bitmask(decision)
output = core._wait_for_output(future)
if output is None:
    output = core.model_executor.sample_tokens(grammar)

core._process_aborts_queue()
packets = core.scheduler.update_from_output(decision, output)
```

`decision` 是本次调度的产物。它包括新加入的请求、已在运行的请求需要的更新、每条请求安排多少输入，以及哪些旧请求可以从上一批移除。一个请求先后出现在多份决定里，一份决定也可以包含多条请求。仅凭请求号无法唯一标识一次执行。

`non_block=True` 使执行器可以用 future 表示一个稍后取得的结果。这里仍然在更新调度状态之前等到了该结果。接口允许延后取值，单看这个参数还不能断定下一批已开始。

## 前向和采样为何可以分开

通常的文本生成要先算隐藏状态，再在需要的位置形成词表分数并选择词元。若输出还必须符合某种语法，哪些词元可以选还取决于当前语法状态。核心可以先提交模型执行，再取得这轮要用的约束。普通续写没有额外语法限制，也经过同一控制点。

在本次单卡生成路径中，Runner [保存本次执行状态](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2318-L2349)，其中包括输入批次和隐藏状态。[`sample_tokens`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/model_runner.py#L2350-L2377) 取出这些状态，清掉 Runner 上这份临时引用，继续生成结果。这里的 `None` 告诉核心还要调用采样入口。若执行器已经给出完整结果，核心会跳过这个分支。

可以在同一份记录中连续读事件 13–20。`i` 是记录程序从零开始给事件分配的序号。

| 事件 | 此时知道了什么 |
|---|---|
| 13–14　调度与提交 | 决定 1 给 A 安排了 16 行。调度器为它取得了块 1 |
| 15　输入准备结束 | 本批的 16 行都属于 A，取行下标为 15 |
| 16–17　Runner 返回，执行器进入采样 | `NoneType` 后发生 `sample`，还没有给用户的字符串 |
| 18　调度器处理返回 | 新增 6602，A 仍在活动集合里 |
| 19–20　前端收包和交付 | 先收到内部编号对应的 `[6602]`，再交付 A 的 `' Friday'` |

## 更新进度时为什么还要带上原来的决定

假如只有一个整数 6602，调度器并不知道它对应本批哪条请求，也不知道这次给它安排了多少行。看[运行器的返回结构](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/outputs.py#L308-L320)，`req_ids` 按执行端的批内顺序列出请求号，`sampled_token_ids` 按这个顺序给出各自的结果。原来的决定则保存了本次安排的工作。

调度器遍历工作时不能假定这两个顺序相同。假设决定里先写 A、后写 B，执行端按 B、A 返回两行结果。若直接顺序配对，A 就会收到 B 的编号。[这里的实现](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2706-L2741)先枚举 `req_ids` 建立 `req_indices`，这样查 A 就会找到下标 1。[`update_from_output`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/sched/scheduler.py#L2627) 根据实际取到的结果更新进度、接受输出并处理停止条件。

还要读第三份信息，即**现在的请求状态**。上面代码在处理执行结果前先检查撤销。曾经排进某一批的请求，到结果回来时可能已经退出。只按旧的决定交付，就会把已撤销的输出重新送出去。第 4 章会看到一次实际发生的迟到返回。

## 核心给出新增项，前端选择交付方式

第二次核心只返回 `[11]`，结束原因是 `length`。前端从已登记的输出状态取回第一次的结果，本次按 [`CUMULATIVE` 方式](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/output_processor.py#L512-L529) 返回 `[6602,11]` 和 `' Friday,'`。如果应用把两次累计结果直接相加，屏幕上会出现 `' Friday Friday,'`。

再回头看最初的离线调用。[`LLM` 添加请求时](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/common/offline.py#L595-L614)选择 `FINAL_ONLY`。第一次核心结果仍要用来继续生成，只是用户没有看到中途那份字符串。这也是读源码时很有用的区分。模型算了什么、核心确认了什么、调用者拿到了什么，分别要去不同的位置观察。
