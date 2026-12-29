---
description: 沿一次真实 chat 请求追踪角色、模板、特殊词元和采样限制，解释为什么四项正文占用了十六个提示位置。
keywords: OpenAI Chat Completions、Renderer、chat_template、InputProcessor、EngineCoreRequest
updated: 2026-12-29
pageClass: compact-tables
---

# 文本续写和聊天消息怎样变成引擎输入

前两章从固定的 16 个编号开始追踪。现在换一个同样占用 16 个位置的请求。它的全部用户文字只有一句 `Name a color.`。

这是[读者工程](../../../../../examples/vllm/entry/streaming.py)实际发往 `/v1/chat/completions` 的消息体。服务只在本机运行，`local` 是 Qwen3 的服务名。

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Name a color."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0,
  "max_tokens": 3
}
```

返回的文字是 `A color is`。模型没有说完就到了生成上限。响应里报告的 `prompt_tokens` 却是 16。如果要估计一次请求的预填充开销，应该从哪里取得这个数？

## 消息列表还没有规定模型输入

同一段话可能是用户的问题、系统指令，也可能是模型上一轮的回答。聊天接口用角色明确这些区别。模型要靠训练时使用的文本格式和特殊词元来辨认角色。哪个标记表示一轮结束，在哪里开始让模型续写，取决于当前模型的聊天模板。

[聊天处理器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/openai/chat_completion/serving.py#L305-L352)先取得渲染后的输入。[在线渲染器](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/renderers/online_renderer.py#L264-L362)结合配置、请求选项和会话构造提示。对照[本次经过的模板](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer_config.json)与[前端记录](../../../../../examples/vllm/results/entry/stream/front.txt)的事件 75–83，可以按下面的区间拆开 `send.ids`。表中 `\n` 表示换行。

| 位置 | 词元编号 | 这些编号解码后表示什么 |
|---|---|---|
| 0–2 | 151644、872、198 | `<\|im_start\|>user\n` |
| 3–6 | 675、264、1894、13 | `Name a color.` |
| 7–8 | 151645、198 | `<\|im_end\|>\n` |
| 9–11 | 151644、77091、198 | `<\|im_start\|>assistant\n` |
| 12–15 | 151667、271、151668、271 | `<think>\n\n</think>\n\n` |

本次设置关闭思考，模板仍写出了**空的思考区间**。这是这份模板对该选项的处理。最后四项属于提示的一部分，不能拿来统计模型实际生成的思考词元。编号 271 在这里表示两个换行，只数字符也算不出提示所占的位置数。

## 在哪个边界比较两个接口的输入

普通续写可以向 `/v1/completions` 传文字，也可以直接传编号。第 1 章的 16 项就是一段没有角色标记的提示。若只把 `Name a color.` 送去续写，模型面对的是这句话的下文。若通过上述聊天接口提交，模型面对的是以助手身份开始回答的位置。即便文字、模型、温度相同，两份条件分布也没有相等的理由。

最直接的对照是保留完整的渲染结果。在文字路径中按服务实际使用的模板与分词器生成编号，在编号路径中直接提供相同序列。先逐项检查两边送入核心的编号，再对齐采样参数、停止规则和其他会改变计算的输入。只对齐提示长度会放过整段替换。只比较最后的自然语言回答，也分不清差异是发生在模型之前还是模型之后。

## 输入处理器怎样划定请求边界

离线实验里的 [`render`](../../../../../examples/vllm/entry/capture.py)显式调用 `parse_model_prompt` 和 `renderer.render_cmpl`。得到引擎输入以后，[`InputProcessor.process_inputs`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/input_processor.py#L395)还会检查生成参数、模型能力和长度，组装[交给核心的请求](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/__init__.py#L212-L280)。对本次普通文本输入，后续计算主要需要词元编号、采样参数和身份信息。多模态还会有额外特征，不能只看编号。

## 提示占 16 项，上下文只剩两项时会发生什么

再启动一次引擎，把 `max_model_len` 从 192 降到 18。仍然发出本篇开头的那份请求。用户正文只有四项，完整提示却要用去十六项。客户要求最多再生成三项，已经超过剩余空间。

[聊天接口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/openai/chat_completion/serving.py#L346-L374)在得到真实输入长度以后，调用 [`get_max_tokens`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/serve/utils/api_utils.py#L231-L267)。这里没有要求截短提示，也没有其他更紧的上限。生成预算取请求上限与上下文剩余量的较小值，即 `min(3, 18−16) = 2`。

运行 `python3 read.py context`，或直接打开[短上下文记录](../../../../../examples/vllm/results/entry/context/front.txt)。事件 2 的请求仍写着 `max_tokens=3`。事件 4 发给核心的 16 个编号逐项未变，`limit` 却已经变成 2。核心返回 32、1894，随后因长度结束。客户端得到 `A color`，比原先少了末尾的 `' is'`。

在这条路径上，提示能完整放下，服务缩短了生成预算。如果提示本身已经超过上下文，又不允许截断，连第一步的输入检查都无法通过。检查一次意外的短回复时，先对照请求参数、渲染后长度和送进引擎的实际限制。这也能避免把前端的决定误诊为 GPU 没有足够的缓存块。
