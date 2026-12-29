---
description: 沿一次真实的本机 HTTP 请求，区分响应写入、SSE 接收、主动断开与正常完成后的断连通知。
keywords: StreamingResponse、ASGI、http.disconnect、SSE、v1/completions、with_cancellation
updated: 2026-12-29
pageClass: compact-tables
---

# 怎样从 HTTP 事件判断流式响应是否中断

[读者工程](../../../../../examples/vllm/entry/streaming.py)发出两次流式请求。第一次读到首项就关闭响应，第二次一直读到服务端告诉它已结束。给应用收到的消息加上记录，**两次都看到了 `http.disconnect`**。

我们本来想用这条消息判断客户是否提前离开。要弄清它为什么不能单独承担这个任务，先看一条结果从生成器到达客户端要经过哪些地方。

## 一个提示的编号沿途怎样变化

实验把 vLLM 的 `build_app`、`init_app_state` 与正在使用的 `AsyncLLM` 接在一起，交给 Uvicorn，在本机回环地址启动服务。客户端用 HTTP/1.1 发送 `POST /v1/completions`。这是实际的 HTTP 连接。客户端和服务端协程运行在同一进程里，核心在另一进程。这样可以同时记录应用侧和客户侧事件。生产部署中，两边通常没有这样一张共用的事件表。

请求带着 `X-Request-Id: example`，要求 `stream=true`，只传一份提示，只要一条续写。先看第一次的[前端记录](../../../../../examples/vllm/results/entry/stream/front.txt)。

| 哪一层在用这个号 | 记录中的值 |
|---|---|
| 客户端提供的名字 | `example` |
| 响应里表示本次补全文本的 `id` | `cmpl-example` |
| 第 0 份提示提交给异步引擎的名字 | `cmpl-example-0` |
| 前端发给核心的内部编号 | `cmpl-example-0-ba0992ee` |

服务用[请求头或自动生成的编号](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/serve/engine/serving.py#L136)生成响应标识。[补全接口](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/openai/completion/serving.py#L230-L325)允许一份 HTTP 请求中含多个提示，每份提示分别提交，结果再合并到同一条响应流中。这里的 `-0` 表示提示序号。上章 `n=2` 产生的两个子请求则对应同一提示下的两份续写。

## 应用写出响应与客户端收到 SSE 事件的先后顺序

[路由函数](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/openai/completion/api_router.py#L44-L74)把产出内容的异步迭代器交给 `StreamingResponse`。每次取到一段内容，应用通过 ASGI 发送响应体。ASGI 是异步 Python 应用与服务器之间的接口。服务器负责把响应写到连接上。

这里的应用使用 SSE 格式。比如一个事件由一行 `data: ` 和后面的 JSON 组成，空行标明事件结束。完整响应的末尾还有一条 `data: [DONE]`。客户端要从字节流中还原事件，才能取出 JSON 里的文字和结束原因。一个事件可以含有多个词元，连接上的一次读取也可能只拿到半个事件。

第二次请求自然结束时，这些动作的先后次序很有意思。

| 事件序号 | 观察位置 | 刚完成的工作 |
|---|---|---|
| 66 | 前端 | 从核心取得 304，生成到达长度上限 |
| 67、68 | 应用 | 发送末项和 14 字节的 `data: [DONE]\n\n` |
| 69 | 应用 | 发出空的收尾消息，`more_body=false` |
| 70 | 应用 | 收到 `http.disconnect` |
| 72、73 | 客户端 | 读出末项 `' in'`，随后读到 `[DONE]` |

在事件 70，应用已经完成响应，客户端还在读取先前交给传输层的数据。[ASGI 规范](https://asgi.readthedocs.io/en/latest/specs/www.html#disconnect-receive-event)规定，响应发出后再调用 `receive`，或者连接已经关闭，都可能得到这个通知。因此它单独出现，既不能证明客户端提前离开，也不能证明客户已读完所有内容。

## 首项后关掉连接，谁负责停止生成

第一次请求的事件 49–55 则是另一种顺序。应用发送首项，客户读到 `' Friday'`，主动退出流并关闭响应。此时没有发送末项，没有 `[DONE]`，也没有正常收尾。应用收到断连通知后，记录到了向核心发送旧内部号的撤销请求。

查这条路径时，有两段容易混淆的代码。

1. vLLM 路由上的 [`with_cancellation`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/serve/utils/api_utils.py#L65-L106) 让处理函数与断连监听同时运行。对于流式结果，处理函数可以很快就返回一个 `StreamingResponse` 对象。这时正文还没发完，装饰器的这次等待已结束。
2. 本次 Uvicorn 向应用声明的 ASGI HTTP 版本为 2.3。Starlette 1.11.2 的 `StreamingResponse.__call__` 在这条分支让响应发送与断连监听并行，任意一边完成便取消另一边。若服务器声明 2.4 或更高，框架会走另一条发送失败处理路径。判断实际分支要看记录里的 `spec`。

取消沿正在迭代的生成器传播。单个输入时，[合并迭代器的清理逻辑](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/utils/async_utils.py#L91-L111)会显式关闭它持有的生成器。[`AsyncLLM.generate`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/engine/async_llm.py#L846-L859) 对任务取消和生成器关闭都安排了撤销。这里实测到了通知和撤销发送，具体穿过每一层的异常类型没有记录。

到这一步，只能确认前端不打算再交付旧请求。发出撤销的那一刻，核心已经为它安排了几批工作？下一篇沿内部编号去另一份记录里查。
