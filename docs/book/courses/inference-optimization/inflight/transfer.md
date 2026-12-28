---
description: 沿一次双向传输区分提交返回、DMA 完成、设备和主机可以读取的时刻，分析锁页内存与异步输出。
keywords: 锁页内存、异步拷贝、DMA、non_blocking、CUDA Stream、vLLM 异步输出
updated: 2026-12-28
pageClass: compact-tables
---

<script setup>
import HostCopy from './HostCopy.vue'
</script>

# 锁页内存与异步拷贝的完成时刻

服务程序可以在 GPU 计算第一个批次时，准备第二批的输入。也可以让 GPU 开始第二批计算，再由 CPU 整理第一批的输出。这两种重叠都要求程序在一次操作**尚未结束**时，就把后面的工作安排好。已经提交、仍有操作未完成的批次，下面称为在途批次。

回顾[第一轮解码的时间线](../entry/events.md)，CPU 最终要读取两个词元编号。它可以先得到一个指向主机内存的张量，稍后才具备读取其中两个整数的条件。两者之间，谁在访问这块内存？

## 从主机的一次写入到设备的一次读取

以独立显卡为例。CPU 将本批词元编号写进主机上的数组 `h`，GPU 要从显存数组 `x` 里读它们。经过准备，设备上的复制引擎可以通过直接内存访问（DMA）搬运数据。CPU 不需要亲自搬每个字节，但传输期间源端的物理页面需要保持可用。

普通主机内存的页面可能被操作系统换出。驱动可以先把数据暂存到锁页内存，再由设备传输。这一步可能引入主机等待。预先分配锁页内存（pinned memory），应用可以直接在那里准备输入，消去这次中转的需要。锁页限制了操作系统调配内存的自由，频繁申请和复制也有代价。把一次性的普通张量先 `pin_memory()` 再上传，未必比直接上传省时。

在 PyTorch 里，已有锁页源和显存目的地时，可以这样安排传输。

```python
with torch.cuda.stream(upload):
    x.copy_(h, non_blocking=True)
    ready.record()
compute.wait_event(ready)
```

`copy_` 返回，表示主机可以继续提交。假如这时 CPU 把下一批写进 `h`，DMA 可能只搬走了前半段。锁页保证页面可用，**不会禁止 CPU 改写内容**。主机要观察到 `ready` 完成才能放心地覆写 `h`。相反，`compute.wait_event` 只给计算流后续的工作加上先后条件，CPU 执行到下一行时，传输可能根本没有开始。

<HostCopy />

## 从设备输出到主机可读的结果

下载方向正好能暴露另一种过早访问。设备在 `y` 中写好词元，下载流把它们复制到锁页数组 `r`。CPU 即便只想读出第一个编号，也要确认覆盖该编号的传输已经完成。主机端的普通数组访问没有自动等待某条 CUDA 流的语义。

[vLLM 0.11.2 的异步结果对象](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/worker/gpu_model_runner.py#L174-L232)把启动传输和提取结果分到了两个方法里。

- 构造时记下当前流。拷贝流执行 `wait_stream`，等到这个调用之前已提交给当前流的工作完成，然后把采样结果和可选的对数概率异步传回主机，最后记录一个事件。
- 这段时间对象持有设备张量的引用。主机可以去准备别的请求。调用 `get_output` 时才同步这个事件，随后读取主机张量、处理无效请求等。

这里只需要等本批结果。若提前做一次设备级同步，可能顺带等完其他流上的下一批，两个方法分开的好处也就消失了。若主机要继续使用 `r` 的视图，下载完成只是 CPU 开始读的时刻。要把 `r` 留到**最后一个主机读者**退出，或把内容复制到业务对象自己的存储里。

## 张量仍有引用，为什么内容还能被覆盖

PyTorch 的缓存分配器还要防止一块已交还的显存在别的流上被过早分给新张量。可以像上面那样持有引用，也可以按[跨流使用规则](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-streams)利用 `record_stream` 告诉分配器这块存储还有哪条流在用。它不会让下载流等到生产者写完，也挡不住调用者向仍然存活的 `y` 原地写入新结果。

这一区别在[静态输出地址](../graphs/ownership.md)上尤其重要。只要执行器保留了图和输出，分配器就可能从头到尾没有参与。第二批仍然可以把第一批尚未下载的内容改掉。要知道应该在哪里等，需要把两批对同一地址的访问放在一起看。

传输条件可对照 [CUDA 的复制与计算并发说明](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#overlap-of-data-transfer-and-kernel-execution)和 [PyTorch 的锁页内存实验](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)。即使满足异步执行条件，具体调用也可能因资源或实现而阻塞。后面会直接测量设备上的活动区间。
