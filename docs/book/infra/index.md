# AI Infra

一个用户发来一句话，希望尽快看到第一个字。另一位用户的回答已经生成了一半。模型权重可以共用，两次请求的历史却要分开。服务器在下一轮接纳谁，又要给哪一条请求预留空间？

## 从一句话怎样变成训练数据开始

[Transformer 与现代语言模型](../courses/language-models/index.md)从八条短报讲起。先给一句话算概率，再看它怎样变成一组预测题。接着从[前文怎样抵达当前位置](../courses/language-models/transformer/paths.md)进入 Transformer，沿[两层解码器](../courses/language-models/transformer/decoder.md)追到生成，再看[翻译中的交叉注意力](../courses/language-models/transformer/cross.md)。

有了网络，接下来就能研究[没见过的组合](../courses/language-models/generation/training.md)。同一套权重可以给参考答案[计分](../courses/language-models/generation/likelihood.md)，也可以[自己选择后续](../courses/language-models/generation/sampling.md)。[增量前向](../courses/language-models/generation/cache.md)和[跨块反向传播](../courses/language-models/generation/truncation.md)分别说明推理和训练需要保留什么。

读到[分组查询注意力](../courses/language-models/checkpoint/groups.md)，就能算出 Qwen 的每一层留下多少历史。接着从[配置](../courses/language-models/checkpoint/blueprint.md)走到[真实权重](../courses/language-models/checkpoint/weights.md)，对照[四次模型调用](../courses/language-models/checkpoint/continuation.md)。

把输入换成长文，可以继续研究[远处的信息怎样传到末行](../courses/language-models/history/window.md)。再看 [MLA 如何保存每个位置](../courses/language-models/history/latent.md)、[稀疏注意力如何选择位置](../courses/language-models/history/selection.md)，最后沿[一份跨层索引表](../courses/language-models/history/reuse.md)追踪几个层如何读同一份历史。

另一类模型把过去逐步[写进矩阵](../courses/language-models/recurrence/kernel.md)。从 [Mamba 的选择性递推](../courses/language-models/recurrence/mamba.md)和 [Delta Rule 的定向修正](../courses/language-models/recurrence/delta.md)，读到 [Qwen3.5 怎样同时使用矩阵和逐位置 KV](../courses/language-models/recurrence/hybrid.md)，就能检查两条续写从同一个前缀[分叉](../courses/language-models/recurrence/fork.md)时各自需要什么。

读完历史后，一个位置可能[只调用部分前馈参数](../courses/language-models/experts/router.md)。对照 [Engram 的后缀查表](../courses/language-models/experts/address.md)与 [Qwen3.6 和 Nemotron 3 Super 的专家选择](../courses/language-models/experts/qwen.md)，可以分清哪些参数能提前读取，哪些选择必须等到主干算出当前表示。

若要看同一个位置怎样穿过很多层，可沿[多路残差](../courses/language-models/depth/streams.md)读到[层间注意力](../courses/language-models/depth/attnres.md)。想分清训练信号、生成条件与缓存复用，可以比较[串接 MTP](../courses/language-models/prediction/module.md) 和[双向去噪](../courses/language-models/prediction/refresh.md)。

研究多模态模型，可比较[视觉编码与直接投影](../courses/language-models/multimodal/fusion.md)，或从[声音表示](../courses/language-models/multimodal/audio.md)读到[音画对齐](../courses/language-models/multimodal/omni.md)与[全双工交互](../courses/language-models/multimodal/duplex.md)。

把前面的知识放进 [DeepSeek-V4.1-Flash 的一次预测](../courses/language-models/deepseek/ced.md)。后半段网络都能查阅同一份原文，为什么还要为每层保存局部窗口？从[一次分支恢复](../courses/language-models/deepseek/restore.md)可以看到，漏掉一项历史，眼前的预测仍然可能正确。

研究新架构时，可以从[训练预算与规模](../courses/language-models/research/allocation.md)读到[改变注意力范围的消融实验](../courses/language-models/research/ablation.md)。想自己判断一次，可以只打开[一份隐去名字的模型配置](../courses/language-models/research/case.md)，先预测哪些层需要保存历史，再对照执行结果。

## 从已有权重出发

[大模型推理原理](../courses/inference-systems/index.md)从一次真实续写进入引擎。看[三行输入怎样分给两个请求](../courses/inference-systems/requests/batch.md)，再从[客户端的等待](../courses/inference-systems/requests/latency.md)和[vLLM 的 GPU 记录](../courses/inference-systems/requests/vllm.md)找回每一轮做过的工作。

从一轮执行估算机器能承担的工作，见[批量与解码成本](../courses/inference-systems/performance/batching.md)。用[同批任务的 GPU 对照](../courses/inference-systems/performance/mixing.md)和[整页准入](../courses/inference-systems/performance/admission.md)检查吞吐与容量的区别。

多条请求还可以共享同一段历史。从[页表与跨页读取](../courses/inference-systems/pages/table.md)到[前缀匹配](../courses/inference-systems/pages/identity.md)，再用[真实分支的下一步预测](../courses/inference-systems/pages/corruption.md)检查共享是否安全。

让请求按时到达，跟踪[迭代级调度](../courses/inference-systems/schedule/members.md)如何改变批次。用[真实混批记录](../courses/inference-systems/schedule/interrupt.md)比较两种等待，再沿[单机引擎](../courses/inference-systems/schedule/engine.md)检查抢占以后如何恢复。

从[经典调度算法](../courses/inference-systems/online/classic.md)进入[缓存计费与租户公平](../courses/inference-systems/online/accounting.md)，再看 [MoE 按层执行器](../courses/inference-systems/online/executor.md)。最后让[仿真](../courses/inference-systems/online/simulation.md)和[设备记录](../courses/inference-systems/online/comparison.md)解释同一次停顿。

也可以直接读[从连续生成到并发请求](./paths/requests.md)。只需要会读向量和矩阵运算。用两层小模型算出一个新 token，再跟着第二条请求进来，区分真正保存的内容和提前分配的空间。无需先学编译器，也不要求先训练出自己的模型。

## 从一次解码进入 GPU

[大模型推理算子与 GPU 优化](../courses/inference-kernels/index.md)沿着同一层注意力找到[实际执行的内核](../courses/inference-kernels/gpu/trace.md)。从逐行归约开始，自己算[线程读到哪些地址](../courses/inference-kernels/gpu/layout.md)、[一个 SM 能放下多少块](../courses/inference-kernels/gpu/residency.md)，再用[两次计时](../courses/inference-kernels/gpu/scale.md)检验性能预测。接着从[一个点积](../courses/inference-kernels/matrix/dot.md)写到 [Tensor Core 矩阵内核](../courses/inference-kernels/matrix/fragments.md)，沿真实模型验证[旋转与 KV 写入](../courses/inference-kernels/fusion/consume.md)，为[词表计分](../courses/inference-kernels/fusion/normalizer.md)选择输出。[配套实验](../../../examples/labs/index.md#inference-kernels)保留设备记录，也可在本地编译和改写。进一步研究[在线合并](../courses/inference-kernels/attention/combine.md)、[解码分段选择](../courses/inference-kernels/decoding/heldout.md)和[分页注意力](../courses/inference-kernels/decoding/plan.md)。研究长历史时，可从 [MLA 的四种计算次序](../courses/inference-kernels/history/absorb.md)进入，沿[稀疏读取](../courses/inference-kernels/history/locality.md)读到[压缩状态的回退](../courses/inference-kernels/history/branch.md)。递推模型可从[分段扫描](../courses/inference-kernels/scan/compose.md)读到 [Mamba-2 的跨块读出](../courses/inference-kernels/scan/pieces.md)和 [Gated DeltaNet 的三角求解](../courses/inference-kernels/scan/solve.md)。

MoE 从[一次 Top-k 选择](../courses/inference-kernels/moe/routes.md)出发，对照 [DeepGEMM 的设备调度](../courses/inference-kernels/moe/scheduler.md)和 [Qwen3.6 两行输入的真实专家计算](../courses/inference-kernels/moe/qwen.md)。

低精度专题沿[四位权重的打包顺序](../courses/inference-kernels/precision/packing.md)追到[实际矩阵指令](../courses/inference-kernels/precision/mma.md)，再用[逐层替换和查表任务](../courses/inference-kernels/precision/scores.md)判断哪些数值差异会影响结果。

最后用[同一条请求的换批对照](../courses/inference-kernels/capstone/batch.md)追查浮点差异，再从[硬件计数](../courses/inference-kernels/capstone/traffic.md)回到[替换分页注意力后的整轮交付](../courses/inference-kernels/capstone/delivery.md)。

## 从推理程序到运行时执行

[推理图编译与运行时执行](../courses/inference-optimization/index.md)沿两轮 Qwen3 调用，先看[怎样把不同进度的请求放进一次前向](../courses/inference-optimization/entry/forward.md)，再追踪[本轮更新由谁读取](../courses/inference-optimization/entry/observable.md)。结合 [Nsight Systems 记录](../courses/inference-optimization/entry/launch.md)，判断[输入准备和存储复用能否提前](../courses/inference-optimization/entry/path.md)。接着读[捕获图与守卫](../courses/inference-optimization/capture/capture.md)，检查[动态批次](../courses/inference-optimization/capture/axes.md)如何改变程序选择，以及[下一次查询怎样发现漏写](../courses/inference-optimization/capture/paged.md)。

[推理图分区与代码生成](../courses/inference-optimization/partition/boundaries.md)从同一份计算的不同切法进入编译器。对照[投影的实现选择](../courses/inference-optimization/partition/selection.md)和[同一份程序内的换核](../courses/inference-optimization/partition/dispatch.md)，再用[不同历史长度的七条请求](../courses/inference-optimization/partition/padding.md)判断是否值得补齐到八条。

[计划复用与 CUDA Graph](../courses/inference-optimization/graphs/workload.md)从一份过期的注意力计划讲到[流捕获](../courses/inference-optimization/graphs/record.md)，再对照[编译与重放](../courses/inference-optimization/graphs/variants.md)和[图内存池](../courses/inference-optimization/graphs/pools.md)。

[多批次在途时的正确性与性能](../courses/inference-optimization/inflight/transfer.md)从三条流的传输与计算讲到[验证树的状态提交](../courses/inference-optimization/inflight/commit.md)，对照[专家任务排列](../courses/inference-optimization/inflight/experts.md)和[多模态前缀](../courses/inference-optimization/inflight/positions.md)。

[部署选择与跨层验证](../courses/inference-optimization/deploy/contract.md)从导出投影与跨设备回退进入[两轮 vLLM 追踪](../courses/inference-optimization/deploy/requests.md)，把[前缀复用与分桶](../courses/inference-optimization/deploy/buckets.md)的联合作用追到下一轮输出和首词延迟。

## 换一条入口

- **想拆开一层网络**　从[一次前向](../courses/workloads/decoder/forward.md)追踪一行输入。再看[旋转位置嵌入](../courses/language-models/transformer/position.md)怎样改变注意力打分，以及 [RMSNorm](../courses/language-models/transformer/residual.md)怎样调整残差流。
- **想看机器如何执行**　读 [GPU 的执行与存储](../../notes/hardware/gpu/index.md)，再看[分块注意力](../../notes/kernels/algorithms/flash_attention.md)如何减少中间结果的搬运。
- **想追踪引擎**　从 [vLLM 的请求与执行](../courses/vllm/index.md)追到[流式返回与断连](../courses/vllm/entry/http.md)，也可对照 [nano-vLLM 源码笔记](../../notes/inference/nanovllm.md)。要研究实现选择，可以接着看[编译后的程序如何复用](../compiler/paths/shapes.md)。
- **想把模型分给多张卡**　从[分布式推理系统](../courses/distributed-inference/index.md)理解张量分片，用两个 CPU 进程[执行 Qwen3](../courses/distributed-inference/replica/feedback.md)，再算[四张卡能接下哪些请求](../courses/distributed-inference/replica/choices.md)。

[课程与学习路线](./curriculum.md)介绍从基础到训练、推理、强化学习和平台的安排。研究引擎时可以按问题选读 [vLLM、SGLang 或 DeepInfer 的课程规划](./curriculum.md#推理与服务)。目前可读的教材章节见[课程索引](../courses/index.md)。
