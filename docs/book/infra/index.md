# AI Infra

一个用户发来一句话，希望尽快看到第一个字。另一位用户的回答已经生成了一半。模型权重可以共用，两次请求的历史却要分开。服务器在下一轮接纳谁，又要给哪一条请求预留空间？

## 从已有权重出发

可以直接读[从连续生成到并发请求](./paths/requests.md)。只需要会读向量和矩阵运算。用两层小模型算出一个新 token，再跟着第二条请求进来，区分真正保存的内容和提前分配的空间。无需先学编译器，也不要求先训练出自己的模型。

## 换一条入口

- **想看懂模型**　从[一次前向](../courses/workloads/decoder/forward.md)认识注意力和前馈网络。回到[模型结构笔记](../../notes/inference/model_architecture.md)查归一化与位置编码。
- **想看机器如何执行**　读 [GPU 的执行与存储](../../notes/hardware/gpu/index.md)，再看[分块注意力](../../notes/kernels/algorithms/flash_attention.md)如何减少中间结果的搬运。
- **想追踪引擎**　[nano-vLLM 源码笔记](../../notes/inference/nanovllm.md)提供已有的入口和引擎片段。要研究实现选择，可以接着看[编译后的程序如何复用](../compiler/paths/shapes.md)。

预训练、后训练与平台方向目前有[课程设计和学习次序](./curriculum.md)，尚未形成可连续阅读的完整教程。已能独立学习的章节也可以从[课程索引](../courses/index.md)进入。
