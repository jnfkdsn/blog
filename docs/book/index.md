---
layout: page
sidebar: false
aside: false
title: 学习路线
description: 从构造编译器或理解模型执行开始，沿两条路线选读同一份模型与实验。
---

<script setup>
import BookIcon from '../.vitepress/theme/BookIcon.vue'
</script>

<main class="library-page library-index">
<div class="book-width">
<span id="教材"></span><span id="ai-compiler-教材"></span><span id="从哪里开始"></span>
<p class="kicker">READING PATHS</p>

# 学习路线

<p class="library-lead">可以从写一个编译器开始，也可以先看模型怎样生成下一个词。两条路线都能独立起步。</p>

<div class="book-directions">
<section>
<span id="进入一套编译系统"></span>
<span id="ai-compiler"></span>
<div class="direction-header"><BookIcon name="layers" />AI Compiler</div>

## 从程序到机器

能读懂函数、条件和循环，就可以动手构造编译器。

1. [传统编译原理](./courses/traditional-compiler/index.md)　从源文件构造语法树，沿不同的执行路径追踪变量的值。
2. [MLIR 与多层中间表示](./courses/mlir/index.md)　构造两种控制流，写改写规则，再让编译器利用自己定义的方言。
3. [TVM 的第一次执行](../notes/compile/tvm/01_execution.md)　跟着一次调用，找到生成的函数与运行时之间的分工。

<div class="direction-links">

[AI Compiler 导读](./compiler/index.md) · [八部完整目录](./compiler/curriculum.md)

</div>
</section>
<section>
<span id="ai-infra"></span>
<div class="direction-header"><BookIcon name="network" />AI Infra</div>

## 从模型到系统

从[Transformer 与现代语言模型](./courses/language-models/index.md)看文字怎样变成训练目标，前文又怎样影响下一次预测。手上已经有权重，也可以直接从一次生成开始。

1. [模型的一次前向](./courses/workloads/decoder/forward.md)　从输入的编号算到输出的分数，看看注意力读了哪些位置。
2. [从连续生成到并发请求](./infra/paths/requests.md)　引入第二位用户，算一算两条请求各需要多少缓存。
3. [vLLM 推理引擎与编译实现](./courses/vllm/index.md)　沿一次生成追到执行与交付。也可对照 [nano-vLLM 源码笔记](../notes/inference/nanovllm.md)。
4. [分布式推理系统](./courses/distributed-inference/index.md)　让两个进程共同执行一份模型，再判断每个副本能放下多少历史。

<div class="direction-links">

[AI Infra 导读](./infra/index.md) · [方向与课程](./infra/curriculum.md)

</div>
</section>
</div>

<span id="按问题选读"></span>

<section class="reference-links">

## 同一段计算，两种读法

模型第一次读入三个 token，下一次只读一个。沿两条路线选读同一组章节，读完再回到各自的问题。

- **编译器**　输入长度变了，能否沿用第一次生成的程序？[追踪形状与程序复用](./compiler/paths/shapes.md)
- **推理服务**　另一条请求加入时，已有缓存还能放得下吗？[计算并发请求的空间](./infra/paths/requests.md)

</section>
<span id="已经可以连读的基础单元"></span>
<section class="reference-links">

## 想系统读一门课

从[课程目录](./courses/index.md)进入，按课程自己的顺序读下去。要复现书中的结果，可以在[实验中心](../../examples/labs/index.md)下载包含配套输入与参考记录的实验包。已经知道要找哪项机制，可以去[专题知识库](../notes/index.md)查源码、指令和案例。

</section>
</div>
</main>
