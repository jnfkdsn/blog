---
excludeFromSidebar: true
order: 6
title: TVM 与 PyTorch Compiler 课程覆盖表
updated: 2026-12-13
---

# TVM 与 PyTorch Compiler 课程覆盖表

本表检查当前课程承诺的主题和证据。正文与参考实验已提供，不将作者运行成功记录成读者已掌握。更深的硬件优化和生产后端开发是后续任务，仍保留在长期能力范围内。

## TVM

[课程入口](./tvm/index.md)和[实验索引](../../../examples/tvm/README.md.txt)提供各章程序及 CPU 输出。这里使用 TVM v0.20.0 和 LLVM 14。

| 要查的问题 | 从哪里读 | 可以核对的结果 |
|---|---|---|
| 模型怎样变成一次调用 | [01 执行程序](./tvm/01_execution.md) | 同一份模型在两次构建中分别调用一次和三次数值函数 |
| 行数在哪里固定 | [02 导入](./tvm/02_relax.md) | 同一张 FX 图分别导入两行、五行，手写符号行数的 Relax 在同一 VM 接受三种行数 |
| 哪些操作能放在一起 | [03 图优化](./tvm/03_graph_optimization.md) | 在六个模型上对照分类与实际分组，含两支汇合和双输出 |
| 怎样识别归约 | [04 TensorIR](./tvm/04_tensor_ir.md) | 观察轴声明怎样影响清零，切换循环范围看读写区域。分成四份部分和后，段号在两块中含义不同 |
| 调度究竟改了什么 | [05 调度](./tvm/05_schedule.md) | 列宽与尾块、搬运与写回。把同一个内积放到行或列循环，比较重算和临时空间 |
| 怎样选择实现 | [06 自动调度与外部实现](./tvm/06_implementation_selection.md) | 同一负载下比较手写和搜索结果，复验查库未命中与模型内重放。演示外部调用与区域提取，未接入生产后端 |
| 输出怎样传回调用者 | [07 代码生成与 VM](./tvm/07_runtime.md) | 对照两种长度的 LLVM 内积循环，用一次和两次调用交付同一对结果。核对地址、存储持有与重载 |
| 怎样找第一处偏差 | [08 改写与定位](./tvm/08_investigation.md) | 改写时机、返回值共享、偏置下标与 reshape。接入模拟库后核对双输出、实参和回调 |

## PyTorch Compiler

| 主题 | 主要正文 | 作者证据 | 深入边界 |
|---|---|---|---|
| compile与执行 | [01](/notes/compile/pytorch-compiler/01_execution) | Inductor CPU数值与实际wrapper/C++ | 小例子不作通用加速承诺 |
| Dynamo/FX | [02](/notes/compile/pytorch-compiler/02_capture) | backend收到FX、第二次复用 | 观察后端返回FX Python，单独标注 |
| guards/动态shape/断图 | [03](/notes/compile/pytorch-compiler/03_specialization) | 静态/动态计数、显式断图、Inductor动态执行 | 数据相关shape和完整控制流另学 |
| 规范化/分解 | [04](/notes/compile/pytorch-compiler/04_normalization) | add_→add、输入修改补copy_、前后状态验证 | 独立functionalize观察，不冒充所有AOT实际顺序 |
| Inductor IR/layout | [05](/notes/compile/pytorch-compiler/05_inductor_ir) | 连续/非连续输入、调度表示 | 复杂布局与目标机制按任务深入 |
| 融合/调度/codegen | [06](/notes/compile/pytorch-compiler/06_codegen) | addmm+ReLU、Softmax内部循环和临时存储 | Triton路径说明职责，未GPU执行 |
| export/AOT | [07](/notes/compile/pytorch-compiler/07_export_aot) | 导出约束、包编译加载、三种batch与wrapper越界拒绝 | 未验证裸ABI完整检查或C++服务 |
| 训练机制 | [08](/notes/compile/pytorch-compiler/08_training) | AOT前后向图、真实Inductor loss与三项梯度 | 分布式/优化器编译/重算性能另学 |

## 交叉能力

[系统对照](/notes/compile/compiler_comparison)连接输入、IR、shape、实现选择、产物和运行边界；两套系统保持各自真实路径。练习分别体验图改写与算子调度，为方向选择提供实际依据。

复现与证据记录见 [课程实验环境](https://github.com/jnfkdsn/aicompiler/blob/main/environments/ai-compiler-course.md)。目录生成、源码阅读、实际运行和学习者独立完成分别记录，不能互相替代。
