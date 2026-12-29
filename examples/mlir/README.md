# MLIR 实验

想自己设计编译器，可以从[独立实验 1–10](./workshop/README.md)接手绑定树或给定的分支 IR。接着用自己的方言表示失败、跨函数交付，再依据范围事实消除检查。接入循环后，从[共享视图](./workshop/labs/06-views.md)出发，识别张量计算并完成缓冲化与运行时分派。[调度与演进](./workshop/DELIVERY.md)继续比较两种执行方式，并在扩展语言后重跑旧程序。标量路线可从实验 5 直接进入实验 10。独立包带工具骨架和调用者。下面的随书工程另包提供，适合对读完整实现。

[构造、检查与执行](./ir-construction/README.md)从对象到 CPU，涉及传统编译课的树和普通图。[修改标量编译器](./scalar-compiler/README.md)接着改写这两种控制流，跟踪规则与分析，保留新的分支作为独立实践。[定义方言](./scalar-compiler/dialect/README.md)用同一个驱动读取新操作，查上界、改写比较并验证 CPU 返回值。[分析与变换](./scalar-compiler/analysis/README.md)把上界传过块、区域与调用，再用它消去比较。[跨方言转换](./scalar-compiler/conversion/README.md)从同一份源文件生成两版共享库，检查调用与事件。[缓冲化](./bufferization/README.md)只需要 `mlir-opt` 与一份输入。

[张量值与结构化算子](./tensor-compiler/structured/README.md)从张量的局部更新和迭代域开始，把带偏置的矩阵乘法分解成两个算子。实调只取最终结果和同时取两个结果的入口，比较偏置放进归约前后的差异。

[张量、缓冲与一条可调用的基线](./tensor-compiler/buffers/README.md)继续使用上述结构化函数。检查 One-Shot 的复制决策，给已有方言接入模型，追踪归还责任，再让 C 和 Python 传入带间距的矩阵。

[结构化调度与依赖](./tensor-compiler/scheduling/README.md)重新从张量程序分支，核对分块次序与并行组装，为加一操作实现分块接口。用相同调用者检验直接分块、Transform 扩展和生产者融合。

[向量语义与目标选择](./tensor-compiler/vectors/README.md)沿用这个分块结果，核对点积和外积两种形式。另用四版逐项计算比较显式与自动向量化，在同一调用入口检查余块、汇编和原始时间。

[设备程序与异构交付](./tensor-compiler/device/README.md)用分组交换追踪尾部线程、共享槽、参数打包与两版真实启动。[依赖和容量模型](./tensor-compiler/device/models.py)及随书结果只需要 Python。

[开发调试与交付工具](./tools/README.md)提供两版方言工具、失败缩减、C/C++/Python 编辑入口与插件。可单独从一个下标计算开始，无需运行设备工程。

[领域方言与互操作](./domains/README.md)从 TOSA 和 StableHLO 追踪广播轴，用定点整数实现量化加法，切换压缩方向和运行库核对稀疏循环。三个案例可以分开读。

[领域表示与研究方法](./research/README.md)把同一条比较分别交给验证器和优化器，再对照两种转置布局。复算记录只需 Python，原生工具、验证方言和 GPU 测量可分开运行。

[独立贯通的算子实践](./kernels/README.md)可从 Softmax 的权重去向、矩阵乘的两行累加器或 Attention 的在线状态独立进入。先用 Python 复算记录，再用 LLVM/MLIR 20.1.8 构建并调用 CPU 版本。
