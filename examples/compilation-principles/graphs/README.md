# 从返回约定到具体的计算图

[AI 编译通用原理](../../../docs/book/courses/compilation-principles/index.md) · [TVM 与 PyTorch Compiler 对读](../../../docs/notes/compile/compiler_comparison.md)

在 `examples/compilation-principles/graphs` 运行。第一项只需要 PyTorch，参考环境用 Python 3.12、PyTorch 2.7.1+cpu。几个固定函数的参数位置是已知的，涉及 FX 的检查只覆盖这些图。

```sh
python3 uses.py
```

先看 [uses.txt](./results/uses.txt) 中的 `single t+t`。两个输入位置都引用 t，`users` 却只列出一个加法。再看 `pair t+t`，图中的加法没变，返回值里多了一个 t。现在把加法的第二个位置改掉，哪些引用还在？把打印的 `positions` 和图中每条边对上。

## 多交还一个值

以下实验会编译 CPU 代码，需要本机 C++ 工具链。关注图与行为，首次编译的耗时不用于推断吞吐。

```sh
python3 observe.py --inductor
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS=aot_graphs,post_grad_graphs,ir_post_fusion,output_code python3 returns.py
TORCH_LOGS=recompiles python3 batches.py
```

- [输出共享](./results/cpu.txt)　先核对数值，再改写一份输出，观察另一份是否一起改变。
- [三种返回方式](./results/returns.txt)　分别让调用者拿到激活、偏置相加后的值或矩阵乘积。记录摘录了生成代码，省去日志前缀。
- [批量变化](./results/batches.txt)　输入行数依次为 2、5、2。重新进入函数和重新生成代码是两件事。

## 可选的 TVM 对照

在另一个能导入带 LLVM 后端的 TVM v0.20.0 及 PyTorch 的环境里，用 `python3 observe.py --relax` 检查共享，另运行 `python3 returns.py --tvm` 和 `python3 batches.py --tvm`。分别对照 [CPU 记录](./results/cpu.txt)、[FX 导入结果](./results/from_fx.txt)和[批量变化](./results/batches.txt)。[较早的 TVM 阶段摘录](./results/tvm.txt)来自另一套程序，只供对读。`returns.py` 明确列出所用的五个 Relax 变换，单独保留直接编译的对照。工具版本变化时，先核对输入和返回约定，再看生成函数与指令。
