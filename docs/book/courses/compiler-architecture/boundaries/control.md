---
title: 控制程序的编译与运行时观测边界
description: 沿 __vmtir__main 定位一次没有留下 VM 调用事件的矩阵乘，重建编译、加载、执行三者的关系。
keywords: TVM、编译执行、字节码解释、控制程序、插桩、可观测性
updated: 2026-12-29
pageClass: compact-tables
---

<script setup>
import Routes from './Routes.vue'
</script>

# 控制程序的编译与运行时观测边界

在 Python 中给虚拟机装一个观察函数。每遇到一次由它通知的调用，就在真正调用之前记下名字。首先只对照双输出版本。

```python
events = []
def hook(fn, name, before, result, *args):
    if before:
        events.append(str(name))

vm.set_instrument(hook)
c, y = vm["main"](x, w, b)
```

[两次独立装载的结果](../../../../../examples/compiler-architecture/boundaries/results/tvm-deploy.txt)相当不同。第一次记录里有形状检查、分配和三个熟悉的计算名字。第二次得到一张空表。两次却都交付了乘积与分数，换一组偏置，分数又都按预期改变。连长度错误的偏置也都被拒绝了。

## 一条消失的调用指令

两份制品从相同的 Relax 程序生成。只将 `relax.build` 的 `exec_mode` 从 `"bytecode"` 改成 `"compiled"`。[第二份 VM 文本](../../../../../examples/compiler-architecture/boundaries/results/pair-compiled.txt)只剩下一个入口声明。

```text
@main num_inputs=3 vm_tir_func;
```

这里没有 `call matmul`。那就换一份同次构建的产物，读 [pair-compiled.ll](../../../../../examples/compiler-architecture/boundaries/results/pair-compiled.ll)。先找 `define` 开头的 `@__vmtir__main`。它检查参数并转入 `@__vmtir__main_compute_`。在后者内部搜索 `call i32 @matmul(`，能读到下面这一行，末尾略去了调试信息。

```llvm
%168 = call i32 @matmul(i8* nonnull %stack_value, i32* nonnull %stack_tcode,
                        i32 3, i8* undef, i32* undef, i8* undef)
```

第三个参数是 3。前两张表打包了输入、权重和目的张量及其类型信息。`i32` 返回状态码，乘积仍然按[第 4.2 节](./slots.md)看到的约定写进目的张量。这一次，组织调用的程序和计算乘法的程序都能在同一个 LLVM 模块里找到。静态文本说明有这条调用路径，实际有没有执行还要结合入口选择和运行条件判断。

## 回调装在了哪条路径上

在 TVM 0.20 的[运行时分派代码](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L621-L663)中，`main` 有两种实现方式。

字节码函数进入 `InvokeBytecode`。解释器的[指令循环](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L820-L840)遇到调用指令，交给 `RunInstrCall`。正是在[这段处理代码](https://github.com/apache/tvm/blob/v0.20.0/src/runtime/relax_vm/vm.cc#L780-L815)里，解释器检查有没有安装观察函数，有就把名字、调用前后标记等交给它。记录里的名字来自这里。

遇到 `kVMTIRFunc`，运行时按名字找到 `__vmtir__main`。它准备寄存器表，将三个实参放进去，连同虚拟机上下文、常量表和函数表一起传给生成的控制函数。函数返回后，运行时从紧跟在输入之后的槽中取回结果。这个入口仍要用到 VM 的对象和调用约定。内部那条直接调用乘法的机器代码却无需进入字节码的 `RunInstrCall`。

<Routes />

所以空表准确地报告了**这个回调没有收到事件**。若要比较两条路线的执行时间，应先找两者共同经过的起止点，如已经装载好制品后的请求入口与同步结果返回。若要比较乘法本身，还得把观察点放进两条路线都调用的计算函数，并确认插桩没有被优化消去。仅凭这里的事件数，推不出哪条路线更快。

## 从 Relax 构建到调用，编译器和运行时各做了什么 {#把整次交付画回来}

沿着本章的例子，现在能在一张纸上区分两条时间线。

- **构建时**，Relax 函数给出输入约束、计算和返回顺序。编译器选择计算实现，还为 `main` 编排检查、存储和调用。两种控制形式都可以随库交给另一个进程。
- **请求到来时**，宿主加载制品、绑定实际权重和输入，运行时提供张量和调用设施。控制程序把数据交给各计算函数，最后把仍有效的结果交回宿主。若改走 `direct`，中间那段编排由宿主承担。

第一章提出部署机上可能没有 Python。现在可以作更精确的判断。实验已经拿掉了构建进程，仍用 Python 创建 VM、准备输入和取回结果。单改 `exec_mode` 没有替换这个宿主。若还要求恢复[第二章](./capture.md)的中途日志，现有两份 Relax 程序里甚至没有这项行为。等整个请求结束再额外交付乘积，能否满足“即使加法失败也要留下这条日志”的要求？

试着为这个新要求画一次部署图。标出日志最迟发生的位置、失败后允许重试的部分，以及一条能区分两个设计的调用记录。这个判断用到了前三章的系统边界、控制权与可观察行为。至于源语言里哪些动作会被编进图，哪些只在构图时发生，还需要进一步研究前端怎样执行源程序。
