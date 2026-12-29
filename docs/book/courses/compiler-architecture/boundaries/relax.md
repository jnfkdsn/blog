---
title: 从 Relax 函数到可装载的 CPU 制品
description: 分开构建和运行两个进程，查清一份 TVM 动态库里有哪些计算入口和控制信息。
keywords: TVM、Relax、AOT、制品、动态库、LLVM、代码生成、编译流水线
updated: 2026-12-29
pageClass: compact-tables
---

# 从 Relax 函数到可装载的 CPU 制品

现在可以把[第 1 章里的三个函数](./responsibility.md)真的交给另一进程了。我们选一个特别容易核对的版本。推理时不记录日志，所有参数显式传递，只收固定形状的 CPU 张量。准备两种用途，一种只取分数 $Y$，另一种还要取走乘积 $C$。

本章用 Apache TVM 0.20.0 和 LLVM 14。本地运行了构建程序和独立的加载程序。读者可以直接对读[构建记录](../../../../../examples/compiler-architecture/boundaries/results/tvm-build.txt)与[运行记录](../../../../../examples/compiler-architecture/boundaries/results/tvm-deploy.txt)。[实验手册](../../../../../examples/compiler-architecture/boundaries/README.md)列出了重建这几份制品的命令。

## 先确定调用者要带走什么

```text
X = [[ 1, -2,  3],      W = [[2,  0],     b = [1, 2]
     [ 4,  0, -1]]           [1,  5],
                              [1, -2]]
```

第一行第二列的乘积是 $1\times 0+(-2)\times 5+3\times(-2)=-16$。加第二项偏置 2 后得到 $-14$，激活后变成零。三个不同的数适合用来辨认三个阶段。

$$
C=\begin{bmatrix}3&-16\\7&2\end{bmatrix},\qquad
Z=\begin{bmatrix}4&-14\\8&4\end{bmatrix},\qquad
Y=\begin{bmatrix}4&0\\8&4\end{bmatrix}.
$$

只要 $Y$ 的调用者从最终的零分辨不出先前究竟有多小。若有人要原来的 $-16$，从 $Y$ 反推不回来。第二个版本必须在原值仍可得时保留它，或另行重算。

## 构建进程看到的程序

Relax 是这里表达整段张量计算的语言。在[构建程序](../../../../../examples/compiler-architecture/boundaries/build_tvm.py)中，`R.function` 标记一个由 TVM 解析的函数。下面是双输出版本。

```python
@R.function
def main(x: R.Tensor((2, 3), "float32"),
         w: R.Tensor((3, 2), "float32"),
         b: R.Tensor((2,), "float32")) -> R.Tuple(
             R.Tensor((2, 2), "float32"), R.Tensor((2, 2), "float32")):
    c = R.matmul(x, w)
    y = R.nn.relu(R.add(c, b))
    return c, y
```

构建时有形状、类型和返回顺序，却没有给出上面任何一个输入元素。矩阵乘输出所需的空间已经能确定。哪几项会被激活置零仍要等到运行时。把 `w` 放在参数里还意味着制品本身不能告诉加载方“这次应使用哪个模型的权重”。

固定目标与默认优化管线，先让 TVM 生成字节码形式的控制程序。

```python
exe = relax.build(Both, target="llvm -num-cores=1",
                  exec_mode="bytecode")
print(exe.as_text())
exe.export_library("pair-bytecode.so")
```

沿[构建函数的末尾](https://github.com/apache/tvm/blob/v0.20.0/python/tvm/relax/vm_build.py#L246-L268)看，Relax 管线先处理输入模块。`_vmcodegen` 接着组织控制程序，把仍要生成实现的函数交给后续步骤。`_vmlink` 把计算模块等材料与执行所需的信息组合起来。这里有两份互补的证据。

- [字节码文本](../../../../../examples/compiler-architecture/boundaries/results/pair-bytecode.txt)中有 `@main`，可以找到检查、分配、调用和返回。里面没有三重循环在做点积。
- 同一次构建的 [LLVM 模块导出清单](../../../../../examples/compiler-architecture/boundaries/results/tvm-build.txt)里有 `matmul`、`add`、`relu`。三个函数都接受张量参数，但其中任何一个都没有承担整个 `main`。

因此字节码执行与本地机器代码可以出现在同一次调用里。虚拟机逐条处理控制指令，遇到乘法时转去执行已经生成的 CPU 函数。机器上的每次浮点乘法不需要各发一条虚拟机指令。

## 关掉编译进程再调用

另一个 Python 进程加载 `libtvm_runtime.so`，读入共享库并创建虚拟机。

```python
mod = tvm.runtime.load_module("pair-bytecode.so")
vm = VirtualMachine(mod, tvm.cpu())
c, y = vm["main"](x, w, b)
```

这里的实参已经用 `tvm.nd.array` 准备好。实验启动第二个进程时设置 `TVM_USE_RUNTIME_LIB=1` 并核对实际加载的库。它没有再构造 Relax 模块，也没有继承第一个进程里名为 `Both` 的对象。只换偏置为 `[-9,19]`，同一份制品交付的 $Y$ 变为 `[[0,3],[0,21]]`，$C$ 保持原样。

这次分离证明了在所用环境中，执行不需要继续持有原编译进程。部署端仍然有 Python 宿主、TVM 运行库和正确的输入。若产品要求连 Python 都拿掉，还得另行提供加载与调用的宿主。

最容易漏掉的一步藏在上面短短的第三行里。调用者没有为 `c` 分配数组，也没有把它交给 `matmul`。那么第一章所说的那 16 字节从哪里来？[沿字节码跟一次分配](./slots.md)。
