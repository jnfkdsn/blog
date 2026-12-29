---
title: 宿主直接调用与整图入口的责任分配
description: 在同一个 TVM 模块里绕过 main，手工分配三份数组，比较两个入口各自接受哪些请求。
keywords: 宿主、调用约定、PackedFunc、入口检查、虚拟机、运行时
updated: 2026-12-29
pageClass: compact-tables
---

# 宿主直接调用与整图入口的责任分配

一份 `pair-bytecode.so` 交给两位开发者。一位使用 `vm["main"]`，另一位在同一个模块里直接查找 `matmul`、`add` 和 `relu`。他们都想交付乘积 $C$ 和分数 $Y$。如果两次调用都算对了，第二位开发者究竟替第一位做了哪些事？

## 用局部变量接替 VM 的槽

在[加载程序](../../../../../examples/compiler-architecture/boundaries/deploy.py)里找 `direct`。下面把三个函数的查找分开写，便于对照参数。

```python
mm = mod.get_function("matmul", query_imports=True)
add = mod.get_function("add", query_imports=True)
relu = mod.get_function("relu", query_imports=True)

c, z, y = (tvm.nd.empty((2, 2), "float32") for _ in range(3))
mm(x, w, c)
add(c, bias, z)
relu(z, y)
return c, y
```

查找时允许进入模块导入的其他模块。拿到的是 TVM 运行时可调用的函数，参数按它的打包约定传递。`mm` 对应的底层符号在 [LLVM 文本](../../../../../examples/compiler-architecture/boundaries/results/pair-compiled.ll)里接收的是参数表、类型码表、参数数目等信息。不能仅凭 Python 里写了三个数组，就在 C 里把同名符号声明成一个接受三个 `float *` 的函数。

从 `add` 的位置往两侧读。左边的乘法把结果放进 `c`，右边的激活要从 `z` 取数。`add(c, bias, z)` 同时把这两条边接好。若交换首尾参数，`c` 和 `z` 的形状、设备、类型完全一样，单靠这些检查发现不了接反。加法会读一份尚无有效内容的数组，还会覆盖调用者要的乘积。

这就能解释字节码里很有用的一项信息。它记下了这一次计算**哪一个实现的哪一次写，应该交给哪一次读**。单独导出三个函数，即使附上完整的张量形状，也不能唯一确定这件事。

## 返回约定写在哪里

从单输出换成双输出时，`main` 路线要改 Relax 的返回语句，重新生成控制程序。上节已经找到了保留 `%4` 和构造元组的指令。

手写宿主却可以从 `one-bytecode.so` 里取出同样三个名字，仍然返回 `c, y`。原因就在这几行里。宿主自己申请了 `c`，有权在加法完成后继续保存它。实验对四份制品都走了这条路。对于单输出的 `main`，只把其唯一结果和 `direct` 的第二项相比，另外单独校验后者的乘积。两者的公开返回接口已经不同。

这里有一个很强的假设。乘法要能被单独查找，它还得把完整的乘积写到外部指定的位置。另一次构建完全可以把乘法、偏置和激活融合起来，只为外部提供 `main` 承诺的 $Y$。只要没人承诺要保留内部函数，那个能额外交出 $C$ 的宿主就得随构建一起改。**依赖内部入口会扩大编译器以后必须维持的接口。**

## 谁拒绝不合尺度的请求

现在把偏置改成三项。乘法不使用偏置，单看它的参数仍然可以执行。整段请求却已经不满足约定。

[双输出字节码](../../../../../examples/compiler-architecture/boundaries/results/pair-bytecode.txt)在乘法之前先检查三份输入。最后一次 `match_shape` 对 `%2` 的第零轴要求长度 2。实验给 `main` 传入 `[1, 2, 3]`，[记录](../../../../../examples/compiler-architecture/boundaries/results/tvm-deploy.txt)中能看到三个张量检查、三次形状匹配，随后在偏置处报错，尚未出现 `matmul` 的调用事件。

手写的 `direct` 只在满足约定的输入上运行。它没有在第一行核对整段程序的形状。即使某个内核包含本地的参数检查，也不能据此认定它会在第一次分配或乘法之前替整个请求把关。若产品要求在提交任何工作前拒绝坏请求，手写宿主还需要在前面加一次整体验证。

两条路的数值对照成立，比较的输入域和结果项现在也都说清楚了。还有一个独立选择。假如依然想让编译器负责检查和组织调用，执行时一定要逐条解释这些指令吗？[把控制程序也编成本地函数](./control.md)就能观察到第三种安排。
