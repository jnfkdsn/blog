---
title: Python 构造与遍历，操作包装对象何时失效
description: 用显式删除和空管线区分操作被销毁、包装对象失效与离开默认上下文。
keywords: Python 绑定、操作生命周期、Python Bindings、OpView、InsertionPoint、PassManager.run、invalidate_ops
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

<script setup>
import WrapperLife from './WrapperLife.vue'
</script>

# Python 构造与遍历，操作包装对象何时失效

[Python 编辑器](../../../../../examples/mlir/tools/edit.py)第一次取得函数后，没有改任何指令，只运行一个空管线。

```python
first = m.body.operations[0].operation
before = str(m)
PassManager.parse("builtin.module()").run(m.operation)
print(str(m) == before)
first.verify()
```

在本组的官方 Python 绑定上，先打印 `True`，下一行却报告 `the operation has been invalidated`。重新从 `m.body` 取出函数，它又可以正常使用。弄清这一点后，即使碰到一个不知道会改哪些操作的外部 Pass，也有办法安排自己的脚本。

## 一个操作，两层 Python 访问

`m.body.operations[0]` 取出块里的第一个操作视图。绑定可以根据操作名返回特定的 `OpView` 子类，让程序按该操作的字段访问 IR。`.operation` 取得通用的 `Operation` 包装对象。两者指向同一个底层操作。把通用对象再存进一个列表，无法保住一条将被删掉的指令。

这个函数只有一个块。重新取得函数与块后，编辑器从两条常量之后取出加法，沿第二个操作数的 `owner` 找到常量 7。这里已知该值是操作结果。如果遍历任意函数，还要考虑块参数，它的拥有者是块。

```python
addition = block.operations[2].operation
old = addition.operands[1].owner
with ir.InsertionPoint(addition):
    probe = arith.ConstantOp(ir.IntegerType.get_signless(32), 8).operation
```

`InsertionPoint` 为作用域内的构造指定插入位置。常量创建后已经在加法之前。为了看清移动，脚本先把新常量 `detach_from_parent()`，仍能读出它的名字 `arith.constant`，然后重新插入。此时没有人使用它。接下来才改变加法。

```python
addition.operands[1] = probe.results[0]
if list(old.results[0].uses):
    raise ValueError("unexpected live use")
old.erase()
```

这个局部检查利用了旧定义是无副作用、只有一个结果的常量。`old.erase()` 会使包装对象失效并销毁操作。Python 变量 `old` 还在，绑定却不会再让它执行 `verify()`。

## 空管线究竟清理了什么

<WrapperLife />

读 20.1.8 的 [`Pass.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bindings/Python/Pass.cpp)。`run` 的 `invalidate_ops` 默认开启，绑定先调用 `clearOperationsInside`，才调用 `mlirPassManagerRunOnOp`。再看 [`IRCore.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bindings/Python/IRCore.cpp)，清理沿前序走访跳过根，对下层操作已有的包装对象做失效处理。这里的根是 `m.operation`，函数在根下面。空管线也走这条路径。

再作一次对照。把刚刚重新取得的函数 `fn` 交给 `PassManager.parse("func.func()").run(fn)`。现在函数本身是根。调用前保存的加法包装失效，`fn.verify()` 却仍然成功。两次都没有改写 IR，改变的是哪一棵子树交给了管理器。

这是一项保守的接口约定。绑定无需精确追踪每个 C++ Pass 删除了什么，代价是有些还存在的操作也必须重新查找。将 `invalidate_ops` 关掉并不能使底层对象免遭删除。只为省去重新查找就关掉保护，会把问题变成脚本无法可靠判断的对象寿命问题。

## 退出 Python 上下文后，哪些对象仍然有效 {#离开-with-会发生什么}

脚本在 `with ir.Context(), ir.Location.unknown()` 外再次验证模块，得到真。离开作用域撤销的是构造新对象时可用的默认上下文和位置。脚本仍持有模块，绑定也维持了它所需的上下文引用。可对照[对象生存期说明](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Bindings/Python.md)与[实测记录](../../../../../examples/mlir/tools/results/edit.txt)。

所以，脚本要在两次变换之间记住一个待查位置时，可以先保存符号名和预期签名，变换后从有效的根重新查询。若变换有权改名、内联或复制函数，还要让变换提供对应关系，或者重新按程序含义识别。查到一个同名函数只说明这个名字现在能解析。
