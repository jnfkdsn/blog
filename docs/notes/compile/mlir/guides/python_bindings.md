---
order: 60
title: Python 绑定中的构造、变换与生命周期
updated: 2026-11-24
---

# Python 绑定中的构造、变换与生命周期

[C API](./c_api)展示了一个外部程序怎样管理模块并改变返回值。Python 绑定进一步把这些动作包装成可组合的对象接口，适合原型工具、测试输入生成和编译流程组织。它并没有另外实现一套 Python IR：脚本仍在操纵底层 MLIR 对象。

本章沿同一个 `20+22 → 42 → 改为7` 的过程展开。先完成一次变换，再解释看似简洁的 with、操作包装和插入点背后保留了哪些约束。

## 1. 解析与运行 Pipeline

下面的程序使用固定源码构建出的官方 mlir Python 包：

```python
from mlir.ir import Context, Location, Module
from mlir.passmanager import PassManager

source = """module {
  func.func @answer() -> i32 {
    %a = arith.constant 20 : i32
    %b = arith.constant 22 : i32
    %r = arith.addi %a, %b : i32
    return %r : i32
  }
}"""
with Context() as ctx, Location.unknown():
    module = Module.parse(source)
    pm = PassManager.parse("builtin.module(canonicalize)")
    pm.run(module.operation)
    print(module)
```

输出仍然是一个返回常量 42 的函数。PassManager 调用的是 C++ 编译基础设施；Python 在这里组织流程，没有执行 answer 的目标机器码。

`with Context()` 设置当前线程的默认 Context，Location.unknown 设置默认位置，后续构造与解析据此取得参数。退出作用域时撤销这些默认值，对象的存活则继续遵循绑定中的生命周期关系。

## 2. 访问对象与定位修改位置

在同一个 with 中继续取得 return：

```python
function = module.body.operations[0]
block = function.regions[0].blocks[0]
ret = block.operations[len(block.operations) - 1]
```

module.body 是模块的 Block，function 是其中的操作包装；其第一个 Region 的第一个 Block 是函数体。本例结构固定，实际工具面对任意模块时仍需检查名称和形状。

Python 可以返回通用 Operation 或具体 OpView，它们访问同一底层对象。通过 `.operation` 可以取得通用操作入口。

这里使用 `len-1` 取得最后一项，符合当前版本列表接口支持的索引方式。

## 3. 插入点与 SSA 修改

现在构造一个常量 7：

```python
from mlir.ir import InsertionPoint, IntegerType, IntegerAttr
from mlir.dialects import arith

with InsertionPoint(ret):
    i32 = IntegerType.get_signless(32)
    seven = arith.ConstantOp(i32, IntegerAttr.get(i32, 7))
ret.operands[0] = seven.result
assert module.operation.verify()
pm.run(module.operation)
print(module)
```

InsertionPoint(ret) 指定新操作插在 ret 之前。因此 seven 的定义支配 return 的使用。arith.ConstantOp 的 Python 构造包装把类型和属性交给底层操作构造；插入点负责让它进入正确的 Block。

`ret.operands[0] = seven.result` 改变的是引用关系。它没有计算整数返回值，也没有自动删掉常量 42。第二次 canonicalize 才清除死常量，输出为：

```text
module {
  func.func @answer() -> i32 {
    %c7_i32 = arith.constant 7 : i32
    return %c7_i32 : i32
  }
}
```

默认插入点减少了显式参数，但也意味着代码有一个环境依赖。较长函数或多个 Block 的构造中，应让插入点作用范围尽量清晰；否则一个正确操作可能被插进错误区域。必要时可显式传入位置/插入点参数。

## 4. 对象存活与默认作用域

Python 包装会保留相关拥有者的引用，让合法使用不必完全照搬 C 的手动释放。下面的模块在离开 with 后仍然可以验证：

```python
with Context():
    module = Module.parse("module { func.func @f() { return } }")
print(module.operation.verify())  # True
```

module 保留了对底层 Context 的生命周期依赖。退出 with 只撤销默认 Context，仍存活的 module 可以继续使用它。

显式 erase 后，Python 变量仍存在，但其底层操作已删除。这个版本的行为如下：

```python
victim.operation.erase()
victim.operation.verify()
```

第二行产生 RuntimeError：`the operation has been invalidated`，因为显式删除使这个包装失效。经过外部 C++ Pass 改写后，安全的做法是从存活模块重新取得操作。

因此，运行修改 IR 的 pipeline 后，应重新取得需要的操作，避免继续持有已被 rewrite/erase 的叶操作包装。

## 5. 错误报告与验证层次

文本不合法会在 parse 时失败；pipeline 名字错误会在 PassManager.parse 阶段失败；Pass 执行失败发生在 run；构造出的结构违反契约则由 verifier 报告。这些位置与 C++ 工具是一致的，只是调用者看到 Python 异常和诊断。

不要用一个宽泛 `except: pass` 吞掉所有错误后继续使用 module。若这是编译服务，应保留失败阶段、诊断和输入快照，并让上层知道没有得到有效编译结果。

本例 C 与 Python 两条路径产生相同的两份规范 IR，这比仅检查“import 成功”更有意义。但它仍不证明所有 dialect 的 Python 包装可用；某些扩展需要额外的生成绑定、注册和编译配置。

## 6. 从脚本原型到实际接入

Python 很适合生成边界输入、组合已有 Pass 和检查输出。例如把 answer 中两个常量参数化，得到一组可预测的常量折叠测试。但核心 rewrite 若需要与 driver、分析缓存及性能要求紧密合作，通常仍会放进 C++ Pass，再由 Python 调度。

本系列使用 LLVM 20.1.8 的 MLIRPythonModules 及同一次构建的本地扩展库。安装时按实验环境说明匹配依赖、Python 版本和 package 路径。

可以做一个有限练习：把构造的 7 改为输入参数指定的整数，预测两次打印差异，再加入错误 pipeline 名称，说明错误发生在执行前还是执行中。无需先记住整套绑定 API。

## 依据与实践

固定来源：[Python 绑定及所有权](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/docs/Bindings/Python.md)、[IR 包装实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Bindings/Python/IRCore.cpp)。当前在线[绑定文档](https://mlir.llvm.org/docs/Bindings/Python/)适合查询新版本，示例行为以固定构建为准。

[23 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/23-bindings)包含完整脚本、与 C 输出的对照、删除包装反例和默认 Context 作用域检查。后续若要把 IR 保存为紧凑文件，还需要区分[Bytecode 与方言版本](./bytecode)。
