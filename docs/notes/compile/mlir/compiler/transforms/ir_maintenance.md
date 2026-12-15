---
order: 25
title: CFG 克隆、移动与符号维护
updated: 2026-11-24
---

# CFG 克隆、移动与符号维护

[C++ IR API](./ir_api)介绍了创建、替换和删除。面对一个有分支、嵌套Region和函数调用的函数，操作还要维护不同种类的关系：SSA引用、CFG边、Region所有权以及符号解析。

本章围绕同一个 helper 函数完成重命名、克隆和常量移动。通过比较修改前后的引用，观察哪些对象需要重新映射，以及移动后如何检查支配与作用域。

## 1. 一个函数里的几种连接

helper有四个Block：入口、yes、no、merge。入口常量one被两个分支使用；yes还包含一个scf.if，其内部捕获函数参数x；merge通过Block参数接收结果，再调用leaf。

简化结构为：

```text
helper(flag,x):
  one = 1
  branch flag -> yes / no
  yes: v = nested if using x and one; branch merge(v)
  no:  b = x - one; branch merge(b)
  merge(m): r = call @leaf(m); return r
```

调用者另外有call @helper。这时至少要区分：operand指向哪个Value，branch指向哪个Block，操作属于哪个Region，call通过哪个SymbolRef找到函数。这些关系不能用同一种“改名字”统一处理。

## 2. 重命名要维护符号使用者

仅修改helper的sym_name，会让call @helper仍使用旧名字。固定工程使用SymbolTable：

```cpp
SymbolTable table(module);
if (failed(table.rename(helper, "renamed")))
  return failure();
```

目标名称必须不存在；本例先选择确定无冲突的新名。实际输出中caller的调用变为call @renamed，符号表查询也以新名称找到同一函数。

函数调用通过符号引用定位 callee，这类引用由 [SymbolTable 接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/SymbolTable.h) 查询和更新。函数体内的 SSA operands 则由 Value 的使用关系连接，使用 RAUW 等接口修改。

## 3. 克隆整个 CFG 的映射

接下来复制renamed：

```cpp
IRMapping mapping;
auto copy = cast<func::FuncOp>(helper->clone(mapping));
copy.setName("helper_copy");
table.insert(copy);
```

Clone 递归复制函数体，建立旧 Block/Value 到新对象的映射。新函数使用自己的入口参数和操作结果，分支的 successor 也映射到新 Block。

固定探针检查了四个Block的归属、BlockArgument身份、条件分支的两个目标，以及嵌套if里的add左值确实是新函数的x参数。输出全部确认映射成立。

clone 中的 call @leaf 仍通过符号解析指向原模块的 leaf。克隆相互调用或递归的函数集合时，需要在 SSA/Block 映射之外，另行建立符号映射并更新调用。

## 4. 跨 Block 移动破坏了什么

原来的one在入口定义，支配yes和no。现在用moveBefore把它移到yes中的第一条操作之前：

```text
entry: branch flag -> yes / no
  yes: one = 1; ... use one ...
  no:  b = x - one
```

从入口直接走no时，没有经过one的新定义。因此对象列表虽然已经更新，verifier报告operand does not dominate this use。

固定工程只在编译器对象上构造这个反例，验证失败后把one移回入口terminator前，重新验证成功。它没有把非法IR编译执行。

`moveBefore` 更新操作的位置和所属容器。调用前需要检查移动后的 operands 是否可用、结果是否仍支配 uses，以及 Region 是否允许相应捕获。跨越 `IsolatedFromAbove` 时，应通过参数或合法操作结构传值。

## 5. Verifier 通过之后仍要证明语义

即使移动保持支配，也可能改变内存读写顺序、条件执行次数或异常/未定义行为的触发条件。例如把可能除零的计算从分支提升到入口，结构可以合法，却可能在原本不执行它的路径上引入问题。

所以合法移动需要两层判断：先维持IR结构关系，再依据效果、依赖与可推测执行条件证明语义。相关事实见[优化合法性](../analysis/legality)。如果在Pattern driver内部实施修改，还应使用对应rewriter通知协议；本例是独立C++探针，没有正在运行的driver需要接收通知。

## 6. 未知符号作用域的保守策略

未注册的带 Region 操作可能定义额外符号表。工具缺少相应信息时，需要保守处理其内部引用，待结构明确后再重命名。

固定工程在模块body上调用getSymbolUses，遇到这种未知区域返回无法完整确定的结果。随后由本工具自己的保护条件拒绝重命名，保留原符号h。

本例在符号表的 body Region 中查询使用者。符号表操作本身与 body 的查询范围不同，嵌套符号表也会限制遍历；工具据此加入保护检查，保证重命名覆盖已知的引用范围。

在真实工程里，如果新操作本来就属于已知方言，应注册它并提供明确结构；保守拒绝适用于当前确实无法理解的输入边界。

## 依据与实践

固定来源：[Operation克隆与移动](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/Operation.h)、[IRMapping](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/IRMapping.h)、[SymbolTable实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/IR/SymbolTable.cpp)。

[26 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/26-ir-maintenance)提供完整函数、映射身份检查、重命名结果、非法移动诊断及恢复。有限练习：增加一个只在yes使用的常量，比较它移入yes所需的条件，与当前one的区别。
