---
order: 70
title: 区域、循环与调用的接口协议
updated: 2026-11-24
---

# 区域、循环与调用的接口协议

[区域操作定义](./regions_assembly)已经约定了 `my.scope` 的语义：进入一次，把输入交给 Block 参数，最后把 yield 的值交给父结果。解析器能建立这个容器，verifier 能检查类型对应，但通用常量传播还不知道“外面的 5 就是里面的 x”。

本章把这条传值关系提供给分析器，观察它怎样推出整个 scope 的结果为 7。随后把同一思路推广到分支、循环和调用，解释这些接口分别让消费者看到了哪一部分程序。

## 1. 容器里的一次计算

为集中观察协议，本章工程把 scope 收窄为一个 i32 输入和结果；执行一次、显式传值、禁止外部 SSA 捕获的语义与前章相同。

```mlir
func.func @scope_constant() -> i32 {
  %c5 = arith.constant 5 : i32
  %r = "my.scope"(%c5) ({
    ^bb0(%x: i32):
      %c2 = arith.constant 2 : i32
      %sum = arith.addi %x, %c2 : i32
      my.yield %sum : i32
  }) : (i32) -> i32
  return %r : i32
}
```

按 scope 的定义，x=5 时得到 sum=7、r=7。通用分析器需要通过接口获知区域是否执行、可能执行几次，以及入口和出口如何传值，才能作出同样的推导。

因此“拥有一个 Region”没有提供足够的执行事实。我们需要显式说明入口、出口以及相应值的位置关系。

## 2. RegionBranch 描述控制转移

`RegionBranchOpInterface` 将父操作和它拥有的区域看作几个控制转移点。对 scope，可能路径只有：

```text
父操作入口 → body → 父操作的结果
```

查询起点是 parent 时，操作回答 body；查询起点是 body 时，回答 parent 的结果。核心实现为：

```cpp
void ScopeOp::getSuccessorRegions(
    RegionBranchPoint point,
    SmallVectorImpl<RegionSuccessor> &successors) {
  if (point.isParent())
    successors.emplace_back(&getBody(),
        getBody().empty() ? Block::BlockArgListType{}
                         : getBody().front().getArguments());
  else
    successors.emplace_back(getOperation()->getResults());
}
```

空 body 分支让接口在错误 IR 上也能安全返回；操作 verifier 随后给出空 body 的诊断。

从区域出发查询到 parent successor，表示退出区域并形成父操作结果；从父操作查询区域 successor，则表示进入 body。按查询起点和方向读取这两类转移。

## 3. 控制边上的值对应

为了继续推导 x=5，分析器还需要知道 scope 输入与入口参数之间的传值对应关系。

本例 `getEntrySuccessorOperands` 返回 scope 的输入序列，对应 body successor 中列出的一个 Block 参数。于是这条边建立了：

```text
%c5 → %x
```

出口则由 `my.yield` 的终结操作协议描述。它声明 `ReturnLike`，将其 operand 序列作为退出区域时传出的值；父操作的 successor inputs 指向结果 r。于是建立第二条边：

```text
%sum → %r
```

入口和出口是两次独立映射，不能根据名字相似或恰好只有一个值就省略。多结果情况下尤其需要保持顺序；若第三个返回值的类型或数量不匹配，接口/操作验证应拒绝对应 IR。

我们的自定义检查仍负责“恰好一个 i32 入口参数、终结操作必须为 my.yield”；接口的控制边验证与这些结构条件协作。已有普通 verifier 不会自动替你生成正确的控制流语义。

## 4. 常量传播穿过边界

消费者现在能完成连续推演：

| 分析位置 | 得到的事实 | 信息来源 |
|---|---|---|
| scope 外部 | c5=5 | arith.constant |
| body 入口 | x=5 | RegionBranch 的入口映射 |
| body 内部 | sum=7 | arith.addi 的常量计算 |
| scope 结果 | r=7 | yield 与父结果的映射 |

工程执行 SCCP，再进行 canonicalize 后，实际得到：

```mlir
func.func @scope_constant() -> i32 {
  %c7_i32 = arith.constant 7 : i32
  return %c7_i32 : i32
}
```

这里展示优化后的 IR。清理还会查询效果：本例 body 为纯计算，已知结果可被常量替换；若 body 含有可观察写入，则仍需保留相应效果。

这里不需要为 SCCP 新增一个“认识 my.scope 名字”的分支。通用分析消费控制流接口，具体操作负责准确描述自己的语义。

## 5. 分支与循环的不同路径

同样的协议可以描述 SCF，但答案与 scope 不同。

未知条件的 `scf.if` 可进入 then 或 else。两边分别返回 7 和 9 时，结果保留为非常量；若入口可达性分析确认条件为 true，则只考虑 then，结果可确定为 7。

对于携带一个状态的 `scf.for`，固定版本的基本 successor 查询给出：

```text
parent → body 或 parent
body   → body 或 parent
```

第一行包括零次执行，第二行包括回边与退出。迭代参数既接收入口初值，也接收上一轮 yield；分析需要沿这些边传播信息，直到稳定。

诱导变量由循环边界和步长产生，loop-carried 参数则从 init 和回边接收值。Successor inputs 可以只列后者，其余参数由循环协议或专门分析处理。

探针输出 `scf.for from parent: region0[1] parent[1]`，其中方括号记录沿该边关联的值数。

## 6. LoopLike 与 RegionKind 的职责

`LoopLikeOpInterface` 提供循环区域、边界和状态等查询。LICM 可借此定位循环，再结合效果、依赖和推测执行条件判断哪些操作适合移出。

另一层区别是区域自身采用什么语义。`RegionKindInterface` 区分 SSACFG 与 Graph：前者具有基本块控制流和相应 SSA 支配要求；后者不采用相同的顺序控制流规则。探针观察到函数体与本例 scope 的 body 需要 SSA dominance，而 `builtin.module` 的区域是 Graph。

RegionKind 作用于当前区域：Graph 区域中的 func 仍可以包含自己的 SSACFG 区域。各区域的执行含义继续由父操作和方言定义。

因此三个问题需要分开回答：

- RegionKind：这个区域内部采用哪类结构语义？
- RegionBranch：控制怎样进入、离开或在所拥有的区域间流动？
- LoopLike：这个操作怎样作为循环被查询和变换？

操作根据区域用途选择所需接口：

## 7. 从区域边界到函数调用

函数调用还多了一步：找到被调用者。工程的另一个例子是 `entry` 调用 `choose(true,3)`，被调用函数在 true 分支返回 7，然后 entry 把该值作为循环初始状态。

`FunctionOpInterface` 描述函数签名和参数结果结构，`CallableOpInterface` 描述可调用实体及其 body，`CallOpInterface` 描述调用目标和实参，并可借助符号表解析直接目标。自定义操作可按自己的调用模型实现相应接口。

本例探针解析到实际 callee。加入 inliner、SCCP 和清理后，调用与分支消失，循环的初始值成为 7。n=0 时返回 7；n 次循环每次再加 3，则按 i32 算术得到相应结果。这段数值关系是语义推演，实验主要核对变换后的 IR。

内联需要解析目标、允许搬入 body，并重连参数和 return。`DialectInlinerInterface` 提供相关约定，工具还需注册 Func 的 inliner extension。外部声明、无法解析的间接调用或禁止内联的边界，会限制可内联的范围。

## 8. 克隆与移动的额外约束

复制整个 Region 时，入口 BlockArgument、内部结果和分支目标都要映射到副本。`IRMapping` 可以记录这些对应，但它不会自动证明新位置的外部捕获依然受支配，也不会将符号引用转换成 SSA 引用。

本例使用隔离，将 SSA 输入集中到操作边界，降低了映射遗漏的风险。内联还需要把 caller 的实参与被复制 body 的入口参数关联，把 return 值接到原 call 的 users，并处理必要的 CFG 连接。控制流接口提供语义依据，具体重写仍须维护结构和作用域。

若自定义操作已有完整 Region verifier，下一步应先明确目标消费者需要什么：常量传播关心可达边与传值，循环移动关心循环范围与效果，内联关心跨边界是否合法。按这个问题选择接口，比同时添加大量接口再猜它们为何有效更容易验证。

## 检查与依据

可做一个有限修改：把 scope 的输入从常量 5 改成函数参数，预测 SCCP 能否继续把返回值改成 7。另一个思考题是将内部加法换成带副作用的操作；结果常量化和区域可删除还是否等价？

固定依据为 [ControlFlowInterfaces](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/ControlFlowInterfaces.td)、[稀疏数据流消费者](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Analysis/DataFlow/SparseAnalysis.cpp)、[SCF 实现](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/SCF/IR/SCF.cpp)、[调用接口](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Interfaces/CallInterfaces.td)与 [RegionKind 定义](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/IR/RegionKindInterface.td)。

[19 工程](https://github.com/jnfkdsn/aicompiler/tree/main/llvm-mlir/19-extension-interfaces)提供 scope 接口、常量传播、分支与循环查询、函数内联及错误输入，可用来观察接口信息如何影响分析和变换。
