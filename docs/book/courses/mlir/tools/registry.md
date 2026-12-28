---
title: 方言注册、按需加载与 Pass 依赖
description: 在一个最小上下文里分三次观察同一个操作，再追查输入里从未出现的 arith 方言。
keywords: DialectRegistry、MLIRContext、getOrLoadDialect、getDependentDialects、方言注册
updated: 2026-12-28
pageClass: compact-tables mlir-tools
---

# 方言注册、按需加载与 Pass 依赖

两位同事都能读出 `func.func`，一人却在第一条 `"my.advance"` 处收到方言未注册的诊断。把输入换成通用打印形式没有帮助。双引号已经表明它在使用通用形式了。

先把两个命令行工具的差异缩小到一个上下文。在没有解析任何输入前，问三件事。

- 当前上下文是否有办法按名字构造 `my`？
- 这个上下文里是否已经有了 `my` 的实例？
- 操作名 `my.advance` 是否已经有了注册定义？

## 从构造办法到具体对象

[`registry.cpp`](../../../../../examples/mlir/tools/registry.cpp) 从一个新的 `MLIRContext` 开始。把下面三行和[实际记录](../../../../../examples/mlir/tools/results/plugins.txt)对应起来。

```cpp
mlir::DialectRegistry r;
r.insert<mlir::my::MyDialect>();
ctx.appendDialectRegistry(r);
```

| 观察时刻 | `my` 可用 | `my` 已加载 | 操作已注册 |
|---|---:|---:|---:|
| 新建上下文 | 0 | 0 | 0 |
| 追加上面的登记表后 | 1 | 0 | 0 |
| 调用 `ctx.getOrLoadDialect("my")` 后 | 1 | 1 | 1 |

第二行尤其重要。在这一刻，若仅仅想确认能否按需加载，查询 `getLoadedDialect` 就问错了问题。它只报告已有实例。下一步请求加载时，上下文才用登记的构造方法建立对象。随书 [`MyDialect::initialize`](../../../../../examples/mlir/tools/Advance.cpp) 把 `AdvanceOp` 加入这个上下文，也装好上一章用到的字节码接口。

这三列描述的是本例。加载某个方言不能保证拼写出来的任意操作名都合法。若方言只定义了 `advance`，查另一个名字还要看它是否也有注册定义，以及方言如何处理未知操作。

## 为什么大多数命令没有显式加载语句

跟踪[文本解析器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/AsmParser/Parser.cpp)的 `parseGenericOperation`。看到带双引号的操作名，它先查现有定义。若还没有注册，从第一个点号之前取到 `my`，尝试查找或按需加载方言。加载成功就重新取得操作名信息。这样，工具可以一开始就登记许多方言，只在读到其中几种时建立相应实例。

允许未注册方言时，通用语法仍给出了操作数、属性、结果类型等边界，解析器能够把结构保留下来。若输入只写了一段由方言自定义的简写，工具还缺少消费那些记号的解析方法。即使读进通用形式，第二版步幅必须为正的那条规则也不会凭名字出现。

## 输入里找不到的方言从哪里来

换[另一份输入](../../../../../examples/mlir/tools/discard.mlir)。函数使用一个 i32 参数，只含移动和返回，没有任何 `arith` 操作。运行 `my-expand` 却要创建 `arith.constant` 和 `arith.addi`。若之前的测试总是包含常量 17，解析器早已加载 `arith`，很难发现这项依赖。

[展开 Pass](../../../../../examples/mlir/tools/Passes.cpp) 因此声明

```cpp
void getDependentDialects(DialectRegistry &r) const override {
  r.insert<arith::ArithDialect>();
}
```

在[运行管线之前](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Pass/Pass.cpp)，管理器收集这些依赖，追加到当前上下文并逐项加载，再进入可能并行的执行阶段。在刚才的最小工具上，`arith` 的已加载状态确实从 0 变成了 1。

注意时序。读输入需要的 `my` 必须在解析时已经可用。即便未来某个 Pass 声明依赖它，也来不及挽救已经失败的输入解析。这些信息属于不同的消费者。
