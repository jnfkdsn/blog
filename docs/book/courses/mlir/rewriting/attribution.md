---
title: 用匹配记录区分折叠与模式改写
description: 固定输入和规则，单独打开折叠，再交换规范化和自定义 Pass 的顺序。
keywords: GreedyRewriteConfig、Listener、notifyPatternEnd、greedy-rewriter、改写归因
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 用匹配记录区分折叠与模式改写

给 `RemoveZero` 写一项回归测试，输入是 `@twice`，最后用 FileCheck 验证 `x+x`。假设模式失效了，这项测试一定会报错吗？

## 启用折叠后，加零模式少命中几次 {#只改变一个开关}

[模式工具](../../../../../examples/mlir/scalar-compiler/src/pattern.cpp)从同一份模板生成了几个 Pass。这里比较其中两个。它们都只装入 `RemoveZero`，都关掉常量合并和区域简化。`course-pattern` 关闭折叠，`course-fold` 则允许它。两次都保留驱动的平凡死操作清理。

只看负责计数的部分，可以把监听者写成下面这样。

```cpp
struct Trace : RewriterBase::Listener {
  unsigned attempts = 0, hits = 0;
  void notifyPatternEnd(const Pattern &, LogicalResult result) override {
    ++attempts;
    hits += succeeded(result);
  }
};
```

把一条规则接到一个函数上，需要把驱动将要使用的模式集合和配置一起交给它。这里沿用工程中的两个模板参数。`foldFirst` 决定是否尝试折叠，`track` 决定是否启用额外的记录与分析保留。下面用工程中的完整 `Trace`，它比刚才的计数版本多了一个 `reportSlots` 开关和修改通知回调。

```cpp
RewritePatternSet patterns(&this->getContext());
patterns.add<RemoveZero>(&this->getContext());
Trace trace;
trace.reportSlots = track;
GreedyRewriteConfig config;
config.fold = foldFirst;
config.cseConstants = false;
config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
config.listener = &trace;
bool changed = false;
if (failed(applyPatternsGreedily(fn, std::move(patterns), config, &changed))) {
  fn.emitError("did not reach a fixed point");
  return this->signalPassFailure();
}
```

`applyPatternsGreedily` 会在函数的区域内找根，使用准备好的集合尝试改写。它自己返回是否收敛，另用 `changed` 报告是否改过 IR。监听者在这个调用期间一直存在，可以在返回后读取它的计数。

计数单位是驱动完成的一次**模式尝试**。它没统计处理过的所有操作，也不会替另一个 Pass 记账。因为集合中只有一条模式，成功数可以直接归到 `RemoveZero`。

```sh
for p in course-pattern course-fold canonicalize,course-pattern course-pattern,canonicalize
do
  runs/build/course-opt inputs/twice.mlir --mlir-disable-threading \
    "--pass-pipeline=builtin.module(func.func($p))"
done
```

[四次实测](../../../../../examples/mlir/scalar-compiler/results/pipeline.txt)的标准输出逐字相同，诊断流里有下面的差异。

| 运行次序 | 尝试 | 成功 |
|---|---:|---:|
| 自定义模式 | 4 | 1 |
| 同一模式，允许折叠 | 3 | 0 |
| 先规范化，再运行自定义模式 | 1 | 0 |
| 先运行自定义模式，再规范化 | 4 | 1 |

## 加零操作为什么在模式匹配前就消失了 {#在工作表里找缺少的那一次}

[贪心驱动的内层循环](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp#L436-L615)取出一个操作，先看能否直接删掉，再在允许时尝试折叠，随后才把仍待处理的根交给模式匹配。第二行中，加零在轮到模式之前已经折叠成形参。第三行中，等自定义 Pass 拿到函数时，连那条加法都已经不存在。

带断言的调试构建可在命令中加 `--debug-only=greedy-rewriter`。这次在 `course-fold` 处理第一条加法处读到了 `operation was folded`。普通构建可以把第二行换回第一行，并用 `--mlir-print-ir-before-all` 查看第三行传入自定义 Pass 的 IR。仅凭计数为零无法区分“没人给模式机会”和“每次尝试都失败”。

因此随书检查保留了两种断言。要求最终结果满足结构与调用约定，也要求隔离运行时自定义模式确实命中。若只在规范化之后检查最终输出，模式整个消失都可能没有人察觉。

还有个数值得追。函数里明明只有两条加法，第一行为什么会试四次？要解释它，需要把一条局部规则放回整个重写系统。
