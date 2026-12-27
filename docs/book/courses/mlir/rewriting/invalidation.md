---
title: AnalysisManager 的缓存与失效
description: 让两次查询夹住同一项修改，用全量重算揭露仍在命中的旧结论。
keywords: getAnalysis、getCachedAnalysis、PreservedAnalyses、分析失效、缓存
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

<script setup>
import AnalysisCache from './AnalysisCache.vue'
</script>

# AnalysisManager 的缓存与失效

一个函数里有两条加法。第一次查询返回 2，优化删掉一条加法，第二次查询仍返回 2。假如第二次是从头遍历得到的，我们会先怀疑删错了地方。这一次，第二次 `getAnalysis` 直接取出了旧数字。审计器另行构造一份分析，才数出现在只剩一条。

## 请求和构造是两件事

[AddCount](../../../../../examples/mlir/scalar-compiler/src/cache.cpp)只存一个整数，刻意避开已删除对象的指针。这样即使保留了一项错误分析，也能安全地把那个旧数字打印出来。

```cpp
struct AddCount {
  unsigned total = 0;
  explicit AddCount(Operation *root) {
    root->walk([&](arith::AddIOp) { ++total; });
  }
};
```

在 `course-audit` 中，连续做三件事。

```cpp
bool hit = getCachedAnalysis<AddCount>().has_value();
unsigned count = getAnalysis<AddCount>().total;
unsigned fresh = AddCount(fn.getOperation()).total;
```

第一行只探查缓存。第二行向当前函数的分析管理器要一份结果，已有则复用，否则构造。第三行绕过管理器，独立扫描同一个函数。若把第一行移到第二行后面，刚刚新建的结果也会看起来像一次命中。

<AnalysisCache />

## 失效发生在两次请求之间

从 `@twice` 开始，第一次审计建立了 `AddCount=2`，自己没改程序，所以声明保留所有分析。接下来换三种安排。

| 两次审计之间 | 旧结果的处置 | 第二次请求 | 独立扫描 |
|---|---|---|---:|
| 什么也不做 | 保留 | 命中 2 | 2 |
| `course-direct` | 发生修改，未声明保留 | 重建 1 | 1 |
| `course-lie` | 同样修改，却声明保留计数 | 命中 2 | 1 |

最后两条管线调用的**是同一个删除函数**。差别只有 Pass 向管理器报告的保留信息。`markAnalysesPreserved<AddCount>()` 表达的是修改者作出的保证。它不会自动证明加法数没有变化，也不会替我们执行一次减一。

Pass 返回后，管理器按保留声明处理旧结果。对于没有定制失效判断的 `AddCount`，未获保留就需要丢弃。真正重算可以等到下一次有需求时再发生。若后面再也无人请求，失效也不会产生一次新的分析遍历。可以沿 [AnalysisManager.h](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/include/mlir/Pass/AnalysisManager.h) 的 `isInvalidated` 和 `invalidate` 查看默认规则与分析自定义判断的分界。

## 一项结论成立，要看它依赖什么

若只给加法改了位置标记，整数计数可以继续使用。若另一份分析保存“每个加法对应的源行号”，同一次修改就可能使它过期。现在再让一份分析依赖计数，判断函数是否超过预算。删掉一条加法会使“至少有两条”的旧判断失效，即便这个判断本身只存一个布尔值。

做精细保留需要交代每项分析读取的事实及其依赖。无法给出保证时可以让管理器丢弃旧结果。成本究竟有多大，取决于发生变化的范围和后面还会请求多少次。
