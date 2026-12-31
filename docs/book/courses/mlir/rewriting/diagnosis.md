---
title: 从失败转储定位错误的分析保留声明
description: 区分发现错误和引入错误的 Pass，再用 64 个函数量出局部失效省掉的重建。
keywords: signalPassFailure、IR dump、mlir-print-ir-after-failure、分析维护成本
updated: 2026-12-27
pageClass: compact-tables mlir-rewrite
---

# 从失败转储定位错误的分析保留声明

在随书工程里运行下面的命令。这一次期望进程失败。

```sh
runs/build/course-opt inputs/twice.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(func.func(course-audit,course-lie,course-audit))' \
  --mlir-print-ir-after-failure
```

```text
twice build count=2 fresh=2
twice hit count=2 fresh=1
inputs/twice.mlir:1:1: error: stale AddCount
```

## 哪一步首先破坏了约定

转储标题里会出现 `Audit Failed`。下面仍然是一个合法的函数，剩下的加法两个输入都指向形参。`course-audit` 发现两次计算不一致，用 `emitError` 说明理由，调用 `signalPassFailure()` 告知管理器不能继续。这是发现不一致的地方。

现在把选项换成 `--mlir-print-ir-after-all`。第一次审计后还能看到两条加法，`course-lie` 后只剩一条。沿用同一份输入，先把中间的 Pass 去掉，再改成 `course-direct`。前者保留两条加法并命中旧分析。后者产生与错误版本相同的 IR，却得到一次重建。结合[两处声明](../../../../../examples/mlir/scalar-compiler/src/cache.cpp)与[正常分支](../../../../../examples/mlir/scalar-compiler/src/replace.cpp)，可以把问题缩小到谁保留了过期事实。

这一定位依赖两类记录。IR 转储显示程序何时改变，命中记录显示后续算法凭什么还相信旧数字。只把失败后的 IR 单独另存下来重跑审计，新的进程没有原先的分析缓存，第一次查到的反而会是正确的 1。要复现这个故障，应当连同引入旧结果的前缀和 Pass 顺序一起留下。

## 从多函数实验估算分析的重建开销 {#从一个函数到许多个函数}

如果每次都扔掉所有旧结果，可能损失什么？[检查程序](../../../../../examples/mlir/scalar-compiler/check.py)生成 $N$ 个小函数，各有两条加法。只有 `f0` 含有右侧加零，其余把零换成一。函数内都运行“审计、直接改写、审计”。不做改写时 `Direct` 声明原分析全部保留。

第一次每个函数构造一次，共 $N$ 次。第二次只有 `f0` 需要重建，因此管理器响应 $2N$ 次请求，构造 $N+1$ 次，命中 $N-1$ 次。结果与[三种规模的实测](../../../../../examples/mlir/scalar-compiler/results/scale.txt)一致。

| 函数数 | 请求 | 经管理器构造 | 缓存命中 | 为核对另做的扫描 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 2 | 0 | 2 |
| 8 | 16 | 9 | 7 | 16 |
| 64 | 128 | 65 | 63 | 128 |

这里的成本单位是一次构造。若函数大小不同，省下扫描一个巨大函数的代价可能超过省下许多小函数。表中也没有算 Pass 自己定位加法的遍历。尤其不能把 63 次命中解读成编译速度接近翻倍，实验为了检验管理器，主动在每次请求旁边都做了独立扫描。

由此可以设计一个更有区分力的测量。让发生改写的函数数目保持为 1，把最大的函数轮流放在会改变和不会改变的那一组。命中数保持原样，若关心总工作量，还应记录每次构造实际走过多少操作。

## 模式没有命中，可以保留分析吗

换成第十二章的 `course-pattern`。它没有声明保留任何分析。把 `twice` 的零换成 1，模式会试两次，一次也不会命中。最后 IR 跟直接遍历的版本相同，第二次审计却又从头计算了一遍。能否在 `trace.hits == 0` 时直接声明全部保留？

把输入换成[只有一条无用加法的函数](../../../../../examples/mlir/scalar-compiler/inputs/unused.mlir)。下面用 `course-track` 运行同一组模式，额外打印整次驱动有没有改变 IR。

```sh
runs/build/course-opt inputs/unused.mlir --mlir-disable-threading \
  '--pass-pipeline=builtin.module(func.func(course-audit,course-track,course-audit))'
```

```text
unused build count=1 fresh=1
unused changed=1
unused attempts=0 hits=0
unused build count=0 fresh=0
```

加法结果从未被使用，驱动直接删掉它，连一次匹配机会也没留下。若根据 `hits` 判断，旧计数 1 就会被错误保留。模式计数只能描述那条规则，不能替整个驱动作保证。

`course-track` 采用[前面传给驱动](./attribution.md)的 `changed`。本 Pass 对函数的所有修改都由这次驱动完成，因而成功返回且 `changed` 为假时，可以声明保留所有分析。若还在驱动之外做过修改，就得把那部分也考虑进去。[两份零命中记录](../../../../../examples/mlir/scalar-compiler/results/notifications.txt)正好一份保留、一份重建。

再看 64 个函数。`course-pattern` 和 `course-track` 都只匹配成功一次，管理器却分别构造了 128 和 65 次分析。后者和直接遍历一样，保留了其余 63 个函数的结论。如果要研究匹配策略的编译开销，单记成功次数就会漏掉这 63 次重算。
