---
title: LLVM 怎样用值剖面提升间接调用
description: 从插桩得到的两个函数目标，追到地址比较、直接调用和冷路径上的原始间接调用，再用改变分布的输入核对结果。
keywords: LLVM、间接调用提升、间接调用优化、ICP、值剖面、PGO、分支权重、PHI
---

# LLVM 怎样用值剖面提升间接调用

```c
typedef int (*step)(int);
int next(int x)  { return x + 1; }
int twice(int x) { return x * 2; }
int apply(step op, int x) { return op(x); }
```

[这份 C 程序](../../../../../examples/program-analysis/calls/pick.c)调用 apply 一百次，每次 x 都是 5。训练时前 97 次把 next 交给 op，余下 3 次给 twice。换一批输入，只有前 2 次给 next。调用点没有变，常见目标换了。

## 从运行计数找到那条 call

[实验脚本](../../../../../examples/program-analysis/calls/pgo.py)选用 LLVM 14，把插桩、读入剖面和提升分成三个可观察的步骤。先从未内联的 IR 开始，提升局部栈槽，插入计数和目标记录。链接剖面运行库，执行一次训练输入，用 llvm-profdata 合并记录，再在同一份原始 IR 上读入剖面。只把训练输入用于收集，第二批保留到最后。

在[完整记录](../../../../../examples/program-analysis/calls/results/pgo.txt)中，`llvm-profdata-14 show --function=apply --ic-targets` 给出

```text
[  0, next,         97 ] (97.00%)
[  0, twice,          3 ] (3.00%)
```

两个 0 都指向 apply 内同一个间接调用位置。按目标计数才知道谁更常出现。只读函数入口的 `function_entry_count = 100` 得不到这项区别。

读回剖面后，apply 里仍有 `call i32 %0(i32 noundef %1)`。%0 是函数指针，%1 是 x。指令后面的 `!prof` 指向一条 VP 元数据，里面有总数以及目标标识和各自次数。此时尚未改变调用方式。

## 只提升一个候选，保留原函数指针

下一步单独运行 `pgo-icall-prom`，限定至多提升一个目标。摘出结果并把块名缩短，便于看清两个返回值的来源。

```text
%3 = icmp eq i32 (i32)* %0, @next
br i1 %3, label %direct, label %fallback, !prof !38

direct:
  %4 = call i32 @next(i32 noundef %1)
  br label %join
fallback:
  %5 = call i32 %0(i32 noundef %1)
  br label %join
join:
  %6 = phi i32 [ %5, %fallback ], [ %4, %direct ]
  ret i32 %6

!38 = !{!"branch_weights", i32 97, i32 3}
```

这次变化称为间接调用提升（Indirect Call Promotion）。训练中另一个目标恰好只有 twice，失败边上仍然使用 %0。即便有训练没覆盖到的合法目标，这一边也能执行本次原本该调用的函数。若把失败边直接写成 twice，就还需要一份有关全部可能目标的静态证明。

两边各有一条 call，却只执行其中一条。比较成功，实际函数指针就是 next，实参未变。比较失败，原调用保留。最后的 $\phi$ 按到达边选中那次调用的结果。`branch_weights` 记录的是希望后续优化考虑的权重，执行时取哪个分支由地址比较决定。

## 换分布检验失败边

训练输入的总和是 $97\times6+3\times10=612$。第二批是 $2\times6+98\times10=992$。脚本把未提升和已提升两份 IR 各自编成可执行程序，在两批输入上实际运行。

```text
plain train / shift 612 992
final train / shift 612 992
```

第二批让原来的冷路径承担了 98 次调用，已生成的权重仍为 97 和 3。若把热目标当成唯一目标，两批都会算出 600。能解释结果为何仍然正确的是控制流中的比较和保留下来的 %0。

这份实验刻意拆开 LLVM 14 的几个 pass，便于观察[插桩剖面](https://releases.llvm.org/14.0.0/tools/clang/docs/UsersManual.html#profile-guided-optimization)和 IR 的连接。这里没有测量吞吐，也没有假定一个完整的优化流水线最后仍保留相同的块名、权重或调用边界。
