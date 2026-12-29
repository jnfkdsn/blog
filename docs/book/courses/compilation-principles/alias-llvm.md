---
title: LLVM 别名分析与冗余加载消除
description: 两次读取之间夹着一次写入。对照固定下标与运行时下标，追踪一条地址事实怎样影响结果。
keywords: LLVM、BasicAA、别名分析、别名查询、alias analysis、MayAlias、NoAlias、GVN、冗余加载、公共子表达式
---

# LLVM 别名分析与冗余加载消除

<span id="从-llvm-的别名查询读到优化结果"></span>

[第 2.4 节](./order.md)有一段程序，先读一格，写入另一个名字指向的位置，再来读第一次的位置。现在让程序返回两次读数的差。

```python
before = a[2]
a[k] = 7
after = a[2]
return after - before
```

输入是一块已经初始化的普通 32 位整数数组，访问合法且满足对齐要求。这里用低 32 位表示减法结果，没有并发访问。先限制 `k` 永远是 3，再放宽为调用者传入的合法下标。

## 固定下标与运行时下标的别名查询 {#两份程序只差一个下标}

[`offsets.ll`](../../../../examples/compilation-principles/tensors/offsets.ll) 中的 `fixed` 对应固定下标。只看函数体，理解五种指令就够了。

```llvm
%a = getelementptr i32, i32* %base, i64 2
%b = getelementptr i32, i32* %base, i64 3
%x = load i32, i32* %a
store i32 7, i32* %b
%y = load i32, i32* %a
%d = sub i32 %y, %x
ret i32 %d
```

前两行从同一个起点 `%base` 计算地址。下标按 `i32` 元素计，2 与 3 分别对应第 8 和第 12 个字节偏移。`getelementptr` 算地址，`load` 才从那里取数。`store` 向 `%b` 写 7，`sub` 求差，`ret` 交回它。

第二个函数 `variable` 接受额外的参数 `%k`，把第二行的常量 3 换成 `%k`。这样一改，`%x` 和 `%y` 仍然是从一模一样的 `%a` 读取，问题出在中间那次写入。

## 别名分析怎样利用访问宽度

`%a` 和 `%b` 是两个不同的名字。假如调用者传入 `k=2`，它们就指向同一处存储，成为这块存储的两个**别名**。通过一个名字写入的数，换另一个名字也能读到。

编译器要判断两次访问是否可能碰到同一片字节，这类推理称为**别名分析**。要证明一次读取能跨过一次写入，最有用的回答是 `NoAlias`，即这两片访问范围一定不相交。

我们让 LLVM 14.0.0 的 `aa-eval` 枚举指针对，指定使用基础别名分析 BasicAA。先在[完整记录](../../../../examples/compilation-principles/tensors/results/alias.txt)中找左右两边恰好是 `%a`、`%b` 的两行。

```text
fixed       NoAlias    i32* %a, i32* %b
variable    MayAlias   i32* %a, i32* %b
```

第一行可以直接验算。一次普通的 `i32` 访问覆盖四个字节。第一片覆盖偏移 8 到 11，第二片是 12 到 15，两片互不相交。若把第一片的访问宽度换成八字节，光看两个起始地址不相等就不足以排除重叠了。这也是 [LLVM 别名分析](https://releases.llvm.org/14.0.0/docs/AliasAnalysis.html)在描述存储位置时要考虑访问大小的原因。

第二行的 `MayAlias` 表明这项查询没有把重叠排除掉。这个例子里，我们还能找到真会相遇的输入。传入 `k=2`，令第 2 格原来存 3，最后就会读到 7，返回 4。换 `k=3` 又会返回 0。因此这个函数不能对所有输入都把差值替换成 0。

## 从全局值编号到指令合并 {#第二次读取消失之后-为什么连第一次也没了}

对原文件依次运行全局值编号和指令合并，即 `gvn,instcombine`。在[优化后的 `fixed`](../../../../examples/compilation-principles/tensors/results/optimized.ll) 中，函数体只剩下地址计算、写入和返回。

```llvm
%b = getelementptr i32, i32* %base, i64 3
store i32 7, i32* %b, align 4
ret i32 0
```

可以这样为变换辩护。中间那次写入不会改变 `%a` 的四个字节，所以 `%y` 与 `%x` 相同。两者相减恒为 0。现在连 `%x` 的值也没有用途了，第一次普通读取同样可以删除。相反，调用者返回后仍然可以查看第 3 格，程序不能把那次写入一并删掉。

同一份记录里，`variable` 保留了两次读取。还有更积极的实现，例如运行时检查 `k` 是否等于 2，在不同路径上采用不同计算。这里的两个优化步骤没有生成这样的分派。

这次实验分别观察了分析器的回答和一组优化后的 IR。它们相互吻合，足以解释哪种改法可行。要查明某个 Pass 内部实际发起过哪些查询、在哪一步删了哪条指令，还需要逐步记录或跟踪实现。两条命令都在[第 4–7 章实验手册](../../../../examples/compilation-principles/tensors/README.md)的 LLVM 一节。[实验中心](../../../../examples/labs/index.md#principles)提供含输入文件和两份记录的下载包。

到这里，我们一直在读别人得到的分析结果。下一节回到张量程序，自己[把区间推理写成一条优化判据](./prove-shift.md)。
