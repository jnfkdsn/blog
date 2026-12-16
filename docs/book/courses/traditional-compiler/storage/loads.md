---
title: 第二次读取何时可以省掉
description: 对照 LLVM 中只改了写入位置的三个函数。看清复用地址、复用旧值与直接使用新值分别需要什么依据。
keywords: 全局值编号、冗余加载、读取消除
updated: 2026-12-16
pageClass: compact-tables
---

# 第二次读取何时可以省掉

`put` 刚给一格写入了 7，马上又从那里读出 7。`fell` 先从一格读出旧值，中途写了一次数，又回到原来那格。两段程序都有机会省下一次读取，理由却很不一样。

把这件事缩到三行。假定访问的是普通整数，在这段顺序执行的程序里没有其他人能修改它们。两个位置都有效，写入覆盖整个整数。

```text
old = load p
store q, 7
now = load p
```

从最后一行往回找，最近出现的是一次写入。它能告诉我们什么？

- 确信 q 就是 p，可以停在写入这里。此后没有别的写入，`now` 一定是 7。
- 确信这次写入碰不到 p，可以越过它继续往前找。上一次从 p 取得的 `old` 到现在仍然有效。
- 两种情况都有可能，就要同时考虑这两个结果。如果 `old` 可能不是 7，直接选任何一个都可能出错。

接着把 `now < old` 作为结果交给调用者。这个小小的改动会让三种情形在真实 IR 中格外容易辨认。

## 用三个 C 函数观察 LLVM 的 GVN {#先把输入控制住}

下面是[同一份 C 源文件](../../../../../examples/traditional/comparisons/llvm/loads.c)中的第一个函数。它沿用[两段视图的实验](./views.md)，用整数 0 和 1 表示假和真。

```c
int fell(int *a, int *b) {
    int old = a[1];
    b[0] = 7;
    return a[1] < old;
}
```

还编译了两个只接收 a 的函数。`neighbor` 把中间一行换成 `a[0] = 7`，`same` 则换成 `a[1] = 7`。三个函数都没有其他调用，所有读写都是普通的非原子、非 `volatile` 访问。实验只传入足够长、对齐且有效的数组。这几个 C 函数不带小语言的视图长度和越界检查。故意传入越界地址不能用来检验上一节的错误语义。

先用 Clang 14 生成 LLVM IR，允许后续优化，再用[第 7 章的 mem2reg](../control-flow/loop-ssa.md#mem2reg)消去保存形参和局部变量的栈槽。现在查看[优化前的快照](../../../../../examples/traditional/results/loads-before.ll)。`fell` 中，留下了真正访问数组元素的两次读取和一次写入。

```llvm
%arrayidx = getelementptr inbounds i32, i32* %a, i64 1
%0 = load i32, i32* %arrayidx, align 4
%arrayidx1 = getelementptr inbounds i32, i32* %b, i64 0
store i32 7, i32* %arrayidx1, align 4
%arrayidx2 = getelementptr inbounds i32, i32* %a, i64 1
%1 = load i32, i32* %arrayidx2, align 4
%cmp = icmp slt i32 %1, %0
%conv = zext i1 %cmp to i32
ret i32 %conv
```

先把三条长指令认出来。第一条和第三条取地址指令都从 a 前进一个整数，中间那条从 b 前进零个。`%0` 就是 `old`，`%1` 就是 `now`。最后 `icmp slt` 做有符号小于比较，`zext` 把一位答案扩展成可返回的 32 位整数。

下一步只运行一次 [LLVM 14 的 GVN](https://releases.llvm.org/14.0.0/docs/Passes.html#gvn-global-value-numbering)。GVN 是全局值编号（Global Value Numbering）的缩写。它会寻找能够用已有结果替代的计算。对于两条加法，可以从运算和输入判断结果是否相同。遇到读取，还得把中间对存储的影响算进去。现在到[处理后的快照](../../../../../examples/traditional/results/loads-after.ll)里，分别追踪返回值。

## 共用一个地址，为什么还要读两次 {#两次读取共用一个地址}

```llvm
; fell
%arrayidx = getelementptr inbounds i32, i32* %a, i64 1
%0 = load i32, i32* %arrayidx, align 4
store i32 7, i32* %b, align 4
%1 = load i32, i32* %arrayidx, align 4
%cmp = icmp slt i32 %1, %0
%conv = zext i1 %cmp to i32
ret i32 %conv
```

两条 `load` 现在真的都使用同一个 SSA 名字 `%arrayidx`。中间的写入没有改变 a 的值，也没有改变常量 1，地址只需计算一次。那条前进零个整数的指令也不见了，直接用 `%b` 就能写入。

可是调用者能传入 `b = a + 1`。若原来 `a[1]` 是 11，第二次应当读出 7，函数返回 1。若调用者传入 `b = a`，第二次读出的仍是 11，函数返回 0。把 `%1` 无条件换成 `%0` 会让第一种调用出错，换成常量 7 又会让第二种出错。

这里说明的是这两种直接替换都不成立。还可以设想在运行时比较地址，按结果选择不同的值。那又多了一次判断，是否值得是另一个问题。这次的 IR 选择保留两条读取。

## 写到相邻元素，连第一次读取也没了

```llvm
; neighbor
%arrayidx = getelementptr inbounds i32, i32* %a, i64 1
store i32 7, i32* %a, align 4
ret i32 0
```

`a[0]` 与 `a[1]` 是两个不同的整数。用[字节区间](./address.md#一步有多远)表示，写入覆盖 $[B,B+4)$，读取覆盖 $[B+4,B+8)$，两段只在端点相接。因而 `now` 可以用 `old` 代替。

现在把这个结论代回使用它的地方。返回表达式变成了 `old < old`，对任何整数都为假。既然返回 0 已经确定，第一次取出的数也无人需要。这就解释了为什么这次少了**两条**读取。

这里仍能看见一条已经无人使用的 `getelementptr`。它没有读取数组。只看这份 IR 里有没有 `arrayidx`，会高估程序实际做的访存。另一方面，`store` 仍在。哪怕函数的结果恒为 0，调用者回去后也能看到第一个元素变成了 7。

## 正好写到原处，第一次读取反而得保留

```llvm
; same
%arrayidx = getelementptr inbounds i32, i32* %a, i64 1
%0 = load i32, i32* %arrayidx, align 4
store i32 7, i32* %arrayidx, align 4
%cmp = icmp slt i32 7, %0
%conv = zext i1 %cmp to i32
ret i32 %conv
```

这次比较的左边直接出现了 7。用刚写入的数替代紧随其后的读取，通常称为**存储到加载的转发**（store-to-load forwarding）。这里讨论编译期间对 IR 的改写。第一次读出的 `%0` 要与 7 比较。原来是 11 或 3，最后数组里留下的都是 7，返回值却不同。想把这两个输入分开，就得在覆盖以前取得那个旧数。

把三份结果放在一起，能看到中间的写入分别起了什么作用。

| 中间的写入 | `now` 从哪里来 | 比较还需要什么 | 留下的读取数 |
|---|---|---|---:|
| `b[0] = 7` | 再读一次 | 两次取得的数 | 2 |
| `a[0] = 7` | 沿用 `old` | 已知为假 | 0 |
| `a[1] = 7` | 直接用 7 | 覆盖前的数 | 1 |

表中数的是这次 [LLVM IR 的指令](../../../../../examples/traditional/results/loads.txt)。它能帮助解释编译器利用了哪些事实，不能据此读出机器执行时间。改用不同版本或另一组优化，留下的指令也可以不同。

## 能省掉读取，也能省掉边界检查吗 {#回到有边界检查的程序}

现在回到 [`put` 的那张图](./store.md#让位置等到右边算完)。`outside(i)` 按宿主约定原样交回 i，两次下标相同，a 的起点和长度在两次访问之间都没有改变。能走到 `return a[i]` 的路径一定通过了第一次检查。第二次检查因而不会失败，读取的又恰好是刚才写下的 7。可以让成功的路径直接返回 7。

不能顺手把前半段也删掉。下标越界时程序仍须在第一次检查处停止。下标合法时，`outside(7)` 的记录和数组的改变也得留下。要把这份推理用到其他函数，还要重新弄清下标本身是否会调用函数、两次访问之间谁能拿到相同位置、沿哪些路才能走到第二次读取。

## 复现三组 LLVM IR 对照 {#运行这组对照}

在[实验目录](../../../../../examples/traditional/README.md)用 Python 3.9 或更新版本和 LLVM、Clang 14 运行 `python3 -m comparisons.llvm.check_loads`。[脚本](../../../../../examples/traditional/comparisons/llvm/check_loads.py)把两份 IR 分别编成可调用的函数。两个起点各有三种选择，`old` 取六个数，合起来可以核对 $3\times3\times6=54$ 组 `fell` 的结果和最终数组。小语言的树与图也各自运行同一批合法输入。其中两类输入还可以直接与 `neighbor` 和 `same` 对照。写错地址、少写一次或者返回错误的比较结果，都可能被这些对照抓住。

## 把写入放到一条分支上

最后留一段[新的小程序](../../../../../examples/traditional/programs/watch.toy)。如果能证明第二次读出的数等于 `saved`，最后的减法就可以直接换成 0。

```text
fn watch(a: [i32], b: [i32], i: i32, c: bool) -> i32 {
    var saved: i32 = a[i]
    if c && saved > 0 {
        b[outside(1)] = outside(6)
    }
    return a[i] - saved
}
```

先让两段视图长度都为 2，起点自己选。能否固定 a、b 和 i，只改变 c，就让一种情况可以沿用旧值，另一种情况必须考虑新值？再把 b 缩到只有一格。如果只盯着最后一次读取，可能漏掉什么行为？

先画出能走到减法的路径，记下要保留的调用与写入，再用 `python3 -m toycc programs/watch.toy --cfg` 看生成的块。把实参按 a、b、i、c 的顺序交给 `--run`，用 `--memory 3,11,9,5` 指定初值，就能核对自己的判断。

现在可以把两种追踪任务分开了。读局部变量 x，要找出沿着哪些路径、哪些赋值的结果能到达这里。读 `a[i]` 时，还要认出写成 `b[j]` 的赋值是否也改动了这个位置。[第一次项目实践](../project/first-compiler.md)把它们放到同一条减法指令里。从源文件走到执行结果，看看能不能查出减号两边各自的错译。
