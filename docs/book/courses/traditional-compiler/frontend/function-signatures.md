---
description: 从 even 和 odd 的相互调用看签名检查，再把同一份函数体的几次调用同时放到栈上。
keywords: 前向引用、函数参数
title: 还没读到函数体，怎样检查调用
updated: 2026-12-16
pageClass: compact-tables
---

# 还没读到函数体，怎样检查调用

一个整数的奇偶性可以递归地定义。零是偶数。对正整数 $n$，只要知道 $n-1$ 是不是奇数，就知道 $n$ 是不是偶数。反过来也成立。把这两句话各写成一个函数，再让 `score` 给偶数返回原值，给奇数返回相反数。这里的输入约定为非负整数。

```text
fn score(n: i32) -> i32 {
    if even(n) { return n }
    return 0 - n
}

fn even(n: i32) -> bool {
    outside(n)
    if n < 1 { return true }
    return odd(n - 1)
}

fn odd(n: i32) -> bool {
    outside(n)
    if n < 1 { return false }
    return even(n - 1)
}
```

从上往下检查，走到第二行就会遇见后面才定义的 `even`。把 `even` 提到文件开头也不行，它还依赖 `odd`。不管怎样排列，两个定义中总有一个引用了后面的函数。

## 先收集函数签名，再检查相互递归的调用 {#检查一次调用需要知道多少}

先用手挡住三个函数体，只留函数头。在纸上抄下这张表，把宿主提供的 `outside` 也填进去。

| 名字 | 依次需要的参数类型 | 结果类型 |
|---|---|---|
| `score` | `i32` | `i32` |
| `even` | `i32` | `bool` |
| `odd` | `i32` | `bool` |
| `outside` | `i32` | `i32` |

再露出 `score`。当前函数的 n 是整数，足够交给 `even`。表中说调用结果是布尔值，恰好能做条件。到这里，检查器完全可以继续去看两个 `return`。

这张表记录了每个函数与调用者之间的约定，参数类型的有序列表和结果类型合称**签名**。调用者按签名准备实参，函数体则有义务兑现声明的结果。把 `odd` 的第一处 `return false` 改为 `return 0`，在检查 `even` 时仍然一切正常。等读到 `odd` 自己的返回语句，才会在 0 的位置报告它没有履约。只通过调用处的检查，不能证明整份文件通过。

[Source.bind](../../../../../examples/traditional/toycc/frontend/source.py) 因此把同一棵文件树走了两遍。第一遍取每个函数的名字、形参和结果，检查重名。函数体暂存在 `definitions` 中。第二遍才做以下工作。

```python
for name, (params, body) in definitions.items():
    code = tree.bind(self.block(body), params,
                     self.signatures[name].result, self.signatures)
    # 再检查会不会走到这个函数的末尾
```

形参名属于自己的函数，签名里却只需要类型。把 `odd` 中的形参 n 连同它的使用一起改名，不应影响调用 `odd` 的任何人。名称相同的两个函数在这门语言里会冲突，因而一个名字能唯一指定一个函数。只有预先提供的 `outside` 允许一份签名匹配的外部声明。

这也说明为什么相互递归没有让检查器陷入死循环。每个调用只查一次表，不跟进被调方的函数体。若删掉所有结果类型，改由编译器根据各个返回式推断，这张表就不一定能事先填满了。那时互相依赖的一组定义可能需要一起求解，或者要求程序员补上类型。

## 变量名和函数名分别去哪里查 {#两种名字有两套查法}

在这门小语言里，`f` 和 `f()` 的语法位置足以决定去哪张表查找。试读这段程序。

```text
fn f() -> i32 {
    var g: i32 = g()
    return g + g()
}

fn g() -> i32 { return 3 }
```

加号左边查局部作用域，找到变量 g。右边按函数名查文件级签名，找到无参函数 g。结果是 6。这里刻意分开了变量与函数的名字空间。今后如果允许把函数当作值存入局部变量，`g()` 的 g 就也可能要从变量里读出来，这条简便规则随之失效。

即使所有名字都合法，实参表也可能不对。`even()` 少传了一个参数，`even(true)` 传了错误类型的参数。前一种诊断可以标出整个调用，后一种能精确到 `true`。检查器先比较个数，再逐项比较类型。若只把两张列表交给 Python 的 `zip`，多出来的元素会被悄悄丢掉。

## 递归调用为何需要各自的活动记录 {#一个声明可以同时有几份内容}

去[实验目录](../../../../../examples/traditional/README.md)，看一眼绑定后的 [parity.toy](../../../../../examples/traditional/programs/parity.toy)。

```bash
python3 -m toycc programs/parity.toy
python3 -m toycc programs/parity.toy --entry score --run 3
```

在[第一份输出](../../../../../examples/traditional/results/parity.txt)里，`score`、`even` 和 `odd` 读自己的 n 都写作 `('read', 0)`。声明编号在每个函数里从头分配。即使给声明全局编号，运行时仍有另一个问题。先把执行停在最内层的 `odd(0)`。

```text
调用还没有返回       本次调用的 0 号       正在等什么
score(3)                    3             条件的真假
  even(3)                   3             odd(2) 的结果
    odd(2)                  2             even(1) 的结果
      even(1)               1             odd(0) 的结果
        odd(0)              0             返回 false
```

两个 `even` 引用同一个参数声明，却同时需要两份不同的内容。每次调用都从实参新建一张存储表，这份只属于本次调用的状态就是活动记录的一部分。`odd(0)` 返回的 `false` 一路传回 `score`。这时 `score` 还要读自己的 n，算出 $0-3$。如果所有调用共用一张表，最后一次调用留下的 0 就会冒充 3。

[树解释器](../../../../../examples/traditional/toycc/frontend/tree.py)中，`_call` 每次都新建 `values`，却把记录外部调用的 `events` 传了下去。于是一次完整执行留下

```text
score(3)  result=-3  calls=[3, 2, 1, 0]
```

这里把递归交给 Python 的调用栈，只用于小输入。签名检查既不保证递归会停，也不保证调用栈足够大。

## 实参何时求值，函数体何时开始执行 {#调用从哪个时刻开始}

把一次调用写成 `f(outside(1), g(), outside(3))`。这里规定从左向右算出所有实参，再进入 f。若 `g()` 先记录 2 再发生整数溢出，应当保留 `[1, 2]`。第三个实参没有求值，f 的函数体也没有运行。[这组测试](../../../../../examples/traditional/tests/test_semantics.py)还把中间一项放到短路运算的右边，检查跳过它时会不会连第三项也一起漏掉。

检查这个调用时，参数类型按照签名从外向内传给每个实参。每个实参又有自己的结构，可以从内部逐层推得类型。[把这两个方向写下来](./typing.md)，就能说清一次错误究竟发生在哪一层。
