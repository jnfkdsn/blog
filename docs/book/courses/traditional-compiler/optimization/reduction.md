---
title: 从一次错译缩减到可复现的反例
description: 同样报越界，数组里的 1 却不见了。逐步追到第二轮的死存储消除，自动删减源程序，再修复规则并给两种 SSA 补回归测试。
keywords: 测试用例缩减、错误编译、回归测试、DSE、差分测试、llvm-reduce
updated: 2026-12-16
pageClass: compact-tables
---

# 从一次错译缩减到可复现的反例

一份越界报告附带了两个数字。调用者交给 `stamp` 的数组只有一格，初值是 9。解释器运行完，数组里是 1。开启优化，数组里却还是 9。两边都报告 `bounds`，也都向外部发送过一次 5。

```text
fn stamp(a: [i32], i: i32) -> i32 {
    var size: i32 = 2 + 3
    outside(size)
    a[0] = 1
    var probe: i32 = a[i]
    a[0] = 2
    outside(a[0])
    return 0
}
```

故障输入是 `i = 1`。先顺着源码读一遍。写入 1 后，初始化 probe 时下标越界，第二次写入不会发生。现在要解释的是，为什么第一笔写入也不见了。

[复现实验](../../../../../examples/traditional/experiments/optimization/reduce_bug.py)在运行期间临时换掉优化器的一条判断，让同一个源文件可以交给有缺陷和正常的两个版本。实验退出时恢复原判断，常规编译命令始终走正常版本。下面先从运行结果反推原因，最后再打开那条规则。

## 第一份出错的快照

进入 `examples/traditional`。先让正常版本给出参照，再运行故障实验。可以先只看[记录](../../../../../examples/traditional/results/opt-reduce.txt)的前十二步。

```sh
python3 -m toycc --emit ssa programs/stamp.toy --opt --memory 9 --run 0:1 1
python3 -m experiments.optimization.reduce_bug
```

树、普通图和未优化 SSA 一致。实验把每份中间程序都交给同一组初始输入，找到第一次偏离。

| 版本 | 返回或错误 | 调用 | 数组 |
|---|---|---|---|
| 原始 SSA | 越界 | `[5]` | `[1]` |
| 第一轮全部七步 | 越界 | `[5]` | `[1]` |
| 第二轮转发后 | 越界 | `[5]` | `[1]` |
| 第二轮死存储消除后 | 越界 | `[5]` | `[9]` |

只看最后一对相邻快照，把相同的行对齐。下面的减号标出被删掉的一行。

```diff
  call  t1.1 5
  addr  t2.1 v0 0
- store t2.1 1
  addr  t3.1 v0 v1
  store t2.1 2
  call  t8.1 2
  ret   0
```

被删的这行解释了 9 从哪里来。`addr t3.1 v0 v1` 在第二笔写入前报错，第一次写入一旦消失，数组就一直保留初值。可同一项优化在第一轮也运行过，为什么当时没出事？

## 把“还能复现”写成一个判断

在检查规则之前，先把例子缩到足够小。最直接的做法是一次删一条语句，重新编译并运行。难点是要留住**同一种错误**。

仅仅要求“运行失败”，删掉 size 的声明就能制造一个名字解析错误。反过来，如果强求两个版本都必须打印 5，就永远去不掉开头那次与故障无关的调用。更有用的是比较同一份候选程序在两边的行为。

[`classify`](../../../../../examples/traditional/experiments/optimization/reduce_bug.py) 先拒绝不合法的源文件，重新生成图和 SSA。若找不到任何执行差异，这次删减也不接受。找到了，才检查下面这个条件。这里的元组依次保存错误、调用序列和宿主数组。

```python
expected, actual = steps[0][3], steps[k][3]
if (expected[0] == actual[0] == "bounds"
        and expected[1] == actual[1]
        and expected[2] == [1] and actual[2] == [9]):
    return "reproduced"
```

我们要求两边的日志彼此相同，允许它们一起变短。也没有把“第二轮”写进判断。源码变小后，触发错误的机会可能更早出现。

## 一行行删，为什么还得回头

`stamp.toy` 恰好一行一条语句，只有一个函数，没有嵌套的块。保留函数头和末尾的右括号，直接枚举删掉每一行的候选就够了。每次成功就从头再试。

```python
while True:
    for stmt, shorter in candidates(text):
        status = classify(shorter)
        log.append((stmt, status))
        if status == "reproduced":
            text = shorter
            break
    else:
        return text
```

Python 里 `for` 的 `else` 在遍历完候选、没有执行 `break` 时运行。也就是整整一遍没能再删掉一条语句。

第一次试着去掉 size 的声明，`outside(size)` 会找不到名字。先去掉调用，两个版本都少了那次 5，数组的分歧还在。重新从头尝试，这回声明也可以消失。最后一次调用在越界之后，删去它也不会妨碍复现。

```text
fn stamp(a: [i32], i: i32) -> i32 {
    a[0] = 1
    var probe: i32 = a[i]
    a[0] = 2
    return 0
}
```

删掉第一笔写入就没有旧值 1，删掉中间的读取就不会越界，删掉第二笔写入就没有覆盖机会。删掉返回，程序过不了前端。这个结果在**单条语句删除**下已无法继续缩小。若允许成组删除、简化表达式或改变输入，仍可能找到别的更短程序。[LLVM 的 llvm-reduce](https://llvm.org/docs/CommandGuide/llvm-reduce.html)也让使用者单独提供判断候选是否仍能触发问题的测试。

## 第一轮去掉了什么保护

现在把两次逆向扫描放在一起。位置 p 是第一格，q 是下标 i 指向的位置。为了看清差别，省略初始化和返回。

```text
第一轮 DSE 之前             第二轮 DSE 之前
store p 1                  store p 1
q = addr a i               q = addr a i
v = load q
store p 2                  store p 2
```

从底向上，写 2 让 p 进入[必然覆盖集合](./stores.md)。第一轮遇到 `load q`，q 可能就是 p，于是 p 被移出集合。扫描到写 1 的地方，没有依据删除它。

随后[死代码消除](./dead.md)发现 probe 无人使用，去掉了读取，留下会检查下标的 `addr`。这一步完全合法。第二轮再倒着走，唯一能打断覆盖保证的就是 `addr`。现在可以看故障版用了什么判断。

```python
def faulty_total(inst):
    return inst[0] == "addr" or scalar.total(inst)
```

这条规则把所有取址都当成了必定成功的计算。于是第二轮扫过 `addr` 后，p 还留在集合里，第一笔写入就被删掉了。第一轮恰好有另一条指令挡住了这个错误。

## 修复后还要试一次合法访问

修复点在死存储消除对失败的处理。恢复[正常的判断](../../../../../examples/traditional/toycc/transforms/memory_opt.py)，让尚未证明安全的 `addr` 和其他可能失败的指令一样，清空覆盖保证。这样不用把已经证明多余的 `load` 加回去。

回归测试既要运行缩小后的例子，也要回到最初的文件。将 i 改成 0 还可以观察正常路径，保证原本应该完成的第二次写入没有受损。

| 修复后 | `i = 1` | `i = 0` |
|---|---|---|
| 原文件 | 越界，调用 `[5]`，数组 `[1]` | 返回 0，调用 `[5,2]`，数组 `[2]` |
| 缩小后 | 越界，调用 `[]`，数组 `[1]` | 返回 0，调用 `[]`，数组 `[2]` |

```sh
python3 -m unittest tests.test_revision.Reduction
```

[测试](../../../../../examples/traditional/tests/test_revision.py)分别采用两种 SSA 构造方式，在每一步重新执行。它还要求故障版本确实会失败。否则，哪天重排了优化顺序，恰巧再也走不到这个缺陷，单看“修复版通过”就可能误以为反例仍然有效。
