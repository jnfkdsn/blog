---
title: 函数调用怎样接回原来的基本块
description: 第二个实参里藏着一次短路。跟踪调用前后各自的临时量，找出第三个实参该在哪里计算。
keywords: 调用图、调用栈、实参求值顺序
updated: 2026-12-16
pageClass: compact-tables
---

# 函数调用怎样接回原来的基本块

`jump B4` 和调用一个函数都可能让执行转到另一段代码。两者最明显的差别，等到那段代码执行完才看得出来。跳进 B4 以前的那个块已经结束了。发出调用的块却可能只执行到一半，手里还有几个算好的数，等着回来接着用。

把下面的 `pick` 停在调用 `probe` 的那一刻。此时已经算出了哪些实参？如果 `probe` 也用一个名叫 `t0` 的临时量，会不会把第一个实参弄丢？

```text
fn pick(c: bool) -> i32 {
    return finish(outside(1), c && probe(), outside(3))
}

fn probe() -> bool {
    return outside(2) > 0
}

fn finish(x: i32, keep: bool, y: i32) -> i32 {
    if keep { return outside(x + y) }
    return x
}
```

[第 5 章](../frontend/function-signatures.md)已经查过这类调用的签名。`finish` 依次接收一个整数、一个布尔值和一个整数。这里按小语言的约定，从左到右求实参，全部成功以后才进入函数。`outside` 记录参数，再把它原样交回。观察这几个数的先后，就知道第三个实参有没有算早。

## 求实参会改变当前块

翻译 `finish(…)` 时，手里起初只有入口 A。第一个实参很好办，往 A 中写一条 `call t0 1`。这台小机器把唯一的宿主调用简写成 `call`，因此 `t0` 将得到 `outside(1)` 的结果。

第二个实参有些麻烦。若把它用作 `if` 的条件，可以沿真边或假边直接离开。现在 `finish` 要的是一个布尔值，而且无论它是真还是假，之后都要去算第三个实参。于是先留出两个写值的块 B1、B2，再给后续计算留一个合流块 B3。最后才轮到给 `&&` 的右边分配 B4。

把[实际生成的指令](../../../../../examples/traditional/results/call-order.txt)按阅读顺序排开。

```text
A:   call t0 1
     br v0 B4 B2

B4:  invoke t1 probe
     br t1 B1 B2

B1:  set t2 True
     jump B3
B2:  set t2 False
     jump B3

B3:  call t3 3
     invoke t4 finish t0 t2 t3
     ret t4
```

找一下 `call t3 3`。把它移到 B4，就会在 c 为假时漏算第三个实参。把它放到 A 的分支之前，c 为真时会先记录 3 再记录 2。放到两路重新会合的 B3，既不会漏掉它，又能让它排在第二个实参之后。也可以在 B1、B2 各放一份，这里让两条路共用一份代码。

[翻译器](../../../../../examples/traditional/toycc/ir/lower.py)在处理调用时看不到这些块的编号，也不用专门识别实参里的 `&&`。下面就是 `calc` 处理用户函数调用的部分。`args[0]` 是函数名。

```python
actuals = []
for arg in args[1:]:
    b, operand = calc(arg, b)
    actuals.append(operand)
t = temp()
emit(b, "invoke", t, args[0], *actuals)
return b, t
```

每次迭代交接两样东西。`actuals` 记下将来取实参的地方，`b` 记下下一条指令还可以写在哪里。这一行 `b, operand = …` 实际上把之前的开放块约定用到了表达式里面。

| 刚翻译完 | 此时可以接着写的块 | 已经留下的操作数 |
|---|---|---|
| `outside(1)` | A | `t0` |
| `c && probe()` | B3 | `t0, t2` |
| `outside(3)` | B3 | `t0, t2, t3` |

这张表只填了一遍。编译 `pick` 并没有调用 `probe`，也没有拿到具体的真假值。翻译器只需留下一个函数名和一条接收结果的指令，因而遇到[相互递归](../../../../../examples/traditional/programs/parity.toy)也无需反复展开函数体。

## 调用栈怎样隔开两个同名临时量 {#两个-t0-可以同时活着}

现在执行 `pick(true)`。A 已经记录 1，然后进入 B4。`invoke t1 probe` 要求执行器先记住，这次调用如果成功，结果要交给 `pick` 的 `t1`，再从 B4 的 `br` 继续。

`probe` 只有一个块。

```text
A:   call t0 2
     lt t1 0 t0
     ret t1
```

假设停在它的 `ret` 前面。两个名叫 `t0` 的临时量同时活着，各在一张变量表里。

| 这一次调用 | 已经有的内容 | 还要做的事 |
|---|---|---|
| `pick(true)` | `v0 = true`，`t0 = 1` | 等待结果，放到自己的 `t1` |
| `probe()` | `t0 = 2`，`t1 = true` | 交回自己的 `t1` |

`probe` 交回的只有布尔值。它自己的 `t0` 随这次调用一起结束。`pick` 的 `t0` 还在，等一会儿要作为 `finish` 的第一个实参。若把两张表合成一张，`finish` 收到的就会是 2，最后加出 5。

[块执行器](../../../../../examples/traditional/toycc/ir/paths.py)借用了 Python 自己的函数调用。执行 `invoke` 时，它按实参顺序建一张新表，键从 `v0` 重新编号，递归调用 `run`。当内层 `run` 返回时，外层的循环仍停在原来那条 `invoke` 上。它取出返回值，填入目标临时量，再去取下一条指令。这就是这里保存返回位置的办法。等到生成机器代码时，还要回答哪些数据能留在寄存器里、哪些需要另找地方保存。

这里有三种关系，各自适合回答不同的问题。

- **函数内的控制流图**里，`pick` 的 B4 只有 B1、B2 两个正常后继。调用成功后仍然执行 B4 里的下一条指令。
- **调用图**把函数当作节点。只看这份文件中的定义，`pick` 可以调用 `probe` 和 `finish`。这两条边没有规定某次运行一定调用两者。
- **运行时的调用栈**记着这一次谁在等谁。`probe` 返回后才会调用 `finish`，所以它们不会同时压在 `pick` 上面。

## 实参求值失败，哪些调用还没发生 {#出错时-哪一步还没发生}

在[实验目录](../../../../../examples/traditional/README.md)用[这份文件](../../../../../examples/traditional/programs/calls.toy)运行。

```sh
python3 -m toycc programs/calls.toy --cfg
python3 -m toycc programs/calls.toy --entry pick --run false
python3 -m toycc programs/calls.toy --entry pick --run true
```

```text
pick(false)  result=1  calls=[1, 3]
pick(true)  result=4  calls=[1, 2, 3, 4]
```

`calls` 是宿主收到的整数序列。第一行也执行了 `finish`。它的第二个参数是假，直接返回 x，所以日志里没有第四个数。

只改 `probe` 的返回表达式，换成 `outside(2) + 2147483647 > 0`。当 c 为真时，2 已经记下，接着加法溢出。`probe` 没能交回布尔值，B4 里的 `br` 也就没有机会执行。第三个实参和 `finish` 都还没开始，日志停在 `[1, 2]`。当 c 为假时，执行根本不进入 B4，仍旧得到 1 和 `[1, 3]`。[对照测试](../../../../../examples/traditional/tests/test_semantics.py)让树和图分别走了这四种情况。

## 从表达式到函数体，翻译器各层交回什么 {#翻译一个函数要交接什么}

再回到 [lower.py](../../../../../examples/traditional/toycc/ir/lower.py)。如果从文件头往下读，先遇到的都是局部函数的定义。真正开始构图的是接近末尾的一行 `end = sequence(code, new())`。沿着刚才的 `return finish(…)` 往里走，能看见翻译器自己的一串调用。这里缩进一层表示进入一次递归调用，右侧写它交回的结果。

```text
sequence  函数体，起点 A                     → None
  calc    finish(…)                         → B3, t4
    calc    outside(1)                      → A, t0
    calc    c && probe()                    → B3, t2
      branch  c && probe()，真去 B1，假去 B2
        branch  c，真去 B4，假去 B2
          calc    c                         → A, v0
        branch  probe()，真去 B1，假去 B2
          calc    probe()                   → B4, t1
    calc    outside(3)                      → B3, t3
```

这里略去了两个常量叶子。图中出现 `calc probe()`，表示编译器已经**写下了**调用。即使以后每个输入的 c 都是假，构图时也要把 B4 写好。

| 递归调用 | 交进去的东西 | 调用者接下来能做什么 |
|---|---|---|
| `sequence` | 一串语句、开放块、内层循环的目标（若有） | 在交回的块里接下一句。收到 `None` 就停下 |
| `calc` | 要取值的表达式、开放块 | 在交回的块里使用交回的操作数 |
| `branch` | 条件、开放块、真和假两个目标 | 这段条件的出口已经接好，去各个目标里继续写 |

顺着表里的调用往下追，会发现 `calc` 和 `branch` 互相调用。为什么能停下来？`calc` 要一个短路表达式的值时，把同一棵树交给 `branch`。后者遇到 `&&` 就把任务拆成左右两棵**更小的树**。走到普通条件，才让 `calc` 生成测试所需的值。沿一条递归调用链回到同一种请求时，处理的已经是原树的真子树了。

还有件事值得记着。`calc(c, A)` 直接交回 `v0`，连一次复制也没写。只要以后用它时还读得到同一个值，这样就够了。碰到[另一个实参可能改动的数组](../storage/store.md#先求的实参能不能晚点再读)，就得更仔细地选择操作数。

现在看 B3 里等着传出去的三个数。`t0` 来自 A，`t3` 来自 B3 自己。唯独 `t2` 有两条可能写入它的指令。这一次执行知道自己走过哪条路。编译器在运行前能否把两种来源也写进程序？下一章先看[一个变量、两条路径](./ssa.md)，再回到 `pick`，看怎样把选中的值交给 B3。
