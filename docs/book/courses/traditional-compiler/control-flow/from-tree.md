---
description: 亲手搭一个翻译器。让它递归处理嵌套语句，把尚未接好的边补齐，再将执行结果与树解释器对照。
keywords: 开放块、CFG 构造
title: 从语法树构造控制流图
updated: 2026-12-16
pageClass: compact-tables
---

<script setup>
import BuildTrace from './BuildTrace.vue'
</script>

# 从语法树构造控制流图

纸上画完一个 `if`，很自然就会从两边各引一根线，接到下面的语句。可要是其中一边还有一个 `if` 呢？接线时应该回到外层分支的开头，还是去找里面的某个块？翻译到这一步，编译器手里还只有半张图。

我们来写一个翻译器。它从[前端检查过的语法树](../frontend/names-and-types.md)开始，交出[上一节执行器](./expressions.md#让图自己跑一遍)能直接运行的块表。先翻译完一个小函数，看清这半张图上究竟需要记住什么，再把同一种方法用到嵌套分支和循环。

## 构造中的基本块，哪些边还没接好 {#翻译到一半时}

```text
fn choose(c: bool, x: i32) -> i32 {
    if c {
        x = x + 1
    }
    return x
}
```

在[源文件](../../../../../examples/traditional/programs/branches.toy)中，这就是第一个函数。运行 `python3 -m toycc programs/branches.toy` 可以看到[绑定结果](../../../../../examples/traditional/results/frontend.txt)。条件 c 指向声明 0，函数体里的三处 x 都指向声明 1。把表达式旁边的类型也标出来，翻译器看到的是这样一棵树。

```text
函数体
├─ if
│  ├─ 条件  read 0         bool
│  └─ 真侧  write 1
│           └─ +          i32
│              ├─ read 1  i32
│              └─ 1       i32
└─ return
   └─ read 1              i32
```

让执行器为每次调用准备一张表。`v0`、`v1` 是表里分别对应这两个声明的位置，初始内容由调用者填入。写成 `set v1 7`，执行器就会把 7 放到第二个位置。另有 `t0`、`t1` 这样的临时位置，用来接住中间结果。它们都是这台小机器里的名字，还没有分配到处理器的寄存器或栈上。

翻译函数体，先建一个空的入口块 A。看见 `if` 时再建两个空块 B1、B2。现在就能往 A 写下第一条指令。

```text
A:   br v0 B1 B2
B1:
B2:
```

虽然 B1 里一条指令也没有，A 已经能说清真侧要去哪里。**先给块起名字，就能在还没写出目的地内容时指向它。** 整个过程中都不用猜后面的指令有多长。

轮到真侧。翻译加法时，两个孩子分别给出 `v1` 和常量 1。翻译器为加法结果取名 `t0`，再用这个名字写出更新 x 的指令。此时编译器还不知道 x 是几。

```text
B1:  add t0 v1 1
     set v1 t0
```

假侧没有语句，B2 仍然空着。停在这里想想外层函数体。它接下来只剩一句 `return x`，该把它写在哪一个块里？

如果接在 B1 里，假侧到不了那里。接在 B2 里，真侧又要另找去处。我们决定让两侧共用后面的指令。新建 B3，给 B1 和 B2 各补一条 `jump B3`。于是翻译 `if` 的人可以把 B3 交还给翻译函数体的人。外层只需在收到的 B3 里写下 `ret v1`。

下面是这次翻译实际留下的十个时刻。拖到第 6 步，观察哪些块还可以写入指令。再向前四步，看看它们依次在哪里结束。

<BuildTrace />

图画好时，两条路都在。这里移动的是**编译时写指令的进度**。等到执行 `choose(false, 10)`，执行器才会沿 A、B2、B3 走一次，根本不读 B1。两个过程在不同的时候作不同的选择。

## 把可继续的块交还给外层

把末尾还可以添加指令的块叫作**开放块**。一旦写入 `br`、`jump` 或 `ret`，它就结束了。翻译一串语句时，约定它接收一个开放块。处理完这串语句，凡是还能正常走向下一句的路径，都要汇到同一个开放块上。翻译器把这个块交还给调用它的人。若没有这样的路径，就交回 `None`。

这个约定说的是当前这段语句的出口。刚才处理 B1 的时候，B2 也空着，但 B2 是另一段语句的入口，归外层的 `if` 管。

现在就能写出翻译 `if` 的核心代码。`new()` 创建一个空块并返回名字，`emit` 在指定块末尾写一条指令。`branch` 负责让条件的真假两种结果分别到达指定的两个块。

```python
yes, no = new(), new()
branch(condition, b, yes, no)
p = sequence(then_body, yes, loop)
q = sequence(else_body, no, loop)
```

没有 `else` 时就传入一个空列表。翻译空列表没有写入指令，所以 `q` 恰好等于 `no`。传下去的 `loop` 暂时为空，进了循环才用到它。

```python
if p is None or q is None:
    b = q if p is None else p
else:
    b = new()
    emit(p, "jump", b)
    emit(q, "jump", b)
```

用三个差别很小的程序读一遍这几行。

| 条件两侧的内容 | 真侧交回 | 假侧交回 | 下一句写到哪里 |
|---|---|---|---|
| 真侧给 x 加一 | B1 | B2 | 新建的 B3 |
| 真侧返回 x | 无 | B2 | 直接写进 B2 |
| 两侧分别返回 | 无 | 无 | 没有下一句可接 |

`return` 在当前块发出 `ret`，交回 `None`。两侧都结束时，外层的 `sequence` 也停止生成指令。即使下面还写着一句 `outside(99)`，它也不会出现在图里。语法树先前已经整棵检查过，所以这里省掉的语句里若有一个未声明的名字，前端依然会报错。

再看只有一句 `if c { return 7 }` 的函数。从源文件出发，[第 5 章的检查器](../frontend/fallthrough.md)会在右花括号处报告缺失返回，翻译器根本收不到这棵树。为了看看图上会留下什么，可以像 [lower.py 末尾](../../../../../examples/traditional/toycc/ir/lower.py)那样手工构造一棵只做了名字和类型检查的树。

```python
partial = tree.bind([(2, "if", "c", [(2, "return", 7)])])
lower(partial)
```

真侧交回 `None`，假侧交回空的 B2。外层已经读完整个函数体，却还握着一个开放块。这一次没有下一句可以接，翻译器报告 `missing return at B2`。同样的树交给解释器，用 `true` 调用一次，恰好只会看到正常的结果 7。

这里按图上的边检查，保留条件的两个出口。即使某个条件永远为真，只要还画着通向末尾的假边，也可能被拒绝。证明一条边实际上走不到，需要比这次构造更多的信息。

## 短路条件怎样生成基本块 {#条件里也能长出基本块}

把真侧换成提前返回，条件换成短路表达式。

```text
if c && outside(x) > 0 {
    return 1
}
return 0
```

`branch` 收到的目的地仍然是 B1 和 B2。先看左边。为假，可以直接去 B2。为真，还不知道整个条件的答案，只知道要接着求右边。于是为右边新建 B3，把它当成左边为真时的目的地。

```text
A:   br v0 B3 B2
B3:  call t0 v1
     lt t1 0 t0
     br t1 B1 B2
B1:  ret 1
B2:  ret 0
```

`lt t1 0 t0` 检查 `0 < t0`。如果输入是假，A 已经跳过整块 B3，日志是空的。如果输入是 `true, 0`，同样从 B2 返回 0，日志却是 `[0]`。这也说明把比较提前和把整个右操作数提前是两件不同的事。

右边还可以嵌套逻辑表达式。翻译器把刚才的做法递归地用于两棵子树。

```python
if e.op in ("&&", "||"):
    left, right = e.args
    rhs = new()
    if e.op == "&&":
        branch(left, b, rhs, no)
    else:
        branch(left, b, yes, rhs)
    branch(right, rhs, yes, no)
else:
    b, test = calc(e, b)
    emit(b, "br", test, yes, no)
```

这里出现了两种请求。条件上下文只问“接下来去哪”，调用 `branch`。赋值 `c = c && outside(x) > 0` 却要取到一个布尔值，调用 `calc`。它可以让 `branch` 先把控制送到两个小块，各给同一临时位置写入真或假，再汇到一个共同的出口。到那里才能继续翻译给 c 赋值的指令。所以 `calc` 要一起交回**可以接着写的块和装着结果的操作数**。只交回操作数，外层可能回到早已结束的 A 里写那条赋值。

还有个容易漏掉的顺序问题。用 `b < a` 实现 `a > b` 时，翻译器先生成求 a 的指令，再生成求 b 的指令，最后才对调比较指令的两个输入。用 `outside(2) > outside(1)` 验证，日志必须是 `[2, 1]`。

## 嵌套语句里的 break 和 continue 跳到哪里 {#嵌套的循环体把出口交给谁}

把下面的循环读到 `continue` 为止。它隔着两层条件，要回到的是循环头。`break` 也越过一个条件，却要去循环之后。

```text
var i: i32 = 0
while i < x {
    i = i + 1
    if i < 3 {
        if i > 1 { continue }
    }
    if i > 3 { break }
    outside(i)
}
return i
```

在翻译循环体以前，先建好循环头、体入口和出口，分别是 B1、B2、B3。循环头比较 i 和 x，真去 B2，假去 B3。翻译循环体时，除了给它入口 B2，再把两个目标 `(B1, B3)` 一同传给它。

```python
head, body = new(), new()
exit_ = new()
emit(b, "jump", head)
branch(condition, head, body, exit_)
targets = (head, exit_)
end = sequence(stmts, body, targets)
if end is not None:
    emit(end, "jump", head)
b = exit_
```

现在可以回答开头的接线问题。进入第一个 `if` 的真侧时，手里有 B4。在 B4 里翻译内层条件，它的真侧 B6 发出 `jump B1`，交回 `None`。只有假侧 B7 可以继续。因此外层条件的真侧最终交回 **B7**。外层条件的假侧是空的 B5。应该把 B7 和 B5 接到 B8，在那里判断 `i > 3`。若回到 B4 接线，就会试图在一条已经写好的条件跳转后再写一条跳转。

```text
B4   i > 1
     ├─ 真 → B6 → B1  重新测试循环条件
     └─ 假 → B7 ─┐
B5 ──────────────┴→ B8  测试 i > 3
```

B8 的真侧发出 `jump B3`，这就是 `break`。另一侧执行 `outside(i)` 后，把开放块交回循环。循环只给这个剩下的出口补回边。假如进入另一个 `while`，递归调用会换用内层的一对目标。等它交回出口，外面的那对目标仍在，所以两层循环互不抢用对方的出口。

取 x 为 10。i 变成 1 时记录 1，变成 2 时回到循环头，变成 3 时记录 3，变成 4 时跳出。于是返回 4，日志为 `[1, 3]`。换成 x 为 0，第一次比较就去 B3。连循环体都没进过，必须返回初值 0。

再把 i 为 2 的那一轮放进[树解释器的 `execute`](../../../../../examples/traditional/toycc/frontend/tree.py)。内层 `if` 交回 `"continue"`，外层 `if` 继续上传这个信号，直到最近的 `while` 接住它，重新判断条件。第 4 轮传的是 `"break"`，这一次 `while` 让执行走到循环之外。翻译器已经把这两种去处写进跳转，运行块表时就不再需要逐层上传信号。

两份 Python 程序都写到了 `None`，含义刚好容易弄反。

| 接口 | 正常走到语句末尾 | 遇到 `return 0` |
|---|---|---|
| 执行树的 `execute` | 交回 `None`，外层可以继续执行 | 交回整数 0，外层要传出这个返回值 |
| 翻译语句的 `sequence` | 交回能接着写的开放块 | 写下 `ret 0`，交回 `None` |

前者返回的是需要向外传的信号或结果，后者返回的是下一条指令的落脚处。因而解释器在 `if` 之后判断 `result is not None`。若写成 `if result`，恰好会吞掉 `0` 和 `False` 这两个合法的返回值。

## 用树解释器核对控制流图 {#核对翻译的结果}

把 [tree.py](../../../../../examples/traditional/toycc/frontend/tree.py)、[lower.py](../../../../../examples/traditional/toycc/ir/lower.py)、[paths.py](../../../../../examples/traditional/toycc/ir/paths.py) 和 [test_lower.py](../../../../../examples/traditional/tests/test_lower.py) 保留在实验包的原位置。进入 `examples/traditional`，用 Python 3.9 或更新版本运行。

```sh
python3 -m experiments.control_flow.lowering
python3 -m unittest -v tests.test_lower
```

[完整输出](../../../../../examples/traditional/results/lower.txt)按块的创建顺序打印。运行时只跟着跳转走。[随文实验](../../../../../examples/traditional/experiments/control_flow/lowering.py)的 `show` 把同一棵检查过的树交给两条路径。

```text
绑定后的语法树
  ├→ 树解释器
  └→ 翻译器 → 块表 → 块执行器
```

先检查块表。每个块末尾恰有一条终结指令，每个跳转都有目的地。然后比较两条路径的返回值或溢出错误，以及已经发生的外部调用。把短路例子里的 `call` 偷偷挪到 A 的开头，块表仍然合规，两个版本对 `false, 10` 也都返回 0，只有调用记录能揭穿它。把 `choose` 的 x 换成 2,147,483,647，假侧应当正常返回原值，真侧应当在加法处报错。即便没有外部调用，执行一条额外的加法也可能改变行为。

为什么这套构造可以一层层套下去？顺序语句把下一条指令接在前一段的开放块上。分支只接回正常走完的路径，提前退出的边已经各有去处。循环的回边重新从条件开始，正好对应源程序再次求值条件的时刻。只要每一段都守住这个约定，外层就能用同样的方式连接它，里面有多少层嵌套都无关。几组执行结果能帮我们找错，无法替代对任意输入的证明。

还有一个地方会让“下一句”的意思发生变化。上面遇到的 `outside` 由宿主直接交回答案。换成源文件里定义的函数，被调用者有自己的入口 A，也能在好几个地方 `return`。它的 `ret` 该怎么找回调用它的那条指令？接着看[函数调用怎样接回原来的基本块](./calls.md)。
