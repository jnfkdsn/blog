---
title: 条件常量传播与可执行边
description: 用两张表实现条件常量传播。从迟到的回边推导更新规则，直到能把稳定的分析结果写回 SSA。
keywords: 条件常量传播、可执行边、φ、格、不动点、SCCP
updated: 2026-12-16
pageClass: compact-tables
---

# 条件常量传播与可执行边

一条 φ 收到 1 和 7，能不能把它当成 7？这取决于带来 1 的那条边有没有机会走到。

这是上一节 [`route`](../../../../../examples/traditional/programs/scalar.toy) 的全貌。循环体里的 `break` 很重要，它让我们能看清两条通向循环后方的路。

```text
fn route() -> i32 {
    var k: i32 = 2 + 3
    var x: i32 = 1
    while 4 < k {
        x = 7
        break
    }
    if x < 5 { return outside(99) }
    return x + 1
}
```

B1 检查循环条件。可以直接退出到 B3，把 1 带过去。也可以先进 B2，改写 x，再走 `break` 到 B3，把 7 带过去。B3 的第一条指令正是 `x = φ [1, B1] [7, B2]`，这里先用常量写出两个输入。

把所有前驱都算上，x 就没有统一的值。可我们已经知道 `4 < k` 为真。只要这项知识还停留在 B1 的条件上，B3 就会错过一次化简的机会。

<span id="两类事实一起增长"></span>

## 常量信息与可执行边如何相互影响

给每条边做一个标记，含义是“分析认为执行**可能**经过这里”。从入口开始，只增加标记。再给每个 SSA 值留一个格子。

| 格子里的内容 | 目前掌握的信息 |
|---|---|
| `?` | 还没有获得一个结果 |
| 某个常量 c | 目前纳入的结果都等于 c |
| `*` | 无法限定为一个常量，任意合法值都得考虑 |

这里的 `?` 属于分析器。源程序里没有“读到一个问号”这种行为。函数参数可以由调用者任意给定，开始就记为 `*`。对暂时不分析的读取和调用，也宁可把结果记为 `*`。

同一个格子收到新消息时，要把旧结论和新消息合起来。`?` 遇到 7 变成 7。再遇到 7 保持原样，遇到 1 就变成 `*`。`*` 再也回不到一个具体常量。这里把整数和布尔值分开，1 和真在这门语言里有不同的类型。

现在把两类事实接起来。

- **从值走向边。** 到达无条件跳转就标记它的目标边。分支条件为常量时，只标记选中的边。条件为 `*` 时两条都标记。条件还在等待输入时先等一等。
- **从边回到值。** 一条新边到达合流块，就让它带来的实参参加 φ 的合并。即使目标块以前已经处理过，也得重新检查。已标记的边上，实参本身还可能发生变化。

在 `route` 里，5 使 B1 只标记通往 B2 的边。于是只有 B2→B3 送来的 7 参加合并。7 又让 `x < 5` 为假，排除了去调用 `outside(99)` 的路径，最后一次加法得到 8。**一个常量可以通过改变另一个定义的来源，间接算出新的常量。**

## 第一遍只收到 0 的循环头

接下来这个函数恰好能让过早动手的优化器犯错。

```text
fn later() -> i32 {
    var i: i32 = 0
    while i < 2 { i = i + 1 }
    return i
}
```

循环头 B1 有 `i = φ [0, A] [next, B2]`。如果看到 0 就把 `i < 2` 永久改成真，原本返回 2 的程序将失去正常出口。跟着[逐轮记录](../../../../../examples/traditional/results/opt-propagation.txt)走一次。每遍按 A、B1、B2、B3 的顺序扫描，前面刚得到的消息，后面的块立刻可以用。

| 扫描 | 在 B1 处理 φ 时看见的输入 | i 和条件 | 这一遍的进展 |
|---|---|---|---|
| 1 | A 的 0 | 0，真 | 到 B2，算出 next 为 1，标记回边 |
| 2 | A 的 0 和 B2 的 1 | `*`，`*` | 标记出口，next 也变为 `*` |
| 3 | A 的 0 和 B2 的 `*` | `*`，`*` | 不再变化 |

第二遍分析并没有模拟第二次执行。它把所有可能到达 B1 的轮次压进了**同一个**格子。这也解释了为什么已经看到 0 和 1 都小于 2，分析器仍会把出口标出来。合并之后只剩 `*`，它既没有保留集合 {0,1}，也没有记录“每次加一”。真实返回值是常量 2，这套方法推不出来。

## 从空表开始实现求解器

现在把这三遍扫描写出来。以下代码按顺序接在一起，可以在 `examples/traditional` 中另存为一个 Python 文件运行。我们沿用[已有的指令访问器](../../../../../examples/traditional/toycc/analysis/dataflow.py)和[单条指令的折叠规则](../../../../../examples/traditional/toycc/transforms/scalar.py)。先为同一个格子定义“再收到一个结果”是什么意思。

```python
from toycc.analysis.dataflow import definition, operands
from toycc.transforms.scalar import PENDING, MANY, fold, substitute

def join(x, y):
    if x is PENDING:
        return y
    if y is PENDING or (type(x) is type(y) and x == y):
        return x
    return MANY
```

`PENDING` 和 `MANY` 分别表示 `?` 和 `*`。这里先检查类型再比值，因为 Python 会把 `True == 1` 算成真。现在可以试着在纸上展开 `join(join(PENDING, 0), 1)`。如果最后一步直接用 1 覆盖 0，就把入口的贡献忘掉了。

### 给每个定义一个格子，给每条入边一个标记

```python
def analyze(ir, params, trace=None):
    """Dense fixed point over values and possibly executable normal edges."""
    facts = {v: MANY if v in params else PENDING for v in ir.types}
    reached, edges = {"A"}, set()

    def mark(b, s):
        reached.add(s)
        edges.add((b, s))

    def read(x):
        return facts.get(x, x)
```

`facts` 的键是 SSA 名字。`read(2)` 直接得到 2，`read("v0.1")` 则取出当前格子里的状态。集合 `edges` 的每个元素是一对块名，沿用本课程一对端点间至多一条边的约定。

只保留 `reached` 行不行？在 `later` 的第一遍，B1 已在 `reached` 中，B2→B1 还没有标记。等这条回边加入，B1 仍是同一个块，可它的 φ 已经多了一个需要合并的输入。`reached` 只负责跳过还没到达的块，`edges` 才能区分两次到达。

### 按来路更新 φ，再处理块内指令

下面几段都接在 `analyze` 内部。每遍扫描前保存旧值表和旧边数，供最后判断是否有进展。

```python
    while True:
        old, count = facts.copy(), len(edges)
        deferred = []
        for b, code in ir.graph.items():
            if b not in reached:
                continue
            for v, incoming in ir.phis[b].items():
                for p, arg in incoming.items():
                    if (p, b) in edges:
                        facts[v] = join(facts[v], read(arg))
            for inst in code:
                v = definition(inst)
                if v is not None:
                    result = fold(inst[0], [read(x) for x in operands(inst)])
                    facts[v] = join(facts[v], result)
```

回到 B1，把第二遍的变量代进去。`v` 是 `"v0.1"`，它的旧值为 0。A 的实参读出 0，`join(0, 0)` 不变。B2 的实参是 `"v0.3"`，上一遍结束时已知为 1。于是 `join(0, 1)` 把循环头的值推到 `MANY`。接下来同一块的 `lt` 立刻读到这个新状态。

普通运算把各操作数交给 `fold`。输入都已知时可以尝试求值。尚在等待时可能需要再来一遍。遇到不支持的运算、可能的非常量或不能作为普通结果的溢出，保守地给出 `MANY`。没有结果名字的指令跳过这一步，它们仍留在原程序里。

### 分支如何唤醒下一轮

```python
            end = code[-1]
            if end[0] == "jump":
                mark(b, end[1])
            if end[0] == "br":
                _, cond, yes, no = end
                test = read(cond)
                if test is PENDING:
                    deferred.extend([(b, yes), (b, no)])
                if test is True or test is MANY:
                    mark(b, yes)
                if test is False or test is MANY:
                    mark(b, no)
```

最后两个 `if` 必须允许同时成立。对 `MANY`，真假两条边都要加入。`PENDING` 暂时把两条边放进 `deferred`，给其他块一次机会，说不定下一条消息就能确定去向。`trace` 只为观察保留快照。

```python
        if trace is not None:
            trace.append((facts.copy(), edges.copy()))
        if facts != old or count != len(edges):
            continue
        # Never prune an edge merely because we are waiting on its condition.
        missing = set(deferred) - edges
        if not missing:
            return facts, edges
        for b, s in missing:
            mark(b, s)
```

`facts` 里的一个常量可以变成 `MANY`，所以要比较值。边集只增不减，比较大小就够了。只要发现新边，即使没有一个格子变化，也要重新扫描。反过来也一样，老边上送来的值可能已经变了。最后还有未解决的条件，才保守地把它们的两个方向都补上。

## 到什么时候才允许删边

沿用[不动点求解](../construction/fixed-point.md)的想法。一个格子最多从等待变成一个常量，再变成 `*`。一条边最多从未标记变成已标记。格子和边都有穷，只要有变化就再扫一遍，最终会停下来。每遍重扫会多看许多没有变化的块，换来的是非常直接的停止条件。

终止还不够。要相信未标记的边，必须保证每条**真实走过的正常边**都会被覆盖。沿一次实际执行逐步看，入口先被纳入，φ 至少合并了实际来路的值。确定的算术按源语义求值，拿不准就放宽到 `*`。这样到达分支时，要么条件只可能取分析得到的常量，要么两条路都在。即使一个加法实际上会溢出，我们多考虑了它后面可能的正常路径，也只是减少了优化机会。

直到退出 `analyze`，上面的代码一次也没有改动原来的指令。现在才将真正的整数与布尔常量拣出来，替换名字的使用处，再把相应的普通定义改成常量赋值。

```python
def constants(ir, params):
    facts, _ = analyze(ir, params)
    known = {v: x for v, x in facts.items() if type(x) in (bool, int)}
    substitute(ir, known)
    for code in ir.graph.values():
        for i, inst in enumerate(code):
            if definition(inst) in known:  # fold() never returns a constant for effects
                code[i] = ("set", inst[1], known[inst[1]])
```

循环头的 φ 保存在独立的表里。`substitute` 会改写传给它的实参和使用它的指令，这个循环却不会把 φ 本身替换成 `set`。下一步还要按真正留下的边修复那张表。

在文件末尾加上这个入口。先运行 `later`，再看 `route`。

```python
from experiments.optimization.opt_demo import build, show
from toycc.ir.ssa_ir import dump, verify

functions, module = build("scalar")
for name in ("later", "route"):
    fn, ir = functions[name], module[name]
    trace = []
    analyze(ir, fn.params, trace)
    for facts, edges in trace:
        print(name, show(facts["v0.1"]), sorted(edges))
    constants(ir, fn.params)
    verify(fn, ir)
    dump(ir)
```

在 `later` 里，`v0.1` 是 i，三次打印为 `0, *, *`。在 `route` 里，同一个拼法属于另一个函数，代表 k，打印为 `5, 5`。到这一步，[`route` 中的两条边可以删除](./prune.md)，`later` 的回边和出口却都得留下。

这里实现了条件常量传播的值和边规则。每遍重扫所有已到达的块，方便看清变化。换成稀疏条件常量传播（SCCP），可以在一条边新增或一个值变化时，只唤醒受影响的块与使用者。两种做法都得处理那条迟到的回边。读 [Wegman 与 Zadeck 的原论文](https://bears.ece.ucsb.edu/class/ece253/papers/wegman91.pdf)时，可以跟踪两类通知。B2→B1 第一次被发现，和这条边上 next 的值后来变成 `*`，为什么都要重新查看 B1？
