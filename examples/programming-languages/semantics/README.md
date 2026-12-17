# 编程语言与程序语义

前两章用纯表达式和函数。第 3–4 章从可变存储与程序效果开始，另有两种带存储的实现。第 5–7 章把静态类型检查、类型推断和小步执行放在一起对照。第 8–9 章研究程序改写，先找出能区分两段代码的使用方式，再用状态关系检查计数器的两种实现。

## 第 1–2 章　表达式、函数与操作语义

在 blog 仓库的 examples/programming-languages/semantics 目录使用 Python 3.10 以上运行，只依赖标准库。文件可以从已发布仓库整体取得。使用命令行逐步观察时，先执行 python3 进入交互环境，或将文章的 Python 片段另存为同目录下的脚本。

```sh
python3 examples.py
python3 examples.py --check
python3 -m unittest -v
```

- core/terms.py 用整数、布尔和元组表示抽象语法。提供自由变量、同时代换和显示函数。只接收构造器组成的合法语法树，let 是函数应用的缩写。
- core/small.py 做一次分解、局部规约和回填。trace 记录包含起点的路径，limit 限制归约次数。
- core/big.py 按定义环境构造闭包并递归求值，outcome 区分值、失败、卡住和预算耗尽。budget 统计访问规则的次数，与小步数不同。碰到原语 loop 直接报告预算不足。dynamic=True 是有意替换作用域规则的对照。readback 用于还原词法作用域下自由名字已绑定的闭包。动态对照不保存定义环境，outcome 原样返回其函数代码，里面可能有尚待调用者提供的自由名字。
- examples.py 运行文中的算例。results/traces.txt 是求值记录，results/walk.json 和 results/scopes.json 给网页提供步骤与调用环境数据。--check 比对保存结果，--write 才会更新这三份文本。
- tests/test_semantics.py 枚举第一章最多六节点、六种叶子的表达式，另测遮蔽、捕获、递归和函数返回值。这里只对给定的小程序做有限复验。Python 的栈深、整数打印位数和资源都有上限，不能把宿主异常当成语言的语义。

```python
from examples import sample, returned
from core.small import trace
from core.terms import show
from core.big import evaluate, readback

state, path = trace(sample)
for t in path:
    print(show(t))
print(state)
print(show(readback(evaluate(returned))))
```

闭包中保留普通值。课程导读中的赋值、引用、调用日志和机器整数溢出均不在本专题的执行范围内。

## 第 3–4 章　可变存储与程序效果

```sh
python3 effects.py --check
python3 effects.py --trace share
python3 effects.py --trace rescue
python3 -m unittest tests.test_effects
```

[全部输入](./effects.py)由第 1–2 章的构造器和 [新增构造器](./core/effects.py)组成。每次求值从空环境、空存储开始。`evaluate` 按大步规则递归求值，[execute](./core/frames.py)逐步维护求值、返回和抛出三种状态。它们共享语法、闭包和值的表示，不相互调用。先用手推结果作对照，两个实现也可能误读同一条规定。

| 自己想查什么 | 输入名与观察 |
|---|---|
| 闭包记住哪格 | `share` 和 `copy` 的 read 使用相同的名字。观察存储何时增加一格，`target` 再让目标表达式自己产生写入 |
| 分配时机与状态共享 | `one` 复用闭包，`two` 再调用一次 make。加上 `outer-` 前缀把分配移到工厂外，加上 `call-` 把分配移到计数器内部。`argument` 在实参中写入 9 |
| 位置之间的关系 | `ref-ref` 按次序分配内外两个位置，`cycle` 用一个位置保存能读回自身的函数 |
| 加法何时检查类型 | `right-raise`、`stuck`、`right-fail` 的左侧都是 true。观察右侧的异常、正常值与错误如何改变结果 |
| 抛出以后还有谁在等 | `rescue` 的三行 throw 对照 `escape`、`late`。`scope` 改变主体里的同名变量，`nested` 再抛一次 |
| 跳过一次计算有何影响 | `guard` 和 `early` 采用检查加法。`prefix` 和 `lost` 把一次输出放到循环两侧 |
| 两次写能否交换 | `writes-a-r` 中 a 为 1 时两引用共享一格，r 为 1 时交换写入顺序 |

`--trace` 只运行 `execute`，每行记录一步开始时的状态。要比较两套求值器的结果，用 `python3 effects.py --check`。`eval` 后写正在处理的运算，`return` 或 `throw` 后写传出的值。`frames` 从外到内，最右侧是栈顶。`left` 表示还在等二元运算的左操作数，`right` 表示已保留左操作数的值，`seq` 表示等第一段完成后继续，`catch` 是处理帧。`cells` 按分配顺序展示全部格子，`events` 只列出已经发生的外部输出。若要检查存储里的完整闭包，在 Python 中取 `r = execute(t, record=True)`。每条 `r.trace` 的第 4 项保留当时的存储快照，`r.store` 保留结束时的存储。闭包的 `.env` 是定义环境。轨迹只记录帧名，检查求值时的当前环境要在 `execute` 里观察 `rho`。

`value`、`raised`、`error`、`stuck` 分别表示值、未处理的显式异常、不可恢复的失败和缺少规则。`limit` 只表示本次没有继续计算。两套预算单位不同。递归实现遇到 `loop` 直接报告耗尽，显式栈仍会执行到上限。只在相同观察点比较有限前缀。`--check` 核对[文字记录](./results/effects.txt)与[图中数据](./results/effects.json)。输出用 `closure` 省略环境，不能用两个相同的占位词证明闭包等价。

### 独立实验　失败以后看见哪个位置

不修改包里的构造器或答案。在自己的目录写一份能被两个解释器分别执行的新程序。先让处理式看到失败前的写入，再只改变一处绑定，使处理式读到原值。两份程序里要有相同的一次外部输出。不要在处理式里直接写预期的整数。

先画出分配、形成闭包、第一次写入、抛出和进入处理式五个时刻。标出每次实际能找到的位置与内容。再准备两次尽量相似的运行，令其中一次把编号从 41 开始，检查自己的判断有没有依赖具体位置编号。

```python
from core.effects import evaluate
from core.frames import execute

# t 由自己的程序提供
a = evaluate(t)
b = execute(t, start=41, record=True)
print(a.status, a.value, a.store, a.events)
print(b.status, b.value, b.store, b.events)
```

提交两份程序、预期、对应表和第一次不同的状态。另在一个本地副本中故意把处理式改成读取旧存储。用原测试抓出它，再缩小输入。若修改前后的返回值恰好一样，换一次写入的目标，检查原来观察的到底是哪一格。最后说清实验能否区分外部输出回滚和内部写入回滚。

## 第 5–7 章　检查、推断与类型安全

在 `examples/programming-languages/semantics` 下运行，Python 3.10 或更高版本，无第三方依赖。输入是 [types_lab.py](./types_lab.py) 中用构造器写成的语法树。这里没有源文本解析器。不同阶段研究的语言片段有所不同。

| 想跟踪的变化 | 命令 | 先找这一处 |
|---|---|---|
| 由调用点提供类型 | `python3 types_lab.py check` | 同一个无标注函数能否独立综合、按已知类型检查、作为实参使用 |
| 代换怎样传到旧变量 | `python3 types_lab.py twice` | 两次 `solve` 与三次 `bind`。按次序重算 a 的像 |
| 出现检查 | `python3 types_lab.py self` | 如果允许替换，右侧还有没有同一个未知量 |
| 两次使用恒等函数 | `python3 types_lab.py poly` 和 `python3 types_lab.py mono` | 先找量词，再比较两次取用的输入类型 |
| 环境何时更新 | `python3 types_lab.py outer` | 为什么 y 的 b 不能泛化。此例启用纯语言的完整泛化 |
| 主类型中的自由选择 | `python3 types_lab.py partials` | 两处 `use mk` 中哪两个变量仍能独立选择？给它们不同类型，验证结果仍与两次应用相容 |
| 共享位置的反例 | `python3 types_lab.py refs` | 关闭值限制后，哪一次写入与哪一次读取不再共享类型变量 |
| 共享与重新分配 | `python3 types_lab.py factory` | 两格与一格，比较推断和实际求值 |
| 迭代的结果与调用次数 | `python3 types_lab.py iterate` | 先用整数实例预测有序对的结果。哪一行首次能区分两份实现？ |
| 一步归约的前后 | `python3 types_lab.py beta` 和 `python3 types_lab.py heap` | 每步都打印剩余表达式、整体类型和各格的“位置、内容、内容类型” |

### 从一个新输入读懂实现

设 f 要求一个 `Int → Int` 的函数。先预测 f 能否接收无标注的恒等函数，再把恒等函数放到调用的左侧试试。以下代码可在该目录的 Python 交互环境中运行。

```python
from core.terms import app, fun, var
from core.typing_rules import INT, TypingError, arrow, lam, pretty, synth
from core.inference import Infer

ident = fun("x", var("x"))
f = lam("g", arrow(INT, INT), app(var("g"), 2))
print(pretty(synth(app(f, ident))))
left = app(ident, 2)
try:
    print(pretty(synth(left)))
except TypingError as error:
    print(error)
w = Infer()
print(pretty(w.infer(left)), w.log)
```

[双向检查器](./core/typing_rules.py)从调用左边综合类型，再按箭头输入检查右边。`lam` 带形参标注，`fun` 不带。[推断器](./core/inference.py)在无标注语法上解约束，只接收 `fun`，每个独立输入新建一份 `Infer`。它可以为左侧的 `ident` 找到类型。日志中的变量名字取决于遍历顺序，比较两次推断时要核对哪些地方必须使用同一个变量。

如果给开放项指定外部类型环境，`infer` 会在递归之前为环境中已有的类型变量保留编号。比如 x 的类型还不知道，`λy. x` 的结果类型由 x 决定，形参 y 应当得到另一个独立的未知量。把下面的编号 0 改成 1 或 42，检查这两个类型是否仍然相互独立。

```python
from core.inference import Infer, Scheme, TV
from core.terms import fun, var
from core.typing_rules import pretty

a = TV(0)
env = {"x": Scheme((), a)}
t = Infer().infer(fun("y", var("x")), env)
print(pretty(t))
assert t[1] != a and t[2] == a
```

第 6 章的 `bind` 保留 `let` 节点以供泛化。`core.terms.let` 会立刻把它展开成函数应用。`erase_let` 只用于把 `refs` 与 `factory` 这样的共有片段交给第 4 章解释器。推断器默认采用保守值限制，`restrict=False` 用于纯语言或故意放过错误的对照。两套解释器并不处理第 5 章的积类型和类型标注。为运行工厂，它们也接受 `core.effects.UNIT` 作为单位值字面量。

### 在归约时检查不变量

[小步实现](./core/typed_steps.py)只执行带标注的函数、基本运算、条件、有序对与单态引用等第 7 章片段。源程序闭合，从空存储开始。使用 `lam`，不含 `fun`、表达式标注、一般递归构造或异常。第 7 章末的显式递归部分在纸上推导。有环引用的两步循环可以直接运行，见 [test_cycle_after_initialization](./tests/test_types.py)。

对照第 7.1 节，分别把无标注函数、带表达式标注的函数和带形参标注的函数放在调用左侧。`synth` 能为后两种写法给出类型。`observe` 只对最后一种开始归约。

```python
from core.terms import app, fun, var
from core.typed_steps import observe, show
from core.typing_rules import INT, TypingError, ann, arrow, lam, pretty, synth

ident = fun("x", var("x"))
for fn in (ident, ann(ident, arrow(INT, INT)), lam("x", INT, var("x"))):
    e = app(fn, 2)
    try:
        print("synth", pretty(synth(e)))
    except TypingError as error:
        print("synth", error)
    try:
        print("observe", [show(term) for _, term, _, _ in observe(e)])
    except TypingError as error:
        print("observe", error)
```

前两个输入在进入小步求值前就被 `observe` 拒绝。要对照真正卡住的运行，可以让两个未通过检查的调用各走一步。它们只相差一次加法。剩下的项里，哪一个是值，哪一个已经卡住？

```python
from core.big import Stuck
from core.terms import add, app, var
from core.typed_steps import show, step, value
from core.typing_rules import INT, TypingError, lam, pretty, synth

for body in (var("x"), add(var("x"), 1)):
    e = app(lam("x", INT, body), True)
    try:
        print(synth(e))
    except TypingError as error:
        print(error)
    rule, rest, store = step(e, {})
    print(rule, show(rest))
    if value(rest):
        print("value", pretty(synth(rest)))
    else:
        try:
            print("step", step(rest, store)[0])
        except Stuck:
            print("stuck")
```

第一个调用返回 `true`，第二个调用停在 `true + 1`。`step` 只接收还不是值的表达式，不看类型。把一个终值再传给它会触发宿主程序的 `ValueError`，只有非值无路可走才报告 `Stuck`。`observe` 先检查源程序，执行每一步后在分配时扩展存储类型，调用 `compatible` 核对整份存储，最后检查剩余程序是否仍具原类型。达到步数上限只说明观察停止。配图采用 [results/types.json](./results/types.json) 中的合一和存储记录。`python3 types_lab.py --check` 可以单独对照两幅图，`--write` 会覆盖记录。`python3 -m unittest tests.test_types` 已包含这项比对。有限运行不能取代进展与保持的证明。

### 按返回值判断迭代次数

`python3 types_lab.py iterate` 用 `iteration` 给同一个函数体换三组具体标注，分别对整数加一、布尔取反和有序对 `(i, j) ↦ (j, i+j)` 做迭代。`twice` 直接返回 `f (f x)`。`discard` 在这之前还要求出 `f x`，丢掉这一次的结果。手工取两次有序对的后继，比较两行 `Int * Int`。

最后一项 `result * calls` 改用带存储的函数。每次调用都会写计数，先让迭代程序给出答案，再读取计数。两份程序的结果分别是 `(2, 2)` 和 `(2, 3)`。如果反过来先读计数，还能看到这个差异吗？

第 7 章的关系参数性证明用同一份保留抽象类型 a 的推导。实验里的 `observe` 只检查分别填好具体类型的项，不能从几次运行判定任意一组这样的项都来自同一份推导。

### 自己扩展一种可能缺值的类型

在本地副本里给第 7 章的纯语言增加 `Option A`。`none[A]` 明确指出所缺的类型，`some(e)` 先计算 e。`match e with none → q | some x → p` 先算 e，只执行选中的分支。x 只绑定在 p 中。暂不涉及第 6 章的泛化和第 7 章的存储。

先写出值的语法、类型规则、求值上下文和局部动作，再扩展 `synth`、`value`、`replace_closed` 和 `step`。用同一个 `observe` 检查每一步。自己构造一对输入，让外层也有同名的 x，且两个分支应读到不同绑定。再给出一个只在未被执行的分支中有类型错误的程序。

留下三份材料。第一份是两条成功轨迹和失败输入最早无法满足的前提。第二份说明典范形式、代换引理和保持证明各自多了什么情形。第三份在本地刻意写错一个绑定范围，给出能分辨两种实现的最小输入。若两份实现每一步的类型都正确，却返回不同的整数，记录哪种观察能区分它们。

## 第 8 章　用调用者检验一项改写

仍在 `examples/programming-languages/semantics` 下运行。第一次可以只看每行的返回值，第二次再把事件、错误和结束方式加回来。

```sh
python3 relations.py contexts
python3 relations.py motion
python3 relations.py calls
python3 relations.py choices
```

前三条命令用第 4 章的控制栈解释器。[core/observations.py](./core/observations.py) 中的 `aliases` 只保留数组的第一格。输出三元组依次是状态、结果和外部事件。旁边的 `private cells` 是解释器看到的分配数，不在这个调用者的观察范围内。`motion` 每行左边是原程序，右边是提前求值的版本。`limit` 只表示解释器用完了预算。

`motion` 里有一对程序交出相同的整数 5，却在别的地方留下了差异。找到这一行，再看 `calls`。同一个函数体执行两次，第一次调用输出一个数，第二次的值作为最终结果。比较 `fresh q` 和 `same p` 两行，指出哪次调用开始无法保证移动前后读取的格子内容相同。这些演示中 `move` 只负责构造移动前后的表达式并避开名字捕获，故意允许使用者传入不满足移动条件的计算。

`choices` 换成一个能完整枚举的整数语言。每个 `pick` 可以任选 0 或 1，`either` 只执行选中的一支。它有顺序、加法、输出、保留绑定的 `let`、失败和原语 `loop`，没有一般递归和可变存储。`loop` 依定义永远静默运行。除这个原语外，每次递归分析的都是更小的语法子树，所以可以算出整个行为集合。`followed_by` 只让正常返回的路径进入后续计算。

试着在运行之前写出下面两项的行为集合。两者能够打印相同的数。用什么观察能把它们区分开？

```python
from core.effects import emit, seq
from core.observations import behaviors, compare
from core.terms import FAIL, LOOP

p = seq(emit(3), ("either", FAIL, LOOP))
q = ("either", seq(emit(3), FAIL), LOOP)
for e in (p, q):
    print(sorted(str(b) for b in behaviors(e)))
print("p -> q", compare(p, q))
print("q -> p", compare(q, p))
```

`compare(S, T)` 取目标减去源的差集。它只比较这两个完整程序。若要在子表达式上用同一条改写，仍需论证外层上下文不会破坏前提。

### 自己写一个区分上下文

取 `c = false`，令 a 把 p 指向的格子改为 9 再返回 5。用 `move(c, a)` 得到原式和改写式。先给 p 绑定一格初值为 2 的存储，把两段表达式分别放在程序末尾。只看 `relations.project` 能区分它们吗？三元组不包含存储。它代表这段闭程序交给外面的观察，不能替你回答放到别处会怎样。

自行构造一个能区分两者的程序上下文。要求只用第 4 章的语言，不能由 Python 直接检查 `run.store`。然后把接口改成只交付整数，p 在内部新建，没有其他引用能到达它，也不能观察资源消耗。原来的上下文还合法吗？若你认为找不到这样的上下文，说明对任意调用次数都成立的理由。保留两次推理中对观察范围的约定。

## 第 9 章　从匹配步骤到可观察的反例

```sh
python3 relations.py counter
python3 relations.py counter --fault stale
python3 relations.py counter --fault spin 3 2
python3 relations.py counter --fault early 3 read
python3 relations.py counter --initial 7 -- -3 -1 read
python3 relations.py search
python3 relations.py client
```

输入整数表示 `add(k)`，`read` 表示读取。默认初值 10，默认序列 `3 2 read`。用 `--` 可以明确后面都是请求。先对照[两套状态机](./core/counters.py)的 `plain_step`、`split_step`，只看每行的两份状态。位置名表示接下来要做的事。再读 `match` 后的数字和两个列表。数字表示这次让 A 走了几步，两个列表分别是这一小段中 A、B 发出的读数。`rank` 是为正常实现选的秩。

在 `stale` 模式，尝试删掉最后一个 `read`。`violations` 中有些记录会消失，有些会保留。只看公开行为的 `direct` 和 `observe_split` 能否在这条缩短的序列上发现区别？再比较 `spin`。这次没有读数也能区分两边，重复的完整状态和确定的下一步给出了发散依据。

`early` 会跳过最后一条读取。两边在已走过的步骤中计数、进度和输出都匹配。若停在这里，A 到终点的路上还必须产生哪个事件？再只给一条 `read`，检查零步执行也需要核对终态的原因。

`search` 按长度枚举字母表 `3, 2, read` 上不超过 4 条请求的序列，只比较读数序列和结束方式。它不使用拟议的状态关系。找到一个见证就可以推翻等价。`None` 表示在这个有限范围内没找到。页面的逐步图直接读取 [results/simulation.json](./results/simulation.json)，`python3 relations.py check` 同时核对这份记录和工厂图的输入，`write` 会覆盖这两份记录。

### 根据上一次回答发出请求

`client` 用同一份 [`adaptive`](./relations.py) 分别驱动 A 和 B。第一次读到负数就加上它的相反数，否则连续加两次 1。各自的 `commands` 在调用期间逐步增加。先比较两个初值下的请求列表和读数，再看 B 处理 `add(9)` 时为什么要等 `ready` 才能接受下一次读取。

本例仍然禁止重入。若把等待合并结束的过程截在 `clear`，准许调用者立刻询问计数，原来只在 `ready` 下使用的读取公式还适用吗？第 9.6 节分析了这个接口变化。

### 多次创建与多个名字

```sh
python3 relations.py handles fffgf
python3 relations.py handles ffffg
python3 relations.py handles fffgf --alias
```

[三份工厂程序](./core/factories.py)使用第 7 章带形参标注的语法。`single` 每次创建时分配总数，`split` 分配基数和增量，`shared` 把增量移到工厂定义外。默认调用两次 `make 0`，加 `--alias` 则只调用一次并令 g 等于 f。程序把调用按顺序组成有序对，`fg` 对应 `(f 0, (g 0, ()))`。取出这两个返回值相加，就能对照第 3 章的原题。第 6 章的 `types_lab.py factory` 另用无标注语法研究多态引用。

`replies` 列出每次调用实际交给客户端的整数，`cells` 按分配顺序列出内部存储。两次创建时，`split` 的顺序为 `b_f, d_f, b_g, d_g`，`shared` 依次为 `d, b_f, b_g`。给命令传入任意一串 f 和 g 可以改变次序。为便于逐步检查，命令最多接收 32 次。解释器用 `observe` 核对每一步的类型。[图中的状态](./results/factories.json)由同一程序从空存储分别执行各个调用前缀得到。

试试从一段三列 `replies` 都相同的记录出发，只在末尾增加一次调用，让其中一列出现差异。先不看 `cells`，解释客户端如何察觉差异，再把第一次失去状态关系的位置与第一次答错的位置标出来。若允许不断创建新实例，你的观察靠的是某次创建的先后，还是名字之间的别名关系？

### 独立扩展一次带返回值的更新

在自己的副本里加入请求 `take`。它交出调用前的计数，返回时计数归零。对调用者而言仍是一次操作。要求 B 分开更新两个位置，不能把全部工作压成一个内部步，读取旧值也不能依赖 A 的状态。

先决定这次请求在哪一步发出读数，哪些中间状态还不允许接收新请求。画出一个有非零增量的例子，再改两套转换、独立观察器、匹配和搜索。让同一份输入既能在两台机器上各跑一次，也能检查局部关系。保留一条覆盖连续两次 `take` 的轨迹，再选一条含负增量的轨迹。

提交给自己复查的材料应能分开回答三件事。什么关系保证每次读数相同？哪些零步匹配需要严格下降？若刻意漏掉一次更新，区分两边的最短请求是什么？注明搜索的字母表和长度界，并说明你对任意长度的证明还依赖哪些接口假设。

### 结课问题　共享一个位置能否保留两个独立计数

固定一个只创建两只计数器的接口。一次创建同时返回一对 `Int → Int` 的函数，调用其中任何一个，就对相应计数加一并返回新值。两项都从零开始。调用者可以取出任何一项、复制它、传给别的函数、根据回答选择下一项。禁止观察地址、调用时间和内部步骤，更新途中不回调。

参考实现分配两格整数。另一份实现只允许分配一格，内容类型是 `Int × Int`。在第 7 章带标注的语法里，设计第二份实现，或给出做不到的理由。可以用 [`core.typed_steps.observe`](./core/typed_steps.py) 运行闭程序。先确定两边哪些东西应该配对。回看第 9.7 节“交替调用怎样保持每一行的关系”。那里用两只计数器的私有位置不相交，证明更新其中一只时另一只保持原值。现在还能沿用这一步吗？

给出一个让相邻两次调用作用在不同计数上的客户端，再换成两个名字取自同一个分量的客户端。若主张两份实现等价，说明为什么结论不依赖某一条预先写好的调用顺序。若主张存在差异，指出第一个可以被客户端看到的不同。最后考虑允许在读取有序对和写回之间重入一次更新，原来的哪一项论证需要重做？
