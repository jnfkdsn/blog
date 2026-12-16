# 编程语言与程序语义

前两章用纯表达式和函数。第 3–4 章从可变存储与程序效果开始，另有两种带存储的实现。第 5–7 章把静态类型检查、类型推断和小步执行放在一起对照。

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
| 共享位置的反例 | `python3 types_lab.py refs` | 关闭值限制后，哪一次写入与哪一次读取不再共享类型变量 |
| 共享与重新分配 | `python3 types_lab.py factory` | 两格与一格，比较推断和实际求值 |
| 一步归约的前后 | `python3 types_lab.py beta` 和 `python3 types_lab.py heap` | 每步都打印剩余表达式、整体类型和各格的“位置、内容、内容类型” |

### 从一个新输入读懂实现

设 f 要求一个 `Int → Int` 的函数。先预测 f 能否接收无标注的恒等函数，再把恒等函数放到调用的左侧试试。以下代码可在该目录的 Python 交互环境中运行。

```python
from core.terms import app, fun, var
from core.typing_rules import INT, TypingError, arrow, lam, pretty, synth
from core.inference import Infer

ident = fun("x", var("x"))
f = lam("g", arrow(INT, INT), app(var("g"), 8))
print(pretty(synth(app(f, ident))))
left = app(ident, 8)
try:
    print(pretty(synth(left)))
except TypingError as error:
    print(error)
w = Infer()
print(pretty(w.infer(left)), w.log)
```

[双向检查器](./core/typing_rules.py)从调用左边综合类型，再按箭头输入检查右边。`lam` 带形参标注，`fun` 不带。[推断器](./core/inference.py)在无标注语法上解约束，只接收 `fun`，每个闭输入新建一份 `Infer`。它可以为左侧的 `ident` 找到类型。日志中的变量名字取决于遍历顺序，比较两次推断时要核对哪些地方必须使用同一个变量。

第 6 章的 `bind` 保留 `let` 节点以供泛化。`core.terms.let` 会立刻把它展开成函数应用。`erase_let` 只用于把 `refs` 与 `factory` 这样的共有片段交给第 4 章解释器。推断器默认采用保守值限制，`restrict=False` 用于纯语言或故意放过错误的对照。两套解释器并不处理第 5 章的积类型和类型标注。为运行工厂，它们也接受 `core.effects.UNIT` 作为单位值字面量。

### 在归约时检查不变量

[小步实现](./core/typed_steps.py)只执行带标注的函数、基本运算、条件、有序对与单态引用等第 7 章片段。源程序闭合，从空存储开始。使用 `lam`，不含 `fun`、表达式标注、一般递归构造或异常。第 7 章末的显式递归部分在纸上推导。有环引用的两步循环可以直接运行，见 [test_cycle_after_initialization](./tests/test_types.py)。

让两个未通过检查的调用各走一步。它们只相差一次加法。剩下的项里，哪一个是值，哪一个已经卡住？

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

### 自己扩展一种可能缺值的类型

在本地副本里给第 7 章的纯语言增加 `Option A`。`none[A]` 明确指出所缺的类型，`some(e)` 先计算 e。`match e with none → q | some x → p` 先算 e，只执行选中的分支。x 只绑定在 p 中。暂不涉及第 6 章的泛化和第 7 章的存储。

先写出值的语法、类型规则、求值上下文和局部动作，再扩展 `synth`、`value`、`replace_closed` 和 `step`。用同一个 `observe` 检查每一步。自己构造一对输入，让外层也有同名的 x，且两个分支应读到不同绑定。再给出一个只在未被执行的分支中有类型错误的程序。

留下三份材料。第一份是两条成功轨迹和失败输入最早无法满足的前提。第二份说明典范形式、代换引理和保持证明各自多了什么情形。第三份在本地刻意写错一个绑定范围，给出能分辨两种实现的最小输入。若两份实现每一步的类型都正确，却返回不同的整数，记录哪种观察能区分它们。
