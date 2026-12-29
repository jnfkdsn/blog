---
title: 基于 MLIR 的编译器构造与演进
description: 实验 1。从有类型和声明编号的绑定树开始，自行生成分支与合流，让 C 宿主反复调用同一份代码，核对返回值和外部事件。
outline: [2, 3]
---

# 基于 MLIR 的编译器构造与演进

这门实验课从一个能读源文件的前端开始。你负责中间的一整段工作，决定程序在 MLIR 里长什么样，哪些事实保留到下一步，何时允许改写。另一端有个独立的 C 程序，会把不同的实参交给你编译出的同一个函数。

前两项交付能正常返回的程序。实验 3–5 在同一套编译器里引入失败，直到能够证明某些检查可以省去。实验 6–8 继续编译同一个标量函数，研究循环中的读写怎样限制张量化。最后比较调度前后的实际执行，再让一份新需求检验旧设计。

- **[实验 1　从绑定树到第一次原生调用](#first)**　读完 [MLIR 第 1–8 章](https://jnfkdsn.github.io/blog/book/courses/mlir/representation/from-tree.html)就可以开始。自己实现生成器，练习名字绑定、控制流和 SSA 值的合流。
- **[实验 2　条件赋值的识别与改写](./02-rewriting.md)**　读到[模式与改写](https://jnfkdsn.github.io/blog/book/courses/mlir/rewriting/pattern.html)后可以单独做这一项。包里另给六份分支 IR。最后把自己写的 Pass 接到实验 1 的输出上。
- **[实验 3　用方言表达受检加法与失败](./03-dialect.md)**　定义操作，注册并读回自己的模块，检验一个没有使用者的结果。
- **[实验 4　跨函数传播失败与 CPU 交付](./04-calls.md)**　先交付单函数，再让失败跨过真实调用，最后验证转换的合法性。
- **[实验 5　范围分析与溢出检查消除](./05-analysis.md)**　把合流或调用得到的事实用于一处真实改写，重编译新版本。
- **[实验 6　顺序循环、共享视图与首次失败](./06-views.md)**　对照共享存储的逐轮变化，保留失败前的写入与事件。
- **[实验 7　从顺序循环识别张量计算](./07-recognition.md)**　推导读写依赖，区分编译时能证明的条件和调用时才知道的事实。
- **[实验 8　缓冲化与运行时路径选择](./08-dispatch.md)**　编译出一份目标文件，核对不同实参下实际选择的实现。
- **[实验 9　循环调度、余块与性能对照](./09-schedule.md)**　改变自己生成的循环，核对主循环、余块、回退和入口代价。
- **[实验 10　语言扩展与编译器回归](./10-evolution.md)**　交付一项旧版不能处理的新需求，重放原有程序和优化。

[工程评审示范](../REVIEW.md)可以单独运行。跟着同一份源程序，查清一次改写怎样影响到后面的代码，再回头判断自己的实验结果能证明什么。

**标量路线**完成实验 1–5 后可以直接进入实验 10。**数组路线**继续完成实验 6–9，再进入实验 10。已经具备一部分实现，也可以从对应的手册接手。请保留最早的编译命令和测试。引入失败出口以后，原来总能正常返回的程序也要能通过新入口交付。

[下载基于 MLIR 的编译器构造与演进 · 实验 1–10 的起步包](https://jnfkdsn.github.io/blog/examples/labs/mlir-workshop.zip)

十项共用这个包。跟着[随书工程](https://jnfkdsn.github.io/blog/book/labs/#mlir)走可以对读已完成的实现。这里单独提供前端、空工具、输入和调用者。只拿这个包就能开工。

<a id="first"></a>

## 实验 1　从绑定树到第一次原生调用

### 局部声明和赋值写到了哪里

假设你正在排查一份错误报告。两个程序都进入了真分支，外部函数都收到一次 7。编译器让两个程序最后都返回了 7。只凭这两条调用记录，还不能判断哪个程序算错了。

```text
fn shadow(c: bool, x: i32) -> i32 {
    if c {
        var x: i32 = 7
        outside(x)
    }
    return x
}

fn update(c: bool, x: i32) -> i32 {
    if c {
        x = 7
        outside(x)
    }
    return x
}
```

两份源文件各有一个函数。`outside` 会记录实参并原样返回。`shadow` 在分支里声明了一个新变量，`update` 给已有的形参赋值。进入分支前令 `x = 10`。先想一想，在 `outside(x)` 和 `return x` 两处，名字 `x` 分别指谁。

前端把形参 `c` 和 `x` 绑定到声明 0 和 1。`shadow` 里的局部变量另有编号 2。图中把两次执行并排放在一起。先改 `x`，再关闭分支。

<!-- figure: BindingWalk -->

留意 `update`。第一次读到的 10 和后来写入的 7 都属于声明 1。**声明编号回答“读哪个变量”。要知道读到哪个值，还要看控制流怎样到达这次读取。** 在 `shadow` 中，即使外层变量在真分支里一度无法用名字访问，函数退出分支后仍然需要它的值。

### 真正交给生成器的输入

从解压后含 `examples` 的目录进入工程。以下命令都在 `examples/mlir/workshop` 中运行。

```sh
cd examples/mlir/workshop
python3 check.py --source
python3 check.py --tree --case shadow
python3 check.py --tree --case update
```

第一条 Python 命令在原前端的树解释器里运行。其余两条打印同一批输入的绑定结果。打开[完整的 update 树](../cases/update.json)，从 `functions[0].body` 进入 `if`，只取三个位置来读。

| 在树中寻找 | shadow | update |
| --- | --- | --- |
| 真分支第一条 `write` 的目标 | 2 | 1 |
| `discard` 中 `outside` 的实参 `read` | 2 | 1 |
| 函数末尾 `return` 的实参 `read` | 1 | 1 |

`write` 统一表示初始化与赋值。前端已经消除了拼写的歧义。看见 `discard`，丢弃的是表达式算出的整数。外部调用仍须在执行到这条语句时发生一次。

**现在决定你的合流方式。** 假设两条路径都到达同一个 `return`，在那里你怎样取出声明 1 当前的值？若选用[块参数](https://jnfkdsn.github.io/blog/book/courses/mlir/representation/values-ssa.html)，逐条检查进入该块的边。若选用[区域结果](https://jnfkdsn.github.io/blog/book/courses/mlir/representation/region-results.html)，分别找出两条路径在区域出口交出的值。也可以保留可寻址的存储，说明哪个位置代表哪个声明，以及读写发生的次序。MLIR 的验证器能发现许多不合法的使用。把同样具有 `i32` 类型的两个值弄反，它通常无从得知。

### 自己生成一个可链接的模块

只需接收一个 `(bool, i32) -> i32` 函数。支持布尔和有符号整数常量、读取、局部声明、赋值、`<`、`>`、嵌套条件、可省略的 `else` 和外部调用。表达式从左到右求值。函数末尾返回一次。完整的[树字段、暂未支持的输入和诊断](../README.md)随包提供。

把个人副本放在包外。下面的目录名供第一次创建使用，已有项目可以直接接入。

```sh
mkdir "$HOME/my-mlir" && cp starter/*.* "$HOME/my-mlir/"
python3 check.py --stage emit --case shadow -- python3 "$HOME/my-mlir/main.py"
```

第一次会停在 `emit 尚未实现`。打开运行目录中的 `shadow/emit/request.json`。其中的 `input` 指向你刚才读过的树。现在填写自己副本的 `emit`，或用你自己的命令替换 `--` 后面的部分。每次成功交出一份可由标准工具继续降低的 MLIR 模块。

| 交接处 | 约定 |
| --- | --- |
| 模块导出 | `@ws_value(i32, i32) -> i32`，第一个参数以 0 和 1 表示假与真，第二个是源程序的整数参数 |
| 外部调用 | 需要时声明 `func.func private @outside(i32) -> i32`，由宿主一侧链接实现 |
| 内部表示 | 函数名、内部签名、表示选择由你决定。若内部条件使用 `i1`，要处理好和入口编码的关系 |
| 独立调用 | [调用者](../host/caller.c)在同一进程中逐次重置事件日志，核对每次返回的整数和按顺序收到的全部实参 |

先拿给定的 `cap` 分支模块试通 LLVM/MLIR 20.1.8 的工具链。它与上面两个程序计算的内容不同。然后重试自己的生成器。

```sh
python3 check.py --baseline --case cap
python3 check.py --stage emit --case shadow -- python3 "$HOME/my-mlir/main.py"
python3 check.py --stage emit --case update -- python3 "$HOME/my-mlir/main.py"
```

编译请求只带程序。检查器在拿到模块后才通过独立宿主传入多组运行参数。到 `shadow/before/` 对读 `program.mlir`、`llvm.mlir` 和 `program.ll`。在自己生成的第一份 IR 中，指出真分支的外部调用和最后的返回分别使用哪一个值。沿转换结果找出这次调用在什么条件下执行。

### 从一次错算定位第一次分歧

若现场显示 `shadow(true, 10)` 返回了 7，先查绑定树，再查最靠近生成器的 IR。

- 树中 `return` 读 1，生成的返回却直接取了分支内声明 2 的值。回到你生成分支出口的地方，检查当时保留下来的声明和当前值。
- 真分支返回正确，假分支却多出一次调用。用 `--at 0 10` 缩小输入，沿控制流找出第一次执行到 `outside` 的位置。只看最终整数会错过这个错误。
- 两个文件都正确，换成 [names](../cases/names.toy) 却错了。`var x: i32 = x` 里，右侧读取发生在这个新名字可用之前。找出这个 `write` 两端的编号，再检查另一个变量 `y` 经过内外两层分支后留下的值。

最后去掉 `--case`，运行整组。里面还包括 [order](../cases/order.toy)。它用一次比较的两个操作数检查调用次序，并把结果带到下一处分支。另两条命令应分别给出 `invalid` 和 `unsupported`。前者在不执行的分支里也有类型错误，后者是当前生成器还不用处理的合法加法。

```sh
python3 check.py --stage emit -- python3 "$HOME/my-mlir/main.py"
python3 check.py --source --case illtyped
python3 check.py --source --case later
```

### 独立交付

交出自己的生成命令和一次可重放的调用。再写一个没在包里见过的 `.toy` 文件，让一种看似合理的合流方式失败。保留一组能暴露问题的输入，以及一组会让问题暂时消失的输入。用 `--input 文件名` 代替 `--case` 接到同一位调用者上。说明两次观察的差别，以及你的设计怎样处理这类程序。

若沿用第 8 章的生成器，注明复用了哪些部件，另选一处亲自改变生成策略并证明它仍能交付。接下来的[实验 2](./02-rewriting.md)会从一个恰好适合优化的分支开始。请保留这一版未优化的生成结果。
