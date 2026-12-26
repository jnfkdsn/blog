# 程序分析实验 · 稀疏传播与全局优化

[从 SSA 读起](https://jnfkdsn.github.io/blog/book/courses/program-analysis/sparse/locations.html) · [多层合流的独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/numbering/practice.html) · [实验中心与下载](https://jnfkdsn.github.io/blog/book/labs/#program-analysis)

下载整份程序分析实验包，解压后进入 `examples/program-analysis/sparse`。保留同包的 `program-analysis/abstract` 和 `examples/traditional` 目录。主实验使用 Python 3.9 及以上标准库。第一次可以直接运行

```sh
python3 lab.py propagate
```

[入口](lab.py)通过 [common.py](common.py) 读入 [标量程序](../../traditional/programs/scalar.toy) 和 [本专题的补充程序](cases.toy)。每次都从源文件开始，使用 [toycc](../../traditional/toycc/) 的前端、控制流构造、SSA 转换、验证器和解释器。下面几组变换分别在原图的副本上进行，只有最后的读取实验会先复用检查过的地址，再判断读出的值能否复用。

## 第 13–14 章　改变调度和改变方程

[第一份输出](results/propagate.txt)开头的六行用相同的条件传播规则，逐轮扫描、先进先出、后进先出依次处理同一批程序。`later` 那行的 15、10、14 是处理定义的次数。分支判定、排队和建图不计入这列。运行时会比较整份值表与可执行边集。`returns` 是解释器另跑出来的结果。找出 `later` 中哪个 φ 的最终答案和返回值回答了不同的问题。

在 [propagation.py](propagation.py) 里，`environments` 对应各块出口的整张表，`solve(conditional=False)` 对应每个名字的一格。两者都开通所有边。先检查每个定义在自己块出口的事实，再打开条件判断，看 `route` 中 `v1.1` 的变化。最后在 `simplify` 和输出的 `before`、`after` 之间核对条件、前驱与 φ。这个步骤会保留一部分结果已无用的计算，后面才研究删除。

```sh
python3 lab.py faults
```

第二次只观察分析器。[实验记录](results/faults.txt)中 `omit edge` 漏掉新边对已激活块中 φ 的通知，`omit value` 漏掉旧边实参改变对 φ 的通知。先看 `delayed` 的两次实际执行，再看 `later`。比较两种出队次序，查出哪次待处理的任务恰巧补救了错误。最后一段在 `complete pending branches` 处标出队空后的补边。故障模式不会把不可靠的答案写回原程序。

## 第 15 章　谓词、地址与内容

```sh
python3 lab.py guards
```

[谓词分析](predicates.py)只收紧指定的整数参数，复用 [区间运算](../abstract/domains.py)。[记录](results/guards.txt)里的 `gate` 和 `corner` 都有第二次比较。先在入边上查谁能带来 128，再判断为什么一份图保留了相应的外部调用。

`changed` 的两份视图可以分离，也可以共享。比较 `original`、`checked place` 和故意误用旧值的 `stale`。每一项依次列出返回或失败、调用日志、各视图背后的存储。观察器一次复制全组实参，保留它们之间的别名。块访问序列另存，改图后可以变化。

## 第 16 章　从调用和返回反查条件

```sh
python3 lab.py delete
```

[输出](results/delete.txt)的 `post`、`parent`、`controlled by` 分别表示有限正常退出路径上的后支配点、直接后支配点和直接控制这块的边。`marked` 中数字从 0 起，是块内普通指令的位置。φ 用左侧名字标识。`redirect` 是最终选定的捷径。[control.py](control.py) 会在必要时把不能跳过的条件分支也列为根再做标记。

`quiet`、`sound` 和 `risk` 的合流块都返回原参数。查看最后六行，留意另外两种可以被调用者发现的差异。`choose` 再加入活跃 φ。对照 `same` 与 `differ` 的 `ADCE` 和 `SCCP then ADCE` 两行，判断选择来路何时仍有用。对 `wait` 和 `useless`，图上有环就保留所有跳转。这里打印变换前后的图，`c=true` 的不终止由执行推导说明，不用超时替代证明。

## 第 17 章　同号、代表与实际替换

```sh
python3 lab.py gvn
```

[值编号器](numbering.py)有三个入口，[完整记录](results/gvn.txt)中可按函数名定位。

- `dag` 依次只在块内复用、允许支配代表、允许在合流处构造 φ。看 `share`、`siblings`、`partial` 第一次发生差异的位置。`wrong representative` 是刻意改坏的图触发的验证器诊断。
- `reads` 在复用已检查的地址之后，给全体存储分配一个版本。`unchanged` 与 `reread` 的最后一次读取都使用入口地址。核对它们分别得到了什么版本、实际有没有复用。`caller` 还会用 `invoke` 调用 `touch`。观察时传入 `program=ssas` 保留被调函数，比较共享和分离两种视图。
- `refine` 逐轮细分同块定义。`same add/copy/phi` 三列记录每对加法、复制和 φ 是否还在同一类。检查最后替换了哪些名字，再把 `n=3` 的执行与细化轮数分开读。

## 重跑与对照

```sh
python3 -m unittest -v test_sparse
```

[测试](test_sparse.py)会在同一批图上交叉检查不同求解方式，另用结构验证器和有限输入比较行为。主实验在 CPython 3.12.4 上生成。以下两条可选命令分别使用 MLIR 20.1.8 和 LLVM 14.0.0。未安装时可直接比较原文件与结果。

```sh
mlir-opt --sccp regions.mlir
opt-14 -passes=adce -S branches.ll -o -
```

[区域输入](regions.mlir) · [区域结果](results/regions.mlir) · [LLVM 分支输入](branches.ll) · [LLVM 分支结果](results/branches.ll)

最后的[独立实践](https://jnfkdsn.github.io/blog/book/courses/program-analysis/numbering/practice.html)需要对新的控制流图设计自己的复用规则。请另存工程副本，保留基线结果。现有测试只校验上述教学实现。
