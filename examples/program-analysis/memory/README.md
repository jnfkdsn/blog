# 程序分析实验 · 指针、别名与内存依赖

[课程导读](https://jnfkdsn.github.io/blog/book/courses/program-analysis/) · [从存储位置读起](https://jnfkdsn.github.io/blog/book/courses/program-analysis/locations/objects.html) · [整包下载入口](https://jnfkdsn.github.io/blog/book/labs/#program-analysis)

下载完整的程序分析实验包，进入 `examples/program-analysis/memory`。保留同包的 `traditional` 和 `program-analysis` 目录。主实验只用 Python 3.9 及以上标准库。在本目录运行

```sh
python3 lab.py pointers
python3 lab.py census
python3 lab.py reordered
python3 lab.py heaps
python3 lab.py memory
python3 gather.py
python3 -m unittest test_memory
```

若只想先看一个优化，先运行 `python3 gather.py`，在输出中找到 `same` 和 `partial`。取旧索引 0、新值 1，两处的视图都有交集。预测哪一次能沿用旧索引，再回到第一组查“相交”指的是哪两段字节。

## 指向关系与查询精度 · 第 21–23 章

[cells.py](./cells.py) 是单槽指针语言。三元组依次为操作、目的、来源。`read x p` 表示 `x = *p`，`write p y` 表示 `*p = y`。`new` 产生新的对象，以 `@S#1`、`@S#2` 区分身份，收集时按分配点合并。具体运行到未初始化读取就停。`empty`、`pending` 只用来按指定次序输入约束。

打开[传播和合一记录](./results/pointers.txt)。先跟踪 `late`。在知道 q 的目标之前，谁已经出队？对照 [inclusion.py](./inclusion.py) 中的 `edge` 与 `add`。关掉旧目标补传的 `no replay` 故意保留错误。再看 `cycle` 中压缩的是哪两行，为何 s 和 t 仍须区分。最后在 `fork` 比较两个 `*p vs *q` 回答。从指向集到读写查询的接口在 [regions.py](./regions.py)。

[unify.py](./unify.py) 实现数据指针片段的条件合一。比较 `empty` 和 `pending`，找出谁在等待、哪条约束唤醒等待项。`eager` 改为立即合并，是观察精度损失的对照。加入 `self` 后，可沿 `child` 回到同一个代表，`parent` 仍须形成森林。

[census 的记录](./results/census.txt)按每程序六对查询计数。[lab.py](./lab.py) 检查 6,400 个短程序中的具体观察、全扫描、两种队列和合一结果。枚举不覆盖任意堆、任意循环或外部调用。[reordered](./results/reordered.txt) 固定具体程序，逆序输入合一约束。比较的仍是同一批 38,400 个问题。有 608 个程序的展开表出现差异。一个程序中可能有多项查询受影响。具体执行提前结束的样例也保留了整个语法的分析。可选运行 `python3 timing.py`。先用 `instance` 推导 shared 的事实数随 n 如何增长，再看[本机记录](./results/timing.txt)。建表与查询分别计时，中位数不设验收门槛。`find` 等内部计数止于核心求解，建表时间还包含查询索引准备。

### 换序与无条件闭包

运行 `python3 order_study.py`。先读[独立参照实现](order_study.py)的 `closure` 和 `supplied`，再看[全排列记录](results/order.txt)。`completed` 只按原程序求值一次，`permutations` 改变约束提交顺序，重复语句也按位置计数。`observed` 读取全部初始节点的分组，忽略根编号。较长样例固定种子，允许新分配和自指，用具体解释器筛去会提前停止的下一条语句。还检查等待项的登记与唤醒总数是否相等。参考算法反复扫描所有边对，仅适合小图。证明见[条件合一的次序](https://jnfkdsn.github.io/blog/book/courses/program-analysis/unification/order.html)。

## 堆、逃逸与流敏感分析 · 第 24 章

在 [heap.py](./heap.py) 中，`S!` 表示最近分配，`S*` 汇总更早的实例。该文件只比较直线片段。把第二次分配前后的变量和字段分别列出来，检查指向旧对象的名字是否还找得到它。对照[记录](./results/heaps.txt)中的 `publish inner` 和 `publish box`，哪一条引用边足以改变逃逸集合？`null` 是这里给新字段的初值，和单槽语言未初始化就停的约定分开。

在本目录运行 `python3 flow.py`。[这组实验](./flow.py)给每个具名单槽独立的一行，允许分支和循环，拒绝 `new`。`solve` 和 `explore` 各自会在入口把指令和后继保存为元组，若用一次性迭代器给两个入口传图，每次调用要提供一份新输入。先对照 `base` 三次处理 H 时 p 的目标，再看[记录](./results/flow.txt)最后两组。`bypass` 添加 A → B 旁路，`peeled` 从原图单独复制第一次循环体，两个改动分别以原图为起点。比较 `x` 的三个答案。`inclusion` 抹去程序点后求解，`flow` 在各点合并，`concrete` 以程序点和整份存储去重。最后一种只适合极小的有限状态图，没有设置循环轮数上限。`None` 表示尚无正常到达，空行表示该槽还没有已知指向。两者在入口有不同的作用。

## 版本查询与删除 · 第 25–26 章

[versions.py](./versions.py) 从教学编译器取得控制流、支配和支配边界，给一个节点一项操作的图建立内存版本。`p:J` 是 J 的合流，`d:W` 是 W 的定义。`clobbers` 走版本图，`dense` 逐条走控制流。对读，`forward` 尝试转发完整常数，`reuse` 查可用的前次读取。对写，`observer` 查第一个仍可能读到旧字节的节点和字节编号。

[查询记录](./results/memory.txt)开头用 `from_targets` 把第一组的两种分析接入同一张图。只给 `fork` 增删最后一条复制，检查反查时能否越过 W。这段前缀必须完整执行、q 指向 a 或 b，且 a、b 留给后缀作整数槽。后面让同一条 W 在分支 J 和循环 B 前分别生效。`same` 和 `partial` 的停止点相同，是否都能把 W 的整数原样交给读取？再看三种覆盖路径。观察包括所有读取结果和返回或失败时的存储。`execute` 解释固定地址的字节片段，分支用 0、1 选择后继，省略的初始字节为零。调用只提供效果供查询，带调用的真实执行见下一组。

输入的指令和范围可以是有限迭代器。需要多次使用的地方先保存为元组，尤其要在建立操作时保存读写效果。让不同的字节检查轮流消耗同一个迭代器，可能漏掉真实读取。跨调用要复用一份输入时，请保留可重复遍历的集合或序列。

[回归测试](./test_memory.py)用 `replace` 和 `skip` 分别实调替代读取与删写路径。`test_same_clobbers` 是候选写入集合相同仍不能复用的反例。另有逐字节区间对照、循环、空视图和自引用。

## 在真实的教学编译器里复用读数

[gather.toy](./gather.toy) 定义 put 和 gather。[gather.py](./gather.py) 对这份固定程序生成、修改和校验 SSA。用相同输入比较原程序、原优化器、盲目复用、按整视图分离和按实际首格分离的版本。记录状态、事件与两块底层存储。盲目复用是负例，不能作为编译选项。100 组输入中应有 6 次选错行、6 次漏报越界。另一个循环来自 [第 19 章](../placement/hoist.py)，验证外提后的实际加载次数和调用顺序。详见[输出](./results/gather.txt)。

试着只改一个条件。让某个调用只可能改到首元素的部分字节，或让写入发生前多一条失败边。动手前写出自己期望阻止的优化、仍能保留的优化和一条有区分力的输入。字节场景用 `Flow` 表示，教学语言的视图按完整 i32 元素索引。若改动 put 的实现，需要重新建立调用效果，不能继续套用脚本中的固定匹配。

## 选做 · LLVM 与 MLIR 对照

```sh
sh compare.sh llvm
sh compare.sh mlir
```

前者需要 `opt-14`。对[条件写入](../../traditional/comparisons/llvm/memory-join.ll)和[三种调用](./calls.ll)分别打印 MemorySSA 与 GVN 结果。[LLVM 记录](./results/llvm.txt)不运行违反 noalias 的调用。后者使用 `mlir-opt` 20.1.8。只改 [tensor.extract 的来源](./versions.mlir)，在[缓冲化结果](./results/buffers.mlir)中定位写入与读取的实际对象。这里观察编译器输出，不需要 GPU。
