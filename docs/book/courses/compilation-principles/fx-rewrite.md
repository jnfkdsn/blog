---
title: 在 PyTorch FX 中替换结果与清理死节点
description: 改动同一个减法的结果，分别让调用者取走差值、原始分数和最大值。沿使用表追到最后一个仍有用途的定义。
keywords: FX、torch.fx、图改写、替换使用、replace_all_uses_with、死代码消除、DCE、使用关系、分析失效、守卫
---

<script setup>
import RewriteUses from './RewriteUses.vue'
</script>

# 在 PyTorch FX 中替换结果与清理死节点

<span id="在-fx-图上替换结果与清理旧节点"></span>

先看[三份实际生成的程序](../../../../examples/compilation-principles/transform/results/fx_shift.txt)里的一个差别。第一份已经没有 `x + c`，第二份还有，第三份甚至有两次 `amax`。它们都匹配了上一节的模式，也都采用了同一条等式。

三份源程序只改了最后一行。这里用 `pair` 表示第二份。

```python
def pair(x, c):
    t = x + c
    m = t.amax(dim=1, keepdim=True)
    y = t - m
    return y, t        # 也试 return y 和 return y, m
```

[实验](../../../../examples/compilation-principles/transform/fx_shift.py)用 PyTorch 2.7.1 CPU 的 `symbolic_trace` 取得图。按定义顺序，六个节点依次为 `x, c, add, amax, sub, output`。前两个接收实参，最后一个保存返回结构。把中间三个记作 `t, m, y`。

## 编译前的证明与调用时的输入检查 {#准备程序时证明-调用时检查实参}

`prepare` 先执行 `symbolic_trace(fn)`，取得图以后才尝试改写，最后交给调用者一个 `run` 函数。这里要求源函数能安全地被 FX 跟踪。若换成[第 3 章按输入形状走不同分支的函数](./capture.md#当-python-要求一个真假值)，跟踪就可能在判断条件时失败，此时还没有 `run` 可以回退。若函数在跟踪时向外部列表追加了一条记录，之后检查实参也无法撤销这次写入。

给这一版程序固定形状 `x: (1, 2)`、`c: (2, 1)`。分数是 0 或 1，偏移是 $[-3,2]$ 中的整数。准备程序时，`result_shape` 先算出结果形状 `(2, 2)`，再用[区间判据](./prove-shift.md#把证明翻译成检查)确认单行等式成立。`match` 核对操作种类、参数和三条边，只接受手册列出的几个纯函数写法。

有个容易引起疑惑的细节。上一章 `plan` 在 `expose_t=True` 时会保留加法。这里 `pair` 也要返回 `t`，为什么还能通过检查？

上一章可选的短程序只会返回差值，没有生成 `t` 的代码。现在只为差值这一条路径申请替换，旧的加法可以继续为另一项返回服务。因此这里用 `allows_elision` 检查单独求差值的算术前提。能否删掉整张图里的加法，留到替换后再查。

调用 `run(x, c)` 时，若没有得到可用的改写版本，就执行原函数。若有，`fits` 还要检查实参是否落在上述约定内。两个实参都得是普通的 CPU FP32 张量，采用步长布局，没有维度名，且 `requires_grad=False`。

最后一条限制了等式的用途。我们只证明了返回值满足要求。若调用者还要对结果求导，删掉 `x + c` 可能让 `c` 不再参与求导。[第 18 章](./matrix-gradients.md#零梯度与没有收到梯度)会用这里的输入范围检验这件事。

当前实验会扫描输入来检查整数性和取值范围，代价可能超过省掉的计算。若约束可以从生产这些值的操作直接推出，就有机会省掉扫描。不能确认时，宿主走原函数，原来会因形状不兼容而失败的调用仍然会失败。

## 新定义为什么必须位于使用之前 {#把新定义放在旧使用之前}

`rewrite` 复制原来的图模块，在副本上动手。此时 `g` 是副本里的图，`x, c, t, m, y` 都是图节点。下面几行创建新计算，执行它们时没有拿到任何一批真实分数。

```python
with g.inserting_before(y):
    top = g.call_method("amax", (x,), {"dim": 1, "keepdim": True})
    result = g.call_function(operator.sub, (x, top))
    if shape != xs:
        view = g.call_method("expand", (result, *shape))
        result = g.call_method("clone", (view,))
```

`xs` 是 `x` 的形状，`shape` 是原加法的结果形状。在本例里，新减法只产生一行。`expand` 让两个逻辑行都能读到这一行。`clone` 把展开后的内容复制到新表，保留[调用者分别写入两行的能力](./prove-shift.md#加法在图上还有什么用途)。

插在旧减法之前有两个好处。新计算依赖的 `x` 已经定义，旧差值的所有使用者也都还在后面。接下来执行一次

```python
y.replace_all_uses_with(result)
```

这会把所有引用旧差值的地方改成引用新结果。比如 `return y, t` 变成 `return result, t`。减法本身还留在图里，仍然读着两个旧输入。

为什么新程序得用 `x` 和 `top` 算出 `result`？假如新建的是一个包着旧 `y` 的 `clone(y)`，那么新节点自己也在 `y.users` 里。无区别地替换所有使用，会把它改成 `clone(自己)`。这类插入应先记下原有使用者，只改动那些位置。这里新分支完全不读 `y`，可以安全地替换全部使用。

## 沿使用表删除不再需要的节点 {#沿着使用表反向清理}

切换下图的返回要求。先停在“替换出口”，观察谁还在读旧加法。再按减法、最大值、加法的次序检查。表中只列旧定义，新差值始终由刚才的新分支计算。

<RewriteUses />

这就是[实验源码](../../../../examples/compilation-principles/transform/fx_shift.py)里清理循环的全部判断。

```python
for old in (y, m, t):
    if not old.users:
        g.erase_node(old)
```

即使现在只返回新差值，刚接好出口时直接查 `t.users`，还会读到 `amax` 和 `sub`。删除 `sub` 后，`amax` 才失去最后一个使用者。再删 `amax`，`add` 的使用表才变空。先检查加法也可以，但得有办法在使用者消失时回来再查它。

还有一处容易看漏。返回 `y, m` 时，加法的使用表里从头到尾都没有 `output`。它最后仍然活着，因为 `output` 需要旧最大值。**判断一个值是否仍然有用，要沿依赖追到真正可见的结果。** 对这里的纯无环图，从返回项向上标记所有需要的定义，和反复删除无人使用的计算，会留下相同的必需计算。形式参数可以继续保留，以维持调用方式。

## 改图后的使用关系与分析失效

[第 2 章](./values.md)从 `Node.users` 查直接使用者。FX 修改参数和删除节点时会维护这张表。若我们提前做了 `old_users = tuple(t.users)`，得到的快照却不会跟着变。以后根据它决定是否还有外部读取，结论就可能过期。

连没改过定义的 `x` 也会受影响。它的形状仍是 `(1, 2)`，现在却多了求最大值和减法两个直接使用者。若原先推断加法是 `x` 的最后一次使用，现在根据旧结论提前复用底层空间，就可能破坏后面的读取。有关值本身的事实和有关使用位置的事实，需要分开判断。这个实验只在改写后重新读取使用关系，没有复用旧的生存期结论。

最后执行 `g.lint()` 检查图结构，再执行 `new.recompile()` 更新实际调用的 Python 代码。[FX 的图操作接口](https://docs.pytorch.org/docs/2.7/fx.html#torch.fx.Graph.lint)能帮我们发现定义顺序等结构错误。漏掉 `clone` 时，图照样可以通过结构检查。

[运行记录](../../../../examples/compilation-principles/transform/results/fx_shift.txt)中，给 `[[0, 1]]` 加上两行偏移 `[[2], [-3]]`，再将第一行差值的首项写成 9。第二行仍为 `[-1, 0]`，双输出中的原始分数也没变。只把偏移换成 $2^{24}$，运行路径转回 `original`，两行差值都变为零。这两次调用分别检验了返回后的写入和进入程序前的条件检查。

这里删除无人使用的操作，还暗中用了一条依据。已知形状合法，算术正常结束，这几个旧节点的计算本身不会给外界留下别的记录。[当一个操作可能报错、写入或产生可以独立修改的对象时](./sharing-results.md)，仅看数值的使用表就不够了。
