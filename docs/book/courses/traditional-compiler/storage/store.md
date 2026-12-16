---
title: 翻译一次数组赋值
description: 下标和右侧都会调用函数。沿着语法树生成地址、读取和写入指令，再检查错误发生前究竟做了什么。
keywords: address、load、store、求值顺序
updated: 2026-12-16
pageClass: compact-tables
---

# 翻译一次数组赋值

```text
a[outside(i)] = outside(7)
```

在[第 5 章](../frontend/places.md#当找位置本身也会执行代码)，我们给这条赋值约定了求值顺序。先确定左侧位置，检查下标，成功之后再算右边，最后写入。今天要让翻译器做到这一点。

先把能观察到的差别写出来。`outside` 记下传入的数，原样返回。给 a 两个元素 `[3, 11]`。若 i 为 1，宿主应当依次收到 1 和 7，数组变成 `[3, 7]`。若 i 为 3，宿主只应收到 3，随后程序以越界错误停止，两个元素都不变。

这两次运行排除了两种很容易写出的译法。先求等号右边，会把第一次的调用顺序颠倒。先算出下标却把检查推迟到写入那一刻，会在第二次多记一个 7。**一次赋值要分成寻找位置、取得新值、修改存储三个时刻。** 中间任何一步的失败都可能让它们的先后次序变得可见。

## 找到数组元素的位置后，还要读出它的值吗 {#语法树上还看不出一个下标要不要读}

把这句放回[完整的函数](../../../../../examples/traditional/programs/views.toy)。

```text
fn put(a: [i32], i: i32) -> i32 {
    a[outside(i)] = outside(7)
    return a[i]
}
```

两处方括号里面都是表达式。[递归下降分析器](../../../../../examples/traditional/toycc/frontend/syntax.py)读完名字，看到 `[`，就读一个表达式，再要求一个 `]`，得到 `element(名字, 下标)`。因此 `a[i+1] * 2` 中的加法属于下标，乘法留给外面的表达式。现在读语句开头的名字，还要允许这种新形状。

```text
赋值语句      → 名字 "=" 表达式
              | 元素 "=" 表达式
元素          → 名字 "[" 表达式 "]"
```

两处 `element` 都要检查名字是否指向 `[i32]` 视图，下标能否给出 `i32`。`a[true]` 在这里就被拒绝。`a[3]` 的类型没有错，能否访问还要看这次传进来的长度。

接下来，**父节点决定这个位置还需不需要读取**。赋值接收的位置能写一个 `i32`，于是左侧在求出位置时就停下来。`return` 需要一个 `i32` 值，才在位置外面再包一层 `load`。下面把[绑定后的树](../../../../../examples/traditional/results/views.txt)按层次展开，0 号声明对应 a，1 号声明对应 i。

```text
store
  addr                    寻找位置
    read 0                取到视图
    outside
      read 1
  outside                 准备新值
    const 7
return
  load                    读取位置里的数
    addr
      read 0
      read 1
```

这里有两种看上去都像“读”的动作。`read 0` 从本次调用的变量表取得视图，里面只有起点、长度和它所属的存储。`load` 才从数组取出一个元素。写入 7 以前完全没有必要读取原来的 11。

## 给执行器加上寻址、读取和写入指令 {#给执行器加三条指令}

[块执行器](../../../../../examples/traditional/toycc/ir/paths.py)里，每次调用仍有自己的局部表。让变量表里的一个位置也能保存“宿主数组和格号”这一对信息，就可以先找到位置，过几条指令才使用它。

| 指令 | 执行时的动作 |
|---|---|
| `addr p a i` | 检查 i 在 a 的视图内，把对应位置放入 p。失败时立即报告 `bounds` |
| `load t p` | 读取 p 指定的那一格，把整数放入 t |
| `store p t` | 把 t 的值写进 p 指定的那一格 |

这里把检查和寻址合成一条会失败的 `addr`。例如执行 `addr t1 v0 t0`，从 `v0` 取视图，从 `t0` 取下标，实际做的是

```python
if i < 0 or i >= view.length:
    return "bounds", events, path
values["t1"] = (view.cells, view.start + i)
```

`events` 保留失败前的调用，`path` 保留本次函数已经走过的块。下标 -1 必须在这里拦住。若直接把它交给 Python 列表，可能合法地读到末尾，或者跨到视图前面的格子。那是宿主语言的行为。

这台解释器让 Python 负责按格号访问列表，所以不需要真的乘四。若用[上篇的字节地址](./address.md#一步有多远)实现同一条指令，应当在检查通过后，按元素宽度把偏移换成字节。后面观察到的 LLVM 取地址指令本身并不替我们做这里的检查。

## 先求的实参能不能晚点再读

第 6 章[处理实参的循环](../control-flow/calls.md#求实参会改变当前块)只往列表里存了操作数。等执行到 `invoke` 时，执行器才根据这张列表去取数。假如第二个实参会修改变量，怎么保证第一个实参仍是原来的值？

让 `take(x, y)` 只交回第一个数。[两段小程序](../../../../../examples/traditional/programs/arguments.toy)都从 11 开始，求第二个实参时都要写入 7。

```text
take(x, replaceLocal(x))    // 给自己的形参 x 赋 7
take(a[0], write(a))        // 给收到的视图第 0 格写 7
```

先读[标量版本的指令](../../../../../examples/traditional/results/arguments.txt)。`v0` 是调用者的 x。

```text
invoke t0 replaceLocal v0
invoke t1 take v0 t0
```

`replaceLocal` 收到 11，在**自己的变量表**里执行 `set v0 7`。回来后，调用者的 `v0` 还是 11。这门语言没有把局部标量的位置传出去的办法，调用者可以一直用 `v0` 指认第一个实参。`take` 收到 11 和 7。

再读数组版本。这里调用者的 `v0` 保存视图。

```text
addr t0 v0 0
load t1 t0
invoke t2 write v0
invoke t3 take t1 t2
```

这次同样有两张变量表，恰好两张表里的视图能找到同一个元素。调用返回后，`t0` 仍指着那一格，里面已经是 7。把 `load` 移到 `write` 后面就会给 `take` 两个 7。现在 `t1` 在调用前就取出了 11，所以函数仍返回 11，宿主取回的数组却是 `[7]`。

这两种译法都遵守从左到右求值。区别在于保存一个操作数之后，**从它取到的数能否一直代表求第一个实参那一刻的值**。接下来换到赋值左边。那里恰恰需要把位置保留下来。

## 先求左侧位置，算完右侧再写入 {#让位置等到右边算完}

[生成控制流图](../control-flow/from-tree.md#条件里也能长出基本块)时，`calc` 给回一个能继续写指令的块和一个装着结果的操作数。求位置的 `address` 也采用这个约定，交回的操作数里装的是位置。

```python
def address(e, b):
    b, view = calc(e.args[0], b)
    b, index = calc(e.args[1], b)
    p = temp()
    emit(b, "addr", p, view, index)
    return b, p
```

现在读[翻译器](../../../../../examples/traditional/toycc/ir/lower.py)生成写入的三行。`args[0]` 是左边的 `addr` 子树，`args[1]` 是右边的表达式。

```python
b, p = address(args[0], b)
b, v = calc(args[1], b)
emit(b, "store", p, v)
```

把 `address` 添到[翻译器的分工表](../control-flow/calls.md#翻译一个函数要交接什么)里，它是 `sequence` 和 `calc` 都会用到的第四个函数。翻译赋值的 `sequence` 接过位置，留给 `store`。翻译读取的 `calc` 接过同一个形式的位置，多发一条 `load`，把得到的整数操作数交给外层。

翻译时三行都会执行，先写下的 `addr` 却能在**运行时**阻止后面的指令。和第 6 章的溢出一样，错误直接结束整次执行，图里只画正常继续的边。即使右侧调用函数或者中途经过几个基本块，`p` 也要一直保留到能发出 `store` 的地方。

运行 `python3 -m toycc programs/views.toy --cfg --entry put`，会看到一个基本块。先遮住注释，试着指出 i 为 3 时最后执行到哪一行。

```text
A:  call t0 v1       记录 i
    addr t1 v0 t0    检查，记住位置
    call t2 7        记录 7
    store t1 t2      此时才写
    addr t3 v0 v1    为返回式重新找位置
    load t4 t3
    ret t4
```

取 `a = 0:2`，即使宿主实际准备了四格，第二条指令也必须拒绝 3。下面是从[随文实验](../../../../../examples/traditional/README.md)目录运行的两次调用。

```sh
python3 -m toycc programs/views.toy --entry put --memory 3,11,9,5 --run 0:2 1
python3 -m toycc programs/views.toy --entry put --memory 3,11,9,5 --run 0:2 3
```

```text
put(0:2, 1)  result=7  calls=[1, 7]  memory=[3, 7, 9, 5]
put(0:2, 3)  result=bounds  calls=[3]  memory=[3, 11, 9, 5]
```

## 右边失败时，已经发生的写入怎么办

如果程序只有上面一句赋值，失败时数组恰好没有变化。现在让外层函数先完成一次写入，再在第二次赋值的右边调用 `put`。

```text
fn replace(a: [i32], i: i32, b: [i32]) -> i32 {
    a[0] = outside(4)
    a[outside(i)] = put(b, 0) + 1
    return a[0]
}
```

取 `a = 0:2`、`i = 1`。第一句先把第 0 号格改成 4。第二句的左侧找到第 1 号格，还没写入就要进入 `put`。让 b 从第 1 号格开始，长度先取 0，再取 2。

| b | 在 `put` 里面 | 回到 `replace` 后 |
|---|---|---|
| `1:0` | 先记录 0，检查失败 | 没有正常返回，外层加法和写入都不执行 |
| `1:2` | 先记录 0，再记录 7，写入第 1 号格，返回 7 | 把 7 加 1，向早已选好的第 1 号格写入 8 |

[实际输出](../../../../../examples/traditional/results/views.txt)保留了两个很容易漏掉的细节。

```text
replace(0:2, 1, 1:0)  result=bounds  calls=[4, 1, 0]  memory=[4, 11, 9, 5]
replace(0:2, 1, 1:2)  result=4  calls=[4, 1, 0, 7]  memory=[4, 8, 9, 5]
```

第一行，错误打断了外层表达式，已经写下的 4 没有撤销。第二行，内层和外层向同一格各写一次。只看返回值 4，甚至无从知道最后那个 8 有没有写进去。记住一个位置也不等于锁住那里的内容，右侧完全可以在此期间改写它。

## 怎样用共享存储检验译法 {#怎样让错误的译法暴露出来}

树解释器直接沿着左侧子树找位置，图执行器则依次读 `addr`、`load` 和 `store`。让两者运行同一份文件，要先解决测试程序自己可能引入的一处错误。不能让树先改完数组，再拿改过的数组去跑图。也不能把每个实参分别深拷贝一次，那样两个重叠窗口就被复制到了两块独立的存储上。

[执行入口](../../../../../examples/traditional/toycc/interpreter.py)每次把**整组实参和它们共同指向的数组一起复制**。这样两次执行互不影响，每一次内部又保留原有的别名关系。最后同时核对结果或错误、外部调用的次序与实参、宿主拿回的全部元素。

可以用 `python3 -m unittest -v tests.test_storage` 运行[对照测试](../../../../../examples/traditional/tests/test_storage.py)。其中有一组故意把 `put` 的第二、三条指令换位。下标为 3 时，两种译法都报越界，数组都没变。只有多出来的那次 `outside(7)` 会使比较失败。还有一组删掉 `fell` 里对相邻元素的写入，只有最后一项观察能抓住它。

再看 `put` 最后为返回式生成的两条指令。刚刚写入 7，为什么还要重新求一次地址，重新读一次？按语言的规则逐步翻译，自然会得到这两条指令。接下来换到一份真实的 LLVM IR，看看[第二次读取何时可以省掉](./loads.md)。
