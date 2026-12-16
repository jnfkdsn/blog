---
description: 让函数、块和语句各自负责一段输入。用嵌套的花括号确定一条返回语句属于谁。
keywords: 递归下降分析、AST、抽象语法树
title: 用递归下降构造语法树
updated: 2026-12-16
pageClass: compact-tables
---

# 用递归下降构造语法树

`shadow` 的最后两行值得并排看一下。

```text
        outside(x)
    }
    return x
```

从记号流里抽掉空白，剩下 `id ( id ) } return id`。缩进已经没有了。为了把 `return` 放回正确的块，读到 `}` 的那一刻，程序得知道**这次结束的是哪一次尚未完成的分析**。

[预测表](./prediction.md)能把余下的符号记在栈上。写程序时还有一个现成的栈可以用。让每一种语法结构对应一个函数。读条件语句时调用一次读块的函数，块中又可以调用读语句的函数。每次调用结束，程序自然回到发出这次调用的那一行。这就是**递归下降**。

## 一次递归调用要读完多少记号 {#先给函数一个精确的约定}

解析器有一串记号和一个下标，`current` 永远指向**第一个尚未消费的记号**。调用 `block()` 时它应当指向左花括号。若调用成功，它会返回一个 `block` 节点，且 `current` 恰好停在与之配对的右花括号之后。

这个约定把两个容易混在一起的动作分开。`current.kind` 只是看，`take("{")` 才核对类别，取走当前记号并把下标向前移动。若类别不对，后者在原位置报错。

先写出块的文法。这里用引号标出源程序里的标点，用星号表示允许重复零次或多次。

```text
Block → "{" Stmt* "}"
```

暂时假定 `statement()` 能完整读一条语句，下面就是正常路径的全部逻辑。

```python
def block(self):
    start = self.take("{").start
    items = []
    while self.current.kind != "}":
        items.append(self.statement())
    self.take("}")
    return self.finish("block", start, *items)
```

`finish` 用起点和最近一次取走的记号的终点组成范围。孩子是按源码顺序排好的语句。空块 `{}` 一次循环也不进入，两个括号仍然都要消费。遇到文件结束或嵌套错误时还要照顾其他情况，稍后单独讨论[失败路径](./diagnostics.md)。

## 提取左公因子，区分赋值和调用 {#先分清一句话的开头}

先看只含标量的这部分语句。文法中的方括号包围可选的部分。`Expr` 暂且交给另一个函数，约定它读完一整个表达式，停在不能再接入这个表达式的第一个记号上。

```text
Stmt → var id ":" Type "=" Expr
     | id "=" Expr
     | id "(" Arguments ")"
     | if Expr Block [else Block]
     | while Expr Block
     | return Expr
     | break
     | continue
Type → i32 | bool
```

读到 `var` 可以直接进入声明分支。要读的依次是名字、冒号、类型、等号和初值。读到 `id` 时有两种可能。`x = 7` 是赋值，`outside(x)` 是一次丢掉返回值的调用。按刚才的写法，预测表的同一格里会挤进两条规则。

可以先收下它们的共同前缀，把决定延迟一步。

```text
Stmt      → id AfterName | …
AfterName → "=" Expr | "(" Arguments ")"
```

这一步叫**提取左公因子**。读过名字再看下一个记号，两个候选就分开了。实际代码甚至不必为 `AfterName` 建一个节点。下面省去第 8 章[名字后接方括号](../storage/store.md)的分支。

```python
if k == "id":
    name = self.leaf("id")
    if self.current.kind == "=":
        self.take("=")
        return self.finish("assign", start, name, self.expr())
    if self.current.kind == "(":
        return self.finish("discard", start, self.call(name))
    self.fail("语句开头的名字后需要 = 或 (")
```

`leaf` 保存记号的拼写和范围。调用分支把这个名字交给 `call` 作为被调用者。`call` 既能在这里出现，也能出现在 `return outside(x)` 里面。两处都生成同样的调用节点。单独作为一条语句时，再在外面包一个 `discard`，表明程序仍要执行调用，只是不用它交回的值。

## 嵌套语句怎样回到外层块 {#递归在哪里发生}

条件和循环都先读表达式，再进块。条件语句还要在第一个块结束时看一眼有没有 `else`。

```python
if k in ("if", "while"):
    self.take(k)
    parts = [self.expr(), self.block()]
    if k == "if" and self.current.kind == "else":
        self.take("else")
        parts.append(self.block())
    return self.finish(k, start, *parts)
```

把程序停在 `shadow` 的内层块刚读完 `outside(x)` 时。此时真实的函数调用关系从外到内是

```text
file()                 等整个函数体
  block()              等 if 语句
    statement()        等 if 的第一个块
      block()          current 指向第 5 行的 }
```

最里面的 `block` 消费右括号，带着局部声明和调用返回。上一层 `statement` 看见 `return`，知道没有 `else`，**不取走它**，只把刚建好的 `if` 交出去。等外层 `block` 的循环再次检查输入时，眼前仍是这个 `return`。于是它成了外层的下一条语句。

如果把 `return x` 移到右花括号前，最里面的循环会多执行一次，整棵返回子树也就搬进了内层。此时条件为假会怎样，是后续检查必须回答的问题。仅就语法而言，两份程序都有完整的树。

强制要求两臂使用花括号还有一个结果。读到 `else` 时，可以按配对的块确定它属于哪个条件。不带花括号的语言要额外决定 `if a if b f() else g()` 中的 `else` 归谁。

## 函数头、形参和实参

剩下的结构也可以沿着文法读出来。这里 `File` 接受零项或多项定义或外部声明。外部声明只写签名，定义还要跟一个块。

```text
File      → (Definition | External)*
Definition → fn id "(" Params ")" "->" Type Block
External  → extern fn id "(" Params ")" "->" Type
Params    → [Param ("," Param)*]
Param     → id ":" Type
Arguments → [Expr ("," Expr)*]
```

例如 `extern fn outside(v: i32) -> i32` 只说明如何调用，`fn shadow(c: bool, x: i32) -> i32 { … }` 给出了实现。实验的宿主已经预先提供了 `outside`，所以示例文件可以省略它的声明。

两个列表的元素含义截然不同，分隔它们的标点却完全一致。可以把“怎样读一个元素”当作参数传进去。

```python
def parens(self, item):
    self.take("(")
    items = []
    if self.current.kind != ")":
        items.append(item())
        while self.current.kind == ",":
            self.take(",")
            items.append(item())
    self.take(")")
    return items
```

读形参时传 `self.parameter`，读实参时传 `self.expr`。第一次检查右括号允许整个列表为空。逗号之后则一定要再读一个元素。这正是[预测表中两条不同的选择](./prediction.md#一张可以直接执行的表)。与前面小文法相比，实参已经可以是表达式，`f(g(x), h())` 中每次进入 `parens` 都有自己的一份 `items`。

## 在语法树上核对语句的归属 {#看一棵从文本生成的树}

在[实验目录](../../../../../examples/traditional/README.md)运行

```bash
python3 -m toycc programs/shadow.toy --ast
```

从[实际输出](../../../../../examples/traditional/results/shadow.txt)的函数体开始读。节点旁的两个数是[字符范围](./tokens.md)，起点包含在内，终点留给后面。

```text
block [34,109)
  if [40,94)
    id c [43,44)
    block [45,94)
      var [55,69)
        id x [59,60)
        i32 [62,65)
        num 7 [68,69)
      discard [78,88)
        call [78,88)
          id outside [78,85)
          id x [86,87)
  return [99,107)
    id x [106,107)
```

记号流里的冒号和等号在树上找不到了。`var` 节点的三个孩子分别占着名字、声明类型和初值的位置，已经把原来靠标点表达的关系保存下来。`discard` 与 `call` 可以共享一段原文。反过来，`return` 的范围从 99 开始，已经越过内层块的终点 94。

[解析器源码](../../../../../examples/traditional/toycc/frontend/syntax.py)中所有正常返回都遵守同一个约定。输入前进多远，要看这次调用负责多大的结构。`block` 有花括号指明边界，`parens` 有圆括号。读到 `x - 3 * 2` 时，减号的右边到底应该读到 3 还是 2？这就是留给 [expr 函数](./binding-power.md)的工作。
