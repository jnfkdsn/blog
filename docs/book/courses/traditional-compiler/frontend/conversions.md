---
description: 先在 C 的返回值中找出一次隐式转换，再看 C++ 的两个候选为什么不能靠总分决胜。
keywords: 重载决议、转换序列、整数提升
title: 转换与重载怎样一起决定调用
updated: 2026-12-16
pageClass: compact-tables
---

# 转换与重载怎样一起决定调用

读到 `x + true` 时，若 x 是 `i32`，小语言的加法检查会在右边停下来。但有些语言允许编译器自动补入转换。此时通过检查的树上可能多出一层源码中从未写出的操作。若一个名字又对应多个函数，愿意补哪些转换还会决定调用哪一个函数。

## C 里的布尔转换和整数返回值 {#在返回之前多做的一步}

```c
#include <stdbool.h>
int main(void) {
    int x = 1;
    bool b = x + true;
    return b ? 0 : 1;
}
```

C11 的 `true` 则展开为整数常量 1，先得到整数 2，转成 `_Bool` 时非零值变为 1。C11 的 `if` 也允许标量条件，`x > 0` 这个比较表达式本身具有 `int` 类型。具体规则见 [C11 草案 6.3.1.2、6.5.8 和 7.18](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf)。

中间表示还有自己的类型。把 `int compare(int y) { return y > 10; }` 交给 Clang 14，在 x86-64 上用 `-std=c11 -O0 -S -emit-llvm` 编译[对照程序](../../../../../examples/traditional/comparisons/clang/condition.c)，末尾是

```llvm
%4 = icmp sgt i32 %3, 10
%5 = zext i1 %4 to i32
ret i32 %5
```

比较指令产生一位结果，返回前在高位补零，得到调用者需要的 32 位整数。读到内部的 `i1` 时，要沿着它的使用处继续读，才能知道源语言的约定怎样得到满足。


这两段 C 程序有两种相反的方向。把整数存入布尔对象，要判断是否为零。把比较结果交给需要整数的调用者，可以把一位的 0 或 1 补成更宽的整数。直接截下最低位不能代替非零判断，整数 2 就能区分两种做法。

## C++ 怎样筛选可行的重载候选 {#一个名字对应两份签名}

下面换到 C++17。为看清规则，只取普通的非模板重载和内建算术类型。[对照文件](../../../../../examples/traditional/comparisons/clang/overload.cpp)让两个函数返回不同的数字。

```cpp
constexpr int pick(short, double) { return 1; }
constexpr int pick(int, short)    { return 2; }

constexpr short s = 1;
```

先看 `pick(s, 1.0)`。第一份签名的两个形参恰好都是所需类型。第二份也能调用，代价是把 `short` 提升为 `int`，再把 `double` 转成 `short`。第一份在每个位置都占优，结果是 1。`pick(1, s)` 则恰好匹配第二份，结果是 2。

这里把两个阶段分开很重要。先查找名字，按实参数量和**能否形成允许的转换**筛出可行候选。再比较可行候选。一个函数进入候选集合时，不急着修改实参所在的树，否则排在前面的候选可能先把 s 改成了另一种类型，影响后面候选的判断。

## 把转换的等级相加，会选错什么

现在调用 `pick(s, s)`。只看本例用到的标准转换，在实验平台上按优先程度有精确匹配、提升、一般转换三档。`short` 到 `int` 是整数提升，`short` 到 `double` 是浮点与整数间的转换。

| 可行候选 | 第一个 s | 第二个 s |
|---|---|---|
| A　`(short, double)` | 精确匹配 | 一般转换 |
| B　`(int, short)` | 提升 | 精确匹配 |

如果给三档依次记 0、1、2 分，合计分数 A 是 2，B 是 1，选总分低的办法会调用 B。取第一个参数优先比较，又会调用 A。两种算法都得到了唯一的答案。

在这个例子里，C++ 比较的是**各个位置**。要凭这些转换胜过对方，必须每一项都不差，且至少一项更好。A 输在第二项，B 输在第一项。谁也没有胜过谁，调用有歧义。这种可以出现不可比情形的次序称为偏序。数字可以记住每一档的先后，却没有提供不同参数之间相互抵消的依据。

在[实验目录](../../../../../examples/traditional/README.md)运行

```bash
clang++-14 -std=c++17 -fsyntax-only comparisons/clang/overload.cpp
clang++-14 -std=c++17 -fsyntax-only -DAMBIGUOUS comparisons/clang/overload.cpp
```

第一条由两句 `static_assert` 检查无歧义的选择。第二条多编译一行 `pick(s, s)`。[诊断](../../../../../examples/traditional/results/ambiguous.txt)把两处函数定义都列出来。改用 `pick(s, 1.0)` 确实能消掉错误，但这一步还替调用者决定了该运行第一份函数。编译器缺少依据时，把选择留给调用者有实际含义。

## 把选中的函数和隐式转换记回语法树 {#检查结束以后该保存什么}

回到单签名的[调用节点](./function-signatures.md)。原来的 `invoke` 里有一个函数名和顺序排列的实参，因为名字本身就唯一。一旦引入重载，应该让调用指向**选中的声明**，并在实参上保留选定的转换。例如只保留 A 这份定义，调用 `pick(s, s)` 就能成立，第二项需要从 `short` 转到 `double`。后续生成代码时不能仅凭两个 `short` 猜测调用约定。

完整的 C++ 还会考虑引用绑定、模板以及其他决胜条件。可对照标准草案的[最佳可行函数](https://eel.is/c%2B%2Bdraft/over.match.best.general)和[隐式转换序列的排序](https://eel.is/c%2B%2Bdraft/over.ics.rank)。这些规则只用于对照，实验中的 `.toy` 仍然要求精确匹配。

至此，只看一句 `return`，已经能判断它有没有按约定交出合适的值。把整句删掉，余下的表达式可能照样全都合法。[还有谁负责发现函数漏掉了返回？](./fallthrough.md)
