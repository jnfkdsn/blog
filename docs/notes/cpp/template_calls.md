---
order: 1.3
title: 读懂带类型参数的函数调用
updated: 2026-11-24
---

# 读懂带类型参数的函数调用

读 C++ 框架时经常遇到 `someFunction<SomeType>(...)`。本篇先用一个打印名字的程序解释：尖括号里的类型和圆括号里的值，分别给了函数什么信息。它与上一篇的外部代码生成是不同机制。

## 1. 先看 AddTag 是什么

```cpp
struct AddTag {
  static const char *name() { return "add"; }
};
```

这是一个类类型，名为 AddTag；struct 的成员默认公开。这里没有保存数据的成员，只有一个返回名字的函数。`static` 使它成为静态成员函数，可以通过 `AddTag::name()` 调用，不必先创建 AddTag 对象。

`const char *` 在这个例子中指向字符串字面量。可以先把这个返回值理解为供输出的名字，不需要先展开字符串库。

类定义告诉编译器有哪些成员。程序调用相应方法并输出返回值时，才会打印 add。

## 2. 用类型参数选定要查询的名字

完整程序如下：

<!-- cpp-source: templates/main.cpp -->
```cpp
#include <iostream>

struct AddTag {
  static const char *name() { return "add"; }
};

template <typename T>
void announce(int count) {
  std::cout << T::name() << ": " << count << '\n';
}

int main() {
  announce<AddTag>(2);
  announce<AddTag>(3);
}
```

`template <typename T>` 声明 T 是一个类型参数。编译器处理 `announce<AddTag>(2)` 时，知道这一版本的 T 是 AddTag，所以函数体中的 `T::name()` 指向 `AddTag::name()`。

将这个具体版本写成普通函数的等价示意如下：

```cpp
void announce_for_AddTag(int count) {
  std::cout << AddTag::name() << ": " << count << '\n';
}
```

程序运行时，第一次调用的 count 是 2，第二次是 3，因此输出：

<!-- cpp-output: template -->
```text
add: 2
add: 3
```

两次调用使用同一个模板特化，传入不同运行参数。类型在编译时确定，函数中的输出在运行时发生。

复现命令从 workspace 根目录运行：

```bash
mkdir -p artifacts/builds/cpp-foundations
c++ -std=c++17 aicompiler-labs/common/cpp-foundations/templates/main.cpp \
  -o artifacts/builds/cpp-foundations/template-demo
artifacts/builds/cpp-foundations/template-demo
```

## 3. 类型参数没有偷偷创建对象

在 `announce<AddTag>(2)` 里：

| 位置 | 含义 |
|---|---|
| `AddTag` | 告诉编译器用哪个类型实例化函数模板 |
| `2` | 本次调用传给 count 的普通参数 |

这句代码没有创建一个 AddTag 对象交给 announce。能够调用 name，是因为本例把它定义成静态成员。

换用 int 会在实例化时失败，因为函数体需要 Type::name()，而 int 缺少该成员。这就是模板对类型参数提出的接口要求。

## 4. 回到框架中的写法

以后看到 `addOperations<AddOp>()` 时，可以先读出语法：调用一个函数模板，把 AddOp 作为类型参数，没有普通实参。它内部能利用 AddOp 提供的静态信息做登记，是函数实现规定的行为；尖括号本身不具备“注册”的特殊含义。

`create<AddOp>(...)` 以 AddOp 作为类型参数，具体构造过程由 create 的实现规定。阅读模板调用时，需要同时看类型参数和被调用函数的职责。

announce 通过类型参数选择 name() 并输出，展示了类型怎样参与函数逻辑。MLIR 注册代码还会在此基础上构造注册记录和回调。

更复杂的参数包、继承、CRTP 与模板约束，在遇到具体需要时再深入[模板与编译期编程](./templates)。本篇的目标是能区分类型参数、普通参数、类型定义和对象构造，并认识到模板函数也可以在运行时执行。

试着解释：如果把 AddTag::name 的返回值改为 `"addition"`，为什么需要重新构建程序？如果只把第一次调用的 2 改为 8，改变的是类型参数还是普通参数？
