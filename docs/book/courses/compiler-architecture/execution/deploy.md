---
title: 用独立进程检验装载与调用
description: 从共享库的动态符号和依赖追到一次真实调用，分辨打开、解析、绑定和交付四种证据。
keywords: 独立部署、Linux、共享库、动态链接、dlopen、dlsym、运行时依赖、独立装载
updated: 2026-12-30
pageClass: compact-tables
---

# 用独立进程检验装载与调用

现在拿走构图程序和编译驱动。把下面两份文件放进一个新目录。

```text
deploy/
    client
    pair.so
```

`client` 是事先按[同一份头文件](../../../../../examples/compiler-architecture/execution/pair.h)编译的 C 程序，运行时才打开 `pair.so`。它不读取源图、指令生成器或 MLIR。两份文件以外还需要什么？先查依赖，再让进程实际运行。

## 声明的依赖和运行时才决定的名字

[本次构建记录](../../../../../examples/compiler-architecture/execution/results/native.txt)中，`readelf -d` 在两个文件的 `NEEDED` 项里都只列出 `libc.so.6`。这两张表里甚至没有从 `client` 到 `pair.so` 的边。原因是后者的路径到程序运行时才从命令行取得。只按这张表复制依赖，就会把模型库落下。

再用 `nm -D --defined-only pair.so` 查动态导出，能读到 `pair_v1`。内核 `dot` 和 `post` 没有作为公共符号导出。把内核留在库内，让装载者只依赖一次完整调用的接口，日后就可以在允许的条件下更换内部划分。

## 分别触发动态库装载失败和入口符号查找失败 {#分开制造两种失败}

[客户端](../../../../../examples/compiler-architecture/execution/client.c)用 [dlopen](https://man7.org/linux/man-pages/man3/dlopen.3.html) 打开文件。`RTLD_NOW` 要求在这次装载返回前处理所需的未定义符号。应用自己接下来要查的那个名字，仍要显式请求。

```c
dlerror();
Entry entry = (Entry)dlsym(lib, argv[2]);
const char *error = dlerror();
```

按照 [dlsym 的错误约定](https://man7.org/linux/man-pages/man3/dlsym.3.html)，先清理先前的错误，再读取本次查询的诊断。这个客户端还要求查到的函数地址非空。我们只对受信任、已知和头文件相容的库使用约定入口。

在[配套手册](../../../../../examples/compiler-architecture/execution/README.md)的部署目录下分别执行，退出码由教学客户端定义。

| 命令 | 结果 | 已经知道什么 |
|---|---|---|
| `./client ./missing.so pair_v1` | 3 | 文件没有打开，尚未查入口 |
| `./client ./pair.so pair_v2` | 4 | 库已打开，找不到请求的版本 |
| `./client ./pair.so pair_v1` | 0 | 已实际检查版本 1 的一组调用 |

第三次还把长度错误的偏置与部分重叠的输出交给入口。它们都在乘法之前返回错误。通过库级别的检查以后，每一次调用仍有新的事实要核实。

## 能从新进程推出什么

[构建驱动](../../../../../examples/compiler-architecture/execution/native.py)从 Python 启动客户端，给子进程的 `PATH` 设置了一个不存在的目录。客户端从两文件目录运行，同一份代码还可以手工从 shell 调用。调用路径里无需再启动 Python、解析模型或执行编译器。第 4 章的 [TVM 加载程序](../../../../../examples/compiler-architecture/boundaries/deploy.py)也离开了编译进程，但它用 Python 发起请求，并依赖 TVM 的运行时支持。

这次实验仍然使用本机的 Linux 装载器、系统库、CPU 和浮点环境。它没有在另一种操作系统或另一代处理器上测试。也不能由一次成功执行断言任意未来分支都不会装入额外的库。

三个命令中，前两次都没有发起模型计算。下面把故障从装载阶段移入 `post`，再看调用者得到的错误还能不能按相同方式处理。
