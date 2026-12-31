---
title: 从 V8 的字节码与执行记录定位一次去优化
description: 把真实记录中的三个字节码偏移分别放回循环回边、外层调用和内层取值，复算下标 39000 处的局部量。
keywords: V8、TurboFan、OSR、去优化、字节码偏移、内联帧、wrong call target
updated: 2026-12-30
pageClass: compact-tables
---

<script setup>
import Bytecode from './Bytecode.vue'
</script>

# 从 V8 的字节码与执行记录定位一次去优化

[这次 V8 执行](../../../../../examples/compiler-architecture/feedback/results/engine.txt)留下三个不同的字节码偏移。进入优化代码时记了 25，后来读出的两个帧分别记了 14 和 55。一开始很难从这些数字看出，程序究竟退回了多远。

## 用一个长循环产生一次晚到的变化

[JavaScript 程序](../../../../../examples/compiler-architecture/feedback/loop.js.txt)只调用一次 `score(40000)`。所有表项都指向 A，只有 `targets[39000]` 换成 B。为免保存四万个事件，程序用计数器检查每一次写出必须恰好按次序发生。

```js
function step(i, s) {
  const k = 2*i + 1
  if (next !== i) throw Error('order')
  ++next
  return s + targets[i](k)
}
```

在 Node 20.20.1、V8 11.3.244.8-node.34 上，关闭并发重编译以方便读日志。这次记录里出现了 `score` 的 TurboFan OSR 编译、入口交接，接着出现 `wrong call target`。下面只保留定位所需的字段。

```text
OSR - entry. function: score, osr offset: 25
bailout (kind: deopt-eager, reason: wrong call target)
reading input frame score => bytecode_offset=14
reading input frame step  => bytecode_offset=55
```

`OSR - entry` 证实本次调用进入了优化代码。仅有编译完成的日志还不能确认这一点。失效原因指出了调用目标，后面的帧记录则回答另一个问题，运行时打算把哪段计算交回去。

## 按函数分别查偏移

字节码偏移是相对于**各自函数的字节码数组**的。`score` 和 `step` 都有一个偏移 14，它们没有理由代表相同的指令。

<Bytecode />

第一个 25 指向 `score` 的 `JumpLoop`。那里是回到循环头的边。这次进入优化代码与这条回边关联，并非执行到第 25 轮，也不能据此推出当时的 $i$。

随后恢复信息里的 `score:14` 是调用 `step` 的指令。`score:19` 接收它的结果。外层调用关系必须保留，不能因为看到 14 就再执行一次完整的 `step`。运行时还记录了更内层的 `step:55`，并分别为这两个函数构造了未优化帧。

最有意思的是 `step:55`。那条指令是 `GetKeyedProperty`，按下标读取目标。真正发出调用的 `CallProperty1` 在 59。虽然失败原因叫“调用目标不符”，恢复却可以选在更早的取值处。这里用普通数组和固定表项，重新取值不会改变程序含义。若取属性会执行用户定义的 getter，就不能照着这个结果任意重读。

## 让机器记录和前缀和互相校验

在内层帧的输入中能找到 39000、1521000000 和 78001。独立从程序推一次。

- 前 39000 轮全是 A，$s=39000^2=1\,521\,000\,000$。
- 当前 $i=39000$，本轮局部量 $k=2i+1=78001$。
- 如果全是 A，结果为 $40000^2$。现在有一项从 $k$ 变为 $3k$，因此最终结果是 $1\,600\,156\,002$。

实际输出 `1600156002 40000`。写回 `next` 的指令在 `step:46`，早于 55。若回到本轮开头重新检查，`next` 已是 39001，无法再次通过与 $i$ 的比较。这里能同时核对恢复位置、局部值和事件次序。

## 去优化时，外层栈帧还需要旧的累加值吗 {#同一个旧和-外帧还用得着吗}

`step` 要把计算结果加到旧和上，当然需要 1521000000。外层 `score` 呢？回到字节码，`score:19` 的 `Star0` 把调用结果直接写入 r0，覆盖旧和，随后才推进循环。外帧恢复后没有机会再读这个旧值。

[只改循环体](../../../../../examples/compiler-architecture/feedback/live.js.txt)，让调用者在接受新结果前先检查一次。

```js
const t = step(i, s)
if (t < s) throw Error('sum')
s = t
```

本例每一项都为正，两份程序输出一样。但新字节码在偏移 19 用 `Star2` 保存返回值，20 用 `Ldar r0` 读回旧和，22 才比较。对照[两次恢复的输入记录](../../../../../examples/compiler-architecture/feedback/results/live.txt)，外帧的第 4 号输入从 `optimized out` 变成了 1521000000。内帧第 3 号输入始终是这个数。改变以后，两者甚至来自同一处 `[fp - 96]`。

这里用源程序、字节码和单处变化前后的记录一起确定旧值的用途。编号按各自帧的输入列表读，不等于字节码寄存器号。只需要一份机器存储，就可以恢复两个逻辑位置。这次 `score` 的回边也从 25 移到了 47，继续沿用旧编号就会找错指令。

回到内帧，V8 的记录直接提供了 78001，而[小解释器](./rebuild.md)会从 $p$ 重算它。同一个源变量可以有不同的恢复办法。读取日志时应当按实际字节码与版本判断，[实验手册](../../../../../examples/compiler-architecture/feedback/README.md)给出了重跑命令。改变循环长度、编译时机或引擎版本，可能见到别的退出，甚至完全没有这次退出。
