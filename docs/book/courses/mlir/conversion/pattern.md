---
title: 从限幅语义构造转换模式
description: 证明带符号的两步展开，追踪 OpConversionPattern 中的属性、操作数和替换值。
keywords: OpConversionPattern、ConversionPatternRewriter、OpAdaptor、getDependentDialects、有符号比较
updated: 2026-12-27
pageClass: compact-tables mlir-conversion
---

# 从限幅语义构造转换模式

设上下界是能用有符号 32 位整数表示的 $l\le h$。取出限幅的定义，直接问每一段输入最终该得到什么。

| 输入 | 先取 $\max_s(x,l)$ | 再与 $h$ 取 $\min_s$ |
|---|---|---|
| $x<l$ | $l$ | $l$ |
| $l\le x\le h$ | $x$ | $x$ |
| $h<x$ | $x$ | $h$ |

第一行最后一步用了 $l\le h$。第二行覆盖了两个端点。三行只挑选已有的数，即使 $x$ 是最小负数，也没有先算差再比较时可能发生的溢出。

## 操作名里的符号约定

`i32` 没写正负。用哪个次序比较由操作决定。对 $x=0,l=-4,h=7$，若误用无符号的最大值，位串 `0xfffffffc` 会胜出，再做无符号最小值得 7，恰恰改坏了原本在范围内的 0。

把上表翻译成创建操作的代码，`rw` 是驱动器交给模式的 `ConversionPatternRewriter`，`loc` 取自原来的限幅。

```cpp
auto lo = rw.create<arith::ConstantIntOp>(loc, l, 32);
auto hi = rw.create<arith::ConstantIntOp>(loc, h, 32);
Value boundedBelow = rw.create<arith::MaxSIOp>(loc, x, lo);
return rw.create<arith::MinSIOp>(loc, boundedBelow, hi);
```

## 原操作提供界限，适配器提供输入

[LowerClamp](../../../../../examples/mlir/scalar-compiler/conversion/Lower.cpp) 继承 `OpConversionPattern<my::ClampOp>`。模式只匹配这种根操作。对已经验证过的输入，所有上下界都适用，因此这里没有额外匹配条件。

```cpp
LogicalResult matchAndRewrite(my::ClampOp op, OpAdaptor a,
                             ConversionPatternRewriter &rw) const override {
  rw.replaceOp(op, clip(rw, op.getLoc(), a.getInput(),
                        op.getMinimum(), op.getMaximum()));
  return success();
}
```

`op` 给出旧操作的名字、位置和上下界。`a` 按旧操作的参数名，提供转换驱动器当前为这些参数找到的值。这里第一个输入碰巧还是 `%x`。下一章会遇到读取范围值的操作，旧操作数仍然携带上下界，适配器交来的却已是另一个操作定义的裸整数。若从旧操作上重新取输入，就绕过了这份关联。

原操作只有一个结果，`replaceOp` 告诉驱动器以后用最小值操作的结果代表它。后面还有一次限幅需要读这个值。在哪一刻去改那个使用点，留给驱动器决定，第 32 章会观察它的回退过程。

## 把模式装入这一次转换

向 `RewritePatternSet` 添加 `LowerClamp` 时传入类型转换器和上下文，再把模式集与目标交给 `applyFullConversion`。同一个工具里有别的 Pass 能展开 `my.opaque_clamp`，并不会让那条规则自动进入这个集合。

还有一个很容易被样例掩盖的依赖。`getDependentDialects` 要声明可能新建的操作所属的方言。若一开始就读入 `arith.constant`，解析时已经加载了 `arith`。换成本章开头的输入，模块没有一条 `arith` 操作，第一条常量将由转换自己创建。用这类最小输入，才看得出 Pass 是否能独立工作。
