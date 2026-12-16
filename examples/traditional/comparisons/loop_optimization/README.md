# 第 16 章实验　循环依赖与 Clang 生成的两条循环

一个只给数组元素加一的循环，既可以更新彼此独立的元素，也能让一个数沿着数组一路传下去。决定差别的是调用时传入的两个地址。

从仓库根目录进入 `examples/traditional/comparisons/loop_optimization/`。参考环境为 x86-64 Linux、Clang 和 opt 14.0.0。只看编译器的选择，可以直接读 [add1.ll](./results/add1.ll) 和 [bias.ll](./results/bias.ll)。自己编译时把新文件放在 `runs/`。

## 改变两个数组的相对位置

把 [add1.c](./add1.c)、[bias.c](./bias.c) 和 [check.c](./check.c) 放在同一目录。保留断言和浮点求和顺序。

```sh
mkdir -p runs
clang-14 -std=c11 -O3 -fno-fast-math -fno-unroll-loops \
  add1.c bias.c check.c -o runs/check
./runs/check
```

开头两行都从数组 `[10, 20, 30, 40, 50]` 出发。第一行调用 `add1(a + 1, a, 4)`。第一次写进 `a[1]` 的 11 马上成为下一次读取的值。第二行故意先读完四个输入再写回，等于在计算开始前拍下了一份快照。

```text
sequential    10 11 12 13 14
snapshot      10 11 21 31 41
```

`check_add1` 还会把长度从 0 变到 32，目的区相对源区的偏移从 −32 变到 32。它把原函数和手写四次展开的结果逐格对照顺序循环。四次展开仍然逐次读写，与上面的快照有何区别，可以从第二次读取开始追。

## 在 IR 中找到分流的位置

```sh
clang-14 -std=c11 -O3 -fno-unroll-loops -Rpass=loop-vectorize \
  -fdebug-compilation-dir=. -fno-discard-value-names \
  -S -emit-llvm add1.c -o runs/add1.ll
opt-14 -passes='print<loops>' -disable-output runs/add1.ll
```

参考构建报告的向量宽度是 4。`opt-14` 找到 `vector.body` 和 `for.body`。从入口沿分支走一遍，分别找出长度不足、地址可能重叠、向量主体完成后仍有尾项时，标量循环从哪一个下标开始。可对照[向量化与标量收尾](../../../../docs/book/courses/traditional-compiler/optimization/vectorization.md)。

## 偏置地址不变，读取能否提前

```sh
clang-14 -std=c11 -O2 -fno-vectorize -fno-slp-vectorize \
  -fno-unroll-loops -fno-discard-value-names \
  -S -emit-llvm bias.c -o runs/bias.ll
```

在 `check_bias` 中，第一次调用用 `y[0]` 本身作偏置，第二次用独立变量保存初值。输出 `live / saved  31 / 21`。在两份函数的 IR 中找 `load i32, i32* %p`，前者在 `for.body`，带 `restrict` 的版本在 `for.body.lr.ph`。再看 `n = 0` 的出口，确认两条路径都跳过了这次读取。不要把与输出重叠的偏置传给要求分离的版本。

## 同一程序中的其他对照

| 入口 | 本次输出 | 解释 |
|---|---|---|
| `check_order` | `A[2][0]  4 / 102` | [交换两层循环](../../../../docs/book/courses/traditional-compiler/optimization/dependences.md)改变了读到的那次写入。 |
| `check_order` | `FP32 sums  1 / 2` | 按行、按列累加时，丢失低位的时机不同。 |
| `check_tiles` | `BN=3` 和 `BN=4` 都得到 `105 / 166` | [分块矩阵乘法](../../../../docs/book/courses/traditional-compiler/optimization/tiling.md)的乘加次数与末格相同，数据复用机会可以不同。 |

换用其他版本或目标时，编译器可能换一种检查方式、向量宽度或收尾代码。先核对数值，再解释自己的 IR。这里没有测量运行时间。
